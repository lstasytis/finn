# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""RapidWright island flow as a benchmark of the finn-examples models (test2/islands only).

Per model and committed folding (``_small.json`` first, then the full one):

* ``islands_prep``: the cached reference estimate's convert-phase checkpoint, continued through
  ``phase_build_hardware`` (committed folding, FIFOs sized analytically, HW code and IP
  generated) for the board the island flow builds for (``ISLANDS_BOARD``). Shared by both
  jobs below, cached in ``$FINN_BUILD_DIR/isl_prep_<tag>_*``.
* ``run_islands_job(..., "islands")``: ``PYNQBuild`` with the island flow (cold: own HLS IP
  library, no build cache; per-node synthesis, greedy island planner; shells cached in
  ``$FINN_BUILD_DIR/rwislands/shells``, a shell build is reported and subtracted), then
  ``verify_accel`` (post-route netlist of the stitched accelerator + shell bridges, xsim) on the
  model's golden input, its output compared with the golden output through the dataflow
  parent's pre-/post-processing.
* ``run_islands_job(..., "baseline")``: FINN's regular Vivado ``PYNQBuild`` of the same
  checkpoint (the reference time).

Both use the CPUs the process may run on (``taskset``) as their thread cap and record it with
the 1-min load at start and end. Results: ``report/feature_metrics.json`` of the job's output
dir."""

import pytest

import fcntl
import glob
import json
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from benchmark_helpers import find_cached_build

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.util.basic import make_build_dir

# board of the island flow per model board: islands support the ZCU104 (Zynq shell) and the
# U55C (Vivado-only shell); AUP-ZU3_8GB / KV260_SOM models are built for the ZCU104 with
# their own folding; Versal boards have no shell
ISLANDS_BOARD = {
    "ZCU104": "ZCU104",
    "AUP-ZU3_8GB": "ZCU104",
    "KV260_SOM": "ZCU104",
    "U55C": "U55C",
}
PREP_PHASE = "phase_build_hardware"
# island-flow results without a P&R result (nothing to compare a baseline time with)
NO_BASELINE_STATUS = ("unsupported_vendor_ip", "shell_failed", "no_result")
VERIFY_ATOL = 1e-3


def islands_board(board):
    """Board the island flow builds a model of ``board`` for (skips Versal boards)."""
    if board not in ISLANDS_BOARD:
        pytest.skip("no island-flow shell for %s" % board)
    return ISLANDS_BOARD[board]


def _cached_build(prefix, build_fn, done_file):
    build_dir = os.environ["FINN_BUILD_DIR"]
    with open(os.path.join(build_dir, prefix + "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output_dir = find_cached_build(prefix)
        if output_dir is None or not os.path.isfile(os.path.join(output_dir, done_file)):
            output_dir = make_build_dir(prefix)
            build_fn(output_dir)
        return output_dir


def islands_prep(tag, board, make_cfg, ref_dir):
    """Cached build dir with the committed-folding design after ``PREP_PHASE`` for the
    island-flow board of ``board``. ``make_cfg(output_dir, **overrides)`` is the model's
    configure_build (with its size and step list) and ``ref_dir`` its reference estimate."""
    iboard = islands_board(board)
    _phase("prep")

    def build_prep(output_dir):
        cfg = make_cfg(
            output_dir,
            generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
            stop_step=PREP_PHASE,
            verify_steps=[],
            save_intermediate_models=True,
            # ISLANDS_PREP_NO_FIFO_SIZING=1: FIFO depths of the folding / defaults (ESPCN: the
            # analytical sizer's characterization rtlsim stalled for > 10 h)
            auto_fifo_depths=os.environ.get("ISLANDS_PREP_NO_FIFO_SIZING") != "1",
            auto_fifo_strategy="heuristic_analytical",
            stitched_ip_gen_dcp=False,
        )
        # the model's own build config (folding etc.), built for the island-flow board
        cfg.board = iboard
        cfg.fpga_part = None
        os.makedirs(os.path.join(output_dir, "intermediate_models"), exist_ok=True)
        parent = "intermediate_models/dataflow_parent.onnx"
        shutil.copy(os.path.join(ref_dir, parent), os.path.join(output_dir, parent))
        checkpoint = os.path.join(ref_dir, "intermediate_models", "phase_convert_to_hardware.onnx")
        t0 = time.time()
        assert build.build_dataflow_cfg(checkpoint, cfg) == 0, "prep build failed: " + output_dir
        info = dict(
            board=iboard,
            model_board=board,
            clk_ns=cfg.synth_clk_period_ns,
            ref_dir=ref_dir,
            verify_input_npy=cfg.verify_input_npy,
            verify_expected_output_npy=cfg.verify_expected_output_npy,
            prep_s=time.time() - t0,
            fifo_sizing="heuristic_analytical" if cfg.auto_fifo_depths else "none",
        )
        with open(os.path.join(output_dir, "islands_prep.json"), "w") as f:
            json.dump(info, f, indent=2)

    return _cached_build(f"isl_prep_{tag}_{iboard}_", build_prep, "islands_prep.json")


def _phase(name):
    """Phase of the job for islands_driver.py: prep (estimate / HLS, mostly serial), build
    (the timed bitfile flow), verify (single-threaded simulation, outside the job's lane)."""
    if os.environ.get("ISLANDS_PHASE_FILE"):
        with open(os.environ["ISLANDS_PHASE_FILE"], "w") as f:
            f.write(name + "\n")


def _thread_cap():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def _sdp_io(parent_file, in_npy, frames):
    """(SDP input frames, function mapping SDP output frames to the parent's output) of the
    dataflow parent for the golden input frames."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.onnx_exec import execute_onnx

    parent = ModelWrapper(parent_file)
    nodes = list(parent.graph.node)
    sdps = [i for i, n in enumerate(nodes) if n.op_type == "StreamingDataflowPartition"]
    assert len(sdps) == 1, "expected one dataflow partition in the parent"
    k = sdps[0]
    sdp = nodes[k]
    gin = parent.graph.input[0].name
    ishape = tuple(parent.get_tensor_shape(gin))
    sdp_in = []
    for f in range(frames):
        x = in_npy[f : f + 1].reshape(ishape)
        if k == 0:
            sdp_in.append(x.reshape(parent.get_tensor_shape(sdp.input[0])))
        else:
            ctx = execute_onnx(parent, {gin: x}, True, nodes[0], nodes[k - 1])
            sdp_in.append(ctx[sdp.input[0]])
    sdp_in = np.concatenate(sdp_in, axis=0)

    def post(sdp_out):
        outs = []
        oshape = tuple(parent.get_tensor_shape(sdp.output[0]))
        for f in range(frames):
            y = sdp_out[f : f + 1].reshape(oshape)
            if k == len(nodes) - 1:
                outs.append(y)
            else:
                ctx = execute_onnx(parent, {sdp.output[0]: y}, True, nodes[k + 1], nodes[-1])
                outs.append(ctx[parent.graph.output[0].name])
        return np.concatenate(outs, axis=0)

    return sdp_in, post


def _timing(rpt):
    from finn.util.rwislands.flow import timing_summary

    return timing_summary(rpt) if rpt else {}


def _utilization(model):
    from finn.analysis.fpgadataflow.post_synth_res import post_synth_res

    try:
        res = model.analysis(post_synth_res)
    except Exception as e:  # report only
        return {"error": str(e)}
    top = res.get("(top)") or {}
    return {k: top.get(k) for k in ("LUT", "FF", "BRAM_36K", "BRAM_18K", "URAM", "DSP") if k in top}


def verify_islands(job_dir, islands_dir, prep_dir, info, frames, variants="dr"):
    """verify_accel of an island build on the golden input; returns the verification dict
    (``golden_match``: the stitched accelerator's output, through the dataflow parent's
    post-processing, equals the golden output)."""
    vdir = os.path.join(job_dir, "verify")
    os.makedirs(vdir, exist_ok=True)
    in_npy = np.load(info["verify_input_npy"])
    exp_npy = np.load(info["verify_expected_output_npy"])
    frames = max(1, min(frames, in_npy.shape[0]))
    sdp_in, post = _sdp_io(
        os.path.join(prep_dir, "intermediate_models", "dataflow_parent.onnx"), in_npy, frames
    )
    np.save(os.path.join(vdir, "sdp_in.npy"), sdp_in)
    # AXI-Lite polls bound the simulated time: ~4 cycles per poll, from the estimated latency
    perf = _load_json(os.path.join(prep_dir, "report", "estimate_network_performance.json")) or {}
    cycles = perf.get("critical_path_cycles", 0) + frames * perf.get("max_cycles", 0)
    max_polls = int(2 * cycles / 4) + 50000
    script = os.path.join(os.environ["FINN_ROOT"], "experiments", "dynarapid", "verify_accel.py")
    cmd = [
        sys.executable,
        script,
        "--accel-dir",
        islands_dir,
        "--out",
        vdir,
        "--input-npy",
        os.path.join(vdir, "sdp_in.npy"),
        "--driver-shapes",
        os.path.join(job_dir, "driver_shapes.json"),
        "--lite-words",
        "0",
        "--max-polls",
        str(max_polls),
        "--variants",
        variants,
    ]
    t0 = time.time()
    with open(os.path.join(vdir, "verify.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=vdir)
    summary = _load_json(os.path.join(vdir, "verify_accel.json")) or {}
    res = dict(rc=rc, frames=frames, verify_s=time.time() - t0, max_polls=max_polls)
    res.update({k: summary.get(k) for k in ("dr_done", "ref_done", "dr_sim_ns", "ref_sim_ns")})
    for variant in variants.split(","):
        fn = summary.get("%s_out_npy" % variant)
        if fn is None:
            res["%s_golden_match" % variant] = False
            continue
        out = post(np.load(fn))
        exp = exp_npy[:frames]
        match = out.size == exp.size and bool(
            np.isclose(exp, out.reshape(exp.shape), atol=VERIFY_ATOL).all()
        )
        res["%s_golden_match" % variant] = match
        res["%s_out_head" % variant] = out.flatten()[:8].tolist()
    res["exp_head"] = exp_npy[:frames].flatten()[:8].tolist()
    res["golden_match"] = res.get("dr_golden_match", False)
    return res


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def run_islands_job(tag, prep_dir, flow):
    """One timed bitfile build of the prep checkpoint: ``flow`` = "islands" (island flow +
    verify_accel) or "baseline" (FINN's Vivado flow). Writes and returns the metrics."""
    from qonnx.core.modelwrapper import ModelWrapper

    from finn.transformation.fpgadataflow.make_pynq_proj import PYNQBuild

    info = _load_json(os.path.join(prep_dir, "islands_prep.json"))
    board, clk_ns = info["board"], info["clk_ns"]
    if flow == "baseline":
        # no reference time needed when the island flow could not build this design at all
        isl = sorted(
            glob.glob(
                os.path.join(
                    os.environ["FINN_BUILD_DIR"],
                    f"islands-islands_{tag}_{board}_*",
                    "report",
                    "feature_metrics.json",
                )
            ),
            key=os.path.getmtime,
        )
        status = (_load_json(isl[-1]) or {}).get("status") if isl else None
        if status in NO_BASELINE_STATUS:
            pytest.skip("island flow %s: no baseline" % status)
    out = make_build_dir(f"islands-{flow}_{tag}_{board}_")
    threads = int(os.environ.get("ISLANDS_THREADS") or _thread_cap())
    os.environ["NUM_DEFAULT_WORKERS"] = str(threads)
    # trusted configuration: per-node synthesis (no batch), no build cache
    os.environ["FINN_RWI_SYNTH_BATCH"] = "0"
    os.environ.pop("FINN_RWI_CACHE", None)
    os.environ.pop("FINN_RWI_SPLIT", None)
    os.environ.setdefault("DYNARAPID_VIVADO_SLOTS", str(threads))
    # a thread cap of a few lanes on a loaded machine: the second island attempt (routing margin)
    # only after a failed first one, not speculatively, and island time limits for the
    # oversubscribed case (the defaults are calibrated on an idle machine; MobileNet's islands
    # all timed out at 8 threads)
    os.environ.setdefault("FINN_RWI_ISLAND_HEDGE", "86400")
    os.environ.setdefault("FINN_RWI_ISLAND_TIMEOUT", "21600")
    # islands missing setup on their own still go to the assembly: the build then ends as
    # timing_failed with its time measured (FINN's flow writes its bitstream either way)
    os.environ.setdefault("FINN_RWI_ISLAND_ALLOW_NEG_SLACK", "1")
    if clk_ns < 5.0:
        # above 200 MHz on the Zynq: boundary islands (IODMAs) next to the shell
        os.environ.setdefault("FINN_RWI_ZYNQ_ANCHOR", "1")
    model = ModelWrapper(os.path.join(prep_dir, "intermediate_models", PREP_PHASE + ".onnx"))
    dr = None
    if flow == "islands":
        dr = {
            "flow": "islands",
            "islands": "auto",
            "workers": threads,
            "out_dir": os.path.join(out, "islands"),
            "shell_lib": os.path.join(os.environ["FINN_BUILD_DIR"], "rwislands", "shells"),
            "library_dir": os.path.join(out, "iplib", "lib"),
            "fallback": False,
        }
    metrics = dict(
        test="islands-" + flow,
        tag=tag,
        board=board,
        model_board=info["model_board"],
        clk_ns=clk_ns,
        prep_dir=prep_dir,
        output_dir=out,
        threads=threads,
        load_start=os.getloadavg()[0],
        mem_avail_start_gb=_mem_avail_gb(),
        git=_git(),
    )
    # the job's temporary FINN dirs (stitched IPs, HLS, Vivado projects) inside its output dir,
    # the island flow's caches (devices, Java classes, shells) shared
    _phase("build")
    real_build_dir = os.environ["FINN_BUILD_DIR"]
    tmp = os.path.join(out, "tmp")
    os.makedirs(os.path.join(real_build_dir, "rwislands"), exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    os.symlink(os.path.join(real_build_dir, "rwislands"), os.path.join(tmp, "rwislands"))
    os.environ["FINN_BUILD_DIR"] = tmp
    t0 = time.time()
    error = None
    try:
        model = model.transform(
            PYNQBuild(
                board, clk_ns, partition_model_dir=os.path.join(out, "partitions"), dynarapid=dr
            )
        )
    except Exception:
        error = traceback.format_exc()
    finally:
        os.environ["FINN_BUILD_DIR"] = real_build_dir
    metrics.update(total_s=time.time() - t0, load_end=os.getloadavg()[0], error=error)
    if flow == "islands":
        res = _load_json(os.path.join(out, "islands", "rwislands_zynq.json")) or {}
        shell = res.get("shell") or {}
        # a shell built in this job (one-time cost per board/clock/interface, cached across
        # builds) ran next to the node synthesis: with a cached shell the floorplan starts when
        # the synthesis ends, i.e. the time from synthesis end to shell end is subtracted
        stamps = res.get("stamps") or {}
        shell_s = 0.0
        waited = (shell.get("shell_lock_wait_s") or 0.0) > 1.0
        if (shell.get("status") == "built" or waited) and "shell" in stamps and "synth" in stamps:
            shell_s = max(0.0, stamps["shell"] - stamps["synth"])
        metrics.update(
            status=res.get("status", "no_result"),
            flow_s=res.get("total_s"),
            shell_status=shell.get("status"),
            shell_build_s=shell.get("shell_s") if shell.get("status") == "built" else 0.0,
            shell_subtracted_s=shell_s,
            shell_lock_wait_s=shell.get("shell_lock_wait_s"),
            # the shell is a one-time cost per board/clock/interface (cached across builds)
            time_s=metrics["total_s"] - shell_s,
            stamps=res.get("stamps"),
            islands=len(res.get("islands") or {}),
            floorplan=res.get("floorplan"),
            routing_errors=res.get("nets_with_routing_errors"),
            timing=res.get("timing") or _timing(res.get("timing_rpt")),
            stitch_s=res.get("stitch_s"),
            assembly_s=res.get("assembly_s"),
        )
    else:
        metrics.update(
            status="ok" if error is None else "failed",
            time_s=metrics["total_s"],
            timing=_timing(model.get_metadata_prop("vivado_timing_rpt")) if error is None else {},
        )
    t = metrics.get("timing") or {}
    metrics["timing_met"] = bool(
        t.get("wns") is not None and t["wns"] >= 0 and t.get("whs") is not None and t["whs"] >= 0
    )
    if error is None:
        metrics["utilization"] = _utilization(model)
        metrics["bitfile"] = model.get_metadata_prop("bitfile")
    _write_metrics(out, metrics)
    if flow == "islands" and (error is None or metrics.get("status") == "timing_failed"):
        # (also for a bitstream that misses timing: its netlist is complete)
        with open(os.path.join(out, "driver_shapes.json"), "w") as f:
            json.dump(driver_shapes(prep_dir, board, clk_ns, out), f, indent=2, default=list)
        frames = int(os.environ.get("ISLANDS_VERIFY_FRAMES", "1"))
        # the timed part is over: the (single-threaded) simulation leaves the job's CPU lane
        # to the next build (islands_driver.py reads the phase file)
        if os.environ.get("ISLANDS_PHASE_FILE"):
            _phase("verify")
            os.sched_setaffinity(0, range(os.cpu_count()))
        try:
            metrics["verify"] = verify_islands(
                out, os.path.join(out, "islands"), prep_dir, info, frames
            )
            if not metrics["verify"]["golden_match"]:
                # the stitched-IP RTL reference on the same input: tells a packing problem
                # (both differ) from an island-flow fault (only the island build differs)
                metrics["verify"]["ref"] = verify_islands(
                    out, os.path.join(out, "islands"), prep_dir, info, frames, variants="ref"
                )
            rand = int(os.environ.get("ISLANDS_VERIFY_RANDOM", "0"))
            if rand > 0:
                # the golden output is often one label (TopK): additionally random frames of
                # varied amplitude, island build vs FINN's stitched-IP RTL (byte-exact)
                metrics["verify"]["random"] = verify_random(
                    out, os.path.join(out, "islands"), prep_dir, rand
                )
        except Exception:
            metrics["verify"] = {"error": traceback.format_exc(), "golden_match": False}
        _write_metrics(out, metrics)
    return metrics


def random_ok(r):
    """Island build and stitched-IP RTL wrote the same output; the reference simulation's last
    write burst may miss the drain window (a testbench artifact, seen with the float
    transformer): then every byte it wrote must match and the island build's buffer be complete,
    with at least 95 % of the bytes written by the reference."""
    if r.get("outputs_match") and r.get("ref_wrote_output"):
        return True
    n, w = r.get("output_bytes") or 0, r.get("ref_written_bytes") or 0
    ok = r.get("outputs_match_where_ref_written") and r.get("dr_complete")
    return bool(ok and n and w >= 0.95 * n)


def verify_random(job_dir, islands_dir, prep_dir, frames):
    """verify_accel with random input frames (amplitude varied per frame): island build and
    stitched-IP RTL reference must write identical output buffers."""
    vdir = os.path.join(job_dir, "verify_random")
    perf = _load_json(os.path.join(prep_dir, "report", "estimate_network_performance.json")) or {}
    cycles = perf.get("critical_path_cycles", 0) + frames * perf.get("max_cycles", 0)
    script = os.path.join(os.environ["FINN_ROOT"], "experiments", "dynarapid", "verify_accel.py")
    cmd = [
        sys.executable,
        script,
        "--accel-dir",
        islands_dir,
        "--out",
        vdir,
        "--frames",
        str(frames),
    ]
    cmd += ["--vary-amplitude", "--lite-words", "0", "--max-polls", str(int(cycles / 2) + 50000)]
    os.makedirs(vdir, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(vdir, "verify.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=vdir)
    summary = _load_json(os.path.join(vdir, "verify_accel.json")) or {}
    keys = (
        "dr_done",
        "ref_done",
        "outputs_match",
        "ref_wrote_output",
        "out_head_dr",
        "out_head_ref",
        "output_bytes",
        "ref_written_bytes",
        "dr_complete",
        "outputs_match_where_ref_written",
    )
    res = dict(rc=rc, frames=frames, verify_s=time.time() - t0)
    res.update({k: summary.get(k) for k in keys})
    return res


def driver_shapes(prep_dir, board, clk_ns, out):
    """FINN's PYNQ driver shapes of the prep model, after PYNQBuild's partitioning (IODMAs,
    DWCs, dataflow partitions; no synthesis)."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
    from qonnx.transformation.infer_data_layouts import InferDataLayouts

    from finn.transformation.fpgadataflow.create_dataflow_partition import (
        CreateDataflowPartition,
    )
    from finn.transformation.fpgadataflow.floorplan import Floorplan
    from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
    from finn.transformation.fpgadataflow.insert_iodma import InsertIODMA
    from finn.transformation.fpgadataflow.make_pynq_proj import PYNQBuild
    from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
    from finn.util.basic import get_driver_shapes

    b = PYNQBuild(board, clk_ns)
    model = ModelWrapper(os.path.join(prep_dir, "intermediate_models", PREP_PHASE + ".onnx"))
    model = model.transform(InferDataLayouts())
    pdir = os.path.join(out, "driver_partitions")
    for trn in [
        InsertIODMA(b.axi_port_width),
        InsertDWC(),
        SpecializeLayers(b.fpga_part),
        Floorplan(),
        CreateDataflowPartition(partition_model_dir=pdir),
    ]:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())
    return get_driver_shapes(model)


def assert_islands_job(metrics, flow):
    """A job passes with a bitstream (islands: complete routing, setup and hold met) and,
    for the island flow, the golden output from verify_accel."""
    out = metrics["output_dir"]
    assert metrics.get("error") is None or flow == "islands", "build failed: %s\n%s" % (
        out,
        metrics.get("error"),
    )
    if flow == "islands":
        assert metrics.get("status") == "ok", "island flow %s, see %s" % (metrics["status"], out)
        v = metrics.get("verify") or {}
        assert v.get("golden_match"), (
            "verify_accel: output differs from the golden output (%s)" % out
        )
        r = v.get("random")
        assert r is None or random_ok(r), (
            "verify_accel: random frames differ from the stitched-IP RTL (%s)" % out
        )


def _write_metrics(out, metrics):
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    with open(os.path.join(out, "report", "feature_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def _mem_avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return None


def _git():
    try:
        return subprocess.check_output(
            ["git", "-C", os.environ["FINN_ROOT"], "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


def islands_cleanup(metrics):
    """Delete the bulky intermediates of a passing job (checkpoints, netlists, sources, Vivado
    projects, simulation snapshots); reports, logs, the bitstream and the metrics stay."""
    keep = re.compile(r"\.(json|log|rpt|txt|bit|hwh|xml|npy|sh|tcl)$")
    for root, dirs, files in os.walk(metrics["output_dir"], topdown=False):
        for fn in files:
            if not keep.search(fn) and fn != "accel_routed.dcp":
                try:
                    os.remove(os.path.join(root, fn))
                except OSError:
                    pass
