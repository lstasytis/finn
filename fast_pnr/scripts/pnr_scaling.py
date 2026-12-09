# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Place-and-route scalability benchmark: build time of a model, step by step, as its folding is
scaled from 0.25x to 8x of the committed one, on the U55C and the V80, at 100 / 200 / 300 MHz.

A point = (model, board, scale, clock). Its accelerator is ONE island: a DFX reconfigurable module
implemented in the locked, pre-built static design (finn.util.rwislands.dfx1). The
shell, its place and route and its full bitstream are built once per (board, clock, IODMA
interface) and cached; a point only pays for its own node synthesis, placement, routing and
partial bitstream. See README.md.

  frontend(model, board, scale)       model -> folded, FIFO-sized dataflow graph (untimed, cached)
  build_point(model, board, scale, mhz)  IP generation + the timed single-island DFX build
  point_record(...)                   the timed steps of a finished point (one results.jsonl row)
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.join(ROOT, "experiments", "dynarapid")

# model -> (benchmark of tests/benchmark, board whose committed folding is the 1x reference)
MODELS = {
    "tfc-w1a1": ("bnn-pynq:tfc-w1a1", "AUP-ZU3_8GB"),
    "tfc-w1a2": ("bnn-pynq:tfc-w1a2", "AUP-ZU3_8GB"),
    "tfc-w2a2": ("bnn-pynq:tfc-w2a2", "AUP-ZU3_8GB"),
    "lfc-w1a1": ("bnn-pynq:lfc-w1a1", "AUP-ZU3_8GB"),
    "lfc-w1a2": ("bnn-pynq:lfc-w1a2", "AUP-ZU3_8GB"),
    "cnv-w1a1": ("bnn-pynq:cnv-w1a1", "AUP-ZU3_8GB"),
    "cnv-w1a2": ("bnn-pynq:cnv-w1a2", "AUP-ZU3_8GB"),
    "cnv-w2a2": ("bnn-pynq:cnv-w2a2", "AUP-ZU3_8GB"),
    "cybersecurity-mlp": ("cybersecurity-mlp", "AUP-ZU3_8GB"),
    "kws": ("kws", "AUP-ZU3_8GB"),
    "gtsrb": ("gtsrb", "AUP-ZU3_8GB"),
    "vgg10-radioml": ("vgg10-radioml", "ZCU104"),
    "mobilenet_v1": ("mobilenet_v1", "U55C"),
    "resnet50": ("resnet50", "V80"),
}
BOARDS = ("U55C", "V80")
SCALES = (0.25, 0.5, 1, 2, 4, 8)
CLOCKS_MHZ = (100, 200, 300)
# the steps of the stacked bars (README.md "What is measured"): result key -> rm.log stamps
STEPS = {
    "synth": ("synth_wall", "link"),
    "place": ("opt", "place", "phys_opt"),
    "route": ("route",),
    "bitstream": ("bitstream",),
}


def base_dir():
    """The build directory (large): run directories, shells, static designs, frontends, claims, logs."""
    return os.environ.get("PNR_SCALING_DIR") or os.path.join(os.environ["FINN_BUILD_DIR"], "pnr_scaling")


def results_dir():
    """The results (small, in the repository): results*.jsonl, layers/, sweep.log, report/, proof/."""
    return os.environ.get("PNR_RESULTS_DIR") or os.path.join(os.path.dirname(HERE), "results")


def proof_file(board):
    """proof.json of test_shell_time_excluded: the copy in the results, else the build directory's."""
    f = os.path.join(results_dir(), "proof", "proof_%s.json" % board)
    return f if os.path.isfile(f) else os.path.join(base_dir(), "proof", board, "proof.json")


def shell_lib(board):
    return os.path.join(base_dir(), "shells", board)


def clk_ns(mhz):
    return round(1000.0 / mhz, 3)


def scale_tag(scale):
    return ("%g" % scale).replace(".", "p")


def frontend_dir(model, board, scale):
    """scale None: the committed folding (the reference whose throughput the scales multiply)."""
    return os.path.join(base_dir(), "front", board, model, "ref" if scale is None else "s" + scale_tag(scale))


def frontend_model(model, board, scale):
    return os.path.join(frontend_dir(model, board, scale), "frontend", "intermediate_models", "step_set_fifo_depths.onnx")


def point_dir(model, board, scale, mhz, tag=""):
    return os.path.join(base_dir(), "runs", board, "clk%d" % mhz, "%s_s%s%s" % (model, scale_tag(scale), tag))


def _run(cmd, log, env=None, timeout=None):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal

            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            f.write("\nKILLED: time limit of %d s exceeded\n" % timeout)
            return -9


def estimate(model, board, scale):
    """{"fps", "cycles", resources...} of a finished frontend (FINN's estimate reports)."""
    rep = os.path.join(frontend_dir(model, board, scale), "frontend", "report")
    out = {}
    f = os.path.join(rep, "estimate_network_performance.json")
    if os.path.isfile(f):
        p = json.load(open(f))
        out["fps"] = p.get("estimated_throughput_fps")
        out["cycles"] = p.get("max_cycles")
    f = os.path.join(rep, "estimate_layer_resources.json")
    if os.path.isfile(f):
        tot = json.load(open(f)).get("total", {})
        out.update({k.lower(): v for k, v in tot.items()})
    return out


def frontend(model, board, scale, workers=8, timeout=None):
    """The folded, FIFO-sized dataflow model of a point's (model, board, scale); clock independent
    (the folding is given in cycles per frame). scale None: the committed folding. Else FINN's
    folding search (SetFolding) with scale x the committed folding's throughput as its target,
    without relaxation: past the model's saturation the layers keep unfolding, so the design keeps
    growing (experiments/dynarapid/scaling_folding.py). Cached. Returns the model file."""
    out = frontend_model(model, board, scale)
    if os.path.isfile(out):
        return out
    bench, cfg_board = MODELS[model]
    d = frontend_dir(model, board, scale)
    cmd = [sys.executable, os.path.join(EXP, "run_frontend.py"), "--bench", bench, "--board", board,
           "--config-board", cfg_board, "--clk", "10", "--out", d]
    if scale is not None:
        ref = estimate(model, board, None)
        if not ref.get("fps"):
            frontend(model, board, None, workers, timeout)
            ref = estimate(model, board, None)
        assert ref.get("fps"), "no reference throughput for %s on %s" % (model, board)
        cmd += ["--target-fps", repr(ref["fps"] * scale), "--no-relax"]
    env = dict(os.environ, NUM_DEFAULT_WORKERS=str(workers))
    rc = _run(cmd, os.path.join(d, "frontend.log"), env, timeout)
    assert rc == 0 and os.path.isfile(out), "frontend of %s %s x%s failed (rc %s), see %s" % (
        model, board, scale, rc, os.path.join(d, "frontend.log"))
    return out


def saturated_as(model, board, scale):
    """The smallest scale below `scale` whose folding is the same (the model is fully unfolded
    there, a larger throughput target changes nothing): that point is the same design, building it
    again would only repeat a measurement. None if the folding differs or a frontend is missing."""
    def cfg(s):
        f = os.path.join(frontend_dir(model, board, s), "frontend", "final_hw_config.json")
        return open(f).read() if os.path.isfile(f) else None

    mine = cfg(scale)
    if mine is None:
        return None
    for s in sorted(x for x in SCALES if x < scale):
        if cfg(s) == mine:
            return s
    return None


def hls_buildable(fm):
    """Vitis HLS takes streams of at most 8191 bits. An HLS MVAU / VVAU that keeps its weights in
    a memory outside its datapath (mem_mode internal_decoupled) reads PE x SIMD weights per cycle
    from one stream, which a strongly unfolded layer exceeds (GTSRB from 2x on). Such a layer gets
    its weights embedded in the datapath (internal_embedded, the mode of the other binary networks'
    committed foldings); the folding and so the throughput stay as they are. Returns the model
    file to build (a patched copy next to fm, or fm) and the names of the layers changed."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.custom_op.registry import getCustomOp

    out = fm[:-5] + "_embedded.onnx"
    model = ModelWrapper(fm)
    changed = []
    for n in model.graph.node:
        if n.op_type in ("MVAU_hls", "VVAU_hls"):
            inst = getCustomOp(n)
            if inst.get_nodeattr("mem_mode") == "internal_decoupled" and inst.get_instream_width(1) > 8191:
                inst.set_nodeattr("mem_mode", "internal_embedded")
                changed.append(n.name)
    if not changed:
        return fm, []
    if not os.path.isfile(out):
        model.save(out + ".%d.tmp" % os.getpid())
        os.replace(out + ".%d.tmp" % os.getpid(), out)
    return out, changed


def build_model(fm, d, board, mhz, workers=16, shells=None, timeout=None, fresh=True):
    """IP generation and the single-island DFX build of a dataflow model file in directory d
    (always from scratch: cold). Returns record_dir(d) + rc, wall_s."""
    import shutil

    if fresh and os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, os.path.join(EXP, "run_bitfile_experiment.py"), "--model", fm, "--out", d, "--mode", "dfx",
           "--board", board, "--clk", str(clk_ns(mhz)), "--workers", str(workers), "--shell-lib", shells or shell_lib(board)]
    env = dict(os.environ)
    env.setdefault("FINN_RWI_SYNTH_BATCH", "0")  # per-node synthesis (the verified configuration)
    env.setdefault("FINN_RWI_ALLOW_VENDOR_IP", "1")
    t0 = time.time()
    rc = _run(cmd, os.path.join(d, "build.log"), env, timeout)
    rec = record_dir(d)
    rec.update(rc=rc, wall_s=round(time.time() - t0, 1))
    if rc == -9:
        rec["status"] = "timeout"
    return rec


def build_point(model, board, scale, mhz, workers=16, tag="", shells=None, timeout=None, fresh=True):
    """One point of the model sweep. shells: shell library (default: the benchmark's per-board
    cache); tag: suffix of the run directory (repeats). Returns point_record(...) + rc, wall_s."""
    fm, embedded = hls_buildable(frontend(model, board, scale, workers))
    rec = build_model(fm, point_dir(model, board, scale, mhz, tag), board, mhz, workers, shells, timeout, fresh)
    rec.update(model=model, board=board, scale=scale, mhz=mhz, tag=tag)
    if embedded:
        rec["weights_embedded"] = embedded
    return rec


def point_record(model, board, scale, mhz, tag=""):
    rec = record_dir(point_dir(model, board, scale, mhz, tag))
    rec.update(model=model, board=board, scale=scale, mhz=mhz, tag=tag)
    return rec


def record_dir(d):
    """One results row from a build directory: status, the steps (s), timing, utilization and the
    shell / static bookkeeping that shows what was (not) built during the timed run."""
    rec = {"dir": d, "status": "missing"}
    f = os.path.join(d, "islands", "rwislands_zynq.json")
    if not os.path.isfile(f):
        if os.path.isfile(os.path.join(d, "build.log")):
            rec["status"] = "failed_before_flow"
        return rec
    r = json.load(open(f))
    rec["status"] = r.get("status")
    dfx = r.get("dfx") or {}
    st = dict(dfx.get("steps_s") or {})
    st["synth_wall"] = dfx.get("synth_wall_s", (r.get("stamps") or {}).get("synth"))
    rec["stamps_s"] = st
    rec["steps_s"] = {k: round(sum(st.get(x) or 0.0 for x in parts), 1) for k, parts in STEPS.items()}
    known = sum(rec["steps_s"].values())
    # everything else of the model's own Vivado session: opening the static checkpoint, reading the
    # netlist into it, reports, writing the routed module
    rec["other_s"] = round(sum(v or 0.0 for k, v in st.items() if k not in sum(STEPS.values(), ())), 1)
    rec["total_s"] = round(known + rec["other_s"], 1)
    rec["synth_cpu_s"] = dfx.get("synth_cpu_s")
    rec["threads"] = dfx.get("threads")
    rec["wns"] = (r.get("timing") or {}).get("wns")
    rec["whs"] = (r.get("timing") or {}).get("whs")
    rec["routing_errors"] = r.get("nets_with_routing_errors")
    rec["util"] = dfx.get("util") or {}
    rec["rm_cells"] = dfx.get("rm_cells")
    rec["static_cells"] = dfx.get("static_cells")
    rec["shell_status"] = (r.get("shell") or {}).get("status")
    rec["shell_s"] = (r.get("shell") or {}).get("shell_s")
    rec["shell_key"] = (r.get("shell") or {}).get("shell")
    rec["static_status"] = (r.get("static") or {}).get("status")
    rec["static_s"] = (r.get("static") or {}).get("static_s")
    rec["static_key"] = (r.get("static") or {}).get("key")
    if (r.get("static") or {}).get("variant"):
        # a static design variant (rwislands.dfx1.static_margin), absent for the default
        rec["static_variant"] = r["static"]["variant"]
        mt = os.path.join(d, "islands", "work", "rm", "module_timing.rpt")
        if os.path.isfile(mt):
            import re

            m = re.search(r"Slack[^:]*:\s+(-?[\d.]+)ns", open(mt, errors="ignore").read())
            rec["module_wns"] = float(m.group(1)) if m else None
    rec["flow_total_s"] = r.get("total_s")
    rec["partial"] = dfx.get("partial")
    rec["full_bitfile"] = dfx.get("full_bitfile")
    rec["nodes"] = len(r.get("synth") or {})
    rec["route_s"] = route_phases(d, rec["steps_s"].get("route"))
    return rec


def route_phases(d, route_s=None):
    """route_design of a point split by its log: {"init": building the routing database of the
    whole device with the static design's routes, "check": the DFX design rule check that ends
    route_design (single-threaded; grows with the static design, not with the module), "core":
    everything between = routing the module's nets}. {} without a log."""
    import re

    f = os.path.join(d, "islands", "work", "rm", "rm.log")
    if not os.path.isfile(f):
        return {}
    t = open(f, errors="ignore").read()
    i = t.find("Phase 1 Build RT Design")
    j = t.find("route_design: Time", i)
    if i < 0 or j < 0:
        return {}
    sec = lambda x: sum(float(v) * k for v, k in zip(x.split(":"), (3600, 60, 1)))  # noqa: E731
    ph = [(name.strip(), sec(e)) for name, e in
          re.findall(r"^Phase \d+ ([^|\n]+) \| Checksum.*?elapsed = (\d+:\d+:\d+)", t[i:j], re.S | re.M)]
    if len(ph) < 3 or ph[0][0] != "Build RT Design" or ph[-1][0] != "Post-Route Event Processing":
        return {}
    init, check = ph[0][1], ph[-1][1] - ph[-2][1]
    total = route_s if route_s else ph[-1][1]
    return {"init": round(init, 1), "core": round(max(0.0, total - init - check), 1), "check": round(check, 1)}


def worst_path(d):
    """The worst setup path of a point's module build (<d>/islands/work/rm/timing_summary.rpt):
    {"slack", "source", "destination", "where"}; where = "static" if no cell of the path is in the
    reconfigurable partition (the static design limits the point; also for encrypted, <hidden>
    shell IP), else "module". None without a report."""
    import re

    f = os.path.join(d, "islands", "work", "rm", "timing_summary.rpt")
    if not os.path.isfile(f):
        return None
    t = open(f, errors="ignore").read()
    i = t.find("Max Delay Paths")
    j = t.find("Min Delay Paths", i)
    if i < 0:
        return None
    p = t[i:j if j > 0 else len(t)]
    m = re.search(r"Slack[^:]*:\s+(-?[\d.]+)ns.*?Source:\s+(\S+).*?Destination:\s+(\S+)", p, re.S)
    if not m:
        return None
    rm = re.search(r"^\s+\S+\s+.*\sreconfigurable\s", p, re.M) is not None
    return {"slack": float(m.group(1)), "source": m.group(2), "destination": m.group(3),
            "where": "module" if rm else "static"}


def append_result(rec, path=None):
    path = path or os.path.join(results_dir(), "results.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
