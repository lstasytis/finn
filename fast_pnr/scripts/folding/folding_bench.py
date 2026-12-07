# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Folding benchmark: every model of tests/benchmark, folded three ways, and built to a bitstream
as a whole, node by node and incrementally (README.md in this directory).

  frontend(model, board, method)      folded, FIFO-sized dataflow model; FINN of the folding
                                      optimizer branch (FOLDING_ROOT), untimed, cached
  nodes(model, board, method)         the nodes of that model (FIFOs belong to the node they feed)
  pieces(model, board, method)        ["full", "node00", ..., "pre02", ...]: what is built
  piece_model(...)                    the dataflow model file of a piece (cut out of the full one)
  build_piece(..., mhz)               the timed build: one DFX island in the cached static design
                                      (pnr_scaling.build_model), one results row

A result only counts at a clock it meets: the driver (run_folding_bench.py) starts every piece at
CLOCKS_MHZ[0] and steps down the ladder while the timing fails.
"""

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pnr_scaling as ps  # noqa: E402

# checkout of the folding optimizer branch (feature/dev/set-folding-optimizer); only read
FOLDING_ROOT = os.environ.get("FOLDING_ROOT", "/home/lstasytis/finn/build/wt/pr-folding")
METHODS = ("manual", "target", "maximize")
METHOD_NAMES = {"manual": "manual folding", "target": "optimizer, target = manual throughput",
                "maximize": "optimizer, maximize throughput"}
FIFO_STRATEGIES = ("characterize", "largefifo_rtlsim")
# a point that misses its clock is repeated at the next one
CLOCKS_MHZ = (100, 80, 66, 50, 40)
# models: pnr_scaling.MODELS (benchmark, board of the committed = maximal manual folding)
MODELS = ps.MODELS
# attributes of generated IP (the frontend's FIFO characterization leaves them): the build
# generates its own
IP_ATTRS = ("code_gen_dir_ipgen", "ipgen_path", "ip_path", "ip_vlnv", "code_gen_dir_cppsim", "executable_path",
            "rtlsim_so")
# device totals for the absolute utilization (%): LUT, FF, BRAM36, DSP, URAM
DEVICE = {
    "U55C": {"part": "xcu55c-fsvh2892-2L-e", "lut": 1303680, "ff": 2607360, "bram": 2016, "dsp": 9024, "uram": 960},
    "V80": {"part": "xcv80-lsva4737-2MHP-e-S", "lut": 2574208, "ff": 5148416, "bram": 3741, "dsp": 10848, "uram": 1925},
}
RES = ("lut", "ff", "bram", "dsp", "uram")


def base_dir():
    return os.path.join(ps.base_dir(), "folding")


def results_dir():
    return os.path.join(ps.results_dir(), "folding")


def results_file():
    return os.path.join(results_dir(), "results.jsonl")


def log(msg):
    import time

    os.makedirs(results_dir(), exist_ok=True)
    with open(os.path.join(results_dir(), "bench.log"), "a") as f:
        f.write("%s %s\n" % (time.strftime("%m-%d %H:%M:%S"), msg))


# --- frontend (folding optimizer branch) ---------------------------------------------------------


def frontend_dir(model, board, method):
    return os.path.join(base_dir(), "front", board, model, method)


def frontend_model(model, board, method):
    return os.path.join(frontend_dir(model, board, method), "dataflow.onnx")


def frontend_info(model, board, method):
    """frontend.json + the estimates of a finished frontend."""
    d = frontend_dir(model, board, method)
    f = os.path.join(d, "frontend.json")
    if not os.path.isfile(f):
        return {}
    out = json.load(open(f))
    rep = os.path.join(d, "frontend", "report")
    f = os.path.join(rep, "estimate_network_performance.json")
    if os.path.isfile(f):
        p = json.load(open(f))
        out["est_fps"] = p.get("estimated_throughput_fps")
        out["est_cycles"] = p.get("max_cycles")
        out["est_bottleneck"] = p.get("max_cycles_node_name")
    f = os.path.join(rep, "estimate_layer_resources.json")
    if os.path.isfile(f):
        out["est_res"] = json.load(open(f)).get("total", {})
    return out


def folding_env(fb, workers):
    """The environment of the folding branch's FINN: its sources and benchmark suite instead of
    this checkout's."""
    here = ps.ROOT
    path = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p and not p.startswith(here)]
    path = [os.path.join(FOLDING_ROOT, "src"), os.path.join(FOLDING_ROOT, "tests", "benchmark")] + path
    return dict(os.environ, FINN_ROOT=FOLDING_ROOT, PYTHONPATH=":".join(path), FINN_BUILD_DIR=fb,
                NUM_DEFAULT_WORKERS=str(workers))


def frontend(model, board, method, workers=16, timeout=None):
    """The folded model of (model, board, method). target: the optimizer aims at the estimated
    throughput of the manual folding (built first if missing). Returns the model file."""
    out = frontend_model(model, board, method)
    if os.path.isfile(out):
        return out
    bench, cfg_board = MODELS[model]
    d = frontend_dir(model, board, method)
    os.makedirs(os.path.join(d, "fb"), exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "fold_frontend.py"), "--bench", bench, "--board", board,
           "--config-board", cfg_board, "--method", method, "--out", d]
    if method == "target":
        frontend(model, board, "manual", workers, timeout)
        fps = frontend_info(model, board, "manual").get("est_fps")
        assert fps, "no estimated throughput of the manual folding of %s on %s" % (model, board)
        cmd += ["--target-fps", str(int(fps))]
    # FIFO sizing: the branch's fast strategy first; where it fails (issue 026: its period check
    # trips on a pipelined bottleneck node) the branch's default strategy
    for fifo in FIFO_STRATEGIES:
        log_f = os.path.join(d, "frontend_%s.log" % fifo)
        shutil.rmtree(os.path.join(d, "frontend"), ignore_errors=True)
        rc = ps._run(cmd + ["--fifo", fifo], log_f, folding_env(os.path.join(d, "fb"), workers), timeout)
        if rc == 0 and os.path.isfile(out):
            return out
        log("frontend %s %s %s: FIFO strategy %s failed (rc %s), see %s" % (model, board, method, fifo, rc, log_f))
    raise AssertionError("frontend of %s %s %s failed, see %s" % (model, board, method, d))


# --- pieces ---------------------------------------------------------------------------------------


def _is_fifo(n):
    return n.op_type.startswith("StreamingFIFO")


def node_groups(model):
    """The model's nodes in topological order, each with the FIFOs that belong to it: the FIFOs
    feeding it, and for a node whose output only reaches a graph output through FIFOs, those too.
    Returns [(node name, [names of the group's graph nodes])]. Every graph node is in exactly one
    group, so the groups of all nodes together are the model."""
    owner = {}
    groups = []
    for n in model.graph.node:
        if _is_fifo(n):
            continue
        g = [n.name]
        for inp in n.input:
            p = model.find_producer(inp)
            while p is not None and _is_fifo(p) and p.name not in owner:
                g.insert(0, p.name)
                owner[p.name] = n.name
                p = model.find_producer(p.input[0])
        owner[n.name] = n.name
        groups.append((n.name, g))
    by = dict(groups)
    for n in model.graph.node:  # trailing FIFOs: to the node that feeds them
        if _is_fifo(n) and n.name not in owner:
            p = model.find_producer(n.input[0])
            while p is not None and _is_fifo(p):
                p = model.find_producer(p.input[0])
            assert p is not None, "FIFO %s without a node" % n.name
            by[p.name].append(n.name)
            owner[n.name] = p.name
    return groups


def nodes(model, board, method):
    """[(node name, op type, [graph nodes of its group])] of a finished frontend."""
    from qonnx.core.modelwrapper import ModelWrapper

    m = ModelWrapper(frontend_model(model, board, method))
    op = {n.name: n.op_type for n in m.graph.node}
    return [(name, op[name], g) for name, g in node_groups(m)]


def pieces(model, board, method):
    """Names of what is built: the whole model, every node alone, every prefix of 2..N-1 nodes
    (1 node = node00, N nodes = full)."""
    n = len(nodes(model, board, method))
    return ["full"] + ["node%02d" % i for i in range(n)] + ["pre%02d" % k for k in range(2, n)]


def piece_nodes(model, board, method, piece):
    """Indices of the nodes in a piece."""
    n = len(nodes(model, board, method))
    if piece == "full":
        return list(range(n))
    if piece.startswith("node"):
        return [int(piece[4:])]
    return list(range(int(piece[3:])))


def extract(src, keep, dst):
    """Cut the graph nodes `keep` (names) out of the dataflow model file src: tensors that enter
    the cut become graph inputs, tensors that leave it (or are graph outputs) graph outputs.
    Generated IP of the frontend is forgotten. Saves dst."""
    from onnx import TensorProto, helper
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.custom_op.registry import getCustomOp
    from qonnx.transformation.general import RemoveUnusedTensors

    m = ModelWrapper(src)
    keep = set(keep)
    inits = {i.name for i in m.graph.initializer}
    kept = [n for n in m.graph.node if n.name in keep]
    assert len(kept) == len(keep), "unknown nodes in %s" % sorted(keep - {n.name for n in kept})
    produced = {o for n in kept for o in n.output}
    consumed_out = {i for n in m.graph.node if n.name not in keep for i in n.input}
    gout = {o.name for o in m.graph.output}
    ins, outs = [], []
    for n in kept:
        for i in n.input:
            if i and i not in produced and i not in inits and i not in ins:
                ins.append(i)
        for o in n.output:
            if (o in consumed_out or o in gout) and o not in outs:
                outs.append(o)
    vi = lambda t: helper.make_tensor_value_info(t, TensorProto.FLOAT, m.get_tensor_shape(t))  # noqa: E731
    new_in, new_out = [vi(t) for t in ins], [vi(t) for t in outs]
    for n in [n for n in m.graph.node if n.name not in keep]:
        m.graph.node.remove(n)
    del m.graph.input[:]
    del m.graph.output[:]
    m.graph.input.extend(new_in)
    m.graph.output.extend(new_out)
    for v in [v for v in m.graph.value_info if v.name in ins or v.name in outs]:
        m.graph.value_info.remove(v)
    m = m.transform(RemoveUnusedTensors())
    for n in m.graph.node:
        inst = getCustomOp(n)
        # the cut tensors carry the data types of the nodes at the cut
        for k, t in enumerate(n.input):
            if t in ins:
                m.set_tensor_datatype(t, inst.get_input_datatype(k))
        for k, t in enumerate(n.output):
            if t in outs:
                m.set_tensor_datatype(t, inst.get_output_datatype(k))
        have = {a.name for a in n.attribute}
        for a in IP_ATTRS:
            if a in have:
                inst.set_nodeattr(a, "")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    m.save(dst + ".%d.tmp" % os.getpid())
    os.replace(dst + ".%d.tmp" % os.getpid(), dst)
    return {"inputs": ins, "outputs": outs, "graph_nodes": len(m.graph.node)}


def piece_model(model, board, method, piece):
    f = os.path.join(base_dir(), "pieces", board, model, method, piece + ".onnx")
    if not os.path.isfile(f):
        ns = nodes(model, board, method)
        keep = [g for i in piece_nodes(model, board, method, piece) for g in ns[i][2]]
        extract(frontend_model(model, board, method), keep, f)
    return f


# --- build ----------------------------------------------------------------------------------------


def piece_dir(model, board, method, piece, mhz):
    return os.path.join(base_dir(), "runs", board, "clk%d" % mhz, "%s_%s_%s" % (model, method, piece))


def piece_meta(model, board, method, piece):
    ns = nodes(model, board, method)
    idx = piece_nodes(model, board, method, piece)
    return {"model": model, "board": board, "method": method, "piece": piece,
            "kind": "full" if piece == "full" else "node" if piece.startswith("node") else "prefix",
            "n_nodes": len(idx), "last_node": ns[idx[-1]][0], "last_op": ns[idx[-1]][1],
            "graph_nodes": sum(len(ns[i][2]) for i in idx)}


def build_piece(model, board, method, piece, mhz, workers=16, timeout=None):
    """The timed build of a piece at a clock: one row (pnr_scaling.record_dir + what the piece is)."""
    fm, embedded = ps.hls_buildable(piece_model(model, board, method, piece))
    rec = ps.build_model(fm, piece_dir(model, board, method, piece, mhz), board, mhz, workers, timeout=timeout)
    rec.update(piece_meta(model, board, method, piece), mhz=mhz)
    if embedded:
        rec["weights_embedded"] = embedded
    return rec


def valid(r):
    """A row that counts: built, timing met, and neither shell nor static design built in its run."""
    return (r.get("status") == "ok" and (r.get("wns") is not None and r["wns"] >= 0)
            and r.get("shell_status") == "cached" and r.get("static_status") == "cached")


def load_results(path=None):
    """{(model, board, method, piece): {mhz: last row}}"""
    out = {}
    path = path or results_file()
    if os.path.isfile(path):
        for line in open(path):
            r = json.loads(line)
            out.setdefault((r["model"], r["board"], r["method"], r["piece"]), {})[r["mhz"]] = r
    return out


def best(rows):
    """The valid row at the highest clock of {mhz: row}, else None."""
    ok = [m for m, r in rows.items() if valid(r)]
    return rows[max(ok)] if ok else None


def git_commit(root):
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None
