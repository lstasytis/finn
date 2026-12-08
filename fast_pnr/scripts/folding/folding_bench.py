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
# the folding branch merged with the dev commit the build flow is on (2026-12-08; before: build/wt/pr-folding,
# 463 commits behind, whose Pool layer the build flow could not build; results in results/folding/branch_22171408a)
FOLDING_ROOT = os.environ.get("FOLDING_ROOT", "/home/lstasytis/finn/build/wt/pr-folding-dev")
METHODS = ("manual", "target", "maximize")
METHOD_NAMES = {"manual": "manual folding", "target": "optimizer, target = manual throughput",
                "maximize": "optimizer, maximize throughput"}
FIFO_STRATEGIES = ("heuristic_rtlsim", "largefifo_rtlsim")
# a point that misses its clock is repeated at the next one
CLOCKS_MHZ = (100, 80, 66, 50, 40)
# the reconfigurable partition: sized to the piece (dfx1.rp_fit: the smallest rectangle of a ladder
# that holds the piece at this LUT / FF utilization, implemented in its abstract shell), or with
# FOLDING_RP_FIT=0 the first runs' partition over the whole island region (results.jsonl)
RP_FIT = float(os.environ.get("FOLDING_RP_FIT", "0.5"))
# models: pnr_scaling.MODELS (benchmark, board of the committed = maximal manual folding)
MODELS = ps.MODELS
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


def results_file(fit=None):
    fit = RP_FIT if fit is None else fit
    return os.path.join(results_dir(), "results_fit.jsonl" if fit else "results.jsonl")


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


def frontend(model, board, method, workers=16, timeout=2 * 3600):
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
    if piece.startswith("seg"):  # segment of a split: nodes a..b
        a, b = piece[3:].split("_")
        return list(range(int(a), int(b) + 1))
    return list(range(int(piece[3:])))


# --- split into independently built partitions ----------------------------------------------------

SPLIT_CUTS = (1, 2, 3)


def segment_name(a, b, n):
    """The piece of the nodes a..b (inclusive) of n: an existing piece where it is one."""
    if a == 0 and b == n - 1:
        return "full"
    if a == b:
        return "node%02d" % a
    if a == 0:
        return "pre%02d" % (b + 1)
    return "seg%02d_%02d" % (a, b)


def node_luts(model, board, method):
    """LUTs each node adds to the model: differences of the incremental builds (first k nodes),
    None while one of them has no valid row. The first value contains the build's DMAs."""
    res = load_results()
    n = len(nodes(model, board, method))
    names = ["node00"] + ["pre%02d" % k for k in range(2, n)] + ["full"]
    rows = [best(res.get((model, board, method, p), {})) for p in names]
    if any(r is None for r in rows):
        return None
    luts = [r["util"]["lut"] for r in rows]
    return [luts[0]] + [max(0.0, b - a) for a, b in zip(luts, luts[1:])]


def balanced_cuts(w, parts):
    """The chain w cut into `parts` contiguous segments with the smallest largest segment:
    [(a, b)] inclusive."""
    n = len(w)
    pre = [0.0]
    for x in w:
        pre.append(pre[-1] + x)
    best_ = {(0, 0): (0.0, [])}
    for k in range(1, parts + 1):
        for j in range(k, n + 1):
            c = None
            for i in range(k - 1, j):
                if (k - 1, i) in best_:
                    v = max(best_[(k - 1, i)][0], pre[j] - pre[i])
                    if c is None or v < c[0]:
                        c = (v, best_[(k - 1, i)][1] + [(i, j - 1)])
            if c:
                best_[(k, j)] = c
    return best_[(parts, n)][1]


def split_plan(model, board, method):
    """{"weights": LUTs per node, "splits": {cuts: [piece names of the segments]}} of a folding,
    fixed once the incremental builds are there (results/folding/splits/), None before."""
    f = os.path.join(results_dir(), "splits", "%s_%s_%s.json" % (model, board, method))
    if os.path.isfile(f):
        return json.load(open(f))
    w = node_luts(model, board, method)
    if w is None:
        return None
    n = len(w)
    plan = {"weights": w, "splits": {}, "segments": {}}
    for c in SPLIT_CUTS:
        if c + 1 > n:
            continue
        segs = balanced_cuts(w, c + 1)
        plan["splits"][str(c)] = [segment_name(a, b, n) for a, b in segs]
        plan["segments"][str(c)] = segs
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(plan, open(f, "w"), indent=1)
    return plan


def split_pieces(model, board, method):
    """The segment pieces that are not pieces of the base set."""
    plan = split_plan(model, board, method)
    if not plan:
        return []
    return sorted({p for ps_ in plan["splits"].values() for p in ps_ if p.startswith("seg")})


def extract(src, keep, dst):
    """Cut the graph nodes `keep` (names) out of the dataflow model file src with the
    transformation subgraph.ExtractSubgraph. Saves dst."""
    from qonnx.core.modelwrapper import ModelWrapper
    from subgraph import ExtractSubgraph

    t = ExtractSubgraph(keep)
    m = ModelWrapper(src).transform(t)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    m.save(dst + ".%d.tmp" % os.getpid())
    os.replace(dst + ".%d.tmp" % os.getpid(), dst)
    return {"inputs": t.inputs, "outputs": t.outputs, "graph_nodes": len(m.graph.node)}


def piece_model(model, board, method, piece):
    f = os.path.join(base_dir(), "pieces", board, model, method, piece + ".onnx")
    if not os.path.isfile(f):
        ns = nodes(model, board, method)
        keep = [g for i in piece_nodes(model, board, method, piece) for g in ns[i][2]]
        extract(frontend_model(model, board, method), keep, f)
    return f


# --- build ----------------------------------------------------------------------------------------


def piece_dir(model, board, method, piece, mhz):
    return os.path.join(base_dir(), "runs_fit" if RP_FIT else "runs", board, "clk%d" % mhz,
                        "%s_%s_%s" % (model, method, piece))


def piece_meta(model, board, method, piece):
    ns = nodes(model, board, method)
    idx = piece_nodes(model, board, method, piece)
    return {"model": model, "board": board, "method": method, "piece": piece,
            "kind": "full" if piece == "full" else "node" if piece.startswith("node") else
            "segment" if piece.startswith("seg") else "prefix",
            "n_nodes": len(idx), "last_node": ns[idx[-1]][0], "last_op": ns[idx[-1]][1],
            "graph_nodes": sum(len(ns[i][2]) for i in idx)}


def compat(fm):
    """The folding branch's FINN and the build flow's differ in one layer: Pool. The branch's Pool
    (fed by a sliding window generator, no IFMDim attribute) is built with a copy of the branch's
    implementation (PoolLegacy_hls in the build flow's FINN). Returns the model file to build."""
    from qonnx.core.modelwrapper import ModelWrapper

    model = ModelWrapper(fm)
    old = [n for n in model.graph.node if n.op_type == "Pool_hls" and not any(a.name == "IFMDim" for a in n.attribute)]
    if not old:
        return fm
    out = fm[:-5] + "_compat.onnx"
    if not os.path.isfile(out):
        for n in old:
            n.op_type = "PoolLegacy_hls"
        model.save(out + ".%d.tmp" % os.getpid())
        os.replace(out + ".%d.tmp" % os.getpid(), out)
    return out


def build_piece(model, board, method, piece, mhz, workers=16, timeout=None):
    """The timed build of a piece at a clock: one row (pnr_scaling.record_dir + what the piece is)."""
    fm, embedded = ps.hls_buildable(piece_model(model, board, method, piece))
    fm = compat(fm)
    d = piece_dir(model, board, method, piece, mhz)
    # earlier rows of this piece at this clock: every module build that failed (routing in a
    # partition filled to RP_FIT) lowers the fill by 0.7
    before = []
    if os.path.isfile(results_file()):
        for line in open(results_file()):
            r = json.loads(line)
            if (r["model"], r["board"], r["method"], r["piece"], r["mhz"]) == (model, board, method, piece, mhz):
                before.append(r.get("status"))
    fit = round(RP_FIT * 0.7 ** before.count("rm_failed"), 4)
    if fit:
        os.environ["FINN_RWI_RP_FIT"] = str(fit)
    else:
        os.environ.pop("FINN_RWI_RP_FIT", None)
    rec = ps.build_model(fm, d, board, mhz, workers, timeout=timeout)
    rec.update(piece_meta(model, board, method, piece), mhz=mhz, rp_fit=fit, attempt=len(before))
    try:
        r = json.load(open(os.path.join(d, "islands", "rwislands_zynq.json")))
        rec["rp"] = r.get("rp_fit")
        rec["static_dcp"] = r.get("static_dcp")
    except (OSError, ValueError):
        pass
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
