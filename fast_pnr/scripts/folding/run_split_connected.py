#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Split experiment, connected: a folded model cut into 2-4 partitions (folding_bench.split_plan),
every partition its own reconfigurable partition (tile) of a static overlay, the AXI streams
between consecutive partitions through pipeline registers in the static design
(finn.util.rwislands.overlay with given tiles and a given plan), the partitions placed and routed
independently and in parallel.

    static overlay (cached, not timed): shell + one tile per partition, sized to the partition
        (the segment build's synthesized resources at RP_FIT utilization), the link anchors
        between neighbouring tiles; tile 0 (next to the shell) also holds the DMAs
    timed: node synthesis (shared), then per tile in its abstract shell: link, opt, place,
        phys_opt, route, partial bitstream - all tiles at once

    python run_split_connected.py --models kws --lanes "0-7,64-71 8-15,72-79 ..." (two lanes per job)

Rows: results/folding/results_conn.jsonl (the last row per (model, board, method, cuts, mhz) counts).
A run that built its overlay is repeated. Needs the segment builds of run_folding_bench.py --split
(sizes) and nothing else running on its lanes.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import folding_bench as fb
import pnr_scaling as ps
import run_sweep as rs

HERE = os.path.dirname(os.path.abspath(__file__))
lock = threading.Lock()
ROWS = (61, 178)  # two clock-region rows next to the shell's middle, one row off their edges
GAP = 2  # tile columns between neighbouring tiles (static: the link anchors)
MIN_COLS0 = 12  # tile 0 also takes the shell boundary's partition pins


def results_file():
    return os.path.join(fb.results_dir(), "results_conn.jsonl")


def run_dir(model, board, method, cuts, mhz):
    return os.path.join(fb.base_dir(), "runs_conn", board, "clk%d" % mhz, "%s_%s_c%d" % (model, method, cuts))


def tile_rects(board, needs, fit):
    """One rectangle per partition, from the shell leftwards, each the narrowest that holds its
    partition at `fit` LUT / FF utilization. None if they do not fit the SLR."""
    from finn.util.rwislands.device import capacity, load_device
    from finn.util.rwislands.flow import island_region

    part = fb.DEVICE[board]["part"]
    dev = load_device(part)
    X0, X1, _, _ = island_region(part, dev)[0][0]
    rects, x1 = [], X1 - 1
    for i, need in enumerate(needs):
        w = MIN_COLS0 if i == 0 else 4
        while True:
            x0 = x1 - w + 1
            if x0 < X0:
                return None
            cap = capacity(dev.sites_in(x0, x1, *ROWS))
            if (need.get("lut", 0) <= fit * 8 * cap["slice"] and need.get("ff", 0) <= fit * 16 * cap["slice"]
                    and need.get("lutram", 0) <= fit * 8 * cap["slicem"] and 1.25 * need.get("bram", 0) <= cap["bram"]
                    and 1.25 * need.get("dsp", 0) <= cap["dsp"] and need.get("uram", 0) <= cap["uram"]):
                break
            w += 1
        rects.append([x0, x1, ROWS[0], ROWS[1]])
        x1 = x0 - 1 - GAP
    return rects


def prepare(model, board, method, cuts):
    """(tiles, plan {graph node: tile}, wf, wb, segments) of a split; None while its segment
    builds are missing."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.custom_op.registry import getCustomOp

    plan = fb.split_plan(model, board, method)
    if not plan or str(cuts) not in plan["splits"]:
        return None
    res = fb.load_results()
    rows = [fb.best(res.get((model, board, method, p), {})) for p in plan["splits"][str(cuts)]]
    if any(r is None or not (r.get("rp") or {}).get("need") for r in rows):
        return None
    tiles = tile_rects(board, [r["rp"]["need"] for r in rows], fb.RP_FIT)
    if tiles is None:
        return None
    ns = fb.nodes(model, board, method)
    segs = plan["segments"][str(cuts)]
    # the accelerator's node names: the model is dataflow partition 1 (0 and 2: the DMAs with their
    # width converters, which carry the same short names as the model's)
    where = {"StreamingDataflowPartition_1_" + g: t for t, (a, b) in enumerate(segs) for i in range(a, b + 1) for g in ns[i][2]}
    m = ModelWrapper(fb.frontend_model(model, board, method))
    by = {n.name: n for n in m.graph.node}
    widths = []
    for a, _ in segs[1:]:  # the stream into the first graph node of every later partition
        first = [g for g in ns[a][2] if not any(o in by[g].input for h in ns[a][2] for o in by[h].output)][0]
        widths.append(getCustomOp(by[first]).get_instream_width())
    out_w = getCustomOp(m.graph.node[-1]).get_outstream_width()
    up = lambda w: (int(w) + 7) // 8 * 8  # noqa: E731
    return {"tiles": tiles, "where": where, "wf": up(max(widths)) + 16, "wb": up(out_w) + 16, "segments": segs,
            "cut_widths": widths, "pieces": plan["splits"][str(cuts)]}


def record(d, prep):
    rec = {"dir": d, "status": "missing"}
    f = os.path.join(d, "islands", "rwislands_zynq.json")
    if not os.path.isfile(f):
        return rec
    r = json.load(open(f))
    rec["status"] = r.get("status")
    rec["reason"] = r.get("reason")
    rec["overlay_status"] = (r.get("overlay") or {}).get("status")
    rec["shell_status"] = (r.get("shell") or {}).get("status")
    rec["overlay_plan"] = r.get("overlay_plan")
    rec["synth_wall_s"] = (r.get("stamps") or {}).get("synth")
    rec["flow_stamps"] = r.get("stamps")
    tiles = []
    for k in range(len(prep["tiles"])):
        t = (r.get("tiles") or {}).get("t%d" % k)
        if t is None:
            tiles.append(None)
            continue
        st, prev, step = t.get("stamps") or {}, 0.0, {}
        for name in ("link", "open_abstract", "read_rm", "opt", "place", "phys_opt", "route", "reports", "bitstream", "write"):
            if name in st:
                step[name] = round(st[name] - prev, 1)
                prev = st[name]
        tiles.append({"stamps_s": step, "wns": t.get("wns"), "whs": t.get("whs"), "ok": t.get("ok"), "vivado_s": t.get("s"),
                      "steps_s": {"link": step.get("link", 0.0),
                                  "place": round(sum(step.get(x, 0.0) for x in ("opt", "place", "phys_opt")), 1),
                                  "route": step.get("route", 0.0), "bitstream": step.get("bitstream", 0.0)}})
    rec["tiles"] = tiles
    ws = [t["wns"] for t in tiles if t and t.get("wns") is not None]
    rec["wns"] = min(ws) if ws else None
    return rec


def build(model, board, method, cuts, mhz, cpus, workers, timeout):
    prep = prepare(model, board, method, cuts)
    d = run_dir(model, board, method, cuts, mhz)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    fbd = d + "_fb"
    shutil.rmtree(fbd, ignore_errors=True)
    os.makedirs(os.path.join(fbd, "rwislands"))
    dev = os.path.join(ps.base_dir(), "devices")
    os.symlink(dev, os.path.join(fbd, "rwislands", "devices"))
    json.dump(prep["where"], open(os.path.join(d, "plan.json"), "w"), indent=0)
    json.dump(prep, open(os.path.join(d, "split.json"), "w"), indent=1)
    fm, _ = ps.hls_buildable(fb.piece_model(model, board, method, "full"))
    fm = fb.compat(fm)
    env = dict(os.environ, FINN_BUILD_DIR=fbd, DYNARAPID_VIVADO_SLOTS=str(workers),
               DYNARAPID_VIVADO_SLOTS_DIR=os.path.join(ps.base_dir(), "slots_cpus_" + cpus.replace(",", "_")),
               FINN_RWI_SYNTH_BATCH="0", FINN_RWI_ALLOW_VENDOR_IP="1", FINN_RWI_SPLIT="none",
               FINN_RWI_OVERLAY="wf=%d,wb=%d,pipe=2,plan=greedy,tile0=1" % (prep["wf"], prep["wb"]),
               FINN_RWI_OVERLAY_TILES=json.dumps(prep["tiles"]), FINN_RWI_OVERLAY_PLAN=os.path.join(d, "plan.json"))
    env.pop("FINN_RWI_RP_FIT", None)
    env.pop("FINN_RWI_CACHE", None)
    cmd = ["taskset", "-c", cpus, sys.executable, os.path.join(ps.EXP, "run_bitfile_experiment.py"), "--model", fm,
           "--out", d, "--mode", "overlay", "--board", board, "--clk", str(ps.clk_ns(mhz)), "--workers", str(workers),
           "--shell-lib", ps.shell_lib(board)]
    t0 = time.time()
    with open(os.path.join(d, "build.log"), "w") as log:
        try:
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    rec = record(d, prep)
    rec.update(model=model, board=board, method=method, cuts=cuts, mhz=mhz, rc=rc, wall_s=round(time.time() - t0, 1),
               lane=cpus, tiles_rect=prep["tiles"], segments=prep["segments"], pieces=prep["pieces"], wf=prep["wf"],
               wb=prep["wb"], cut_widths=prep["cut_widths"], time=time.strftime("%Y-%m-%d %H:%M:%S"))
    shutil.rmtree(fbd, ignore_errors=True)
    return rec


def valid(r):
    return (r.get("status") == "ok" and r.get("wns") is not None and r["wns"] >= 0 and r.get("overlay_status") == "cached"
            and r.get("shell_status") == "cached")


def load_results():
    """{(model, board, method, cuts): {mhz: last row}}"""
    out = {}
    if os.path.isfile(results_file()):
        for line in open(results_file()):
            r = json.loads(line)
            out.setdefault((r["model"], r["board"], r["method"], r["cuts"]), {})[r["mhz"]] = r
    return out


def next_clock(rows, clocks):
    for mhz in clocks:
        r = rows.get(mhz)
        if r is None:
            return mhz
        if valid(r):
            return None
        if r.get("status") == "ok" and (r.get("wns") or 0) >= 0:
            return mhz  # only the overlay / shell build disqualifies it
        if r.get("status") in ("ok", "tile_failed") and r.get("wns") is not None and r["wns"] < 0:
            continue  # timing: the next lower clock
        return None  # another failure: one attempt
    return None


def worker(cpus, queue, args):
    while True:
        with lock:
            if not queue or any(os.path.exists(os.path.join(ps.base_dir(), f)) for f in ("folding.stop", "folding.stop.conn", "STOP_ALL")):
                return
            job = queue.pop(0)
        while True:
            with lock:
                mhz = next_clock(load_results().get(job, {}), args.clocks)
            if mhz is None:
                break
            while rs.mem_avail_gb() < 160:
                time.sleep(30)
            fb.log("connected split %s at %d MHz on %s: start" % (job, mhz, cpus))
            try:
                rec = build(*job, mhz, cpus, args.workers, args.timeout)
            except Exception as e:  # noqa: BLE001
                rec = dict(zip(("model", "board", "method", "cuts"), job), mhz=mhz, status="driver_error", error=str(e)[:300])
            with lock:
                ps.append_result(rec, results_file())
            fb.log("connected split %s at %d MHz: %s wns %s overlay %s tiles %s" % (
                job, mhz, rec.get("status"), rec.get("wns"), rec.get("overlay_status"),
                [t and t["steps_s"] for t in rec.get("tiles") or []]))
            subprocess.run([sys.executable, os.path.join(HERE, "make_folding_report.py")], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--board", default="U55C")
    ap.add_argument("--methods", nargs="+", default=list(fb.METHODS))
    ap.add_argument("--cuts", nargs="+", type=int, default=list(fb.SPLIT_CUTS))
    ap.add_argument("--clocks", nargs="+", type=int, default=list(fb.CLOCKS_MHZ))
    ap.add_argument("--lanes", default=rs.DEFAULT_LANES, help="lanes; a job takes two neighbouring ones")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    args = ap.parse_args()
    lanes = args.lanes.split()
    pairs = [",".join(lanes[i:i + 2]) for i in range(0, len(lanes) - 1, 2)]
    queue = []
    for model in args.models:
        for cuts in args.cuts:
            for method in args.methods:
                if not os.path.isfile(fb.frontend_model(model, args.board, method)):
                    continue
                if prepare(model, args.board, method, cuts) is None:
                    fb.log("connected split %s %s %d cuts: no plan / segment builds / room, skipped" % (model, method, cuts))
                    continue
                queue.append((model, args.board, method, cuts))
    res = load_results()
    queue = [j for j in queue if next_clock(res.get(j, {}), args.clocks) is not None]
    fb.log("connected split: %d jobs, %d lane pairs" % (len(queue), len(pairs)))
    ts = [threading.Thread(target=worker, args=(c, queue, args)) for c in pairs]
    for t in ts:
        t.start()
        time.sleep(2)
    for t in ts:
        t.join()
    fb.log("connected split: finished")


if __name__ == "__main__":
    main()
