#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Driver of the folding benchmark (README.md): the frontends of the requested models (three
folding methods, untimed), then every piece (whole model, single nodes, prefixes) as a timed
build, each pinned to one CPU lane that no other build uses (run_sweep.py's lanes, claims and
memory gate).

    setsid nohup python run_folding_bench.py --models kws --board U55C \
        --lanes "0-7,64-71 8-15,72-79 ..." > $PNR_SCALING_DIR/folding/logs/kws.out 2>&1 &

Clock: a result only counts if it meets its clock. Every piece starts at the first clock of
--clocks (default folding_bench.CLOCKS_MHZ, 100 MHz first) and is repeated at the next lower one
while the timing fails. A run that had to build the shell or the static design of its interface
is repeated at the same clock (its synthesis shared the lane with that build).

Rows: results/folding/results.jsonl (appended; the last row per piece and clock counts), log:
results/folding/bench.log. Resumable; `touch $PNR_SCALING_DIR/STOP_ALL` or `<name>.stop` lets the
running builds finish and starts no new ones. After every build the report is regenerated.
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
FINAL = ("ok", "timing_failed")
RETRY = ("static_failed", "rm_failed")


def next_clock(rows, clocks, redo_failed):
    """The clock a piece is to be built at next, None if it is finished: it has a valid row, a
    failure other than timing (unless redo_failed), or the ladder is exhausted."""
    for mhz in clocks:
        r = rows.get(mhz)
        if r is None:
            return mhz
        if fb.valid(r):
            return None
        if r.get("status") in FINAL:
            built = r.get("shell_status") != "cached" or r.get("static_status") != "cached"
            if r["status"] == "ok" and (r.get("wns") or 0) >= 0 and built:
                return mhz  # only the shell build disqualifies it: again at this clock
            continue  # timing missed: the next lower clock
        # a failed static design or module build: again (other partition / Vivado crash), 3 times
        if r.get("status") in RETRY:
            return mhz if r.get("attempt", 0) < 3 else None
        return mhz if redo_failed else None
    return None


def run_build(job, mhz, cpus, args):
    model, board, method, piece = job
    d = fb.piece_dir(model, board, method, piece, mhz)
    fbd = d + "_fb"
    shutil.rmtree(fbd, ignore_errors=True)
    os.makedirs(os.path.join(fbd, "rwislands"), exist_ok=True)
    dev = os.path.join(ps.base_dir(), "devices")
    os.makedirs(dev, exist_ok=True)
    os.symlink(dev, os.path.join(fbd, "rwislands", "devices"))
    env = dict(os.environ, FINN_BUILD_DIR=fbd, DYNARAPID_VIVADO_SLOTS=str(args.slots),
               DYNARAPID_VIVADO_SLOTS_DIR=os.path.join(ps.base_dir(), "slots_cpus_" + cpus.replace(",", "_")),
               DYNARAPID_MIN_FREE_GB=str(args.min_free_gb), FINN_RWI_RM_TIMEOUT=str(args.rm_timeout))
    code = ("import json, os, folding_bench as fb\n"
            "r = fb.build_piece(%r, %r, %r, %r, %r, workers=%d, timeout=%d)\n"
            "r['lane'] = %r; r['load1'] = os.getloadavg()[0]\n"
            "print('RESULT ' + json.dumps(r))\n" % (model, board, method, piece, mhz, args.workers, args.timeout, cpus))
    p = subprocess.run(["taskset", "-c", cpus, sys.executable, "-c", code], env=env, cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            rec = json.loads(line[7:])
    if rec is None:
        rec = ps.record_dir(d)
        rec.update(fb.piece_meta(model, board, method, piece), mhz=mhz, status="driver_error", error=p.stdout[-600:])
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    shutil.rmtree(fbd, ignore_errors=True)
    if not args.keep:  # keep logs, reports and bitstreams; drop the bulky intermediates
        for sub in ("iplib", "partitions", os.path.join("islands", "work", "synth"),
                    os.path.join("islands", "work", "components")):
            shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
        for f in ("rm_synth.dcp", "rm_routed.dcp"):
            try:
                os.remove(os.path.join(d, "islands", "work", "rm", f))
            except OSError:
                pass
    return rec


def report():
    with lock:
        subprocess.run([sys.executable, os.path.join(HERE, "make_folding_report.py")], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)


def stopped(args):
    return any(os.path.exists(os.path.join(ps.base_dir(), f)) for f in ("STOP_ALL", args.name + ".stop"))


def worker(lane, cpus, queue, args):
    free_since = time.time()
    while time.time() - free_since < 30:  # a build of another driver on this lane: wait
        if rs.lane_busy(cpus):
            free_since = time.time()
        time.sleep(10)
    while True:
        with lock:
            if not queue or stopped(args):
                return
            job = queue.pop(0)
            mine = rs.claim(job, "folding")
            if mine is None:
                continue
        try:
            while not stopped(args):
                with lock:
                    mhz = next_clock(fb.load_results().get(job, {}), args.clocks, args.redo_failed)
                if mhz is None:
                    break
                while rs.mem_avail_gb() < args.min_free_gb + 60:
                    time.sleep(30)
                fb.log("lane %d (%s): start %s at %d MHz" % (lane, cpus, job, mhz))
                try:
                    rec = run_build(job, mhz, cpus, args)
                except Exception as e:  # noqa: BLE001
                    rec = dict(zip(("model", "board", "method", "piece"), job), mhz=mhz, status="driver_error",
                               error=str(e)[:300])
                with lock:
                    ps.append_result(rec, fb.results_file())
                fb.log("lane %d: done %s at %d MHz: %s steps %s total %s s wns %s shell %s static %s" % (
                    lane, job, mhz, rec.get("status"), rec.get("steps_s"), rec.get("total_s"), rec.get("wns"),
                    rec.get("shell_status"), rec.get("static_status")))
                if rec.get("status") not in FINAL + RETRY:
                    break  # another failure: one attempt per driver run
                report()
        finally:
            os.remove(mine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--board", default="U55C")
    ap.add_argument("--methods", nargs="+", default=list(fb.METHODS))
    ap.add_argument("--pieces", nargs="+", default=None, help="only these (full, node03, pre05, ...)")
    ap.add_argument("--clocks", nargs="+", type=int, default=list(fb.CLOCKS_MHZ))
    ap.add_argument("--lanes", default=rs.DEFAULT_LANES)
    ap.add_argument("--workers", type=int, default=16, help="threads of a build (= CPUs of a lane)")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--min-free-gb", type=float, default=96)
    ap.add_argument("--timeout", type=int, default=20 * 3600)
    ap.add_argument("--rm-timeout", type=int, default=12 * 3600)
    ap.add_argument("--redo-failed", action="store_true")
    ap.add_argument("--frontend-only", action="store_true")
    ap.add_argument("--split", action="store_true",
                    help="the segments of the 1-3 cut splits (folding_bench.split_plan; needs the incremental builds)")
    ap.add_argument("--name", default="folding")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(fb.base_dir(), "logs"), exist_ok=True)
    with open(os.path.join(ps.base_dir(), args.name + ".pid"), "w") as f:
        f.write(str(os.getpid()))
    lanes = args.lanes.split()

    # frontends: manual first (the target of "target"), then the two optimizer runs side by side
    def front(model, method, cpus):
        try:
            subprocess.run(["taskset", "-c", cpus, sys.executable, "-c",
                            "import folding_bench as fb; fb.frontend(%r, %r, %r)" % (model, args.board, method)],
                           cwd=HERE, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fb.log("frontend %s %s %s: %s" % (model, args.board, method, json.dumps(fb.frontend_info(model, args.board, method))))
        except subprocess.CalledProcessError:
            fb.log("frontend %s %s %s FAILED, see %s" % (model, args.board, method, fb.frontend_dir(model, args.board, method)))

    for model in args.models:
        if "manual" in args.methods or "target" in args.methods:
            front(model, "manual", lanes[0])
        ts = [threading.Thread(target=front, args=(model, m, lanes[i % len(lanes)]))
              for i, m in enumerate(m for m in args.methods if m != "manual")]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if args.frontend_only:
        return

    # whole models first (they also build the static designs of the model's own interface), then
    # the prefixes from long to short, then the single nodes
    queue = []
    for model in args.models:
        per = []
        for method in args.methods:
            if not os.path.isfile(fb.frontend_model(model, args.board, method)):
                continue
            ps_ = fb.split_pieces(model, args.board, method) if args.split else fb.pieces(model, args.board, method)
            if args.pieces:
                ps_ = [p for p in ps_ if p in args.pieces]
            order = {"full": 0, "pre": 1, "nod": 2, "seg": 1}
            ps_.sort(key=lambda p: (order[p[:3] if p != "full" else "full"], -int(p[-2:]) if p != "full" else 0))
            per.append([(model, args.board, method, p) for p in ps_])
        for i in range(max((len(x) for x in per), default=0)):
            queue += [x[i] for x in per if i < len(x)]
    res = fb.load_results()
    queue = [j for j in queue if next_clock(res.get(j, {}), args.clocks, args.redo_failed) is not None]
    fb.log("driver %s: %d pieces to build, %d lanes" % (args.name, len(queue), len(lanes)))
    threads = [threading.Thread(target=worker, args=(i, c, queue, args)) for i, c in enumerate(lanes)]
    for t in threads:
        t.start()
        time.sleep(2)
    for t in threads:
        t.join()
    report()
    fb.log("driver %s: finished" % args.name)


if __name__ == "__main__":
    main()
