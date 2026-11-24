#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Sweep driver of the place-and-route scalability benchmark (README.md).

Runs the points scale by scale (0.25x of every model first, then 0.5x, ...; within a scale the
clocks, the boards, small models first), each point pinned (taskset) to one CPU lane that no other
point uses, with its own Vivado slot directory, so that points running side by side do not share
cores. After every point the row is appended to results.jsonl and the report (report/
pnr_scaling.tex + figures) is regenerated.

    setsid nohup python run_sweep.py [--lanes "0-7,64-71 8-15,72-79 ..."] [--models ...] \
        [--boards U55C V80] [--scales 0.25 0.5 ...] [--clocks 100 200 300] &

A point whose run had to build the shell or the static design (first point of a board / clock /
interface) is repeated: its synthesis shared the lane with the shell build. Finished points
(results.jsonl) are skipped on a restart. Never kills anything it did not start; `touch
<base>/STOP` lets the running points finish and starts no new ones.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import pnr_scaling as ps

HERE = os.path.dirname(os.path.abspath(__file__))
# EPYC 9554P: CCD k = CPUs 8k..8k+7 and their SMT siblings 64+8k..; one CCD (8 cores, own L3) per
# point: Vivado's placer and router use at most 8 threads
DEFAULT_LANES = " ".join("%d-%d,%d-%d" % (8 * k, 8 * k + 7, 64 + 8 * k, 64 + 8 * k + 7) for k in range(6))
FINAL = ("ok", "timing_failed")
lock = threading.Lock()


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def log(msg):
    with lock:
        with open(os.path.join(ps.base_dir(), "sweep.log"), "a") as f:
            f.write("%s %s\n" % (time.strftime("%m-%d %H:%M:%S"), msg))


def done_points(redo_failed):
    done = {}
    f = os.path.join(ps.base_dir(), "results.jsonl")
    if os.path.isfile(f):
        for line in open(f):
            r = json.loads(line)
            if r.get("tag"):
                continue
            clean = r.get("shell_status") == "cached" and r.get("static_status") == "cached"
            if (r["status"] in FINAL and clean) or (r["status"] not in FINAL and not redo_failed):
                done[(r["model"], r["board"], r["scale"], r["mhz"])] = r["status"]
    return done


def run_point(job, cpus, lane, args):
    model, board, scale, mhz = job
    d = ps.point_dir(model, board, scale, mhz)
    # the point's own FINN build directory (generated code, HLS projects): removed afterwards;
    # the device maps are shared
    fb = os.path.join(d + "_fb")
    shutil.rmtree(fb, ignore_errors=True)
    os.makedirs(os.path.join(fb, "rwislands"), exist_ok=True)
    dev = os.path.join(ps.base_dir(), "devices")
    os.makedirs(dev, exist_ok=True)
    os.symlink(dev, os.path.join(fb, "rwislands", "devices"))
    env = dict(os.environ, PNR_SCALING_DIR=ps.base_dir(), FINN_BUILD_DIR=fb,
               DYNARAPID_VIVADO_SLOTS=str(args.slots), DYNARAPID_VIVADO_SLOTS_DIR=os.path.join(ps.base_dir(), "slots_lane%d" % lane),
               DYNARAPID_MIN_FREE_GB=str(args.min_free_gb), FINN_RWI_RM_TIMEOUT=str(args.rm_timeout))
    code = ("import json, sys, pnr_scaling as ps\n"
            "r = ps.build_point(%r, %r, %r, %r, workers=%d, timeout=%d)\n"
            "r['lane'] = %r; r['load1'] = __import__('os').getloadavg()[0]\n"
            "print('RESULT ' + json.dumps(r))\n" % (model, board, scale, mhz, args.workers, args.timeout, cpus))
    p = subprocess.run(["taskset", "-c", cpus, sys.executable, "-c", code], env=env, cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            rec = json.loads(line[7:])
    if rec is None:
        rec = ps.point_record(model, board, scale, mhz)
        rec.update(status="driver_error", error=p.stdout[-600:])
    # keep logs, reports, the netlist and the bitstreams; drop the bulky intermediates
    shutil.rmtree(fb, ignore_errors=True)
    for sub in ("iplib", "partitions", os.path.join("islands", "work", "synth"), os.path.join("islands", "work", "components")):
        if not args.keep:
            shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
    if not args.keep:
        for f in ("rm_synth.dcp", "rm_routed.dcp"):
            try:
                os.remove(os.path.join(d, "islands", "work", "rm", f))
            except OSError:
                pass
    return rec


def report():
    with lock:
        subprocess.run([sys.executable, os.path.join(HERE, "make_report.py")], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)


def worker(lane, cpus, queue, args):
    while True:
        with lock:
            if not queue or os.path.exists(os.path.join(ps.base_dir(), "STOP")):
                return
            job = queue.pop(0)
        while mem_avail_gb() < args.min_free_gb + 60:
            time.sleep(30)
        for attempt in (1, 2):
            log("lane %d (%s): start %s attempt %d" % (lane, cpus, job, attempt))
            try:
                rec = run_point(job, cpus, lane, args)
            except Exception as e:  # noqa: BLE001
                rec = dict(zip(("model", "board", "scale", "mhz"), job), status="driver_error", error=str(e)[:300], tag="")
            with lock:
                ps.append_result(rec)
            log("lane %d: done %s: %s steps %s total %s s wns %s" % (lane, job, rec.get("status"), rec.get("steps_s"),
                                                                 rec.get("total_s"), rec.get("wns")))
            built = rec.get("shell_status") == "built" or rec.get("static_status") == "built"
            if not (built and rec.get("status") in FINAL):
                break
            log("lane %d: %s built its shell, repeating" % (lane, job))
        report()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", default=DEFAULT_LANES)
    ap.add_argument("--models", nargs="+", default=list(ps.MODELS))
    ap.add_argument("--boards", nargs="+", default=list(ps.BOARDS))
    ap.add_argument("--scales", nargs="+", type=float, default=list(ps.SCALES))
    ap.add_argument("--clocks", nargs="+", type=int, default=list(ps.CLOCKS_MHZ))
    ap.add_argument("--workers", type=int, default=16, help="threads of a point (= CPUs of a lane)")
    ap.add_argument("--slots", type=int, default=16, help="concurrent Vivado runs of a point (node synthesis)")
    ap.add_argument("--min-free-gb", type=float, default=96)
    ap.add_argument("--timeout", type=int, default=20 * 3600, help="per point (IP generation + build)")
    ap.add_argument("--rm-timeout", type=int, default=12 * 3600, help="the point's place-and-route session")
    ap.add_argument("--redo-failed", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the intermediates of every point")
    args = ap.parse_args()
    os.makedirs(ps.base_dir(), exist_ok=True)
    with open(os.path.join(ps.base_dir(), "sweep.pid"), "w") as f:
        f.write(str(os.getpid()))
    done = done_points(args.redo_failed)
    queue = [(m, b, s, mhz) for s in args.scales for mhz in args.clocks for b in args.boards for m in args.models
             if (m, b, s, mhz) not in done]
    lanes = args.lanes.split()
    log("sweep: %d points to run (%d done), %d lanes" % (len(queue), len(done), len(lanes)))
    threads = [threading.Thread(target=worker, args=(i, c, queue, args)) for i, c in enumerate(lanes)]
    for t in threads:
        t.start()
        time.sleep(2)
    for t in threads:
        t.join()
    report()
    log("sweep: finished")


if __name__ == "__main__":
    main()
