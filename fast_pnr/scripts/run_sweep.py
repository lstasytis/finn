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

Several drivers (different --name, disjoint --lanes) may run the same queue: a point is claimed
(<base>/claims) by the driver that starts it and skipped by the others.

A variant of points that exist already (e.g. the static design with timing margin): --tag <t>
(run directories <point><t>, rows tagged <t>, claims in <base>/claims_<t>), --results-suffix <s>
(rows in results_<s>.jsonl, apart from the sweep's), --static-margin <ns> (FINN_RWI_STATIC_MARGIN
for the points, rwislands.dfx1.static_margin), --only to pick the points. Without these options
the driver behaves as before.

A point whose run had to build the shell or the static design (first point of a board / clock /
interface) is repeated: its synthesis shared the lane with the shell build. Finished points
(results.jsonl) are skipped on a restart. Never kills anything it did not start; `touch
<base>/STOP_ALL` (every driver) or `<base>/<name>.stop` (one) lets the running points finish and
starts no new ones. A lane is only used once no other process is pinned to its CPUs.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import layer_scaling as ls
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
        with open(os.path.join(ps.results_dir(), "sweep.log"), "a") as f:
            f.write("%s %s\n" % (time.strftime("%m-%d %H:%M:%S"), msg))


def job_key(r):
    if "layer" in r:
        return ("layer", r["layer"], r["i_par"], r["i_width"], r["board"], r["mhz"])
    return ("model", r["model"], r["board"], r["scale"], r["mhz"])


def results_file(layers, suffix=""):
    return ls.layer_results(suffix) if layers else os.path.join(ps.results_dir(), "results%s.jsonl" % ("_" + suffix if suffix else ""))


def done_points(redo_failed, layers=False, tag="", suffix=""):
    """Finished points of the results file (suffix) among the rows of the given tag ("": untagged)."""
    done = {}
    f = results_file(layers, suffix)
    if os.path.isfile(f):
        for line in open(f):
            r = json.loads(line)
            if (r.get("tag") or "") != tag:
                continue
            clean = r.get("shell_status") == "cached" and r.get("static_status") == "cached"
            if (r["status"] in FINAL and clean) or (r["status"] not in FINAL and not redo_failed):
                done[job_key(r)] = r["status"]
    return done


def claim(job, tag=""):
    """Several drivers may work on one queue: a point belongs to the driver whose pid is in its
    claim file (claims of dead drivers are taken over). A tagged variant has its own claims."""
    d = os.path.join(ps.base_dir(), "claims" + ("_" + tag if tag else ""))
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "_".join(str(x) for x in job))
    for _ in (1, 2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return f
        except FileExistsError:
            try:
                pid = int(open(f).read() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid == os.getpid() or os.path.isdir("/proc/%d" % pid):
                return None
            try:
                os.remove(f)
            except OSError:
                pass
    return None


def lane_busy(cpus):
    """A process pinned to exactly this lane's CPUs exists (a point of another driver)."""
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                for line in open("/proc/%s/status" % pid):
                    if line.startswith("Cpus_allowed_list:"):
                        if line.split()[1] == cpus:
                            return True
                        break
            except OSError:
                pass
    return False


def model_queue(args):
    """Order of the model points. "scale": scale by scale (0.25x of everything first). "model":
    whole curves first - board by board, the models in groups of --group, per group clock by
    clock, per model all scales below 8x (one per lane, side by side); 8x of everything last."""
    if args.order == "scale":
        return [("model", m, b, s, mhz) for s in args.scales for mhz in args.clocks for b in args.boards for m in args.models]
    small = [s for s in args.scales if s < 8]
    groups = [args.models[i:i + args.group] for i in range(0, len(args.models), args.group)]
    q = []
    for scales in (small, [s for s in args.scales if s >= 8]):
        for b in args.boards:
            for g in groups:
                for mhz in args.clocks:
                    q += [("model", m, b, s, mhz) for m in g for s in scales]
    return q


def run_point(job, cpus, lane, args):
    if job[0] == "layer":
        _, kind, i_par, i_width, board, mhz = job
        d = ls.layer_dir(kind, i_par, i_width, board, mhz, args.tag)
        call = "ls.build_layer_point(%r, %r, %r, %r, %r, workers=%d, timeout=%d, tag=%r)" % (
            kind, i_par, i_width, board, mhz, args.workers, args.timeout, args.tag)
    else:
        _, model, board, scale, mhz = job
        d = ps.point_dir(model, board, scale, mhz, args.tag)
        call = "ps.build_point(%r, %r, %r, %r, workers=%d, timeout=%d, tag=%r)" % (
            model, board, scale, mhz, args.workers, args.timeout, args.tag)
    # the point's own FINN build directory (generated code, HLS projects): removed afterwards;
    # the device maps are shared
    fb = os.path.join(d + "_fb")
    shutil.rmtree(fb, ignore_errors=True)
    os.makedirs(os.path.join(fb, "rwislands"), exist_ok=True)
    dev = os.path.join(ps.base_dir(), "devices")
    os.makedirs(dev, exist_ok=True)
    os.symlink(dev, os.path.join(fb, "rwislands", "devices"))
    env = dict(os.environ, PNR_SCALING_DIR=ps.base_dir(), PNR_RESULTS_DIR=ps.results_dir(), FINN_BUILD_DIR=fb,
               DYNARAPID_VIVADO_SLOTS=str(args.slots), DYNARAPID_VIVADO_SLOTS_DIR=os.path.join(ps.base_dir(), "slots_cpus_" + cpus.replace(",", "_")),
               DYNARAPID_MIN_FREE_GB=str(args.min_free_gb), FINN_RWI_RM_TIMEOUT=str(args.rm_timeout))
    if args.static_margin:
        env["FINN_RWI_STATIC_MARGIN"] = repr(args.static_margin)
    code = ("import json, sys, pnr_scaling as ps, layer_scaling as ls\n"
            "r = %s\n"
            "r['lane'] = %r; r['load1'] = __import__('os').getloadavg()[0]\n"
            "print('RESULT ' + json.dumps(r))\n" % (call, cpus))
    p = subprocess.run(["taskset", "-c", cpus, sys.executable, "-c", code], env=env, cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            rec = json.loads(line[7:])
    if rec is None:
        rec = ps.record_dir(d)
        if job[0] == "layer":
            rec.update(layer=kind, i_par=i_par, i_width=i_width, board=board, mhz=mhz, tag=args.tag)
        else:
            rec.update(model=model, board=board, scale=scale, mhz=mhz, tag=args.tag)
        rec.update(status="driver_error", error=p.stdout[-600:])
    if args.static_margin:
        rec.setdefault("static_variant", "margin%g" % args.static_margin)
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
    free_since = time.time()
    while time.time() - free_since < 60:  # a point of another (draining) driver on this lane: wait
        if lane_busy(cpus):
            free_since = time.time()
        time.sleep(10)
    while True:
        with lock:
            if not queue or any(os.path.exists(os.path.join(ps.base_dir(), f)) for f in ("STOP_ALL", args.name + ".stop")):
                return
            job = queue.pop(0)
            if job in done_points(args.redo_failed, job[0] == "layer", args.tag, args.results_suffix):
                continue
            mine = claim(job, args.tag)
            if mine is None:
                continue
        while mem_avail_gb() < args.min_free_gb + 60:
            time.sleep(30)
        for attempt in (1, 2):
            log("lane %d (%s): start %s attempt %d" % (lane, cpus, job, attempt))
            try:
                rec = run_point(job, cpus, lane, args)
            except Exception as e:  # noqa: BLE001
                keys = ("layer", "i_par", "i_width", "board", "mhz") if job[0] == "layer" else ("model", "board", "scale", "mhz")
                rec = dict(zip(keys, job[1:]), status="driver_error", error=str(e)[:300], tag=args.tag)
            with lock:
                ps.append_result(rec, results_file(job[0] == "layer", args.results_suffix))
            log("lane %d: done %s: %s steps %s total %s s wns %s" % (lane, job, rec.get("status"), rec.get("steps_s"),
                                                                 rec.get("total_s"), rec.get("wns")))
            built = rec.get("shell_status") == "built" or rec.get("static_status") == "built"
            if not (built and rec.get("status") in FINAL):
                break
            log("lane %d: %s built its shell, repeating" % (lane, job))
        os.remove(mine)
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
    ap.add_argument("--order", choices=("scale", "model"), default="scale", help="see model_queue")
    ap.add_argument("--group", type=int, default=2, help="--order model: models per group")
    ap.add_argument("--redo-failed", action="store_true")
    ap.add_argument("--layers", nargs="*", default=None,
                    help="single-layer sweep (layer_scaling.py) instead of the models: layer kinds (default all)")
    ap.add_argument("--only", nargs="+", default=None, metavar="KIND:PAR:WIDTH",
                    help="--layers: only these cells, e.g. mvau:4:1 (with --boards / --clocks; for --redo-failed); "
                         "models: MODEL:SCALE, e.g. tfc-w1a1:0.25")
    ap.add_argument("--tag", default="", help="variant: suffix of the run directories, tag of the rows, own claims")
    ap.add_argument("--results-suffix", default="", help="variant: rows to results_<suffix>.jsonl (and done from there)")
    ap.add_argument("--static-margin", type=float, default=0.0,
                    help="FINN_RWI_STATIC_MARGIN of the points (ns; the static design variant, rwislands.dfx1)")
    ap.add_argument("--name", default="sweep", help="name of this driver's pid file (<name>.pid)")
    ap.add_argument("--keep", action="store_true", help="keep the intermediates of every point")
    args = ap.parse_args()
    os.makedirs(ps.base_dir(), exist_ok=True)
    with open(os.path.join(ps.base_dir(), args.name + ".pid"), "w") as f:
        f.write(str(os.getpid()))
    done = done_points(args.redo_failed, args.layers is not None, args.tag, args.results_suffix)
    if args.layers is not None:
        # small cells first: diagonals of the (parallelism, width) grid, per clock, per board
        kinds = args.layers or list(ls.LAYERS)
        cells = sorted(((ip, iw) for ip in range(5) for iw in range(len(ls.WIDTHS))), key=lambda c: (c[0] + c[1], c))
        queue = [("layer", k, ip, iw, b, mhz) for ip, iw in cells for mhz in args.clocks for b in args.boards for k in kinds]
    else:
        queue = model_queue(args)
    queue = [j for j in queue if j not in done]
    if args.only and args.layers is not None:
        queue = [j for j in queue if "%s:%d:%d" % j[1:4] in args.only]
    elif args.only:
        queue = [j for j in queue if "%s:%g" % (j[1], j[3]) in args.only]
    if args.layers is None:
        # a model that is fully unfolded at a smaller scale: the same design, not built again
        same = [j for j in queue if ps.saturated_as(j[1], j[2], j[3]) is not None]
        queue = [j for j in queue if j not in same]
        if same:
            log("sweep: %d points skipped, same folding as a smaller scale: %s" % (
                len(same), sorted({(j[1], j[2], j[3]) for j in same})))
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
