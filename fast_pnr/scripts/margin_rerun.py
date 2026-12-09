#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Points whose worst path is in the static design, re-run against the static design variant with
timing margin (rwislands.dfx1.static_margin, FINN_RWI_STATIC_MARGIN).

The V80 static designs at 300 MHz were locked with static paths their build could not see (the
grey box masks them): every small module then failed at -0.368 ns (layers) / -0.291 ns (models)
on a static path, and the passing points report the static design's slack, not their own. The
re-runs keep the original rows and directories: run directories <point><TAG>, rows tagged TAG in
results_<SUFFIX>.jsonl / layers/results_<SUFFIX>.jsonl (make_report.py: a section of its own).

    python margin_rerun.py list                       the points (latest untagged row per point)
    python margin_rerun.py statics --lanes "A B"      the variant's static designs of their shells
    python margin_rerun.py run --lanes "A B"          layers, then models, again for points that
                                                      appear later (while --wait-pid runs)
"""

import argparse
import json
import os
import subprocess
import sys
import time

import layer_scaling as ls
import pnr_scaling as ps

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 0.3
TAG = "_m0p3"
SUFFIX = "v80margin"


def static_limited(board="V80", mhz=300):
    """[(kind, rec)] kind "layer" | "model": the latest untagged row of every finished point of the
    board / clock whose worst setup path is in the static design."""
    out = []
    for kind, f in (("layer", ls.layer_results()), ("model", os.path.join(ps.results_dir(), "results.jsonl"))):
        last = {}
        if not os.path.isfile(f):
            continue
        for line in open(f):
            r = json.loads(line)
            if r.get("board") != board or r.get("mhz") != mhz or r.get("tag") or r.get("status") not in ("ok", "timing_failed"):
                continue
            k = (r["layer"], r["i_par"], r["i_width"]) if kind == "layer" else (r["model"], r["scale"])
            last[k] = r
        for k, r in sorted(last.items(), key=str):
            w = ps.worst_path(r.get("dir") or "")
            if w and w["where"] == "static":
                out.append((kind, r))
    return out


def only_args(points):
    lay = sorted({"%s:%d:%d" % (r["layer"], r["i_par"], r["i_width"]) for k, r in points if k == "layer"})
    mod = sorted({"%s:%g" % (r["model"], r["scale"]) for k, r in points if k == "model"})
    return lay, mod


def cmd_list(args):
    pts = static_limited(args.board, args.mhz)
    for k, r in pts:
        name = "%s p%d w%d" % (r["layer"], r["i_par"], r["i_width"]) if k == "layer" else "%s %gx" % (r["model"], r["scale"])
        print("%-6s %-26s %-14s wns %7.3f static %s shell %s" % (k, name, r["status"], r["wns"], r.get("static_key"), r.get("shell_key")))
    print("%d points, shells: %s" % (len(pts), sorted({r.get("shell_key") for _, r in pts})))


def cmd_statics(args):
    """Builds the variant's static design of every shell the points use, one per lane (in the
    order of the number of failed points), each in its own process pinned to its lane."""
    pts = static_limited(args.board, args.mhz)
    n = {}
    for _, r in pts:
        n[r["shell_key"]] = n.get(r["shell_key"], 0) + (r["status"] != "ok") * 100 + 1
    shells = sorted(n, key=lambda s: -n[s])
    from finn.util.basic import part_map

    part = part_map[args.board]
    code = ("import json, sys\nfrom finn.util.rwislands.dfx1 import build_static\n"
            "d, info = build_static(%r, %r, %r, threads=16)\nprint('STATIC ' + json.dumps(info))\n")
    lanes = args.lanes.split()
    running = {}
    env = dict(os.environ, FINN_RWI_STATIC_MARGIN=repr(args.margin))
    while shells or running:
        for lane in lanes:
            p = running.get(lane)
            if p is not None and p[0].poll() is not None:
                print("%s %s: rc %s" % (time.strftime("%H:%M:%S"), p[1], p[0].returncode), flush=True)
                running.pop(lane)
            if lane not in running and shells:
                while ps_mem_gb() < args.min_avail_gb:
                    time.sleep(60)
                sh = shells.pop(0)
                sd = os.path.join(ps.shell_lib(args.board), sh)
                log = open(os.path.join(args.logs, "static_%s.log" % sh), "w")
                p = subprocess.Popen(["taskset", "-c", lane, sys.executable, "-c", code % (sd, part, os.path.join(
                    ps.shell_lib(args.board), "dfx"))], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
                running[lane] = (p, sh)
                print("%s %s on %s: pid %d" % (time.strftime("%H:%M:%S"), sh, lane, p.pid), flush=True)
        time.sleep(30)


def ps_mem_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def cmd_run(args):
    """run_sweep.py over the points (layers first, then models), then again for points that turn
    up later, until --wait-pid (the board's sweep) has ended and nothing is left."""
    common = ["--boards", args.board, "--clocks", str(args.mhz), "--lanes", args.lanes, "--tag", args.tag,
              "--results-suffix", args.suffix, "--static-margin", repr(args.margin), "--min-free-gb", str(args.min_free_gb)]
    while True:
        lay, mod = only_args(static_limited(args.board, args.mhz))
        done_l = run_sweep_done(True, args)
        done_m = run_sweep_done(False, args)
        todo_l = [x for x in lay if x not in done_l]
        todo_m = [x for x in mod if x not in done_m]
        print("%s layers to do: %s; models to do: %s" % (time.strftime("%m-%d %H:%M"), todo_l, todo_m), flush=True)
        if todo_l:
            subprocess.run([sys.executable, os.path.join(HERE, "run_sweep.py"), "--layers", "--only"] + todo_l + common +
                           ["--name", "margin_layers"], cwd=HERE)
        if todo_m:
            models = sorted({x.rsplit(":", 1)[0] for x in todo_m})
            scales = sorted({float(x.rsplit(":", 1)[1]) for x in todo_m})
            subprocess.run([sys.executable, os.path.join(HERE, "run_sweep.py"), "--models"] + models + ["--scales"] +
                           ["%g" % s for s in scales] + ["--only"] + todo_m + common + ["--name", "margin_models"], cwd=HERE)
        if os.path.exists(os.path.join(ps.base_dir(), "STOP_ALL")) or os.path.exists(os.path.join(ps.base_dir(), "margin.stop")):
            break
        if not (todo_l or todo_m) and not (args.wait_pid and os.path.isdir("/proc/%d" % args.wait_pid)):
            break
        if not (todo_l or todo_m):
            time.sleep(600)
    print("%s finished" % time.strftime("%m-%d %H:%M"), flush=True)


def run_sweep_done(layers, args):
    import run_sweep as rs

    done = rs.done_points(False, layers, args.tag, args.suffix)
    if layers:
        return {"%s:%d:%d" % j[1:4] for j, st in done.items() if j[4] == args.board and j[5] == args.mhz}
    return {"%s:%g" % (j[1], j[3]) for j, st in done.items() if j[2] == args.board and j[4] == args.mhz}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("list", "statics", "run"))
    ap.add_argument("--board", default="V80")
    ap.add_argument("--mhz", type=int, default=300)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--suffix", default=SUFFIX)
    ap.add_argument("--lanes", default="32-39,96-103 40-47,104-111")
    ap.add_argument("--min-free-gb", type=float, default=140, help="run_sweep: starts a point above this + 60 GB")
    ap.add_argument("--min-avail-gb", type=float, default=200, help="statics: starts a build above this")
    ap.add_argument("--logs", default=None)
    ap.add_argument("--wait-pid", type=int, default=0, help="run: keep looking for new points while this pid lives")
    args = ap.parse_args()
    args.logs = args.logs or os.path.join(ps.base_dir(), "logs")
    os.makedirs(args.logs, exist_ok=True)
    {"list": cmd_list, "statics": cmd_statics, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
