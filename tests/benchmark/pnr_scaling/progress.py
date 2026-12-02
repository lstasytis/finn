# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Progress of the sweep as a markdown table: finished / planned points per model (or layer kind)
and clock, per board. A point counts once it has a clean final row; points whose folding equals a
smaller scale's are not planned. "+n" = running now, "!n" = failed.

    PNR_SCALING_DIR=<base> python3 progress.py
"""

import layer_scaling as ls
import os
import pnr_scaling as ps
import run_sweep as rs


def cell(jobs, done, running):
    ok = sum(1 for j in jobs if done.get(j) in rs.FINAL)
    bad = sum(1 for j in jobs if j in done and done[j] not in rs.FINAL)
    run = sum(1 for j in jobs if j in running and done.get(j) not in rs.FINAL)
    return "%d/%d" % (ok, len(jobs)) + (" +%d" % run if run else "") + (" !%d" % bad if bad else "")


def table(title, names, jobs_of, done, running):
    cols = [(b, mhz) for b in ps.BOARDS for mhz in ps.CLOCKS_MHZ]
    out = ["**%s**" % title, "", "| | " + " | ".join("%s %d" % c for c in cols) + " | all |",
           "|---|" + "---|" * (len(cols) + 1)]
    tot = [[] for _ in cols]
    for n in names:
        cells = [jobs_of(n, b, mhz) for b, mhz in cols]
        for t, c in zip(tot, cells):
            t += c
        out.append("| %s | " % n + " | ".join(cell(c, done, running) for c in cells) + " | %s |" % cell(sum(cells, []), done, running))
    out.append("| **all** | " + " | ".join(cell(t, done, running) for t in tot) + " | %s |" % cell(sum(tot, []), done, running))
    return "\n".join(out)


def main():
    cdir = os.path.join(ps.base_dir(), "claims")
    running = set()
    for f in os.listdir(cdir) if os.path.isdir(cdir) else []:
        try:
            alive = os.path.isdir("/proc/%s" % open(os.path.join(cdir, f)).read().strip())
        except OSError:
            alive = False
        if alive:
            running.add(f)
    key = lambda j: "_".join(str(x) for x in j)  # noqa: E731
    run_m = {j for j in (("model", m, b, s, mhz) for m in ps.MODELS for b in ps.BOARDS for s in ps.SCALES
                         for mhz in ps.CLOCKS_MHZ) if key(j) in running}
    cells = [(ip, iw) for ip in range(5) for iw in range(len(ls.WIDTHS))]
    run_l = {j for j in (("layer", k, ip, iw, b, mhz) for k in ls.LAYERS for ip, iw in cells for b in ps.BOARDS
                         for mhz in ps.CLOCKS_MHZ) if key(j) in running}
    print(table("Models (scales 0.25x-8x)", list(ps.MODELS),
                lambda m, b, mhz: [("model", m, b, s, mhz) for s in ps.SCALES if ps.saturated_as(m, b, s) is None],
                rs.done_points(False), run_m))
    print()
    print(table("Single layers (5 parallelism x %d width steps)" % len(ls.WIDTHS), list(ls.LAYERS),
                lambda k, b, mhz: [("layer", k, ip, iw, b, mhz) for ip, iw in cells], rs.done_points(False, True), run_l))
    variant()


def variant():
    """Re-runs against the static design with timing margin (margin_rerun.py), if any: per point
    kind, re-run / to re-run (the points whose original worst path is in the static design), and
    how many of the re-runs meet timing now."""
    import margin_rerun as mr

    files = [rs.results_file(x, mr.SUFFIX) for x in (False, True)]
    if not any(os.path.isfile(f) for f in files):
        return
    todo = mr.static_limited()
    done = {}
    for layers in (True, False):
        for j, st in rs.done_points(False, layers, mr.TAG, mr.SUFFIX).items():
            done[j] = st
    out = ["", "**V80 300 MHz, variant: static design with timing margin (%s, separate rows; the tables above "
           "keep the originals)**" % mr.TAG.strip("_"), "", "| | re-run / to re-run | met timing |", "|---|---|---|"]
    groups = {}
    for k, r in todo:
        j = ("layer", r["layer"], r["i_par"], r["i_width"], r["board"], r["mhz"]) if k == "layer" else \
            ("model", r["model"], r["board"], r["scale"], r["mhz"])
        groups.setdefault(r["layer"] if k == "layer" else r["model"], []).append(j)
    for n in sorted(groups):
        js = groups[n]
        out.append("| %s | %d/%d | %d |" % (n, sum(1 for j in js if done.get(j) in rs.FINAL), len(js),
                                            sum(1 for j in js if done.get(j) == "ok")))
    print("\n".join(out))


if __name__ == "__main__":
    main()
