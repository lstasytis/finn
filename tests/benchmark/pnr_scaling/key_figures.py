#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Key figures of the report (make_report.py calls these), one per step of the argument:

    fig/key_scaling.pdf   synthesis-to-bitstream time over the module size and over the share of
                          the device it uses (does it break down on a full device?)
    fig/key_shell.pdf     the shell's one-time cost next to the model builds
    fig/key_flows.pdf     time saved by the parallel flows: island flow, DFX tile overlay,
                          nested-DFX pages (flow_compare.json, see its "_sources")
"""

import json
import math
import os

import pnr_scaling as ps

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
FINAL = ("ok", "timing_failed")
STEPS = {"synth": "#2a78d6", "place": "#eb6834", "route": "#1baf7a", "bitstream": "#eda100", "other": "#b9b8b0"}
STEP_LABEL = {"synth": "synthesis", "place": "place", "route": "route", "bitstream": "partial bitstream",
              "other": "other (open static, reports)"}
SHELL, STATIC = "#e87ba4", "#008300"
CLOCK_COLOR = {100: "#2a78d6", 200: "#eb6834", 300: "#1baf7a"}
FLOW_COLOR = {"islands": "#2a78d6", "overlay": "#eb6834", "nested": "#1baf7a"}
FLOW_LABEL = {"islands": "island flow (parallel P&R, RapidWright stitch, final route)",
              "overlay": "DFX tile overlay (no global step)", "nested": "nested-DFX pages (vs single DFX island)"}
# device totals (Vivado report_utilization "Available"): the partition's region is smaller
DEVICE = {"U55C": {"lut": 1303344, "ff": 2606688, "bram": 2016, "dsp": 9024, "uram": 960},
          "V80": {"lut": 2574208, "ff": 5148416, "bram": 3741, "dsp": 10848, "uram": 1925}}
BINS = ((0, 10), (10, 20), (20, 40), (40, 60), (60, 101))


def total_min(r):
    return (sum((r.get("steps_s") or {}).values()) + (r.get("other_s") or 0.0)) / 60.0


def share(r):
    """(largest share of a device resource in %, its name, LUT share in %) of a row's module."""
    u, d = r.get("util") or {}, DEVICE[r["board"]]
    s = {k: 100.0 * (u.get(k) or 0.0) / d[k] for k in d}
    k = max(s, key=s.get)
    return s[k], k, s["lut"]


def points(rows):
    """Finished model points with a utilisation, saturated scales once: [(key, row)]."""
    seen, out = set(), []
    for k in sorted(rows):
        r = rows[k]
        if r["status"] not in FINAL or not (r.get("util") or {}).get("lut"):
            continue
        ident = (k[0], k[1], k[3], r["util"]["lut"])
        if ident in seen:
            continue
        seen.add(ident)
        out.append((k, r))
    return out


def _fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0 or syy == 0:
        return 0.0, my, 0.0
    b = sxy / sxx
    return b, my - b * mx, sxy * sxy / (sxx * syy)


def pooled(rows):
    """Per board over all finished points: linear fit of the total time [min] over kLUT (slope,
    intercept, R^2), R^2 of the exponential fit, exponent of the power law, and the bins of the
    device share."""
    out = {}
    for b in ps.BOARDS:
        pts = [(k, r) for k, r in points(rows) if k[1] == b]
        if len(pts) < 3:
            continue
        xs = [r["util"]["lut"] / 1e3 for _, r in pts]
        ys = [total_min(r) for _, r in pts]
        slope, icpt, r2 = _fit(xs, ys)
        ent = {"points": len(pts), "slope_min_per_klut": slope, "intercept_min": icpt, "r2_linear": r2,
               "r2_exponential": _fit(xs, [math.log(y) for y in ys])[2],
               "power": _fit([math.log(x) for x in xs], [math.log(y) for y in ys])[0],
               "max_share": max(share(r)[0] for _, r in pts), "max_lut_share": max(share(r)[2] for _, r in pts),
               "bins": []}
        for lo, hi in BINS:
            sel = [r for _, r in pts if lo <= share(r)[0] < hi]
            if not sel:
                ent["bins"].append({"lo": lo, "hi": hi, "points": 0})
                continue
            med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
            ent["bins"].append({
                "lo": lo, "hi": hi, "points": len(sel), "models": sorted({r["model"] for r in sel}),
                "total_min": med([total_min(r) for r in sel]),
                "klut": med([r["util"]["lut"] / 1e3 for r in sel]),
                "pnr_min_per_100klut": med([(r["steps_s"]["place"] + r["steps_s"]["route"]) / 60.0 / (r["util"]["lut"] / 1e5) for r in sel]),
                "total_min_per_100klut": med([total_min(r) / (r["util"]["lut"] / 1e5) for r in sel]),
                "met": sum(1 for r in sel if r["status"] == "ok"),
                "resource": sorted({share(r)[1] for r in sel})})
        out[b] = ent
    return out


def _style(ax):
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def fig_scaling(rows, fit, path):
    """Per board: total time over the module's kLUT (with the pooled linear fit) and over the
    largest share of a device resource. Colour = clock, hollow = timing not met."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    boards = [b for b in ps.BOARDS if b in fit]
    fig, axes = plt.subplots(len(boards), 2, figsize=(7.0, 2.9 * len(boards)), squeeze=False)
    for row, b in zip(axes, boards):
        pts = [(k, r) for k, r in points(rows) if k[1] == b]
        for ax, kind in zip(row, ("klut", "share")):
            for k, r in pts:
                x = r["util"]["lut"] / 1e3 if kind == "klut" else share(r)[0]
                c = CLOCK_COLOR[k[3]]
                ax.plot([x], [total_min(r)], marker="o", markersize=4.2, linestyle="none", markeredgewidth=0.9,
                        markeredgecolor=c, markerfacecolor=c if r["status"] == "ok" else "white", alpha=0.9)
            _style(ax)
            ax.set_ylim(bottom=0)
            ax.set_xlim(left=0)
            ax.set_ylabel("synthesis to bitstream [min]", color=MUTED)
            if kind == "klut":
                e = fit[b]
                xm = max(r["util"]["lut"] / 1e3 for _, r in pts)
                ax.plot([0, xm], [e["intercept_min"], e["intercept_min"] + e["slope_min_per_klut"] * xm], color=INK, linewidth=1.0)
                ax.text(0.03, 0.96, "linear fit: %.0f min + %.1f min per 100 kLUT\n$R^2$ = %.2f (exponential: %.2f)"
                        % (e["intercept_min"], 100 * e["slope_min_per_klut"], e["r2_linear"], e["r2_exponential"]),
                        transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
                ax.set_xlabel("module size [kLUT]", color=MUTED)
                ax.set_title("%s: time over module size" % b, fontsize=8.5, color=INK, loc="left")
            else:
                ax.axvline(60, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
                ax.text(60, ax.get_ylim()[1] * 0.98, " 60 %", va="top", fontsize=6.5, color=MUTED)
                ax.set_xlim(0, 100)
                ax.set_xlabel("largest share of a device resource (LUT, FF, BRAM, DSP, URAM) [%]", color=MUTED)
                ax.set_title("%s: time over device share" % b, fontsize=8.5, color=INK, loc="left")
    h = [Line2D([], [], marker="o", linestyle="none", markersize=4.5, color=CLOCK_COLOR[m], label="%d MHz" % m) for m in ps.CLOCKS_MHZ]
    h.append(Line2D([], [], marker="o", linestyle="none", markersize=4.5, markerfacecolor="white", markeredgecolor=MUTED, label="timing not met"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=170)
    plt.close(fig)


def shell_cost(base, rows, lrows):
    """Per board: {"shell_s", "static_s"} medians over the runs that built them (+ the proof
    runs), "fixed" = median share of a model build that every module pays for the locked static
    design (opening it, the router's device database, the DFX check), and the model build range."""
    out = {}
    for b in ps.BOARDS:
        sh, st = [], []
        for f in ("results.jsonl", os.path.join("layers", "results.jsonl")):
            f = os.path.join(base, f)
            if not os.path.isfile(f):
                continue
            for line in open(f):
                r = json.loads(line)
                if r.get("board") != b or r.get("tag"):
                    continue
                if (r.get("shell_s") or 0) > 60:
                    sh.append(r["shell_s"])
                if (r.get("static_s") or 0) > 60:
                    st.append(r["static_s"])
        f = os.path.join(base, "proof", b, "proof.json")
        if os.path.isfile(f):
            p = json.load(open(f))
            sh.append(p["shell_s"])
            st.append(p["static_s"])
        pts = [r for k, r in points(rows) if k[1] == b]
        if not sh or not st or not pts:
            continue
        med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
        fixed = []
        for r in pts:
            rs = r.get("route_s") or {}
            fixed.append(((r.get("other_s") or 0.0) + (rs.get("init") or 0.0) + (rs.get("check") or 0.0)) / 60.0)
        tot = [total_min(r) for r in pts]
        out[b] = {"shell_s": med(sh), "static_s": med(st), "shell_builds": len(sh), "static_builds": len(st),
                  "shell_range": [min(sh), max(sh)], "static_range": [min(st), max(st)],
                  "model_min": [min(tot), med(tot), max(tot)], "fixed_min": med(fixed),
                  "fixed_share": med([f / t for f, t in zip(fixed, tot)]), "points": len(pts),
                  "cheaper_than_shell": sum(1 for t in tot if t * 60 < med(sh) + med(st))}
    return out


def fig_shell(rows, cost, path, mhz=100, scale=1.0):
    """Per board: the shell's one-time cost (shell + static DFX design) above one stacked bar per
    model at its committed folding."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    boards = [b for b in ps.BOARDS if b in cost]
    fig, axes = plt.subplots(1, len(boards), figsize=(7.0, 3.9), squeeze=False, sharey=True)
    order = None
    for ax, b in zip(axes[0], boards):
        ms = [m for m in ps.MODELS if (rows.get((m, b, scale, mhz)) or {}).get("status") in FINAL]
        if order is None:
            order = sorted(ms, key=lambda m: total_min(rows[(m, b, scale, mhz)]))
        ms = [m for m in order if m in ms]
        names = ["shell, paid once"] + ms
        c = cost[b]
        ax.barh(0, c["shell_s"] / 60, 0.62, color=SHELL, edgecolor="white", linewidth=0.8)
        ax.barh(0, c["static_s"] / 60, 0.62, left=c["shell_s"] / 60, color=STATIC, edgecolor="white", linewidth=0.8)
        ax.text((c["shell_s"] + c["static_s"]) / 60, 0, " %.0f" % ((c["shell_s"] + c["static_s"]) / 60), va="center", fontsize=6.5, color=INK)
        for i, m in enumerate(ms, 1):
            r = rows[(m, b, scale, mhz)]
            x = 0.0
            for k in STEPS:
                v = ((r.get("steps_s") or {}).get(k) or 0.0) / 60 if k != "other" else (r.get("other_s") or 0.0) / 60
                ax.barh(i, v, 0.62, left=x, color=STEPS[k], edgecolor="white", linewidth=0.8)
                x += v
            ax.text(x, i, " %.0f" % x, va="center", fontsize=6.5, color=INK)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, color=INK)
        if ax is axes[0][0]:
            ax.invert_yaxis()  # (shared axis: once)
        _style(ax)
        ax.yaxis.grid(False)
        ax.set_xlabel("minutes", color=MUTED)
        ax.set_title("%s, %d MHz, committed folding" % (b, mhz), fontsize=8.5, color=INK, loc="left")
    h = [Patch(facecolor=SHELL, label="shell (block design to routed checkpoint)"),
         Patch(facecolor=STATIC, label="static DFX design (grey box, lock, full bitstream)")]
    h += [Patch(facecolor=STEPS[k], label=STEP_LABEL[k]) for k in STEPS]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=170)
    plt.close(fig)


def load_flows(here=None):
    f = os.path.join(here or os.path.dirname(os.path.abspath(__file__)), "flow_compare.json")
    return json.load(open(f)) if os.path.isfile(f) else None


def flow_bars(flows):
    """[(flow, label, baseline_s, time_s, failed)] of the speedup figure."""
    bars = []
    for q in flows["quiet"]:
        bars.append((q["flow"], "%s, %d MHz" % (q["model"], q["mhz"]), q["baseline_s"], q["time_s"], bool(q.get("failed"))))
    for n in flows["nested"]:
        ok = [p for p in n["pages"] if p["ok"] and p["n"] <= 4]
        best = min(ok, key=lambda p: p["wall_s"])
        bars.append(("nested", "%s, %d MHz, %d pages" % (n["model"], n["mhz"], best["n"]), n["single_island_s"], best["wall_s"], False))
    return bars


def bench_pairs(flows):
    """Island benchmark pairs where both flows finished with a bitstream."""
    return [b for b in flows["bench"] if b["islands_status"] in FINAL and b["baseline_status"] in FINAL
            and b["islands_s"] and b["baseline_s"]]


def fig_flows(flows, path):
    """Speedup over the one-run baseline, one bar per measured configuration, grouped by flow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "hatch.linewidth": 0.6, "pdf.fonttype": 42})
    bars = sorted(flow_bars(flows), key=lambda b: (list(FLOW_COLOR).index(b[0]), b[2] / b[3]))
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(bars) + 1.3))
    for i, (flow, label, base, t, failed) in enumerate(bars):
        s = base / t
        ax.barh(i, s, 0.62, color=FLOW_COLOR[flow], edgecolor="white", linewidth=0.8, hatch="////" if failed else None)
        ax.text(s, i, " %.1fx  (%.0f to %.0f min%s)" % (s, base / 60, t / 60, ", timing not met" if failed else ""),
                va="center", fontsize=6.5, color=INK)
    ax.axvline(1.0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[1] for b in bars], color=INK)
    ax.invert_yaxis()
    _style(ax)
    ax.yaxis.grid(False)
    ax.set_xlim(0, max(b[2] / b[3] for b in bars) * 1.45)
    ax.set_xlabel("speedup over the single-run baseline (wall-clock, U55C, shell cached)", color=MUTED)
    fig.legend(handles=[Patch(facecolor=FLOW_COLOR[k], label=FLOW_LABEL[k]) for k in FLOW_COLOR], loc="upper center",
               ncol=1, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=170)
    plt.close(fig)
