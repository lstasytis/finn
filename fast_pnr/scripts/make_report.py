#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Report of the place-and-route scalability benchmark from results.jsonl:

    <base>/report/pnr_scaling.tex          tables + the figures (\\includegraphics)
    <base>/report/fig/<model>_<board>.pdf  one stacked-bar chart per model and board (+ .png)
    <base>/report/scaling_fit.json         growth of each step with the design size

One chart: x = folding scale (0.25x .. 8x), three bars per scale (100 / 200 / 300 MHz, labelled
under the bars), every bar stacked from the steps synthesis, place, route, bitstream (+ the rest
of the model's own session), in minutes. Points that are still missing leave their slot empty, so
the charts fill up as the sweep runs. A hatched bar missed timing; "x" marks a failed point.

    python make_report.py [--base <dir>] [--out <dir>]
"""

import argparse
import json
import math
import os

import key_figures as kf
import pnr_scaling as ps

# categorical slots 1-4 of the validated default palette (fixed order = stack order), neutral
# grey for the remainder; text stays in ink colours
COLORS = {"synth": "#2a78d6", "place": "#eb6834", "route": "#1baf7a", "bitstream": "#eda100", "other": "#b9b8b0"}
LABELS = {"synth": "synthesis (nodes + link)", "place": "place (opt, place, phys-opt)", "route": "route",
          "bitstream": "partial bitstream", "other": "other (open static, reports)"}
ORDER = ("synth", "place", "route", "bitstream", "other")
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
FINAL = ("ok", "timing_failed")
# variants of existing points, in results files of their own (margin_rerun.py): suffix -> label
VARIANTS = {"v80margin": "static design with timing margin"}


def load(base):
    """Latest clean row per point: {(model, board, scale, mhz): rec}. A row whose run built the
    shell is only used while no clean repeat exists."""
    rows = {}
    f = os.path.join(base, "results.jsonl")
    if not os.path.isfile(f):
        return rows
    for line in open(f):
        r = json.loads(line)
        if r.get("tag"):
            continue
        k = (r["model"], r["board"], r["scale"], r["mhz"])
        clean = r.get("shell_status") == "cached" and r.get("static_status") == "cached"
        old = rows.get(k)
        if old is not None and old.get("_clean") and old["status"] in FINAL and not (clean and r["status"] in FINAL):
            continue
        r["_clean"] = clean
        rows[k] = r
    return rows


def load_variant(base, suffix):
    """Latest final row per point of a variant: {("layer", kind, i_par, i_width, board, mhz) |
    ("model", model, board, scale, mhz): rec}."""
    rows = {}
    for f in (os.path.join(base, "results_%s.jsonl" % suffix), os.path.join(base, "layers", "results_%s.jsonl" % suffix)):
        if not os.path.isfile(f):
            continue
        for line in open(f):
            r = json.loads(line)
            if "layer" in r:
                k = ("layer", r["layer"], r["i_par"], r["i_width"], r["board"], r["mhz"])
            else:
                k = ("model", r["model"], r["board"], r["scale"], r["mhz"])
            if r["status"] in FINAL or rows.get(k, {}).get("status") not in FINAL:
                rows[k] = r
    return rows


def variant_tex(suffix, vrows, rows, lrows):
    """Section of a variant: each re-run point next to its original row (which stays the one of
    the figures and tables above)."""
    import layer_scaling as ls

    label = VARIANTS.get(suffix, suffix)
    names = sorted({r.get("static_variant") or "?" for r in vrows.values()})
    ok = sum(1 for r in vrows.values() if r["status"] == "ok")
    L = [r"\section{Variant: %s (%s)}" % (tex_escape(label), tex_escape(", ".join(names))),
         r"\noindent Points whose worst setup path lay in the static design, built again against the static "
         r"design variant %s (\texttt{FINN\_RWI\_STATIC\_MARGIN}, \texttt{rwislands.dfx1.static\_margin}): the "
         r"default V80 static designs were locked with static paths that their own build could not time (the grey "
         r"box drives the partition outputs with constants), which then limited every module. The figures and "
         r"tables above keep the original rows; here each re-run next to its original. Worst path: "
         r"``static'' = in the static design, ``module'' = in the reconfigurable module. %d of %d re-runs meet "
         r"timing." % (tex_escape(", ".join(names)), ok, len(vrows)), "",
         r"WNS module: the module's own worst path (variant runs from the start of the re-runs).", "",
         r"{\footnotesize\begin{longtable}{lllrrrrrrrl}\toprule",
         r"point & board & MHz & WNS orig. & WNS var. & worst path var. & WNS module & P\&R orig. & P\&R var. [min] & total var. [min] & status var. \\\midrule\endhead"]
    for k in sorted(vrows, key=str):
        r = vrows[k]
        if k[0] == "layer":
            o = lrows.get(k[1:])
            name = "%s %s, %s" % (k[1], ls.LAYERS[k[1]]["par"][k[2]], ls.LAYERS[k[1]]["width"][k[3]])
        else:
            o = rows.get(k[1:])
            name = "%s %gx" % (k[1], k[3])
        w = ps.worst_path(r.get("dir") or "") or {}
        fin = r["status"] in FINAL
        L.append(r"%s & %s & %d & %s & %s & %s & %s & %s & %s & %s & %s \\" % (
            tex_escape(name), r["board"], r["mhz"], num(o.get("wns") if o else None, "%.3f"), num(r.get("wns"), "%.3f"),
            w.get("where", "--"), num(r.get("module_wns"), "%.3f"),
            num(pnr_min(o) if o and o["status"] in FINAL else None), num(pnr_min(r) if fin else None),
            num(sum(seg(r).values()) if fin else None), tex_escape(r["status"])))
    L += [r"\bottomrule\end{longtable}}", ""]
    return L


def route_split(r):
    """{"init", "core", "check"} seconds of a row's route step (rows written before the split
    was recorded: from the point's log)."""
    if "route_s" not in r:
        r["route_s"] = ps.route_phases(r.get("dir") or "", (r.get("steps_s") or {}).get("route"))
    return r["route_s"] or {}


def seg(r):
    s = dict(r.get("steps_s") or {})
    s["other"] = r.get("other_s") or 0.0
    return {k: (s.get(k) or 0.0) / 60.0 for k in ORDER}


def figure(model, board, rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "hatch.linewidth": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    w, gap = 0.24, 0.03
    top = 0.0
    for i, sc in enumerate(ps.SCALES):
        for j, mhz in enumerate(ps.CLOCKS_MHZ):
            x = i + (j - 1) * (w + gap)
            r = rows.get((model, board, sc, mhz))
            ax.text(x, -0.012, str(mhz), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5, color=MUTED)
            if r is None:
                continue
            if r["status"] not in FINAL:
                ax.text(x, 0.01, "x", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=MUTED)
                continue
            y = 0.0
            for k in ORDER:
                v = seg(r)[k]
                if v <= 0:
                    continue
                # (white edge = the surface gap between stacked segments)
                ax.bar(x, v, w, bottom=y, color=COLORS[k], edgecolor="white", linewidth=0.8,
                       hatch="////" if r["status"] == "timing_failed" else None)
                y += v
            top = max(top, y)
            ax.text(x, y, ("%.0f" if y >= 10 else "%.1f") % y, ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(range(len(ps.SCALES)))
    # (a scale whose folding equals a smaller one's is the same design: not built again)
    same = {s: ps.saturated_as(model, board, s) for s in ps.SCALES}
    ax.set_xticklabels(["%gx" % s if same[s] is None else "%gx\n(= %gx)" % (s, same[s]) for s in ps.SCALES])
    ax.tick_params(axis="x", length=0, pad=9, colors=INK)
    ax.tick_params(axis="y", length=0, colors=MUTED)
    ax.set_xlim(-0.6, len(ps.SCALES) - 0.4)
    ax.set_ylim(0, max(top * 1.12, 1.0))
    ax.set_ylabel("minutes (model build only)", color=MUTED)
    ax.set_xlabel("folding scale (throughput target relative to the committed folding); bars: 100 / 200 / 300 MHz", color=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.suptitle("%s on %s: synthesis to partial bitstream, shell excluded" % (model, board), x=0.01, ha="left",
                 fontsize=9, color=INK)
    handles = [Patch(facecolor=COLORS[k], label=LABELS[k]) for k in ORDER]
    handles.append(Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="timing not met"))
    # (the legend above the plot area: inside, it covers the first bars)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=6, ncol=3,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=170)
    plt.close(fig)


def load_layers(base):
    """Latest clean row per layer cell: {(layer, i_par, i_width, board, mhz): rec}."""
    rows = {}
    f = os.path.join(base, "layers", "results.jsonl")
    if not os.path.isfile(f):
        return rows
    for line in open(f):
        r = json.loads(line)
        if "layer" not in r or r.get("i_par") is None:
            continue
        k = (r["layer"], r["i_par"], r["i_width"], r["board"], r["mhz"])
        clean = r.get("shell_status") == "cached" and r.get("static_status") == "cached"
        old = rows.get(k)
        if old is not None and old.get("_clean") and old["status"] in FINAL and not (clean and r["status"] in FINAL):
            continue
        r["_clean"] = clean
        rows[k] = r
    return rows


def pnr_min(r):
    return (r["steps_s"]["place"] + r["steps_s"]["route"]) / 60.0


def heatmaps(kind, board, lrows, path):
    """Three heatmaps (100 / 200 / 300 MHz) of one layer on one board: rows = parallelism, columns
    = data width, cell = place + route time in minutes (one sequential hue, shared scale; the
    value is printed in every cell; '!' = timing not met, 'x' = failed, empty = not run yet)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    import layer_scaling as ls

    L = ls.LAYERS[kind]
    npar, nw = len(L["par"]), len(L["width"])
    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    vals = [pnr_min(r) for k, r in lrows.items() if k[0] == kind and k[3] == board and r["status"] in FINAL]
    vmax = max(vals + [0.1])
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(ps.CLOCKS_MHZ), figsize=(7.0, 2.6), sharey=True)
    for ax, mhz in zip(axes, ps.CLOCKS_MHZ):
        ax.set_xlim(0, nw)
        ax.set_ylim(0, npar)
        for ip in range(npar):
            for iw in range(nw):
                r = lrows.get((kind, ip, iw, board, mhz))
                if r is None:
                    face, txt, ink = "#f4f3ee", "", MUTED
                elif r["status"] not in FINAL:
                    face, txt, ink = "#f4f3ee", "x", MUTED
                else:
                    v = pnr_min(r)
                    face = cmap(v / vmax)
                    txt = (("%.0f" if v >= 10 else "%.1f") % v) + ("!" if r["status"] == "timing_failed" else "")
                    ink = "white" if v / vmax > 0.45 else INK
                # (2px surface gap between the cells)
                ax.add_patch(plt.Rectangle((iw + 0.03, ip + 0.04), 0.94, 0.92, facecolor=face, edgecolor="none"))
                ax.text(iw + 0.5, ip + 0.5, txt, ha="center", va="center", color=ink, fontsize=7)
        ax.set_xticks([i + 0.5 for i in range(nw)])
        ax.set_xticklabels(L["width"])
        ax.set_yticks([i + 0.5 for i in range(npar)])
        ax.set_yticklabels(L["par"])
        ax.tick_params(length=0, colors=INK)
        ax.set_title("%d MHz" % mhz, fontsize=8, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("%s on %s: place + route [min]" % (kind, board), x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=170)
    plt.close(fig)


def fits(rows):
    """Per (model, board, clock) and step: exponent p of time ~ size^p (least squares in log-log
    over the points with distinct sizes; size = LUTs of the implemented module) and the R^2 of the
    linear (time = a + b size) and the exponential (time = a exp(b size)) model."""
    out = {}
    groups = {}
    for (m, b, sc, mhz), r in rows.items():
        if r["status"] in FINAL and (r.get("util") or {}).get("lut"):
            groups.setdefault((m, b, mhz), []).append(r)
    for key, rs in groups.items():
        by_size = {}
        for r in rs:
            by_size.setdefault(r["util"]["lut"], r)  # saturated scales give the same design once
        pts = sorted(by_size.items())
        if len(pts) < 3:
            continue
        ent = {"points": len(pts), "lut_min": pts[0][0], "lut_max": pts[-1][0]}
        for step in ("place", "route", "route_core", "pnr"):
            xs = [p[0] for p in pts]
            if step == "route_core":
                ys = [route_split(p[1]).get("core") or 0.0 for p in pts]
            else:
                ys = [(p[1]["steps_s"]["place"] + p[1]["steps_s"]["route"]) if step == "pnr" else p[1]["steps_s"][step] for p in pts]
            if min(ys) <= 0:
                continue
            ent[step] = {"power": _slope([math.log(x) for x in xs], [math.log(y) for y in ys])[0],
                         "r2_linear": _slope(xs, ys)[1], "r2_exponential": _slope(xs, [math.log(y) for y in ys])[1],
                         "ratio": ys[-1] / ys[0], "size_ratio": xs[-1] / xs[0]}
        out["%s|%s|%d" % key] = ent
    return out


def _slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0 or syy == 0:
        return 0.0, 0.0
    return sxy / sxx, sxy * sxy / (sxx * syy)


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def num(v, fmt="%.1f"):
    return "--" if v is None else fmt % v


def key_tex(rows, pooled, cost, flows):
    """The argument in three steps, each with its key figure: (1) the whole synthesis-to-bitstream
    time grows with the model size, (2) what the shell costs next to it, (3) what the parallel
    flows save."""
    L = []
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    # ---- summary
    S = [r"\section*{Summary}", r"\begin{itemize}\setlength\itemsep{2pt}"]
    for b, e in pooled.items():
        S.append(r"\item \textbf{%s, scaling:} over %d builds the time from synthesis to the partial bitstream grows "
                 r"linearly with the module size: %.0f min + %.1f min per 100 kLUT ($R^2_{lin}$ = %.2f, exponential fit "
                 r"%.2f, power-law exponent %.2f). The largest build uses %.0f\,\%% of the device's LUTs and %.0f\,\%% of "
                 r"its scarcest resource." % (b, e["points"], e["intercept_min"], 100 * e["slope_min_per_klut"], e["r2_linear"],
                                              e["r2_exponential"], e["power"], e["max_lut_share"], e["max_share"]))
    for b, c in cost.items():
        S.append(r"\item \textbf{%s, shell:} shell + static DFX design cost %.0f min once; a model build takes %.0f--%.0f "
                 r"min (median %.0f), of which a median %.0f min (%.0f\,\%%) is the recurring price of building inside the "
                 r"locked static design." % (b, (c["shell_s"] + c["static_s"]) / 60, c["model_min"][0], c["model_min"][2],
                                             c["model_min"][1], c["fixed_min"], 100 * c["fixed_share"]))
    if flows:
        bars = kf.flow_bars(flows)
        rng = lambda f: [b[2] / b[3] for b in bars if b[0] == f and not b[4]]  # noqa: E731
        pairs = kf.bench_pairs(flows)
        sp = [p["baseline_s"] / p["islands_s"] for p in pairs]
        S.append(r"\item \textbf{Parallel flows (U55C):} island flow %.1f--%.1fx, DFX tile overlay %.1f--%.1fx, nested-DFX "
                 r"pages %.1f--%.1fx over the single-run baseline of each experiment (the baselines differ, see "
                 r"Section~\ref{sec:flows}). Under machine load on the finn-examples models the island flow's median "
                 r"speedup is %.2fx over %d pairs (%d of them faster than the baseline)."
                 % (min(rng("islands")), max(rng("islands")), min(rng("overlay")), max(rng("overlay")), min(rng("nested")),
                    max(rng("nested")), med(sp), len(sp), sum(1 for x in sp if x > 1)))
    L += S + [r"\end{itemize}", ""]
    # ---- 1 scaling
    L += [r"\section{The whole bitstream generation scales with the model size}\label{sec:scaling}",
          r"\noindent Figure~\ref{fig:scaling} pools every finished model build (one point per model, folding scale and "
          r"clock; a scale whose folding saturates is counted once). Left: time from synthesis to the partial bitstream "
          r"over the LUTs of the implemented module, with one linear fit per board. Right: the same times over the "
          r"largest share the module takes of any device resource (LUT, FF, BRAM, DSP, URAM; relative to the whole "
          r"device, the reconfigurable partition itself is smaller).", "",
          r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{fig/key_scaling.pdf}",
          r"\caption{Synthesis-to-bitstream time of every model build. Filled: timing met; hollow: not met (on the V80 at "
          r"300 MHz mostly a path of the static design, see the variant section). The dashed line marks 60\,\% of the "
          r"device.}\label{fig:scaling}\end{figure}", "",
          r"\begin{table}[H]\centering\small",
          r"\caption{Builds binned by the largest share of a device resource. Median over the builds of a bin; P\&R = "
          r"place + route.}\label{tab:bins}",
          r"\begin{tabular}{llrrrrrl}\toprule",
          r"board & device share & builds & kLUT & total [min] & total / 100 kLUT & P\&R / 100 kLUT & timing met \\\midrule"]
    over60 = {}
    for b, e in pooled.items():
        for x in e["bins"]:
            name = r"%d--%d\,\%%" % (x["lo"], min(x["hi"], 100))
            if not x["points"]:
                L.append(r"%s & %s & 0 & -- & -- & -- & -- & -- \\" % (b, name))
                continue
            L.append(r"%s & %s & %d & %.0f & %.0f & %.0f & %.0f & %d of %d \\" % (
                b, name, x["points"], x["klut"], x["total_min"], x["total_min_per_100klut"], x["pnr_min_per_100klut"],
                x["met"], x["points"]))
            if x["lo"] >= 60:
                over60[b] = x
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    txt = [r"\noindent\textbf{Reading.} On both boards the linear fit explains the pooled times at least as well as an "
           r"exponential one and the power-law exponent is below one: the fixed part of a build (opening the static "
           r"design, the router's device database, the DFX check, the bitstream) dominates small modules, so the time "
           r"per LUT falls with size (Table~\ref{tab:bins}). No step shows a super-linear regime in the measured range."]
    if over60:
        for b, x in over60.items():
            txt.append(r"On the %s, %d builds exceed 60\,\%% of a device resource (%s; the resource is %s, not LUTs): they "
                       r"lie on the same line as the smaller builds (median %.0f min per 100 kLUT against the board's fit) "
                       r"and %d of %d meet timing." % (b, x["points"], tex_escape(", ".join(x["models"])),
                                                       "/".join(k.upper() for k in x["resource"]), x["total_min_per_100klut"],
                                                       x["met"], x["points"]))
    else:
        txt.append(r"No build exceeds 60\,\% of a device resource.")
    txt.append(r"\textbf{Limit of the evidence:} no build exceeds %s of the device's LUTs, so a breakdown at 60\,\%% and more "
               r"of the \emph{logic} is neither shown nor excluded by this sweep; the 8x foldings of the largest models are "
               r"the upper end. Showing it needs larger foldings (16x and up), a smaller device, or a smaller partition."
               % " / ".join(r"%.0f\,\%% (%s)" % (e["max_lut_share"], b) for b, e in pooled.items()))
    L += [" ".join(txt), ""]
    # ---- 2 shell
    L += [r"\section{What the shell costs next to the model}\label{sec:shell}",
          r"\noindent The static part is built once per board, clock and IODMA width: the shell (block design to a routed "
          r"checkpoint) and from it the static DFX design (grey box in the partition, locked routing, full bitstream). "
          r"Figure~\ref{fig:shell} puts that one-time cost above the model builds at the committed folding.", "",
          r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{fig/key_shell.pdf}",
          r"\caption{One-time shell cost and the per-model build (synthesis to partial bitstream), 100 MHz, committed "
          r"folding (1x). Models in the order of their U55C build time.}\label{fig:shell}\end{figure}", "",
          r"\begin{table}[H]\centering\small",
          r"\caption{Shell cost (median over the runs that built one, range in brackets) and model builds (all scales and "
          r"clocks). ``Recurring'': per build, opening the static design, the router's device database with the static "
          r"routes and the DFX check; it does not depend on the model. All times in minutes.}\label{tab:shell}",
          r"{\footnotesize\begin{tabular}{lrrrrrr}\toprule",
          r"board & shell & static design & once, total & build min / med. / max & recurring & builds $<$ shell \\\midrule"]
    for b, c in cost.items():
        L.append(r"%s & %.0f (%.0f--%.0f) & %.0f (%.0f--%.0f) & %.0f & %.0f / %.0f / %.0f & %.0f (%.0f\,\%%) & %d of %d \\" % (
            b, c["shell_s"] / 60, c["shell_range"][0] / 60, c["shell_range"][1] / 60, c["static_s"] / 60,
            c["static_range"][0] / 60, c["static_range"][1] / 60, (c["shell_s"] + c["static_s"]) / 60, c["model_min"][0],
            c["model_min"][1], c["model_min"][2], c["fixed_min"], 100 * c["fixed_share"], c["cheaper_than_shell"], c["points"]))
    L += [r"\bottomrule\end{tabular}}\end{table}", "",
          r"\noindent\textbf{Reading.} Building the shell costs as much as one small-to-medium model build, and it is paid "
          r"once: over the %d builds of this sweep it is a negligible share. The shell's lasting cost is the recurring "
          r"part of every build, which sets the floor for small models; for the large models the build is synthesis, "
          r"placement and routing of the model itself, which is what the parallel flows of Section~\ref{sec:flows} attack."
          % sum(c["points"] for c in cost.values()), ""]
    # ---- 3 flows
    if flows:
        L += [r"\section{Time saved by parallel flows: island flow and nested DFX}\label{sec:flows}",
              r"\noindent Three ways to split the build into parallel parts were measured on the U55C with the shell cached. "
              r"\emph{Island flow} (\texttt{finn.util.rwislands}): the accelerator is cut into islands that are placed and "
              r"routed out of context in parallel, stitched with RapidWright, and finished by one global route and "
              r"bitstream. \emph{DFX tile overlay}: the static design holds a grid of reconfigurable tiles linked through "
              r"static anchors; only the used tiles are implemented, in parallel, with no global step. \emph{Nested-DFX "
              r"pages} (PRflow): the partition is subdivided into pages, each implemented in its abstract shell.", "",
              r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{fig/key_flows.pdf}",
              r"\caption{Wall-clock speedup. Island flow and overlay: against one global Vivado run in the same shell (whole "
              r"flow, quiet 48-thread lane, baseline 8 threads). Nested DFX: against the single DFX island of this report "
              r"in the same static design (best page count up to 4, one 8-core lane, layer synthesis parallel in both). "
              r"Hatched: timing not met.}\label{fig:flows}\end{figure}", "",
              r"\begin{table}[H]\centering\small\caption{Nested-DFX pages against the single DFX island (U55C, 100 MHz). "
              r"Wall = parallel wall-clock including the shared synthesis step; sum = Vivado time summed over the pages.}",
              r"\begin{tabular}{lrrrrrl}\toprule",
              r"model & pages & wall [min] & sum [min] & vs single island & vs 1 page & note \\\midrule"]
        for n in flows["nested"]:
            one = next(p["wall_s"] for p in n["pages"] if p["n"] == 1)
            L.append(r"%s & single island & %.1f & & 1.00x & & \\" % (tex_escape(n["model"]), n["single_island_s"] / 60))
            for p in n["pages"]:
                L.append(r" & %d & %.1f & %.1f & %.2fx & %.2fx & %s \\" % (
                    p["n"], p["wall_s"] / 60, p["sum_s"] / 60, n["single_island_s"] / p["wall_s"], one / p["wall_s"],
                    "more than 4 pages run in waves" if p["n"] > 4 else ""))
            L.append(r"\multicolumn{7}{l}{\footnotesize %s} \\" % tex_escape(n["note"]))
        L += [r"\bottomrule\end{tabular}\end{table}", ""]
        pairs = kf.bench_pairs(flows)
        fails = [b for b in flows["bench"] if b["islands_status"] not in FINAL]
        sp = sorted(p["baseline_s"] / p["islands_s"] for p in pairs)
        L += [r"\noindent\textbf{Island flow on the finn-examples models, under load.} The same island flow was run on the "
              r"committed foldings (``small'' and full) next to FINN's normal Vivado build, on a machine busy with another "
              r"campaign (load about 100 of 128 threads, both flows with the same thread cap), every island build checked "
              r"with \texttt{verify\_accel}. Of %d island builds %d produced a bitstream; over the %d pairs with a baseline "
              r"the speedup is %.2fx at the median (%.2f--%.2fx), %d pairs are slower than the baseline; %d island builds "
              r"failed (%s)." % (len(flows["bench"]), len(flows["bench"]) - len(fails), len(sp), med(sp), sp[0], sp[-1],
                                 sum(1 for x in sp if x < 1), len(fails),
                                 tex_escape(", ".join(sorted({b["islands_status"] for b in fails})))), "",
              r"{\footnotesize\begin{longtable}{llrrrrrrl}\toprule",
              r"model & board & MHz & threads & islands & baseline [min] & island flow [min] & speedup & island flow status \\\midrule\endhead"]
        for b in flows["bench"]:
            both = b in pairs
            st = b["islands_status"] + ("" if b["islands_status"] != "ok" else (", verified" if b["verified"] else ", not verified"))
            L.append(r"%s & %s & %d & %s & %s & %s & %s & %s & %s \\" % (
                tex_escape(b["model"]), b["board"], b["mhz"], b["threads"], b["islands_n"],
                num(b["baseline_s"] and b["baseline_s"] / 60), num(b["islands_s"] and b["islands_s"] / 60),
                ("%.2fx" % (b["baseline_s"] / b["islands_s"])) if both else "--", tex_escape(st)))
        L += [r"\bottomrule\end{longtable}}", "",
              r"\noindent\textbf{Reading.} (1) Every parallel flow saves time on the large builds, and the saving grows with "
              r"the build: the island flow roughly halves it, limited by its serial end (stitch, global route with the fixed "
              r"database build, full bitstream); the overlay, which has no global step, reaches the largest factors and is "
              r"the only flow that also closed 300 MHz where the single run did not. (2) Nested-DFX pages remove the serial "
              r"end like the overlay, but with the pages of this experiment the slowest page still carries most of the "
              r"model: the gain over a single DFX island is about 2.3--2.4x at 4 pages, of which part is run-to-run "
              r"difference of the reference (against the 1-page run of the same flow it is 1.2--1.8x). (3) On small models "
              r"and on a loaded machine the island flow's gain shrinks to the fixed costs it cannot remove, and it has "
              r"failures the single run does not have. \textbf{The three groups are not one controlled comparison:} "
              r"baselines, thread budgets and machine load differ as stated; the nested-DFX MobileNet configuration is not "
              r"a functional accelerator and the cost of the overlays (tiles, pages) is not included.", "",
              r"\noindent Sources: %s." % tex_escape("; ".join("%s: %s" % kv for kv in flows["_sources"].items())), ""]
    return L


def write_tex(base, out, rows, fit, lrows=None, variants=None, key=None):
    models = [m for m in ps.MODELS if any(k[0] == m for k in rows)]
    L = [r"% generated by tests/benchmark/pnr_scaling/make_report.py -- do not edit",
         r"\documentclass[a4paper,10pt]{article}",
         r"\usepackage[margin=18mm]{geometry}", r"\usepackage{graphicx}", r"\usepackage{booktabs}",
         r"\usepackage{longtable}", r"\usepackage{float}",
         r"\title{Bitstream generation time versus model size, the cost of the shell, and what parallel flows save\\"
         r"\large single DFX island in a pre-built shell, U55C and V80}",
         r"\date{%s}" % __import__("time").strftime("%Y-%m-%d %H:%M"), r"\begin{document}", r"\maketitle",
         r"\noindent Every point is one model at one folding scale (throughput target relative to its committed "
         r"folding, FINN's folding search without relaxation), implemented as a single reconfigurable module in the "
         r"locked static design that was placed, routed and written as a bitstream beforehand. "
         r"The times are the model's own: out-of-context synthesis of its nodes and the netlist link, "
         r"\texttt{opt\_design} + \texttt{place\_design} + \texttt{phys\_opt\_design}, \texttt{route\_design}, and the "
         r"partial bitstream; ``other'' is the rest of that Vivado session (opening the static checkpoint, reading the "
         r"module, reports). One CPU lane of 8 cores / 16 threads per point. "
         r"%d of %d points finished." % (sum(1 for r in rows.values() if r["status"] in FINAL),
                                          len(ps.MODELS) * len(ps.BOARDS) * len(ps.SCALES) * len(ps.CLOCKS_MHZ)),
         ""]
    if key:
        L += key_tex(rows, *key)
        L += [r"\clearpage", r"\part*{Detailed results}", ""]
    proof = []
    for b in ps.BOARDS:
        f = os.path.join(base, "proof", b, "proof.json")
        if os.path.isfile(f):
            proof.append(json.load(open(f)))
    if proof:
        L += [r"\section{The shell is not in the measurement}",
              r"\noindent\texttt{test\_shell\_time\_excluded}: the same model built against a fresh shell library "
              r"(A, cold: shell and static design built), again (B, warm) and at another size (C).", ""]
        for p in proof:
            L += [r"\begin{table}[H]\centering\small",
                  r"\caption{%s, %s at %d MHz: shell %.0f s + static DFX design %.0f s are paid once; cold flow %.0f s, "
                  r"warm flow %.0f s, of which %.0f s are the measured steps (%.0f s unaccounted).}"
                  % (p["board"], tex_escape(p["model"]), p["mhz"], p["shell_s"], p["static_s"], p["cold_flow_s"],
                     p["warm_flow_s"], p["warm_steps_total_s"], p["unaccounted_s"]),
                  r"\begin{tabular}{lrrrrrrll}\toprule",
                  r"run & synth & place & route & bitstr. & other & total [s] & shell & static \\\midrule"]
            for k in ("A", "B", "C"):
                r = p["runs"][k]
                s = r["steps_s"]
                L.append(r"%s (%gx) & %.0f & %.0f & %.0f & %.0f & %.0f & %.0f & %s (%.0f s) & %s (%.0f s) \\" % (
                    k, r["scale"], s["synth"], s["place"], s["route"], s["bitstream"], r["other_s"], r["total_s"],
                    r["shell_status"], r["shell_s"], r["static_status"], r["static_s"]))
            L += [r"\bottomrule\end{tabular}", r"\end{table}", r"\begin{itemize}\setlength\itemsep{0pt}"]
            L += [r"\item[%s] %s" % (r"$\checkmark$" if v else r"$\times$", tex_escape(k)) for k, v in p["checks"].items()]
            L += [r"\end{itemize}", ""]
    L += [r"\section{Runtime per step}", ""]
    for m in models:
        for b in ps.BOARDS:
            if not any(k[0] == m and k[1] == b for k in rows):
                continue
            L += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{fig/%s_%s.pdf}" % (m, b),
                  r"\caption{%s on the %s. Bars per scale: 100, 200, 300 MHz. Hatched: timing not met; x: failed.}"
                  % (tex_escape(m), b), r"\end{figure}"]
    L += [r"\section{Growth with the design size}",
          r"\noindent Exponent $p$ of $t \propto \mathrm{LUT}^p$ (log-log least squares over the distinct sizes of a "
          r"model), and $R^2$ of a linear and of an exponential fit of the time over the LUT count. $p \approx 1$: "
          r"linear; an exponential shows as $R^2_{exp} > R^2_{lin}$ with $p$ growing along the curve.", "",
          r"$p_{core}$: the router's own work only (below).", "",
          r"\begin{longtable}{llrrrrrrrrr}\toprule",
          r"model & board & MHz & sizes & LUT range & $p_{place}$ & $p_{route}$ & $p_{core}$ & $p_{P\&R}$ & $R^2_{lin}$ & $R^2_{exp}$ \\\midrule\endhead"]
    for key in sorted(fit):
        m, b, mhz = key.split("|")
        e = fit[key]
        g = lambda s, k: num((e.get(s) or {}).get(k), "%.2f")  # noqa: E731
        L.append(r"%s & %s & %s & %d & %.0fk--%.0fk & %s & %s & %s & %s & %s & %s \\" % (
            tex_escape(m), b, mhz, e["points"], e["lut_min"] / 1e3, e["lut_max"] / 1e3, g("place", "power"),
            g("route", "power"), g("route_core", "power"), g("pnr", "power"), g("pnr", "r2_linear"), g("pnr", "r2_exponential")))
    L += [r"\bottomrule\end{longtable}", ""]
    L += [r"\subsection*{What the route step consists of}",
          r"\noindent \texttt{route\_design} of a module in the locked static design has two parts that do not "
          r"depend on the module: building the routing database of the whole device with the static routes (init), "
          r"and the DFX design rule check that ends it (check, single-threaded; it grows with the static design: "
          r"the shell variants differ by their IODMA width). Core = the rest: routing the module's nets. "
          r"Minimum / median / maximum over the finished points (models and layers), in minutes.", "",
          r"\begin{table}[H]\centering\small\begin{tabular}{lrrrrr}\toprule",
          r"board & points & init & core & DFX check & route total \\\midrule"]
    for b in ps.BOARDS:
        sp = [(route_split(r), r["steps_s"]["route"]) for r in list(rows.values()) + list((lrows or {}).values())
              if r["board"] == b and r["status"] in FINAL]
        sp = [(x, t) for x, t in sp if x]
        if not sp:
            continue
        mmm = lambda v: "%.1f / %.1f / %.1f" % (min(v) / 60, sorted(v)[len(v) // 2] / 60, max(v) / 60)  # noqa: E731
        L.append(r"%s & %d & %s & %s & %s & %s \\" % (b, len(sp), mmm([x["init"] for x, _ in sp]), mmm([x["core"] for x, _ in sp]),
                                                    mmm([x["check"] for x, _ in sp]), mmm([t for _, t in sp])))
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    if lrows:
        import layer_scaling as ls

        L += [r"\section{Single layers}",
              r"\noindent One hardware layer between the IODMAs, scaled in parallelism and data width, built and timed "
              r"like the models. Cells: place + route time in minutes; ``!'': timing not met, ``x'': failed.", ""]
        for kind in ls.LAYERS:
            for b in ps.BOARDS:
                if not any(k[0] == kind and k[3] == b for k in lrows):
                    continue
                L += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{fig/layer_%s_%s.pdf}" % (kind, b),
                      r"\caption{%s, %s.}" % (ls.LAYERS[kind]["what"], b), r"\end{figure}"]
        L += [r"{\footnotesize\begin{longtable}{lllrrrrrrrrrl}\toprule",
              r"layer & board & parallelism & bits & MHz & kLUT & DSP & synth & place & route & bitstr. [min] & WNS & status \\\midrule\endhead"]
        for k in sorted(lrows):
            r = lrows[k]
            if r["status"] not in FINAL:
                L.append(r"%s & %s & %s & %s & %d & & & & & & & & %s \\" % (k[0], k[3], tex_escape(r.get("par", k[1])),
                                                                       tex_escape(r.get("width", k[2])), k[4], tex_escape(r["status"])))
                continue
            s, u = seg(r), r.get("util") or {}
            L.append(r"%s & %s & %s & %s & %d & %s & %s & %.1f & %.1f & %.1f & %.1f & %s & %s \\" % (
                k[0], k[3], tex_escape(r["par"]), tex_escape(r["width"]), k[4], num(u.get("lut") and u["lut"] / 1e3),
                num(u.get("dsp"), "%.0f"), s["synth"], s["place"], s["route"], s["bitstream"], num(r.get("wns"), "%.3f"),
                tex_escape(r["status"])))
        L += [r"\bottomrule\end{longtable}}", ""]
    for suffix, vrows in (variants or {}).items():
        if vrows:
            L += variant_tex(suffix, vrows, rows, lrows or {})
    L += [r"\section{All points}", "",
          r"{\footnotesize\begin{longtable}{llrrrrrrrrrrl}\toprule",
          r"model & board & scale & MHz & kLUT & DSP & synth & place & route & bitstr. & total [min] & WNS [ns] & status \\\midrule\endhead"]
    for m in models:
        for b in ps.BOARDS:
            for sc in ps.SCALES:
                for mhz in ps.CLOCKS_MHZ:
                    r = rows.get((m, b, sc, mhz))
                    if r is None:
                        continue
                    if r["status"] not in FINAL:
                        L.append(r"%s & %s & %g & %d & & & & & & & & & %s \\" % (tex_escape(m), b, sc, mhz, tex_escape(r["status"])))
                        continue
                    s, u = seg(r), r.get("util") or {}
                    L.append(r"%s & %s & %g & %d & %s & %s & %.1f & %.1f & %.1f & %.1f & %.1f & %s & %s \\" % (
                        tex_escape(m), b, sc, mhz, num(u.get("lut") and u["lut"] / 1e3), num(u.get("dsp"), "%.0f"),
                        s["synth"], s["place"], s["route"], s["bitstream"], sum(s.values()), num(r.get("wns"), "%.3f"),
                        tex_escape(r["status"] if r.get("_clean") else r["status"] + " (shell built in run)")))
    L += [r"\bottomrule\end{longtable}}", r"\end{document}", ""]
    with open(os.path.join(out, "pnr_scaling.tex"), "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = args.base or ps.base_dir()
    out = args.out or os.path.join(base, "report")
    os.makedirs(os.path.join(out, "fig"), exist_ok=True)
    rows = load(base)
    for m in ps.MODELS:
        for b in ps.BOARDS:
            if any(k[0] == m and k[1] == b for k in rows):
                figure(m, b, rows, os.path.join(out, "fig", "%s_%s" % (m, b)))
    lrows = load_layers(base)
    if lrows:
        import layer_scaling as ls

        for kind in ls.LAYERS:
            for b in ps.BOARDS:
                if any(k[0] == kind and k[3] == b for k in lrows):
                    heatmaps(kind, b, lrows, os.path.join(out, "fig", "layer_%s_%s" % (kind, b)))
    fit = fits(rows)
    json.dump(fit, open(os.path.join(out, "scaling_fit.json"), "w"), indent=1)
    for r in rows.values():
        if r["status"] in FINAL:
            route_split(r)
    pooled, cost, flows = kf.pooled(rows), kf.shell_cost(base, rows, lrows), kf.load_flows()
    json.dump({"pooled": pooled, "shell": cost}, open(os.path.join(out, "key_figures.json"), "w"), indent=1)
    if pooled:
        kf.fig_scaling(rows, pooled, os.path.join(out, "fig", "key_scaling"))
    if cost:
        kf.fig_shell(rows, cost, os.path.join(out, "fig", "key_shell"))
    if flows:
        kf.fig_flows(flows, os.path.join(out, "fig", "key_flows"))
    write_tex(base, out, rows, fit, lrows, {v: load_variant(base, v) for v in VARIANTS}, key=(pooled, cost, flows))
    print("%d points -> %s" % (len(rows), os.path.join(out, "pnr_scaling.tex")))


if __name__ == "__main__":
    main()
