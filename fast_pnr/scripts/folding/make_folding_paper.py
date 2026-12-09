#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The folding benchmark as the evaluation section of a two-column conference paper (IEEEtran,
FPL: IEEE double-column, long papers 8 pages + references), one self-contained LaTeX file:

    results/folding/paper/foldpnr.tex

Abstract and introduction are left empty. Figures (pgfplots, each one column wide):
  1  the layers as groups of three stacked bars (the three foldings), each layer built alone
  2  the same, incremental (the model up to and including the layer)
  3  every build: time over device utilization (% LUT, 0-100)
  4  speedup of place + route when the model is split into partitions
All tables are in the appendix (one column).

    python make_folding_paper.py [--models kws ...] [--board U55C]
"""

import argparse
import os
import time

import folding_bench as fb
import make_folding_report as R

STEPS = R.STEPS
LETTER = {"manual": "H", "target": "T", "maximize": "M"}
NAME = {"manual": "hand-tuned", "target": "matching throughput", "maximize": "maximize"}
MARK = {"manual": ("cplace", "*"), "target": ("csynth", "square*"), "maximize": ("croute", "triangle*")}
OFFSET = {"manual": -0.27, "target": 0.0, "maximize": 0.27}
esc = R.esc


def is_layer(node):
    """Width converters are an artefact of a folding, not a layer of the model."""
    return "DataWidthConverter" not in node["name"]


def layers(data):
    """The layers of the model in graph order (the same in every folding)."""
    out = []
    for m in data["methods"].values():
        for n in m["nodes"]:
            if is_layer(n) and n["name"] not in out:
                out.append(n["name"])
    return out


def layer_pieces(m, kind):
    """{layer name: piece} of a folding: the build of the layer alone (kind node) or of all nodes
    up to and including it (kind pre)."""
    out = {}
    n = len(m["nodes"])
    for k, node in enumerate(m["nodes"]):
        if not is_layer(node):
            continue
        if kind == "node":
            name = "node%02d" % k
        else:
            name = "node00" if k == 0 else "full" if k == n - 1 else "pre%02d" % (k + 1)
        p = m["pieces"].get(name, {})
        if "steps_s" in p:
            out[node["name"]] = p
    return out


def sample_counts(n, parts=20, level=1):
    """Evenly spaced prefix lengths (by layer count) of an n-node chain: level 1 = parts points
    ending at n, every further level adds the points halfway between those of the level before."""
    out = set()
    for lv in range(level):
        step = parts * 2 ** lv
        out |= {max(1, int(i * n / step + 0.5)) for i in range(1, step + 1)}
    return sorted(out)


def sampled_groups(data, parts=20, method="target"):
    """[(label "a-b", {method: piece})]: the incremental builds at the sampled prefix lengths that
    exist (all levels that have data); the label is the range of nodes the build adds."""
    ms = {method: data["methods"][method]} if method in data["methods"] else {}
    n = max([len(m["nodes"]) for m in ms.values()] or [0])
    def piece(m, k):
        nn = len(m["nodes"])
        p = m["pieces"].get("node00" if k == 1 else "full" if k == nn else "pre%02d" % k, {})
        return p if "steps_s" in p else None
    have = lambda k: any(piece(m, k) for m in ms.values())  # noqa: E731
    ks = [k for k in sample_counts(n, parts, 1) if have(k)]
    for level in (2, 3):  # a further level only once it is complete
        c = sample_counts(n, parts, level)
        if all(have(k) for k in c):
            ks = c
    out, prev = [], 0
    for k in ks:
        out.append((("%d-%d" % (prev + 1, k)) if k > prev + 1 else str(k), {me: piece(m, k) for me, m in ms.items() if piece(m, k)}))
        prev = k
    return out


def layer_groups(data, kind):
    """[(layer label, {method: piece})] for kind node / pre."""
    out = []
    for name in layers(data):
        out.append((R.short(name), {me: layer_pieces(m, kind)[name] for me, m in data["methods"].items()
                                    if name in layer_pieces(m, kind)}))
    return out


def grouped_axis(data, kind, legend, xlabels, height="3.7cm", title=None, groups=None, barw=0.22):
    """One row of a bar figure: per group three stacked bars (H, T, M) and the builds' LUTs."""
    groups = layer_groups(data, kind) if groups is None else groups
    lay = [g[0] for g in groups]
    bars = []  # (x, method, piece)
    for g, (_, per) in enumerate(groups):
        for method, p in per.items():
            bars.append((g + 1 + OFFSET[method], method, p))
    if not bars:
        return []
    xr = "xmin=0.5, xmax=%.1f" % (len(lay) + 0.5)
    ticks = ", ".join(str(g + 1) for g in range(len(lay)))
    letters = ", ".join("{%s}" % esc(n) for n in lay)
    extra = ("title={%s}, title style={font=\\scriptsize, at={(0.02,0.90)}, anchor=north west, inner sep=1pt}, enlarge y limits={upper, value=0.22}, " % esc(title)) if title else ""
    L = ["\\begin{tikzpicture}",
         "\\begin{axis}[ybar stacked, bar width=%s, width=0.87\\columnwidth, height=%s, scale only axis=false, "
         "ylabel={time (s)}, ylabel style={font=\\footnotesize}, tick label style={font=\\scriptsize}, "
         "xtick={%s}, xticklabels={%s}, x tick label style={%s}, xtick style={draw=none}, %s"
         "ymin=0, %s, axis y line*=left, axis x line*=bottom, %s]" % (
             barw, height, ticks, letters,
             "font=\\scriptsize, rotate=30, anchor=north east" if len(lay) <= 12 else "font=\\tiny, rotate=90, anchor=east", extra, xr,
             "legend style={at={(0.5,1.04)}, anchor=south, legend columns=4, draw=none, font=\\scriptsize, /tikz/every even column/.append style={column sep=4pt}}, "
             "legend image code/.code={\\draw[#1, draw=none] (0cm,-0.08cm) rectangle (0.22cm,0.1cm);}" if legend else "legend style={draw=none}")]
    for s in STEPS:
        L.append("\\addplot[fill=c%s, draw=none] coordinates {%s};" % (s, " ".join("(%.2f,%.1f)" % (x, p["steps_s"][s]) for x, _, p in bars)))
    if legend:
        L.append("\\legend{%s}" % ", ".join(R.STEP_NAMES[s] for s in STEPS))
    L += ["\\end{axis}",
          "\\begin{axis}[width=0.87\\columnwidth, height=%s, axis y line*=right, axis x line=none, ymin=0, %s, "
          "ylabel={device LUTs (\\%%)}, ylabel style={font=\\footnotesize}, tick label style={font=\\scriptsize}]" % (height, xr),
          "\\addplot[black, only marks, mark=*, mark size=0.9pt] coordinates {%s};" % " ".join(
              "(%.2f,%.3f)" % (x, 100.0 * p.get("own", p["util"])["lut"] / data["device"]["lut"]) for x, _, p in bars),
          "\\end{axis}", "\\end{tikzpicture}"]
    return L


def fig_layers(datas, kind, place="t", rows=4):
    """One figure per experiment, one row per model: kind node = every layer built alone, kind pre = incremental."""
    single = isinstance(datas, dict)
    if single:
        datas = [datas]
    body, names = [], []
    for d in datas:
        if len(names) == rows:
            break
        a = grouped_axis(d, kind, not names, True, height="3.4cm", title=d["model"] if len(datas) > 1 else None)
        if a:
            body += ([] if not names else ["\\\\[-2pt]"]) + a
            names.append(d["model"])
    if not names:
        return []
    what = "each layer built alone" if kind == "node" else "incremental builds (model up to and including the layer)"
    return (["\\begin{figure}[%s]\\centering" % place] + body +
            ["\\caption{%s: %s. Bars per layer, left to right: hand-tuned, matching throughput, maximize. "
             "Dots: layer LUTs in \\%% of the device.}" % (", ".join(esc(n) for n in names), what),
             "\\label{fig:%s%s}" % ("alone" if kind == "node" else "incr", "-" + names[0] if single else ""), "\\end{figure}"])


def fig_sampled(datas, models=("cnv-w1a1", "vgg10-radioml", "mobilenet_v1"), place="t"):
    """Incremental builds of the larger models, one row per model: a model of more than 32 nodes
    is sampled at evenly spaced prefix lengths (20 points, then the points between them)."""
    body, names = [], []
    for name in models:
        d = next((x for x in datas if x["model"] == name), None)
        if d is None:
            continue
        if "target" not in d["methods"]:
            continue
        n = len(d["methods"]["target"]["nodes"])
        groups = sampled_groups(d) if n > 40 else [(g, {"target": per["target"]}) for g, per in layer_groups(d, "pre")
                                                   if "target" in per]
        a = grouped_axis(d, "pre", not names, True, height="3.4cm", title=name, groups=groups, barw=0.5)
        if a:
            body += ([] if not names else ["\\\\[-2pt]"]) + a
            names.append(name)
    if not names:
        return []
    return (["\\begin{figure}[%s]\\centering" % place] + body +
            ["\\caption{Incremental builds (model up to and including the nodes on the axis); models of more than 40 "
             "nodes at evenly spaced node counts. Matching-throughput folding. Dots: LUTs of the "
             "build in \\% of the device.}", "\\label{fig:sampled}", "\\end{figure}"])


def fig_util(datas):
    """Every build of every model: time over device utilization."""
    L = ["\\begin{figure}[t]\\centering", "\\begin{tikzpicture}",
         "\\begin{axis}[width=\\columnwidth, height=5.2cm, xlabel={device utilization (\\% LUT)}, ylabel={build time (s)}, "
         "xmin=0, xmax=100, ymin=0, label style={font=\\footnotesize}, tick label style={font=\\scriptsize}, "
         "legend pos=south east, legend style={font=\\scriptsize}, grid=major, grid style={gray!20}]"]
    n = 0
    for method in fb.METHODS:
        pts = []
        for data in datas:
            m = data["methods"].get(method)
            if m:
                pts += [(100.0 * p["util"]["lut"] / data["device"]["lut"], R.total(p)) for name, p in m["pieces"].items()
                        if "util" in p and not name.startswith("seg")]
        if pts:
            n += len(pts)
            L += ["\\addplot[only marks, mark=%s, color=%s, mark size=1.5pt] coordinates {%s};" % (
                MARK[method][1], MARK[method][0], " ".join("(%.3f,%.1f)" % q for q in sorted(pts))),
                "\\addlegendentry{%s}" % NAME[method]]
    L += ["\\end{axis}", "\\end{tikzpicture}",
          "\\caption{Build time of every build (whole models, single layers, incremental) over its share of the device's "
          "LUTs; %s.}" % ", ".join(esc(d["model"]) for d in datas),
          "\\label{fig:util}", "\\end{figure}"]
    return L if n else []


def fig_split(datas):
    L = ["\\begin{figure}[t]\\centering", "\\begin{tikzpicture}",
         "\\begin{axis}[width=\\columnwidth, height=5.2cm, xlabel={partitions}, ylabel={speedup of place + route}, "
         "xtick={1,2,3,4}, xmin=0.8, xmax=4.2, ymin=0, label style={font=\\footnotesize}, tick label style={font=\\scriptsize}, "
         "ymax=4.2, legend style={at={(0.5,-0.28)}, anchor=north, legend columns=2, font=\\scriptsize, draw=none}, legend cell align=left, "
         "grid=major, grid style={gray!20}]",
         "\\addplot[gray, dashed, domain=1:4] {x};", "\\addlegendentry{ideal}"]
    n = 0
    many = len(datas) > 1
    for data in datas:
        for method, m in data["methods"].items():
            lab = ("%s, " % esc(data["model"]) if many else "") + NAME[method]
            st = R.split_stats(m)
            pts = [(1, 1.0)] + [(int(c) + 1, x["pnr_speedup"]) for c, x in sorted(st.items()) if "pnr_speedup" in x]
            if len(pts) > 1:
                n += 1
                L += ["\\addplot[color=%s, mark=%s, mark size=1.5pt] coordinates {%s};" % (
                    MARK[method][0], MARK[method][1], " ".join("(%d,%.2f)" % q for q in pts)), "\\addlegendentry{%s}" % lab]
            full = m["pieces"].get("full", {})
            con = []
            for c, x in sorted((m.get("connected") or {}).items()):
                if "problem" not in x and "steps_s" in full:
                    pnr = [t["steps_s"]["place"] + t["steps_s"]["route"] for t in x["tiles"] if t]
                    con.append((int(c) + 1, (full["steps_s"]["place"] + full["steps_s"]["route"]) / max(pnr)))
            if con:
                n += 1
                L += ["\\addplot[color=%s, mark=%s, mark size=1.5pt, densely dotted, mark options={solid, fill=white}] coordinates {%s};" % (
                    MARK[method][0], MARK[method][1], " ".join("(%d,%.2f)" % q for q in [(1, 1.0)] + con)),
                    "\\addlegendentry{%s, connected}" % lab]
    L += ["\\end{axis}", "\\end{tikzpicture}",
          "\\caption{Place-and-route speedup of a model cut into LUT-balanced partitions built in parallel. Solid: "
          "independent partitions; dotted: connected in one design.}",
          "\\label{fig:split}", "\\end{figure}"]
    return L if n else []


def tables_only(L):
    """The table environments of a list of report lines."""
    out, on = [], False
    for line in L:
        if line.startswith("\\begin{table}"):
            on = True
        if on:
            out.append(line)
        if line.startswith("\\end{table}"):
            on = False
    return out


def text(datas):
    """The prose of the section; numbers from the data."""
    board = datas[0]["board"]
    dev = datas[0]["device"]
    T = ["\\section{Evaluation}", "\\label{sec:eval}",
         "\\subsection{Setup}",
         "Every model is folded three ways: \\emph{hand-tuned} is the folding committed with the model, \\emph{matching "
         "throughput} is the folding optimizer given the hand-tuned folding's estimated throughput as its target, and "
         "\\emph{maximize} is the optimizer without a target, bounded by the device. For each folding we build the whole "
         "model, every layer alone and every prefix of the layer chain down to a bitstream on an Alveo %s (%d LUTs) with "
         "Vivado 2024.2. A build is one reconfigurable module in a locked static design that holds the shell and the DMA "
         "interface; the static design is built once and not timed. The reconfigurable partition is the smallest rectangle "
         "of a fixed ladder that holds the module's synthesized resources at %.0f\\,\\%% LUT and FF utilization, and the module is "
         "implemented in the partition's abstract shell. We time out-of-context synthesis of the nodes and the netlist link "
         "(synthesis), opt, place and phys-opt (place), route, and the partial bitstream, with one build per 8-core CPU "
         "lane and 8 threads. A time only counts if the build meets its clock; all builds here start at %d\\,MHz and are "
         "repeated at a lower clock if they miss it. Every build contains an input and an output DMA besides its layers."
         % (esc(board), dev["lut"], 100 * datas[0]["rp_fit"], fb.CLOCKS_MHZ[0]), ""]
    T += ["\\subsection{Build time per layer}"]
    for data in datas[:1]:
        fulls = {me: m["pieces"]["full"] for me, m in data["methods"].items() if "steps_s" in m["pieces"].get("full", {})}
        singles = [(R.total(p), p) for m in data["methods"].values() for n_, p in m["pieces"].items()
                   if n_.startswith("node") and "steps_s" in p]
        s = ("Fig.~\\ref{fig:alone} shows the build time of every layer built alone, Fig.~\\ref{fig:incr} "
             "that of the model as it grows layer by layer. For %s: " % esc(data["model"]))
        if fulls:
            s += "The whole model takes %s for the %s foldings (%s LUTs). " % (
                ", ".join("%.0f\\,s" % R.total(p) for p in fulls.values()), ", ".join(NAME[me] for me in fulls),
                ", ".join("%.0f" % p["util"]["lut"] for p in fulls.values()))
        if singles:
            t, p = min(singles, key=lambda q: q[0])
            s += ("The smallest single-layer build (%.0f LUTs) still takes %.0f\\,s, of which %.0f\\,s are synthesis and "
                  "%.0f\\,s placement: a build has a fixed cost that does not shrink with the layer. " % (
                      p["util"]["lut"], t, p["steps_s"]["synth"], p["steps_s"]["place"]))
        T += [s, ""]
    T += ["\\subsection{Build time and device utilization}",
          "Fig.~\\ref{fig:util} relates the build time of every build to the share of the device it occupies.", "",
          "\\subsection{Splitting a model into partitions}",
          "We cut each folding at one, two and three layer boundaries so that the largest partition has as few LUTs as "
          "possible, and place and route the partitions in parallel. %sIndependent partitions each carry their own DMAs; connected partitions share one "
          "static design in which the streams between partitions cross through pipeline registers." % (
              "Fig.~\\ref{fig:split} gives the speedup of place and route over the unsplit model. " if fig_split(datas) else ""), ""]
    for data in datas[:1]:
        sp = [(x["pnr_speedup"], int(c) + 1, me) for me, m in data["methods"].items() for c, x in R.split_stats(m).items()
              if "pnr_speedup" in x]
        if sp:
            b = max(sp)
            T += ["For %s the best split reaches %.2f$\\times$ (%d partitions, %s folding); the fixed cost per build "
                  "bounds the gain for a model of this size." % (esc(data["model"]), b[0], b[1], NAME[b[2]]), ""]
    return T


def make(models, board, out_dir):
    datas = []
    for model in models:
        d = R.collect(model, board)
        for m in d["methods"].values():
            R.derived(m)
        if any("steps_s" in m["pieces"].get("full", {}) for m in d["methods"].values()):
            datas.append(d)
    if not datas:
        return None
    L = ["%% generated by fast_pnr/scripts/folding/make_folding_paper.py (%s), do not edit" % time.strftime("%Y-%m-%d %H:%M"),
         "\\documentclass[conference]{IEEEtran}",
         "\\usepackage{booktabs}", "\\usepackage{float}", "\\usepackage{xcolor}", "\\usepackage{pgfplots}",
         "\\pgfplotsset{compat=1.16}",
         "\\pgfplotsset{scaled ticks=false, tick label style={/pgf/number format/fixed, /pgf/number format/1000 sep={}}}"]
    L += ["\\definecolor{c%s}{HTML}{%s}" % kv for kv in R.COLORS.items()]
    L += ["\\begin{document}",
          "\\title{FOLDPNR - Folding and routing machine learning models on FPGAs at speed}",
          "\\author{\\IEEEauthorblockN{Anonymous Authors}}", "\\maketitle", "",
          "\\begin{abstract}", "% TODO: abstract", "\\end{abstract}", "",
          "\\section{Introduction}", "% TODO: introduction", ""]
    body = text(datas)
    # figures in the order 1 (layers), 2 (time over utilization), 3 (split), placed at the start of the section
    L += body[:2] + fig_sampled(datas) + fig_layers(datas, "node") + fig_layers(datas, "pre") + fig_util(datas) + fig_split(datas) + body[2:]
    L += ["\\clearpage", "\\onecolumn", "\\appendix", "\\noindent All tables of the evaluation. Times in seconds.", ""]
    for d in datas[4:]:
        for kind in ("node", "pre"):
            L += fig_layers(d, kind, "H")
    for d in datas:
        L += ["\\subsection*{%s}" % esc(d["model"])]
        L += R.table_folding(d) + R.table_full(d) + R.table_fit(d) + tables_only(R.section_split(d)) + R.table_nodes(d)
        for method in d["methods"]:
            L += R.table_pieces(d, method, "node") + R.table_pieces(d, method, "pre")
        L += ["\\clearpage"]
    L += ["\\end{document}", ""]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "foldpnr.tex")
    with open(out + ".tmp", "w") as f:
        f.write("\n".join(L))
    os.replace(out + ".tmp", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--board", default="U55C")
    ap.add_argument("--out", default=os.path.join(fb.results_dir(), "paper"))
    args = ap.parse_args()
    models = args.models or [m for m in fb.MODELS if os.path.isdir(os.path.join(fb.base_dir(), "front", args.board, m))]
    print(make(models, args.board, args.out))


if __name__ == "__main__":
    main()
