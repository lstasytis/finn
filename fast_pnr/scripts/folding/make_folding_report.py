#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Report of the folding benchmark from results/folding/results.jsonl: one self-contained LaTeX
file per model and board (tables + pgfplots figures, no external images),

    results/folding/report/folding_<model>_<board>.tex
    results/folding/report/folding_<model>_<board>.json   the numbers of the tables

Per folding method: the whole model (absolute utilization of the device, step times), every
node and every prefix (utilization relative to the whole model, step times, time relative to
the whole model, and that relative time divided by the relative LUT count).

    python make_folding_report.py [--models kws ...] [--board U55C]
"""

import argparse
import json
import os
import time

import folding_bench as fb
import pnr_scaling as ps

STEPS = ("synth", "place", "route", "bitstream")
STEP_NAMES = {"synth": "synthesis", "place": "place", "route": "route", "bitstream": "bitstream"}
COLORS = {"synth": "2A78D6", "place": "EB6834", "route": "1BAF7A", "bitstream": "EDA100"}
RES_NAMES = {"lut": "LUT", "ff": "FF", "bram": "BRAM36", "dsp": "DSP", "uram": "URAM"}


def esc(s):
    return str(s).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def short(name):
    """Node name without the implementation suffix: MVAU_hls_1 -> MVAU 1."""
    for a, b in (("StreamingDataWidthConverter", "DWC"), ("Thresholding", "Thr"), ("LabelSelect", "LabelSel"),
                 ("ConvolutionInputGenerator", "SWG"), ("StreamingMaxPool", "MaxPool"), ("FMPadding", "Pad"),
                 ("_hls", ""), ("_rtl", "")):
        name = name.replace(a, b)
    return name.replace("_", " ")


def num(v, fmt="%.0f", none="--"):
    return none if v is None else fmt % v


def total(r):
    return sum(r["steps_s"][s] for s in STEPS)


def piece_label(meta, ns, piece, idx):
    if piece == "full":
        return "whole model"
    if piece.startswith("node"):
        return "%d: %s" % (idx[0] + 1, short(ns[idx[0]][0]))
    return "1--%d (.. %s)" % (len(idx), short(ns[idx[-1]][0]))


def collect(model, board):
    """Everything the report of a model shows: per method the frontend's facts and, per piece, the
    row that counts (valid at the highest clock) or why there is none."""
    res = fb.load_results()
    out = {"model": model, "board": board, "device": fb.DEVICE[board], "methods": {}}
    for method in fb.METHODS:
        info = fb.frontend_info(model, board, method)
        if not info or not os.path.isfile(fb.frontend_model(model, board, method)):
            continue
        ns = fb.nodes(model, board, method)
        hw = os.path.join(fb.frontend_dir(model, board, method), "frontend", "final_hw_config.json")
        cfg = json.load(open(hw)) if os.path.isfile(hw) else {}
        m = {"info": info, "nodes": [], "pieces": {}}
        for name, op, group in ns:
            c = cfg.get(name, {})
            fold = ", ".join("%s %s" % (k, c[k]) for k in ("PE", "SIMD") if k in c)
            m["nodes"].append({"name": name, "op": op, "fifos": len(group) - 1, "folding": fold,
                               "mem": " / ".join(str(c[k]) for k in ("mem_mode", "ram_style", "resType") if k in c)})
        for piece in fb.pieces(model, board, method):
            rows = res.get((model, board, method, piece), {})
            idx = fb.piece_nodes(model, board, method, piece)
            p = {"label": piece_label(None, ns, piece, idx), "n_nodes": len(idx),
                 "tried": {str(k): {"status": r.get("status"), "wns": r.get("wns")} for k, r in sorted(rows.items(), reverse=True)}}
            b = fb.best(rows)
            if b is not None:
                p.update(mhz=b["mhz"], wns=b["wns"], whs=b.get("whs"), steps_s=b["steps_s"], other_s=b.get("other_s"),
                         util={k: (b.get("util") or {}).get(k) or 0.0 for k in fb.RES}, dir=b.get("dir"),
                         route_s=b.get("route_s"))
            elif rows:
                last = rows[min(rows)]
                p["problem"] = "no clock met" if last.get("status") in ("ok", "timing_failed") else str(last.get("status"))
            m["pieces"][piece] = p
        out["methods"][method] = m
    return out


def derived(m):
    """Adds the relative numbers of every built piece of a method (needs the whole model)."""
    full = m["pieces"].get("full", {})
    if "util" not in full:
        return
    ft = total(full)
    for p in m["pieces"].values():
        if "util" not in p:
            continue
        p["total_s"] = round(total(p), 1)
        p["rel_util"] = {k: (p["util"][k] / full["util"][k] if full["util"][k] else None) for k in fb.RES}
        p["rel_time"] = {s: (p["steps_s"][s] / full["steps_s"][s] if full["steps_s"][s] else None) for s in STEPS}
        p["rel_time"]["total"] = p["total_s"] / ft
        rl = p["rel_util"]["lut"]
        p["norm_time"] = {k: (v / rl if (v is not None and rl) else None) for k, v in p["rel_time"].items()}


# --- LaTeX ----------------------------------------------------------------------------------------


def pct(v, digits=1):
    return "--" if v is None else ("%%.%df" % digits) % (100.0 * v)


def table_folding(data):
    L = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{llrrlrrl}", "\\toprule",
         "method & FIFO sizing & cycles/frame & est.\\ fps (100 MHz) & bottleneck & nodes & FIFOs & folding time (s) \\\\",
         "\\midrule"]
    for method, m in data["methods"].items():
        i = m["info"]
        L.append("%s & %s & %s & %s & %s & %d & %d & %s \\\\" % (
            esc(method), esc(i.get("fifo")), num(i.get("est_cycles")), num(i.get("est_fps")), esc(short(i.get("est_bottleneck") or "--")),
            len(m["nodes"]), sum(n["fifos"] for n in m["nodes"]), num(i.get("total_s"))))
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{The three foldings of %s. Throughput and bottleneck: FINN's estimate at 100\\,MHz. Folding time: "
          "the whole frontend (model import to sized FIFOs), not part of any build time below.}" % esc(data["model"]),
          "\\end{table}"]
    return L


def table_nodes(data):
    """The foldings side by side, node by node (the node lists differ: width converters)."""
    L = []
    for method, m in data["methods"].items():
        L += ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{rlllr}", "\\toprule",
              "\\# & node & folding & memory / resource style & FIFOs \\\\", "\\midrule"]
        for k, n in enumerate(m["nodes"]):
            L.append("%d & %s & %s & %s & %d \\\\" % (k + 1, esc(n["name"]), esc(n["folding"] or "--"), esc(n["mem"] or "--"), n["fifos"]))
        L += ["\\bottomrule", "\\end{tabular}", "\\caption{%s, %s: the nodes in dataflow order. FIFOs: the stream FIFOs "
              "counted to the node (those at its input; for the last node also the one at its output).}" % (
                  esc(data["model"]), esc(fb.METHOD_NAMES[method])), "\\end{table}"]
    return L


def table_full(data):
    dev = data["device"]
    L = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lrr" + "r" * 5 + "}", "\\toprule",
         "method & clock (MHz) & WNS (ns) & " + " & ".join(RES_NAMES[k] for k in fb.RES) + " \\\\", "\\midrule"]
    for method, m in data["methods"].items():
        p = m["pieces"].get("full", {})
        if "util" not in p:
            L.append("%s & \\multicolumn{7}{l}{%s} \\\\" % (esc(method), esc(p.get("problem", "not built yet"))))
            continue
        L.append("%s & %d & %.3f & %s \\\\" % (esc(method), p["mhz"], p["wns"], " & ".join(
            "%s (%.2f\\,\\%%)" % (num(p["util"][k], "%.0f" if k != "bram" else "%.1f"), 100.0 * p["util"][k] / dev[k]) for k in fb.RES)))
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Whole model: resources of the placed and routed module, absolute and in percent of the device "
          "(%s: %s). Clock: the highest of the ladder that the build meets.}" % (esc(data["board"]), ", ".join(
              "%d %s" % (dev[k], RES_NAMES[k]) for k in fb.RES)), "\\end{table}",
          "\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lrrrrrr}", "\\toprule",
          "method & synthesis & place & route & bitstream & sum & (other) \\\\", "\\midrule"]
    for method, m in data["methods"].items():
        p = m["pieces"].get("full", {})
        if "util" in p:
            L.append("%s & %s & %.0f & %.0f \\\\" % (esc(method), " & ".join("%.0f" % p["steps_s"][s] for s in STEPS), total(p), p.get("other_s") or 0))
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Whole model: Vivado time per step in seconds. Other: the rest of the module's Vivado session "
          "(opening the static design, reading the netlist, reports), not in the sum.}", "\\end{table}"]
    return L


def table_pieces(data, method, kind):
    """Two tables for the single nodes (kind node) or the prefixes (kind pre) of a method."""
    m = data["methods"][method]
    full = m["pieces"].get("full", {})
    res = [k for k in fb.RES if full.get("util", {}).get(k)] or ["lut"]
    names = [p for p in m["pieces"] if p.startswith(kind)]
    if kind == "pre":  # the incremental series runs from the first node to the whole model
        names = ["node00"] + names + ["full"]
    what = "single nodes" if kind == "node" else "incremental build (first k nodes)"
    A = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lr" + "r" * len(res) + "rrrrr}", "\\toprule",
         " & & \\multicolumn{%d}{c}{resources (\\%% of whole model)} & \\multicolumn{5}{c}{Vivado time (s)} \\\\" % len(res),
         "nodes & MHz & " + " & ".join(RES_NAMES[k] for k in res) + " & synth. & place & route & bitstr. & sum \\\\", "\\midrule"]
    B = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lrrrrrrrrrrr}", "\\toprule",
         " & LUT & \\multicolumn{5}{c}{time (\\% of whole model)} & \\multicolumn{5}{c}{time / LUT (relative time : relative LUTs)} \\\\",
         "nodes & (\\%) & synth. & place & route & bitstr. & sum & synth. & place & route & bitstr. & sum \\\\", "\\midrule"]
    for name in names:
        p = m["pieces"][name]
        lab = esc(p["label"]) if not (kind == "pre" and name == "node00") else esc("1 (%s)" % short(m["nodes"][0]["name"]))
        if kind == "pre" and name == "full":
            lab = "1--%d (whole model)" % len(m["nodes"])
        if "rel_util" not in p:
            why = esc(p.get("problem", "not built yet" if "util" not in p else "whole model missing"))
            A.append("%s & \\multicolumn{%d}{l}{%s} \\\\" % (lab, 6 + len(res), why))
            B.append("%s & \\multicolumn{11}{l}{%s} \\\\" % (lab, why))
            continue
        A.append("%s & %d & %s & %s & %.0f \\\\" % (lab, p["mhz"], " & ".join(pct(p["rel_util"][k]) for k in res),
                                                  " & ".join("%.0f" % p["steps_s"][s] for s in STEPS), p["total_s"]))
        keys = STEPS + ("total",)
        B.append("%s & %s & %s & %s \\\\" % (lab, pct(p["rel_util"]["lut"]), " & ".join(pct(p["rel_time"][k], 0) for k in keys),
                                           " & ".join(num(p["norm_time"][k], "%.1f") for k in keys)))
    cap = "%s, %s, %s" % (esc(data["model"]), esc(fb.METHOD_NAMES[method]), what)
    A += ["\\bottomrule", "\\end{tabular}", "\\caption{%s: resources relative to the whole model's (100\\,\\%% = the whole model "
          "of this folding) and time per step.}" % cap, "\\end{table}"]
    B += ["\\bottomrule", "\\end{tabular}", "\\caption{%s: time relative to the whole model's, and that relative time divided "
          "by the relative LUT count (1 = the time is proportional to the LUTs; $>$1 = slower than its share of the "
          "LUTs).}" % cap, "\\end{table}"]
    return A + B


def fig_incremental(data, method):
    m = data["methods"][method]
    names = ["node00"] + [p for p in m["pieces"] if p.startswith("pre")] + ["full"]
    pts = [(len(m["pieces"][n_]["steps_s"]) and m["pieces"][n_]["n_nodes"], m["pieces"][n_]) for n_ in names if "steps_s" in m["pieces"][n_]]
    if not pts:
        return []
    L = ["\\begin{figure}[H]\\centering", "\\begin{tikzpicture}",
         "\\begin{axis}[ybar stacked, bar width=9pt, width=0.62\\textwidth, height=6.2cm, xlabel={first $k$ nodes}, "
         "ylabel={Vivado time (s)}, xtick=data, ymin=0, axis y line*=left, legend style={at={(0.5,1.03)}, anchor=south, "
         "legend columns=4, draw=none, font=\\small}, enlarge x limits=0.08]"]
    for s in STEPS:
        L.append("\\addplot[fill=c%s, draw=none] coordinates {%s};" % (s, " ".join("(%d,%.1f)" % (k, p["steps_s"][s]) for k, p in pts)))
    L.append("\\legend{%s}" % ", ".join(STEP_NAMES[s] for s in STEPS))
    L += ["\\end{axis}",
          "\\begin{axis}[width=0.62\\textwidth, height=6.2cm, axis y line*=right, axis x line=none, ymin=0, "
          "ylabel={LUTs}, enlarge x limits=0.08, xmin=%d, xmax=%d]" % (pts[0][0], pts[-1][0]),
          "\\addplot[black, mark=*, mark size=1.5pt] coordinates {%s};" % " ".join("(%d,%.0f)" % (k, p["util"]["lut"]) for k, p in pts),
          "\\end{axis}", "\\end{tikzpicture}",
          "\\caption{%s, %s: incremental build. Bars: time per step of the build of the first $k$ nodes ($k$ = %d: the whole "
          "model); line: its LUTs (right axis).}" % (esc(data["model"]), esc(fb.METHOD_NAMES[method]), len(m["nodes"])),
          "\\end{figure}"]
    return L


def fig_time_vs_lut(data):
    """All pieces of all methods: place + route time over LUTs, and the sum of the four steps."""
    L = ["\\begin{figure}[H]\\centering", "\\begin{tikzpicture}",
         "\\begin{axis}[width=0.8\\textwidth, height=7cm, xlabel={LUTs of the build}, ylabel={Vivado time (s), sum of the four steps}, "
         "xmin=0, ymin=0, legend pos=south east, legend style={font=\\small}, grid=major, grid style={gray!20}]"]
    marks = {"manual": ("cplace", "*"), "target": ("csynth", "square*"), "maximize": ("croute", "triangle*")}
    any_ = False
    for method, m in data["methods"].items():
        pts = [(p["util"]["lut"], total(p)) for p in m["pieces"].values() if "util" in p]
        if pts:
            any_ = True
            L.append("\\addplot[only marks, mark=%s, color=%s, mark size=1.8pt] coordinates {%s};" % (
                marks[method][1], marks[method][0], " ".join("(%.0f,%.1f)" % x for x in sorted(pts))))
            L.append("\\addlegendentry{%s}" % esc(method))
    L += ["\\end{axis}", "\\end{tikzpicture}",
          "\\caption{%s: every build (whole models, single nodes, prefixes) of the three foldings, time over size.}" % esc(data["model"]),
          "\\end{figure}"]
    return L if any_ else []


def overhead(m):
    """The part of every build that is not the piece: with N single-node builds and the whole
    model, (sum of the nodes - whole model) / (N - 1) per resource and step. None if incomplete."""
    full = m["pieces"].get("full", {})
    singles = [p for n_, p in m["pieces"].items() if n_.startswith("node")]
    if "util" not in full or len(singles) < 2 or any("util" not in p for p in singles):
        return None
    n = len(singles)
    return {"lut": (sum(p["util"]["lut"] for p in singles) - full["util"]["lut"]) / (n - 1),
            "ff": (sum(p["util"]["ff"] for p in singles) - full["util"]["ff"]) / (n - 1),
            "min_total_s": min(total(p) for p in singles), "min_lut": min(p["util"]["lut"] for p in singles)}


def make(model, board, out_dir):
    data = collect(model, board)
    for m in data["methods"].values():
        derived(m)
    n_built = sum(1 for m in data["methods"].values() for p in m["pieces"].values() if "util" in p)
    n_all = sum(len(m["pieces"]) for m in data["methods"].values())
    L = ["% generated by fast_pnr/scripts/folding/make_folding_report.py, do not edit",
         "\\documentclass[a4paper,10pt]{article}", "\\usepackage[margin=16mm]{geometry}", "\\usepackage{booktabs}",
         "\\usepackage{float}", "\\usepackage{xcolor}", "\\usepackage{pgfplots}", "\\pgfplotsset{compat=1.16}"]
    L += ["\\definecolor{c%s}{HTML}{%s}" % (s, COLORS[s]) for s in STEPS]
    info = next(iter(data["methods"].values()))["info"] if data["methods"] else {}
    L += ["\\begin{document}", "\\section*{Folding benchmark: %s on the %s}" % (esc(model), esc(board)),
          "\\noindent Generated %s; %d of %d builds finished with a met clock. FINN for the folding: \\texttt{%s} at "
          "\\texttt{%s}; build flow: \\texttt{feature/rapidwright-islands} at \\texttt{%s}, Vivado 2024.2." % (
              time.strftime("%Y-%m-%d %H:%M"), n_built, n_all, esc(info.get("finn_branch")), esc((info.get("finn_commit") or "")[:9]),
              esc(fb.git_commit(ps.ROOT))),
          "",
          "\\paragraph{What is built.} The model is folded three ways: \\emph{manual} = the committed folding of "
          "\\texttt{tests/benchmark} (\\texttt{%s}); \\emph{target} = the folding optimizer "
          "(\\texttt{folding\\_style=\"optimizer\"}, default flags, seed 1) with the manual folding's estimated throughput as "
          "\\texttt{target\\_fps}; \\emph{maximize} = the optimizer without a target (maximum throughput within the %s's "
          "resource budget). Of every folding, the whole model, every node alone and every prefix of the first $k$ nodes is "
          "built to a bitstream. A node is a node of the folded dataflow graph other than a stream FIFO; the FIFOs "
          "(sized for the whole model) stay with the node they feed." % (esc(os.path.basename(info.get("folding_config") or "")), esc(board)),
          "",
          "\\paragraph{How it is built and timed.} Every build is one reconfigurable module in a pre-built, locked static "
          "design (shell with XDMA and the DMA interface; built once per clock and interface width, not timed). Timed "
          "are the module's own steps: out-of-context synthesis of its nodes and the netlist link (synthesis), "
          "opt/place/phys-opt (place), route, partial bitstream. One build per 8-core CPU lane, 8 place-and-route "
          "threads, Vivado default directives. Every build contains, besides its nodes, the input and output DMA and "
          "their width converters; this fixed part is in every row.",
          "",
          "\\paragraph{Clock.} A time only counts if the build meets its clock (setup and hold). Builds start at "
          "%d\\,MHz; one that misses is repeated at %s\\,MHz until it meets. The MHz column says which clock a row is from." % (
              fb.CLOCKS_MHZ[0], ", ".join(str(c) for c in fb.CLOCKS_MHZ[1:])), ""]
    if not data["methods"]:
        L.append("No frontend finished yet.")
    else:
        L += table_folding(data) + table_full(data) + fig_time_vs_lut(data)
        notes = []
        for method, m in data["methods"].items():
            o = overhead(m)
            if o:
                notes.append("%s: about %.0f LUTs and %.0f FFs per build are not the piece itself (sum of the single-node builds "
                             "minus the whole model, per extra build); the smallest single-node build has %.0f LUTs and takes %.0f\\,s"
                             % (esc(method), o["lut"], o["ff"], o["min_lut"], o["min_total_s"]))
        if notes:
            L += ["\\paragraph{Fixed part of a build.} " + "; ".join(notes) + ". Relative resources of small pieces therefore "
                  "add up to more than 100\\,\\%, and their time per LUT is dominated by the fixed cost of a build.", ""]
        L += table_nodes(data)
        for method in data["methods"]:
            L += ["\\clearpage", "\\subsection*{%s}" % esc(fb.METHOD_NAMES[method])]
            L += table_pieces(data, method, "node") + table_pieces(data, method, "pre") + fig_incremental(data, method)
    L += ["\\end{document}", ""]
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "folding_%s_%s" % (model, board))
    with open(stem + ".tex.tmp", "w") as f:
        f.write("\n".join(L))
    os.replace(stem + ".tex.tmp", stem + ".tex")
    with open(stem + ".json.tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(stem + ".json.tmp", stem + ".json")
    return stem + ".tex"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--board", default="U55C")
    ap.add_argument("--out", default=os.path.join(fb.results_dir(), "report"))
    args = ap.parse_args()
    models = args.models or sorted(m for m in fb.MODELS if os.path.isdir(os.path.join(fb.base_dir(), "front", args.board, m)))
    for model in models:
        print(make(model, args.board, args.out))


if __name__ == "__main__":
    main()
