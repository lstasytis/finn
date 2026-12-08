# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Island bitfile flow for Zynq: parallel out-of-context place and route of FINN node groups
at their final location, stitched with RapidWright, inserted into a pre-implemented shell.

    ZynqBuild partitions (idma, kernel, odma) -> one accelerator graph
      -> in parallel: shell (cached per board / clock / IODMA interfaces)
                      out-of-context synthesis of every node      (resource numbers)
      -> islands: the node chain cut into K groups, floorplan (rwislands.floorplan)
      -> in parallel: place and route of every island in its pblock (one Vivado run each)
                      synthesis of the accelerator top (islands as black boxes)
      -> RapidWright: fill the black boxes with the routed islands, route the nets between
                      islands inside the island region (IslandStitcher.java, RWRoute)
      -> Vivado: shell + accelerator, route the remaining (boundary, clock, static) nets,
                 bitstream (rwislands.assembly)

No component library, relocation or placement database: every island is placed and routed
once, where it ends up.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from finn.util.dynarapid.components import (
    batch_groups,
    batch_synth_tcl,
    component_name,
    direct_sources,
    direct_synth_tcl,
    synth_tcl,
    vendor_ip_cores,
)
from finn.util.dynarapid.graph import mm_ports
from finn.util.dynarapid.shell import PS_BOUNDARY_INT_X, build_shell
from finn.util.dynarapid.tools import TIMEOUT_RC, java_bin, kill_run, run_vivado, usable_cpus, vivado_slots, vivado_version
from finn.util.dynarapid.zynq import _reports, merge_partitions
from finn.util.rwislands.assembly import assemble_tcl, final_tcl
from finn.util.rwislands.device import load_device, pblock_ranges
from finn.util.rwislands.floorplan import floorplan, island_cost, partition
from finn.util.rwislands.netlist import (
    TOP_MODULE,
    boundary_ports,
    channel_graph,
    island_regslice_widths,
    island_verilog,
    stream_widths,
    top_verilog,
)
from finn.util.rwislands.regslice import regslice_name, regslice_res, regslice_synth_tcl
from finn.util.rwislands.profiles import profile, synth_args

# island region of the Vivado-only Alveo shell (dynarapid.shell.ALVEO_SHELL; the shell takes
# clock regions X6-X7 of SLR0 around the PCIe block, the islands one rectangle per SLR; tile
# columns 131-147 (X7) hold transceivers/IO in SLR1/SLR2)
VIVADO_ALVEO_REGION = {
    "xcu55c-fsvh2892-2L-e": [(6, 108, 0, 239), (6, 130, 240, 479), (6, 130, 480, 719)],
}
# Zynq: INT column where the island flow's shell region starts (it spans [SHELL_X0, PS boundary
# + ISLAND_SHELL_STRIP_COLS)); the fabric left of it (above the PS on the xczu7ev) is an extra
# island region. CONTAIN_ROUTING does not hold the nets of the PS8 (even with the PS8 in the
# pblock), and with the 3-column strip of the DynaRapid flow 434 PS<->shell nets ran through
# INT columns 30-34 of the islands; with 5 columns 28 nets remain, nearly all in the next column,
# which is therefore left empty (ISLAND_MOAT_COLS): the islands start right of it
ISLAND_SHELL_STRIP_COLS = int(os.environ.get("FINN_RWI_SHELL_STRIP", "5"))
ISLAND_MOAT_COLS = int(os.environ.get("FINN_RWI_MOAT", "1"))
SHELL_X0 = {"xczu7ev-ffvc1156-2-e": 20, "xczu9eg-ffvb1156-2-e": 17}
# hold margin (ns) of the island routing, see island_tcl
ISLAND_HOLD_MARGIN_NS = float(os.environ.get("FINN_RWI_ISLAND_HOLD_MARGIN", "0.05"))

HERE = os.path.dirname(os.path.abspath(__file__))

# Vivado's link_design of RTL + checkpoints reports a spurious error in 2024.2
# (Designutils 20-50) although the design is linked
_LINK = """if {[catch {link_design -top %s -part %s -mode out_of_context} err]} {
    if {[catch {current_design}] || [llength [get_cells -quiet -hier -filter {IS_BLACKBOX}]] > 0} {error $err}
    puts "INFO: link_design error ignored, design linked: $err"
}"""


def rapidwright_root():
    for d in (
        os.environ.get("RAPIDWRIGHT_PATH"),
        os.path.join(os.environ["FINN_ROOT"], "deps", "RapidWright"),
        os.path.join(os.environ["FINN_ROOT"], "deps", "DynaRapid", "RapidWright"),
    ):
        if d and os.path.isdir(os.path.join(d, "jars")):
            return d
    raise RuntimeError("RapidWright not found (set RAPIDWRIGHT_PATH)")


def stitcher_classpath():
    """Compile IslandStitcher.java (once per source version) against RapidWright."""
    rw = rapidwright_root()
    cp = "%s:%s" % (os.path.join(rw, "bin"), os.path.join(rw, "jars", "*"))
    src = os.path.join(HERE, "IslandStitcher.java")
    out = os.path.join(os.environ["FINN_BUILD_DIR"], "rwislands", "classes")
    cls = os.path.join(out, "IslandStitcher.class")
    if not os.path.isfile(cls) or os.path.getmtime(cls) < os.path.getmtime(src):
        os.makedirs(out, exist_ok=True)
        javac = os.path.join(os.path.dirname(java_bin()), "javac")
        subprocess.run([javac, "-cp", cp, "-d", out, src], check=True)
    return "%s:%s" % (out, cp)


def parse_util(f):
    """Resources of a synthesized component from report_utilization."""
    res = dict.fromkeys(("lut", "lutram", "ff", "carry", "bram", "dsp", "uram"), 0.0)
    if not os.path.isfile(f):
        return res
    txt = open(f, errors="ignore").read()
    pats = {
        "lut": r"\|\s*CLB LUTs\*?\s*\|\s*([\d.]+)",
        "lutram": r"\|\s*LUT as Memory\s*\|\s*([\d.]+)",
        "ff": r"\|\s*(?:CLB )?Registers\s*\|\s*([\d.]+)",
        "carry": r"\|\s*(?:CARRY8|LOOKAHEAD8)\s*\|\s*([\d.]+)",
        "bram": r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)",
        "dsp": r"\|\s*DSPs\s*\|\s*([\d.]+)",
        "uram": r"\|\s*URAM\s*\|\s*([\d.]+)",
    }
    for k, p in pats.items():
        m = re.search(p, txt)
        if m:
            res[k] = float(m.group(1))
    return res


_CHEAP_OPS = {
    "StreamingFIFO_rtl",
    "StreamingDataWidthConverter_rtl",
    "StreamingDataWidthConverter_hls",
    "FMPadding_rtl",
    "FMPadding_hls",
}


def _synth_estimate(node):
    """Rough synthesis effort of a node (FINN's LUT estimate; unknown -> large)."""
    from qonnx.custom_op.registry import getCustomOp

    try:
        return float(getCustomOp(node).lut_estimation())
    except Exception:
        return 1e9


def build_cache():
    """FINN_RWI_CACHE=<dir>: incremental builds (PLD -O1 / HiPR: unchanged pages are kept). Node
    checkpoints (content-addressed component names), routed tiles (keyed by the tile netlist and
    everything that enters its implementation) and the last plan per model are kept there; a tile
    whose key is cached is not implemented again. Unset: cold builds (the default for timing)."""
    d = os.environ.get("FINN_RWI_CACHE")
    if d:
        for sub in ("synth", "tiles", "plans"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def _copy(src, dst):
    try:
        if os.path.exists(dst):
            os.remove(dst)
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def link_modules(mods, links, work, part):
    """Synthesizes the overlay link modules `mods` (overlay._link_mod names) that
    are not in the cache dir `links` yet, one Vivado session each (callers run them in parallel)."""
    from finn.util.rwislands.overlay import link_synth_tcl

    for m in mods:
        if os.path.isfile(os.path.join(links, m + "_synth.dcp")):
            continue
        d = os.path.join(work, "links", m)
        os.makedirs(d, exist_ok=True)
        tcl = os.path.join(d, "links.tcl")
        with open(tcl, "w") as f:
            f.write(link_synth_tcl([m], d, part))
        run_vivado(tcl, os.path.join(d, "links.log"), d)
        f = os.path.join(d, m + "_synth.dcp")
        if os.path.isfile(f):
            os.replace(f, os.path.join(links, m + "_synth.dcp"))  # (atomic: shared cache)


def synthesize(accel, dcps, work, part, clk_ns, cpus, slots, links=None, regslices=True):
    """Out-of-context synthesis of every distinct component, in parallel. Nodes with plain HDL
    are synthesized in shared Vivado sessions (the start and device load are paid once per
    session), the others (weight streamer hierarchies) through a one-node block design.
    Returns {dcp: {"status", "synth_s", "util"}}."""
    synth_dir = os.path.join(work, "synth")
    os.makedirs(synth_dir, exist_ok=True)
    first = {}
    for n in accel.graph.node:
        first.setdefault(dcps[n.name], n)
    # only small, fast node types share sessions; every other node (compute layers, whose
    # synthesis can take minutes, e.g. thresholds in distributed RAM) gets its own Vivado run
    # so that no heavy node waits behind others; longest (estimated) first
    single, cheap = [], []
    for dcp, n in first.items():
        if direct_sources(n) is not None and n.op_type in _CHEAP_OPS:
            cheap.append((dcp, n))
        else:
            single.append((dcp, n))
    res = {}
    cache = build_cache()
    if cache:
        for dcp in first:
            for ext in ("_synth.dcp", ".util"):
                f = os.path.join(cache, "synth", dcp + ext)
                if os.path.isfile(f) and os.path.isfile(os.path.join(cache, "synth", dcp + ".util")):
                    _copy(f, os.path.join(synth_dir, dcp + ext))
    # checkpoints left by an interrupted run of the same build directory (or cached) are reused
    for dcp, n in list(first.items()):
        f = os.path.join(synth_dir, dcp + "_synth.dcp")
        u = os.path.join(synth_dir, dcp + ".util")
        if os.path.isfile(f) and os.path.isfile(u):
            res[dcp] = {"status": "ok", "synth_s": 0.0, "done_s": 0.0, "util": parse_util(u), "reused": True}
    single = [it for it in single if it[0] not in res]
    cheap = [it for it in cheap if it[0] not in res]
    batches = []
    if os.environ.get("FINN_RWI_SYNTH_BATCH", "1") == "1":
        # batch synthesis (components.batch_synth_tcl): every node with plain HDL, up to ~12 per
        # Vivado run, one synth_design for all of them (ResNet50, U55C: 18 nodes in 156 s instead
        # of ~750 slot-seconds); the largest few stay single so that no batch waits behind them
        direct = [(dcp, n) for dcp, n in single + cheap if direct_sources(n) is not None]
        rest_ = [(dcp, n) for dcp, n in single if direct_sources(n) is None]
        direct.sort(key=lambda it: -_synth_estimate(it[1]))
        n_big = len(direct) // 20
        single = rest_ + direct[:n_big]
        direct = direct[n_big:]
        if direct:
            n_b = min(len(direct), max(slots, -(-len(direct) // 12)))
            items = [(dcp, n) + tuple(direct_sources(n)) for dcp, n in direct]
            groups, left = batch_groups(items, n_b)
            batches = [[(dcp, n) for dcp, n, _, _ in grp] for grp in groups]
            single += [(dcp, n) for dcp, n, _, _ in left]
        cheap = []
    from finn.util.dynarapid.shell import versal_shell

    if versal_shell(part) is not None:
        # (Vivado 2024.2 dies in the second synth_design of a session on Versal parts,
        # "terminate called without an active exception": one node per Vivado run)
        single, cheap = single + cheap, []
    single.sort(key=lambda it: -_synth_estimate(it[1]))
    # sessions of a few cheap nodes each (they queue behind the heavy nodes)
    n_sess = max(1, min(len(cheap), min(cpus, slots)))
    sessions = [cheap[k::n_sess] for k in range(n_sess)] if cheap else []

    def run(tcl_lines, name, items):
        d = os.path.join(work, "components", name)
        os.makedirs(d, exist_ok=True)
        tcl = os.path.join(d, "synth.tcl")
        with open(tcl, "w") as f:
            f.write("\n".join(tcl_lines) + "\n")
        t0 = time.time()
        rc, t = run_vivado(tcl, os.path.join(d, "synth.log"), d)
        # a memory init file synthesis could not open leaves the memory all zero (Synth 8-4445 is
        # only a critical warning): a wrong accelerator, so the node counts as failed
        log = open(os.path.join(d, "synth.log"), errors="ignore").read()
        bad_init = "Synth 8-4445" in log
        for dcp, _ in items:
            ok = os.path.isfile(os.path.join(synth_dir, dcp + "_synth.dcp")) and not bad_init
            res[dcp] = {
                "status": "ok" if ok else "synth_failed",
                "synth_s": t,
                "done_s": time.time() - t0,
                "util": parse_util(os.path.join(synth_dir, dcp + ".util")),
            }

    def single_job(item):
        dcp, n = item
        d = os.path.join(work, "components", dcp)
        # leftovers of an interrupted run (block-design sources are copied in with add_files)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        direct = direct_sources(n)
        if direct is not None:
            body = direct_synth_tcl(
                n, dcp, d, synth_dir, part, 1, direct[0], direct[1], metadata=False, directive=synth_args(part)
            )
        else:
            body = synth_tcl(
                accel, n, dcp, d, synth_dir, part, clk_ns, 1, metadata=False, directive=synth_args(part)
            )
        run(body.splitlines(), dcp, [item])

    def batch_job(items):
        name = "batch_" + items[0][0]
        d = os.path.join(work, "components", name)
        shutil.rmtree(d, ignore_errors=True)
        body = batch_synth_tcl([(dcp, n) + tuple(direct_sources(n)) for dcp, n in items], d, synth_dir, part, 1,
                               synth_args(part), edif=not links)
        run(body.splitlines(), name, items)
        # a failed batch (one node's HDL, a missing memory init file): every node on its own
        bad = [it for it in items if res[it[0]]["status"] != "ok"]
        for it in bad if len(items) > 1 else []:
            single_job(it)

    def sess_job(items):
        lines = ["set_param general.maxThreads 1"]
        for dcp, n in items:
            d = os.path.join(work, "components", dcp)
            os.makedirs(d, exist_ok=True)
            files, top = direct_sources(n)
            body = direct_synth_tcl(
                n, dcp, d, synth_dir, part, 1, files, top, metadata=False, directive=synth_args(part)
            )
            lines += [l for l in body.splitlines() if not l.startswith("set_param")]
            lines += ["close_design", "remove_files -quiet [get_files -quiet]"]
        run(lines, "session_" + items[0][0], items)

    # register slices for the island boundaries: every stream width may end up crossing islands
    # (the islands are cut after synthesis); a few widths per session
    # (the overlay has no register slices: its links are the tile boundaries)
    widths = [w for w in stream_widths(channel_graph(accel))
              if regslices and not links and not os.path.isfile(os.path.join(synth_dir, regslice_name(w) + "_synth.dcp"))]
    rs_groups = [widths[k::max(1, (len(widths) + 3) // 4)] for k in range(max(1, (len(widths) + 3) // 4))] if widths else []

    def rs_job(ws):
        _, txt = regslice_synth_tcl(ws, work, synth_dir, part, synth_args(part))
        run(txt.splitlines(), "regslices_%d" % ws[0], [(regslice_name(w), None) for w in ws])

    # overlay link transmitters / receivers (rwislands.overlay): model-independent, cached per
    # width in `links` (one Vivado session for all widths of VGG10 took 494 s, the critical path)
    lk_mods = []
    if links:
        os.makedirs(links, exist_ok=True)
        # (receivers for one-edge links; deeper ones for longer links after the plan: link_modules)
        from finn.util.rwislands.links import rx_depth
        from finn.util.rwislands.overlay import overlay_knobs

        pipe = overlay_knobs()["pipe"]
        lk_mods = [m for w in stream_widths(channel_graph(accel))
                   for m in ("rwi_link_tx_w%d_p%d" % (w, pipe), "rwi_link_rx_w%d_d%d_p%d" % (w, rx_depth(1, pipe), pipe))]
        # configuration chain (cfgnet): the funnel, its links and the chain nodes of up to 8 local
        # slaves (more are synthesized after the plan)
        from finn.util.dynarapid.graph import mm_ports
        from finn.util.rwislands import cfgnet

        cfg_ports = [e for e in mm_ports(accel) if not e["iodma"]]
        if cfg_ports and overlay_knobs().get("plan", "dp") == "dp":
            n_c = len(cfg_ports)
            a_w = max(c["width"] for e in cfg_ports for c in e["in"] if c["name"].endswith("_AW"))
            rq = cfgnet.req_width(a_w, n_c)
            lk_mods += [cfgnet.funnel_name(n_c, a_w, n_c)]
            lk_mods += [cfgnet.node_name(l, a_w, n_c, e) for l in range(min(n_c, 8) + 1) for e in (0, 1)]
            lk_mods += ["rwi_link_tx_w%d_p%d" % (w, pipe) for w in (rq, cfgnet.RESP_W)]
            lk_mods += ["rwi_link_rx_w%d_d%d_p%d" % (w, rx_depth(1, pipe), pipe) for w in (rq, cfgnet.RESP_W)]
        lk_mods = [m for m in sorted(set(lk_mods)) if not os.path.isfile(os.path.join(links, m + "_synth.dcp"))]

    def links_job(m):
        link_modules([m], links, work, part)

    with ThreadPoolExecutor(max_workers=max(1, min(slots, len(single) + len(sessions) + len(batches) + len(rs_groups)
                                                       + len(lk_mods)))) as ex:
        futs = [ex.submit(rs_job, ws) for ws in rs_groups] + [ex.submit(links_job, m) for m in lk_mods]
        futs += [ex.submit(single_job, it) for it in single] + [ex.submit(sess_job, s) for s in sessions]
        futs += [ex.submit(batch_job, b) for b in batches]
        for f in futs:
            f.result()
    if cache:
        for dcp, r in res.items():
            if r["status"] == "ok" and not r.get("reused"):
                for ext in ("_synth.dcp", ".util"):
                    f = os.path.join(synth_dir, dcp + ext)
                    if os.path.isfile(f):
                        _copy(f, os.path.join(cache, "synth", dcp + ext))
    return res


def island_tcl(
    name, island_v, dcp_files, part, clk_ns, ranges, cr, threads, out_dir, contain=True, boundary=(), clock=None,
    alt=False, prohibit=(),
):
    """Out-of-context place and route of one island in its pblock (ranges). boundary: ports that
    connect to the shell; they get partition pins on the island's slices, so that their nets are
    routed from the driver / to the load up to the island's edge (an out-of-context port without
    partition pin leaves its net unrouted, and the island's own routing may take all exits of
    its driver: VGG10, 4 IODMA AXI-Lite nets the assembly router could not get out)."""
    steps = dict(profile(part))
    if alt:
        # directives for local congestion (not used by the flow: on the island below they stayed
        # stuck as well, at 18 overlaps)
        steps.update(place="place_design -directive AltSpreadLogic_high",
                     route="route_design -directive AlternateCLBRouting")
    t = [
        "set_param general.maxThreads %d" % threads,
        "set t0 [clock milliseconds]",
        'proc stamp {n} {global t0; puts "STAMP $n [expr ([clock milliseconds] - $t0) / 1000.0]"}',
        "read_verilog %s" % island_v,
    ]
    t += ["read_checkpoint %s" % f for f in dcp_files]
    t += [
        _LINK % (name, part),
        "stamp link",
        "create_clock -period %.3f -name clk [get_ports clk]" % clk_ns,
    ]
    if clock:
        # the shell's kernel clock buffer and clock root: the island is timed (and its hold
        # fixed) with the insertion delays of the real clock tree, whose distribution delay
        # differs by ~0.5 ns between neighbouring clock-region rows on the U55C. With a stand-in
        # buffer in the island's own region the clock is a small local tree, and paths across a
        # region boundary missed hold by up to 0.33 ns once the real tree was attached (U55C
        # VGG10 8x, 2026-10-09). The clock routing is discarded when the island is stitched.
        t += [
            "set_property HD.CLK_SRC %s [get_ports clk]" % clock[0],
            'if {[catch {set_property USER_CLOCK_ROOT %s [get_nets -of [get_ports clk]]} e]} {puts "INFO: no clock root: $e"}'
            % clock[1],
        ]
    else:
        # clock source of the out-of-context run (the clock routing is discarded when the
        # island is stitched; Vivado routes the real clock tree at assembly)
        t += [
            "set bufg [lindex [get_sites -quiet -filter {SITE_TYPE == BUFGCE && CLOCK_REGION == %s}] 0]" % cr,
            'if {$bufg == ""} {set bufg [lindex [get_sites -filter {SITE_TYPE == BUFGCE}] 0]}',
            "set_property HD.CLK_SRC $bufg [get_ports clk]",
        ]
    t += [
        "create_pblock pb",
        "resize_pblock pb -add {%s}" % " ".join(ranges),
        "add_cells_to_pblock pb -top",
    ]
    if prohibit:
        # routing margin: the pblock includes these sites (contained routing may use them), no
        # placement on them
        t.append("set_property PROHIBIT 1 [get_sites {%s}]" % " ".join(prohibit))
    if contain:
        t.append("set_property CONTAIN_ROUTING 1 [get_pblocks pb]")
    if boundary:
        slices = " ".join(r for r in ranges if r.startswith("SLICE"))
        t += [
            "set bports [get_ports -quiet [concat %s]]" % " ".join("{%s} {%s[*]}" % (p, p) for p in boundary),
            "set_property HD.PARTPIN_RANGE {%s} $bports" % slices,
        ]
    t += [
        steps["opt"],
        "stamp opt",
        steps["place"],
        "stamp place",
        steps["phys_opt"],
        "stamp phys_opt",
        # hold margin for the island's own paths: their clock is routed here from a stand-in
        # buffer and re-routed from the shell's clock tree at assembly, which shifts the skew
        # (TFC: 12 island-internal paths at -37..-4 ps after assembly without margin)
        "set_clock_uncertainty -hold %.3f [get_clocks clk]" % ISLAND_HOLD_MARGIN_NS,
        'if {[catch {%s} err]} {puts "INFO: route_design error: $err"}' % steps["route"],
        "stamp route",
    ]
    if steps["post_route_phys_opt"]:
        t += [steps["post_route_phys_opt"], "stamp post_route_phys_opt"]
    t += [
        "report_route_status -file %s/route_status.rpt" % out_dir,
        # nets that are not completely and legally routed, except the island's port nets
        # (out of context they end at a partition pin or stay open: the stitcher routes them);
        # the summary's category counts overlap, so they cannot be combined into this number
        "report_route_status -list_all_nets -file %s/route_nets.rpt" % out_dir,
        "set pn [dict create]",
        # (all segments: a port net is listed under its driver's name, e.g. an IODMA register)
        "foreach n [get_nets -quiet -segments [get_nets -quiet -of [get_ports]]] {dict set pn [get_property NAME $n] 1}",
        "set fi [open %s/route_nets.rpt]; set fo [open %s/island_errors.txt w]; set sec {}" % (out_dir, out_dir),
        "while {[gets $fi line] >= 0} {",
        "  if {[regexp {^(\\S.*):\\s*$} $line -> h]} {set sec $h; continue}",
        '  if {$sec in {"Unrouted Nets" "Partially Routed Nets" "Nets with Routing or Site Pin Conflicts" "Nets with Antennas or Islands"}} {',
        "    if {[regexp {^    (\\S+)$} $line -> n] && ![dict exists $pn $n]} {puts $fo \"$sec\\t$n\"}",
        "  }",
        "}",
        "close $fi; close $fo; file delete %s/route_nets.rpt" % out_dir,
        "report_timing_summary -max_paths 5 -file %s/timing_summary.rpt" % out_dir,
        # the clock routing of the out-of-context run starts at a stand-in BUFGCE; the real
        # clock tree comes from the shell, so leave the clock net to the assembly
        "route_design -unroute -nets [get_nets -of_objects [get_ports clk]]",
        "report_utilization -file %s/utilization.rpt" % out_dir,
    ]
    if os.environ.get("FINN_RWI_ALLOW_VENDOR_IP") == "1":
        # encrypted IP (HLS floating point) is written as .edn netlists named after its cells:
        # island-specific cell names, so that the islands' netlists do not collide when they are
        # merged (RapidWright renames colliding cells, and the .edn definitions no longer match)
        t.append("rename_ref -prefix_all %s_" % name)
    t += [
        "write_checkpoint -force %s/%s_routed.dcp" % (out_dir, name),
        "write_edif -force %s/%s_routed.edf" % (out_dir, name),
        "stamp write",
    ]
    return "\n".join(t) + "\n"


def top_tcl(top_v, part, out_dir):
    return "\n".join(
        [
            "set_param general.maxThreads 2",
            "read_verilog %s" % top_v,
            "synth_design -top %s -part %s -mode out_of_context" % (TOP_MODULE, part),
            "write_checkpoint -force %s/top_bb.dcp" % out_dir,
            "write_edif -force %s/top_bb.edf" % out_dir,
        ]
    ) + "\n"


def choose_islands(n_nodes, total_cost, slots, islands):
    if islands not in (None, "auto"):
        return int(islands)
    # every Vivado run costs ~1 min of fixed effort on the xczu7ev: islands of at least
    # ~6000 cost units (LUT + FF/2 + ...), no more islands than parallel Vivado runs
    return max(1, min(n_nodes, slots, int(total_cost // 6000) + 1))


def merge_small(segs, costs, min_frac=0.15):
    """Merge islands (contiguous segments (a, b) of the chain) smaller than min_frac of the
    largest one into a neighbour, as long as the merged island stays within the largest. A
    dominant node fixes the largest island; the min-max partition is indifferent to how the rest
    is cut and, for exactly k islands, leaves tiny ones (VGG10, 20 islands: 16 of cost 66-900,
    packed into single columns, whose wide buses the stitcher could not reach)."""
    segs = list(segs)
    cost = lambda s: sum(costs[s[0] : s[1]])
    while len(segs) > 1:
        top = max(cost(s) for s in segs)
        cand = []
        for i, s in enumerate(segs):
            if cost(s) >= min_frac * top:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(segs) and cost(s) + cost(segs[j]) <= top:
                    cand.append((cost(s) + cost(segs[j]), i, j))
        if not cand:
            break
        _, i, j = min(cand)
        a, b = min(i, j), max(i, j)
        segs[a : b + 1] = [(segs[a][0], segs[b][1])]
    return segs


def island_time_limit(cost):
    """Time limit (s) of an island's place and route: three times the expected time plus 15 min.
    Expected from VGG10 / MobileNet U55C islands (2026-10-08/09): ~150 s fixed + 0.0036 s per
    cost unit (a 58k-LUT, 768-DSP MVAU, cost 184k: 806 s). A pathological island (MobileNet 2x:
    one node in a 4-column sliver) routed for 4.6 h before failing. FINN_RWI_ISLAND_TIMEOUT
    overrides (s)."""
    env = os.environ.get("FINN_RWI_ISLAND_TIMEOUT")
    if env:
        return float(env)
    return 3 * (150 + 0.0036 * cost) + 900


def routing_margin(dev, rects, region, cols=2, rows=10):
    """(pblock ranges, prohibited sites) of an island's rectangles grown by a routing margin,
    clipped to the island region (never into the shell): the margin's sites are in the pblock
    (contained routing may use them) but prohibited for placement."""
    inner = {st.name for r in rects for st in dev.sites_in(*r)}
    outer = {}
    for x0, x1, y0, y1 in rects:
        for rx0, rx1, ry0, ry1 in region:
            a, b, c, d = max(x0 - cols, rx0), min(x1 + cols, rx1), max(y0 - rows, ry0), min(y1 + rows, ry1)
            if a <= b and c <= d:
                for st in dev.sites_in(a, b, c, d):
                    outer[st.name] = st
    return pblock_ranges(list(outer.values())), sorted(n for n in outer if n not in inner)


def island_hedge_after(cost):
    """Seconds after which an island's second attempt starts (twice the expected P&R time plus
    two minutes, see island_time_limit); FINN_RWI_ISLAND_HEDGE=0 disables the second attempt."""
    env = os.environ.get("FINN_RWI_ISLAND_HEDGE")
    if env is not None:
        return None if float(env) <= 0 else float(env)
    return 2 * (150 + 0.0036 * cost) + 120


def grid_knobs():
    """Knobs of the fixed-grid island floorplan (packing "grid"), from FINN_RWI_GRID, e.g.
    "cols=12,rows=60,order=rows,pack=1": tile width (tile columns), tile height (rows; 60 = one
    clock-region row), snake order ("rows" along row bands, "cols" along column bands), the most
    tiles an island of several nodes may take (a node larger than that takes what it needs)."""
    kn = {"cols": 12, "rows": 60, "order": "rows", "pack": 1, "align": "cr"}
    for kv in filter(None, os.environ.get("FINN_RWI_GRID", "").split(",")):
        k, v = kv.split("=")
        kn[k] = v if k in ("order", "align") else int(v)
    return kn


def plan_grid(names, node_res, dev, rects, first, res, g, costs, anchor, front=()):
    """Islands on a fixed grid of tiles in snake order (floorplan.grid_tiles / allocate_grid):
    consecutive nodes share a tile while they fit, a node that does not fit starts a new island
    on the next tiles, a large node takes as many consecutive tiles as it needs. Tiles start on
    clock-region rows, so no path inside an island crosses a clock-region boundary (rows=60).
    Tries LUT utilizations 0.5..0.9, the main region first, then with the extra rectangles
    (Zynq: the fabric above the PS) appended to the snake."""
    from finn.util.rwislands.floorplan import allocate_grid, grid_tiles, merge_tiles, tile_groups

    kn = grid_knobs()
    # the IODMAs (front) first, next to the shell: at the end of the snake the output DMA's AXI
    # paths to its shell bridge crossed two SLRs (VGG10 8x / MobileNet grid runs, setup -0.6 to
    # -1.2 ns at 100 MHz)
    cost_of = dict(zip(names, costs))
    names = [n for n in names if n in front] + [n for n in names if n not in front]
    costs = [cost_of[n] for n in names]
    nres = [node_res[n] for n in names]

    def extra(idx):
        tot = {}
        if g is not None:
            for w in island_regslice_widths(g, [names[i] for i in idx]):
                for k, v in regslice_res(w).items():
                    tot[k] = tot.get(k, 0) + v
        return tot

    plan, tried = None, []
    for rr in [rects] + ([rects + first] if first else []):
        tiles = grid_tiles(dev, rr, cols=kn["cols"], rows=kn["rows"], order=kn["order"],
                           start="right" if anchor is not None else "origin",
                           align=None if kn["align"] == "none" else kn["align"])
        for u in (0.5, 0.6, 0.7, 0.8, 0.9):
            util = {"lut": u, "bram": min(1.0, u + 0.4), "dsp": min(1.0, u + 0.4), "uram": 1.0}
            plan = allocate_grid(dev, nres, tiles, util, pack=kn["pack"], extra=extra, groups=tile_groups(tiles, rr))
            tried.append((u, len(rr), plan is not None))
            if plan is not None:
                break
        if plan is not None:
            break
    res["floorplan_tries"] = tried
    if plan is None:
        raise RuntimeError("the nodes do not fit on the grid %s" % kn)
    isl, isl_res, rects_out, ranges = {}, [], [], []
    for k, (idx, tl) in enumerate(plan):
        name = "island_%d" % k
        mem = [names[i] for i in idx]
        isl[name] = mem
        tot = {}
        for i in idx:
            for kk, v in nres[i].items():
                tot[kk] = tot.get(kk, 0) + v
        for kk, v in extra(idx).items():
            tot[kk] = tot.get(kk, 0) + v
        isl_res.append(tot)
        rs = merge_tiles(tiles, tl)
        rects_out.append(rs)
        ranges.append([r for x in rs for r in pblock_ranges(dev.sites_in(*x))])
    res["islands"] = {
        name: {"nodes": mem, "res": r, "cost": sum(costs[names.index(n)] for n in mem), "rects": rc}
        for (name, mem), r, rc in zip(isl.items(), isl_res, rects_out)
    }
    res["floorplan"] = {"util": util, "grid": kn, "tiles": len(tiles), "tiles_used": sum(len(t) for _, t in plan)}
    res["placement_order"] = "grid_" + kn["order"]
    return isl, ranges


def plan_islands(
    names, node_res, dev, region, first, slots, islands, res, packing="snake", anchor=None, boundary=None, g=None
):
    """Cut the node chain (names, in topological order; node_res: synthesized resources per
    node) into islands and floorplan them in the region (list of tile rectangles) plus, for the
    snake, the extra rectangles first. Tries island counts and utilizations (see
    islands_and_stitch); falls back to one island per region rectangle, then to a single island.
    Fills res["islands"], res["floorplan"], res["floorplan_tries"]; returns ({island: member
    names}, pblock ranges per island). anchor: the shell's (x, y) tile position; islands with
    a node in boundary (nodes with ports to the shell, e.g. the IODMAs) are pulled towards it
    (skyline packing)."""
    costs = [island_cost(node_res[n]) for n in names]
    rect_list = region if isinstance(region, list) else [region]
    if packing == "grid":
        # (node names carry their op type: StreamingDataflowPartition_<k>_IODMA_hls_<i>)
        iodma = {n for n in names if "_IODMA_" in n}
        return plan_grid(names, node_res, dev, rect_list, list(first), res, g, costs, anchor, front=iodma)

    def anchors_of(isl_k):
        if anchor is None or not boundary:
            return None
        return [anchor if set(mem) & boundary else None for mem in isl_k.values()]

    def islands_of(k, exact=False):
        segs = merge_small(partition(costs, k, exact), costs)
        isl_k = {"island_%d" % i: names[a:b] for i, (a, b) in enumerate(segs)}
        res_k = []
        for mem in isl_k.values():
            tot = {}
            for n in mem:
                for kk, v in node_res[n].items():
                    tot[kk] = tot.get(kk, 0) + v
            if g is not None:
                # the island's register slices (streams to / from other islands)
                for w in island_regslice_widths(g, mem):
                    for kk, v in regslice_res(w).items():
                        tot[kk] = tot.get(kk, 0) + v
            res_k.append(tot)
        return isl_k, res_k

    # island counts to try: the automatic (or requested) one, then halving; the snake first
    # (fast) at <= 0.8 utilization for every count, then the 2D packing for small counts
    k0 = choose_islands(len(names), sum(costs), slots, islands)
    ks = []
    k = k0
    while k >= 1:
        ks.append(k)
        k //= 2
    ks = sorted(set(ks), reverse=True)
    plan, tried = None, []
    if packing == "skyline":
        # lowest utilization first, at each level the fewest islands (exact counts: more,
        # smaller islands pack better); scarcest-first order for the search, chain order (closer
        # neighbours) if it fits at the same level
        kmax = min(len(names), max(k0, slots))
        kc = sorted({min(kmax, max(1, int(round(k0 * f)))) for f in (1, 1.5, 2, 3)} | ({20, 28, 40} if kmax >= 20 else set()))
        kc = [k for k in kc if k <= kmax]

        def fewest(u, reg, alloc):
            # per count: first the fewest islands reaching the minimal largest island (a dominant
            # node bounds the largest island anyway; more islands would only add tiny ones, each
            # a Vivado run and stitching work), then exactly k (smaller islands pack better)
            for k in kc:
                for exact in (False, True):
                    isl_k, res_k = islands_of(k, exact=exact)
                    try:
                        floorplan(dev, res_k, reg, allocators=(alloc,), utils=(u,), anchors=anchors_of(isl_k))
                        return k, exact
                    except RuntimeError:
                        tried.append((u, k, exact, alloc, len(reg)))
            return None

        # the main region first; then with the extra rectangles (e.g. the fabric above the PS,
        # whose nets to the main region cross the shell: the stitcher leaves them to the
        # assembly's router), for designs that need its resources (CNV-w1a1 PE=SIMD=1: 222 BRAM36)
        # chain order first: every island next to its predecessor, so that the streams between
        # islands stay short (VGG10 8x scarcest-first: consecutive islands two SLRs apart, the
        # assembly router started at WNS -1.1 ns and ripped up for 380 s); scarcest first only
        # if the chain does not fit anywhere
        levels = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
        for alloc in ("skyline_chain", "skyline_hard"):
            for reg in [region] + ([region + list(first)] if first else []):
                for li, u in enumerate(levels):
                    found = fewest(u, reg, alloc)
                    if found is None:
                        continue
                    k, exact = found
                    # the next level if it needs at most half the islands (the stitching cost
                    # grows with the island count: 82 islands took 555 s to stitch)
                    if li + 1 < len(levels):
                        f2 = fewest(levels[li + 1], reg, alloc)
                        if f2 is not None and len(islands_of(*f2)[0]) * 2 <= len(islands_of(k, exact)[0]):
                            u, (k, exact) = levels[li + 1], f2
                    isl, isl_res = islands_of(k, exact=exact)
                    plan = floorplan(dev, isl_res, reg, allocators=(alloc if alloc == "skyline_chain" else "skyline",),
                                     utils=(u,), anchors=anchors_of(isl))
                    res["placement_order"] = alloc
                    break
                if plan is not None:
                    break
            if plan is not None:
                break
        res["skyline"] = {"candidates": kc}
    for allocs, kmax, utils in ((("snake",), None, (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)), (("rects",), 8, None)):
        if plan is not None:
            break
        for k in ks:
            if kmax is not None and k > kmax:
                continue
            isl, isl_res = islands_of(k)
            try:
                plan = floorplan(dev, isl_res, region, first_lanes=first, allocators=allocs, utils=utils)
                break
            except RuntimeError:
                tried.append((k, len(isl), allocs[0]))
        if plan is not None:
            break
    res["floorplan_tries"] = tried
    if plan is None and len(rect_list) > 1:
        # one island per region rectangle (e.g. per SLR), chain cut by cost
        from finn.util.rwislands.device import capacity, pblock_ranges
        from finn.util.rwislands.floorplan import need

        isl, isl_res = islands_of(len(rect_list))
        util = {"lut": 0.9, "bram": 1.0, "dsp": 1.0, "uram": 1.0}
        if len(isl) == len(rect_list) and all(
            all(capacity(dev.sites_in(*rc))[kk] >= v for kk, v in need(r, util).items())
            for r, rc in zip(isl_res, rect_list)
        ):
            res["floorplan_fallback"] = "one island per region rectangle"
            lanes = list(rect_list)
            plan = ([[rc] for rc in rect_list], [pblock_ranges(dev.sites_in(*rc)) for rc in rect_list], util, lanes)
    try:
        if plan is None:
            raise RuntimeError("the islands do not fit into the region %s (tried %s)" % (region, tried))
        rects, ranges, util, lanes = plan
    except RuntimeError as e:
        # too dense for one rectangle per island (e.g. BRAM/URAM in few columns): the whole
        # accelerator as one island in the main region (one connected rectangle, so its
        # routing stays contained; without containment its routing used shell tiles and the
        # assembly lost the shell's placement)
        from finn.util.rwislands.device import pblock_ranges

        res["floorplan_fallback"] = str(e)
        isl = {"island_0": names}
        tot = {}
        for n in names:
            for kk, v in node_res[n].items():
                tot[kk] = tot.get(kk, 0) + v
        isl_res = [tot]
        # the first rectangle of the region (one SLR on Alveo)
        lanes = [region[0] if isinstance(region, list) else region]
        rects = [lanes]
        ranges = [[g for r in lanes for g in pblock_ranges(dev.sites_in(*r))]]
        util = None
    res["islands"] = {
        name: {"nodes": mem, "res": r, "cost": sum(costs[names.index(n)] for n in mem), "rects": rc}
        for (name, mem), r, rc in zip(isl.items(), isl_res, rects)
    }
    res["floorplan"] = {"util": util, "lanes": lanes, "region": region}
    return isl, ranges


def islands_and_stitch(
    accel, g, dcps, synth, dev, part, clk_ns, work, cpus, slots, islands, region, first, res, stamp,
    # the stitch only pre-routes the inter-island nets; pins boxed in by island routing (which
    # RWRoute keeps) stay unrouted after a few iterations and are routed at assembly, where
    # Vivado may rip up island routes (MobileNet: stuck at 10 overlaps from iteration 11 to 29,
    # ~78 s per iteration)
    rwroute_max_iter=10,
    max_island_overlaps=0,
    packing="snake",
    stitch_region=None,
    anchor=None,
    shell_rw=None,
):
    """Islands, floorplan (region + first lanes), island P&R in parallel with the top synthesis,
    RapidWright stitching. Fills res; returns (failure status or None, stitched accelerator dcp).
    packing "snake": consecutive islands in lanes; "skyline": variable-size staircase islands
    packed by resource mix (floorplan.allocate_skyline), searched over the utilization and the
    island count. stitch_region: site ranges the inter-island routes must stay in (the island
    region; the stitched design does not know the shell's routing). shell_rw: (shell dcp, its
    EDIF, accelerator cell): the stitcher inserts the accelerator into the shell and routes the
    complete design (final route in RapidWright, see IslandStitcher); the returned checkpoint is
    then the whole design."""
    names = [n.name for n in accel.graph.node]
    node_res = {n: synth[dcps[n]]["util"] for n in names}
    # 2. islands and floorplan
    # nodes with ports to the shell (IODMAs, compute nodes with AXI-Lite): their islands go next
    # to the shell
    boundary = {n for n in names if len(boundary_ports(g, [n])) > 1}
    isl, ranges = plan_islands(
        names, node_res, dev, region, first, slots, islands, res, packing, anchor=anchor, boundary=boundary, g=g
    )
    stamp("floorplan")

    # 3. island place and route + accelerator top, in parallel
    isl_dir = os.path.join(work, "islands")
    threads = max(1, min(8, cpus // max(1, len(isl))))
    synth_dir = os.path.join(work, "synth")

    def island_job(name):
        mem = isl[name]
        d = os.path.join(isl_dir, name)
        os.makedirs(d, exist_ok=True)
        v = os.path.join(d, name + ".v")
        with open(v, "w") as f:
            f.write(island_verilog(name, g, mem, dcps))
        files = [os.path.join(synth_dir, dc + "_synth.dcp") for dc in sorted({dcps[n] for n in mem})]
        files += [os.path.join(synth_dir, regslice_name(w) + "_synth.dcp") for w in sorted(set(island_regslice_widths(g, mem)))]
        r0 = res["islands"][name]["rects"][0]
        cr = next(s.cr for s in dev.sites_in(*r0) if s.type.startswith("SLICE"))
        def write_tcl(out_dir, margin):
            os.makedirs(out_dir, exist_ok=True)
            tcl = os.path.join(out_dir, "island.tcl")
            rr, prohibit = ranges[list(isl).index(name)], ()
            if margin:
                rr, prohibit = routing_margin(dev, res["islands"][name]["rects"], region + list(first))
            with open(tcl, "w") as f:
                f.write(
                    island_tcl(
                        name, v, files, part, clk_ns, rr, cr, threads, out_dir,
                        boundary=boundary_ports(g, mem), prohibit=prohibit,
                    )
                )
            return tcl

        def result(out_dir, rc, t):
            info = {"pnr_s": t, "rc": rc, "timed_out": rc == TIMEOUT_RC, "dir": out_dir}
            info.update(_island_reports(out_dir))
            log = os.path.join(out_dir, "island.log")
            info["stamps"] = {
                kk: float(vv) for kk, vv in re.findall(r"^STAMP (\w+) ([\d.]+)", open(log).read() if os.path.isfile(log) else "", re.M)
            }
            info["dcp"] = os.path.join(out_dir, name + "_routed.dcp")
            errs = info.get("routing_errors")
            # an island that misses setup on its own keeps its paths through the assembly (whose
            # route_design keeps routed nets), so the build would fail timing anyway
            info["ok"] = (
                rc == 0 and os.path.isfile(info["dcp"]) and errs is not None and errs <= max_island_overlaps
                # (FINN_RWI_ISLAND_ALLOW_NEG_SLACK=1: an island that misses setup on its own is
                # kept, the build ends as timing_failed with its time measured; benchmarks at
                # clocks the regular flow misses as well)
                and (info.get("wns") is None or info["wns"] >= 0
                     or os.environ.get("FINN_RWI_ISLAND_ALLOW_NEG_SLACK") == "1")
            )
            return info

        # attempt 1; once it runs well past its expected time (or fails), a second attempt runs
        # alongside (own directory) whose contained routing may also use a margin around the
        # island (no placement there): MobileNet 0.25x U55C, a FIFO + sliding-window island in a flat
        # 59-column x 35-row region stayed at 12 overlaps under CONTAIN_ROUTING (24 min, and 18
        # with congestion directives) and routed in 52 s with a 10-row / 2-column margin. A margin
        # may overlap a neighbour's routing; the stitcher reports such conflicts and the assembly's
        # route_design resolves them. The first attempt that passes its checks is taken
        limit = island_time_limit(res["islands"][name]["cost"])
        hedge = island_hedge_after(res["islands"][name]["cost"])
        h1, h2, out = {}, {}, {}

        def attempt(k, out_dir, alt, handle):
            t0 = time.time()
            rc, t = run_vivado(write_tcl(out_dir, alt), os.path.join(out_dir, "island.log"), out_dir,
                               timeout=limit, handle=handle)
            out[k] = result(out_dir, rc, time.time() - t0)
            return out[k]

        with ThreadPoolExecutor(max_workers=2) as hx:
            t_start = time.time()
            f1 = hx.submit(attempt, 1, d, False, h1)
            f2 = None
            while True:
                if any(out[k]["ok"] for k in list(out)):
                    break
                # the second attempt: after the hedge time, or at once when the first one failed
                if f2 is None and hedge is not None and (f1.done() or time.time() - t_start > hedge):
                    f2 = hx.submit(attempt, 2, os.path.join(d, "alt"), True, h2)
                if all(f.done() for f in (f1, f2) if f is not None) and (f2 is not None or hedge is None):
                    break
                time.sleep(2)
            ok = [k for k in (1, 2) if k in out and out[k]["ok"]]
            for k, hdl in ((1, h1), (2, h2)):
                if not ok or k != ok[0]:
                    kill_run(hdl)
        info = out[ok[0]] if ok else out.get(1) or out.get(2)
        info.update(time_limit_s=limit, hedged=f2 is not None, attempt=ok[0] if ok else None,
                    pnr_s=time.time() - t_start)
        return name, info

    def top_job():
        d = os.path.join(work, "top")
        os.makedirs(d, exist_ok=True)
        v = os.path.join(d, "top.v")
        with open(v, "w") as f:
            f.write(top_verilog(g, isl))
        tcl = os.path.join(d, "top.tcl")
        with open(tcl, "w") as f:
            f.write(top_tcl(v, part, d))
        rc, t = run_vivado(tcl, os.path.join(d, "top.log"), d)
        return rc, t, d

    with ThreadPoolExecutor(max_workers=max(1, min(slots, len(isl) + 1))) as ex:
        f_top = ex.submit(top_job)
        # largest islands first
        order = sorted(isl, key=lambda n: -res["islands"][n]["cost"])
        infos = dict(f.result() for f in [ex.submit(island_job, n) for n in order])
        top_rc, top_s, top_dir = f_top.result()
    stamp("islands")
    for name, info in infos.items():
        res["islands"][name].update(info)
    res["top_s"] = top_s
    bad = [n for n, i in infos.items() if not i["ok"]]
    if bad or top_rc != 0:
        res.update(failed=bad, top_rc=top_rc)
        return "island_failed", None

    # 4. stitch with RapidWright
    st_dir = os.path.join(work, "stitch")
    os.makedirs(st_dir, exist_ok=True)
    accel_dcp = os.path.join(st_dir, "full_routed.dcp" if shell_rw else "accel_routed.dcp")
    cmd = [
        java_bin(),
        "-Xmx%dG" % (128 if shell_rw else 32),
        "-cp",
        stitcher_classpath(),
        "IslandStitcher",
        os.path.join(top_dir, "top_bb.dcp"),
        os.path.join(top_dir, "top_bb.edf"),
        accel_dcp,
        str(rwroute_max_iter),
        str(max(1, min(16, cpus))),
    ]
    if stitch_region:
        cmd.append("--region=" + stitch_region)
    if shell_rw:
        cmd += ["--shell=%s,%s" % shell_rw[:2], "--shellcell=" + shell_rw[2]]
    cmd += ["%s=%s,%s" % (n, i["dcp"], i["dcp"].replace(".dcp", ".edf")) for n, i in infos.items()]
    t0 = time.time()
    log = os.path.join(st_dir, "stitch.log")
    env = dict(os.environ, RW_QUIET_MESSAGE="1")
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    res["stitch_s"] = time.time() - t0
    txt = open(log, errors="ignore").read()
    res["stitch_stamps"] = {kk: float(vv) for kk, vv in re.findall(r"^STAMP (\w+) ([\d.]+)", txt, re.M)}
    m = re.search(r"RESULT unrouted_pins (\d+)", txt)
    res["stitch_unrouted_pins"] = int(m.group(1)) if m else None
    res["stitch_unrouted_nets"] = re.findall(r"^UNROUTED_NET (\S+)", txt, re.M)
    # PIPs used by two nets after stitching (RapidWright's check): islands whose contained
    # routing overlaps (shared INT columns) or stitch routes over island routing
    res["stitch_pip_conflicts"] = len(re.findall(r"^pip \S+ users = ", txt, re.M))
    # nets RWRoute ripped up and re-routed (not timing-driven): the assembly re-routes them
    rerouted = set()
    for blk in re.findall(r"Unpreserving \d+ nets[^\n]*\n((?:\t[^\n]*\n)*)", txt):
        rerouted |= {x.strip() for x in blk.splitlines() if x.strip()}
    res["stitch_rerouted_nets"] = len(rerouted)
    with open(os.path.join(st_dir, "rerouted_nets.txt"), "w") as f:
        f.write("".join(n + "\n" for n in sorted(rerouted)))
    stamp("stitch")
    if rc != 0 or not os.path.isfile(accel_dcp):
        return "stitch_failed", None
    load = accel_dcp.replace(".dcp", "_load.tcl")
    if os.path.isfile(load) and not shell_rw:
        # encrypted IP in the islands (HLS floating-point cores): RapidWright wrote their .edn
        # netlists next to the checkpoint and a script that reads them; the assembly's
        # read_checkpoint -cell needs one self-contained checkpoint
        tcl = os.path.join(st_dir, "encrypted.tcl")
        with open(tcl, "w") as f:
            f.write("source %s\nwrite_checkpoint -force %s\n" % (load, accel_dcp))
        rc, res["encrypted_merge_s"] = run_vivado(tcl, os.path.join(st_dir, "encrypted.log"), st_dir)
        if rc != 0:
            return "stitch_failed", None

    return None, accel_dcp


def shell_for_rapidwright(shell_dir, part, dev, rects):
    """The implemented shell prepared for the final route in RapidWright (once per shell, cached
    in <shell>/rw): a checkpoint and its netlist as EDIF (write_edif; encrypted IP such as the
    XDMA comes as .edn files, which RapidWright takes from the EDIF's directory, so that
    directory holds nothing else). Two additions to the shell's routing:

    * clock spine: the kernel clock is routed by Vivado into every clock region of the island
      region (rects), to one temporary flip-flop per region, which is removed again; its routing
      (root, vertical and horizontal distribution) stays. RapidWright then only adds the leaf
      routes from the regions' distribution lines to the islands' loads. Without the spine
      RapidWright extends the tree into new regions itself, without Vivado's skew balancing:
      0.5 ns skew between neighbouring flip-flops across a region boundary, hold missed by up to
      0.33 ns at 5.5k endpoints (U55C VGG10 8x, 2026-10-09)
    * static nets: the shell leaves a few VCC/GND pins unrouted (clock-converter and MMCM
      tie-offs, routed by the assembly's route_design so far); route_design -physical_nets.
    Returns (dcp, edf, status, seconds)."""
    d = os.path.join(shell_dir, "rw")
    rp = open(os.path.join(shell_dir, "rp_cell.txt")).read().strip()
    src = os.path.join(shell_dir, "shell_routed.dcp")
    dcp = os.path.join(d, "shell_routed.dcp")
    edf = os.path.join(d, "shell_routed.edf")
    done = os.path.join(d, "done")
    if os.path.isfile(done) and os.path.getmtime(done) >= os.path.getmtime(src):
        return dcp, edf, "cached", 0.0
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    crs = {}
    for r in rects:
        for st in dev.sites_in(*r):
            if st.type.startswith("SLICE"):
                crs.setdefault(st.cr, []).append(st)
    sites = [sorted(v, key=lambda st: (st.sx, st.sy))[len(v) // 2].name for _, v in sorted(crs.items())]
    t = [
        "open_checkpoint %s" % src,
        "set kbuf [get_cells -hier -filter {REF_NAME =~ BUFG* && NAME =~ *clk_kernel*}]",
        "set clk [get_nets -of [get_pins -of $kbuf -filter {DIRECTION == OUT}]]",
        "set_property IS_ROUTE_FIXED 0 $clk",
        "set cells {}",
    ]
    for k, site in enumerate(sites):
        t += [
            "create_cell -reference FDRE rwi_spine_%d" % k,
            "connect_net -net $clk -objects [get_pins rwi_spine_%d/C]" % k,
            "place_cell rwi_spine_%d %s/AFF" % (k, site),
            "lappend cells rwi_spine_%d" % k,
        ]
    t += [
        # (route_design reports the black box's driverless boundary nets as errors)
        "catch {route_design -nets $clk}",
        "remove_cell $cells",
        'puts "SPINE [llength $cells] regions, [llength [get_nodes -of $clk -filter {INTENT_CODE_NAME == NODE_GLOBAL_HDISTR}]] HDISTR nodes"',
        "set_property IS_ROUTE_FIXED 1 $clk",
        "set static [get_nets -hier -quiet -filter {TYPE == POWER || TYPE == GROUND}]",
        "set_property IS_ROUTE_FIXED 0 $static",
        "catch {route_design -physical_nets}",
        "report_route_status -file %s/route_status.rpt" % d,
        # the kernel clock's buffer site and root, for the islands' out-of-context runs
        "set f [open %s w]" % os.path.join(shell_dir, "rw_clock.txt"),
        "puts $f \"[get_property LOC $kbuf] [get_property CLOCK_ROOT $clk]\"",
        "close $f",
        # the shell/accelerator boundary as Vivado sees it: per black-box pin the shell's leaf
        # pins and their site pins. Most boundary nets are driven or loaded inside encrypted IP
        # (SmartConnect, AXI interconnect), through which RapidWright cannot follow the netlist
        "set f [open %s w]" % os.path.join(shell_dir, "rw_boundary.txt"),
        "foreach p [get_pins %s/*] {" % rp,
        "  set n [get_nets -quiet -of $p]",
        "  if {$n == {} || [get_property TYPE $n] != {SIGNAL}} continue",
        "  foreach lp [get_pins -quiet -leaf -of $n] {",
        "    set sp [get_site_pins -quiet -of $lp]",
        "    if {[llength $sp] == 1} {puts $f \"[get_property REF_PIN_NAME $p] [get_property DIRECTION $lp] $sp\"}",
        "  }",
        "}",
        "close $f",
        "write_checkpoint -force %s" % dcp,
        "write_edif -force %s" % edf,
    ]
    tcl = os.path.join(shell_dir, "shell_rw.tcl")
    with open(tcl, "w") as f:
        f.write("\n".join(t) + "\n")
    rc, sec = run_vivado(tcl, os.path.join(shell_dir, "shell_rw.log"), shell_dir)
    if rc != 0 or not os.path.isfile(edf) or not os.path.isfile(dcp):
        return dcp, edf, "failed", sec
    open(done, "w").close()
    return dcp, edf, "built", sec


def rw_islands_zynq_build(
    kernel_models,
    board,
    part,
    clk_ns,
    out_dir,
    shell_lib,
    islands="auto",
    workers=None,
    rwroute_max_iter=10,
):
    """Build the bitfile of a ZynqBuild design (partition models with generated IP).
    Returns a result dict with the bitfile, hwh and per-stage times."""
    os.makedirs(out_dir, exist_ok=True)
    cpus = workers or usable_cpus()
    _, slots = vivado_slots()
    work = os.path.join(out_dir, "work")
    res = {"out_dir": out_dir, "board": board, "part": part, "clk_ns": clk_ns, "flow": "rwislands"}
    stamps = {}
    t_total = time.time()

    def stamp(k):
        stamps[k] = time.time() - t_total

    accel = merge_partitions(kernel_models)
    accel.save(os.path.join(out_dir, "accel.onnx"))
    vendor = {n.name: vendor_ip_cores(n) for n in accel.graph.node}
    vendor = {k: v for k, v in vendor.items() if v}
    if vendor and os.environ.get("FINN_RWI_ALLOW_VENDOR_IP") != "1":
        res.update(status="unsupported_vendor_ip", vendor_ip=vendor)
        return _done(res, stamps, out_dir, t_total)
    ports = mm_ports(accel)
    assert ports, "the island shell flow needs IODMAs at the accelerator boundary"
    g = channel_graph(accel)
    # (keyed by the synthesis options too: a checkpoint synthesized with other settings is
    # never reused)
    sk = hashlib.sha1(synth_args(part).encode()).hexdigest()[:6]
    dcps = {n.name: "%s_%s" % (component_name(accel, n, part, clk_ns), sk) for n in accel.graph.node}
    # (Versal parts are only built as a single DFX partition, whose region is given in clock
    # regions: no site map needed)
    from finn.util.dynarapid.shell import versal_shell

    dev = load_device(part) if versal_shell(part) is None else None

    # final route: Vivado's route_design after read_checkpoint -cell (default), or, experimental
    # (FINN_RWI_FINAL=rapidwright), RapidWright routes the complete design and Vivado only loads
    # it and writes the bitstream. Not working yet (U55C VGG10 8x, 2026-10-09): hold missed by
    # 0.33 ns (the islands are timed out of context without the real clock tree's ~0.5 ns step
    # between clock-region rows), ~200 shell/accelerator boundary nets through encrypted shell
    # IP still unrouted, clock-leaf DRCs on shell BRAMs; see NOTES_ISLANDS.md
    final = os.environ.get("FINN_RWI_FINAL", "vivado")
    res["final_route"] = final

    def shell_job():
        d, r = build_shell(
            board, part, clk_ns, ports, shell_lib, max(1, min(8, cpus // 4)), SHELL_X0.get(part, 0),
            ISLAND_SHELL_STRIP_COLS,
        )
        if final == "rapidwright" and r["status"] in ("built", "cached"):
            rg, fs = island_region(part, dev)
            r["rw"] = dict(zip(("dcp", "edf", "status", "s"), shell_for_rapidwright(d, part, dev, rg + fs)))
        return d, r

    # 1. shell (cached) and node synthesis, concurrently
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_shell = ex.submit(shell_job)
        synth = synthesize(accel, dcps, work, part, clk_ns, cpus, slots,
                           links=overlay_links_dir(shell_lib) if islands == "overlay" else None,
                           # (a single partition has no island boundaries: no register slices)
                           regslices=islands != "dfx")
        stamp("synth")
        shell_dir, shell_res = f_shell.result()
    stamp("shell")
    res["shell"] = shell_res
    res["synth"] = synth
    failed = [d for d, r in synth.items() if r["status"] != "ok"]
    if failed:
        res.update(status="synth_failed", failed=failed)
        return _done(res, stamps, out_dir, t_total)
    if shell_res["status"] not in ("built", "cached"):
        res["status"] = "shell_failed"
        return _done(res, stamps, out_dir, t_total)
    rp = open(os.path.join(shell_dir, "rp_cell.txt")).read().strip()
    shell_rw = None
    if final == "rapidwright":
        if shell_res["rw"]["status"] == "failed":
            res["status"] = "shell_failed"
            return _done(res, stamps, out_dir, t_total)
        shell_rw = (shell_res["rw"]["dcp"], shell_res["rw"]["edf"], rp)

    if islands == "global":
        return _global_build(accel, g, dcps, work, part, shell_dir, out_dir, cpus, res, stamps, stamp, t_total)
    if islands == "overlay":
        return _overlay_build(accel, g, dcps, synth, dev, work, part, shell_dir, shell_lib, out_dir, cpus, slots,
                              res, stamps, stamp, t_total)
    if islands == "dfx":
        # one island = one DFX reconfigurable partition in the cached static design (rwislands.dfx1)
        from finn.util.rwislands.dfx1 import dfx1_build

        return dfx1_build(accel, g, dcps, synth, dev, work, part, shell_dir, shell_lib, out_dir, cpus, res, stamps,
                          stamp, lambda: _done(res, stamps, out_dir, t_total))

    asm_dir = os.path.join(out_dir, "assembly")
    os.makedirs(asm_dir, exist_ok=True)
    bitfile = os.path.join(out_dir, "resizer.bit")
    accel_dcp = os.path.join(work, "stitch", "full_routed.dcp" if shell_rw else "accel_routed.dcp")
    trigger = os.path.join(asm_dir, "accel_ready")
    if os.path.exists(trigger):
        os.remove(trigger)
    asm_tcl = os.path.join(asm_dir, "assemble.tcl")
    f_asm = None
    if not shell_rw:
        # the assembly Vivado opens the shell now and waits for the stitched accelerator.
        # The full route_design by default: once the shell and the islands do not overlap, it
        # only routes the boundary/clock/static nets, at a fixed cost (VGG10: RT build + timing
        # init ~80 s, hold fixing ~70 s); the interactive router (incremental) saves little on
        # top and fails on single nets it cannot finish (VGG10: after 170 s)
        incremental = os.environ.get("FINN_RWI_ASM_ROUTE", "full") == "incremental"
        with open(asm_tcl, "w") as f:
            f.write(
                assemble_tcl(
                    shell_dir, accel_dcp, asm_dir, bitfile, part, threads=min(16, cpus), trigger=trigger,
                    incremental=incremental,
                )
            )
        asm_pool = ThreadPoolExecutor(max_workers=1)
        f_asm = asm_pool.submit(run_vivado, asm_tcl, os.path.join(asm_dir, "assemble.log"), asm_dir)

    def abort(status, **kw):
        if f_asm is not None:
            with open(trigger, "w") as f:
                f.write("abort")
            f_asm.result()
        res.update(status=status, **kw)
        return _done(res, stamps, out_dir, t_total)

    # 2.-4. islands, floorplan, island P&R, stitching
    region, first = island_region(part, dev)
    # skyline packing (compact variable-size islands) by default; the snake (consecutive islands
    # in ~10-column lanes) made few, dense, partly L-shaped islands on the xczu7ev (VGG10: 4
    # islands at 75 % LUTs, one router stuck on a single overlap for ~250 s)
    # (the skyline packs the main region only: the fabric above the PS is cut off from it by the
    # shell, whose routing the stitcher does not know; the snake fallback still uses it)
    packing = os.environ.get("FINN_RWI_PACKING", "skyline")
    rects = region + first
    stitch_region = " ".join(rg for r in rects for rg in pblock_ranges(dev.sites_in(*r)))
    fail, accel_dcp2 = islands_and_stitch(
        accel, g, dcps, synth, dev, part, clk_ns, work, cpus, slots, islands, region, first, res,
        stamp, rwroute_max_iter, packing=packing, stitch_region=stitch_region, anchor=shell_anchor(part, dev),
        shell_rw=shell_rw,
    )
    if fail is not None:
        return abort(fail)
    assert accel_dcp2 == accel_dcp

    # 5. assembly
    t0 = time.time()
    log = os.path.join(asm_dir, "assemble.log")
    if shell_rw:
        # RapidWright routed the complete design: load it and write the bitstream
        with open(asm_tcl, "w") as f:
            f.write(final_tcl(accel_dcp, rp, asm_dir, bitfile, part, threads=min(16, cpus)))
        rc, _ = run_vivado(asm_tcl, log, asm_dir)
    else:
        # (the shell is already open in the waiting Vivado)
        with open(trigger, "w") as f:
            f.write("go full" if res.get("stitch_unrouted_pins") else "go")
        rc, _ = f_asm.result()
        asm_pool.shutdown()
    res["assembly_s"] = time.time() - t0
    stamp("assembly")
    txt = open(log, errors="ignore").read()
    res["assembly_stamps"] = {kk: float(vv) for kk, vv in re.findall(r"^STAMP (\w+) ([\d.]+)", txt, re.M)}
    res["assembly_route"] = route_log_summary(log)
    m = re.search(r"^FINAL route_errors (\S+) wns (\S+) whs (\S+)", txt, re.M)
    if m:
        # the RapidWright-routed design as loaded, before any fallback
        res["final_check"] = {"route_errors": int(m.group(1)), "wns": float(m.group(2)), "whs": float(m.group(3))}
        res["final_fallback"] = "FINAL fallback route_design" in txt
    res.update(_reports(asm_dir))
    res["timing_rpt"] = os.path.join(asm_dir, "timing_summary.rpt")
    res["utilization_xml"] = os.path.join(asm_dir, "synth_report.xml")
    if rc != 0 or not os.path.isfile(bitfile):
        res["status"] = "assembly_failed"
        return _done(res, stamps, out_dir, t_total)
    # the bitstream counts only when the design is completely routed and meets setup and hold
    # (Vivado writes it either way; the hold repair gives up after three passes)
    res["timing"] = timing_summary(res["timing_rpt"])
    bad = []
    if res.get("nets_with_routing_errors") != 0:
        bad.append("routing errors: %s" % res.get("nets_with_routing_errors"))
    if res["timing"].get("wns") is None or res["timing"]["wns"] < 0:
        bad.append("WNS %s" % res["timing"].get("wns"))
    if res["timing"].get("whs") is None or res["timing"]["whs"] < 0:
        bad.append("WHS %s" % res["timing"].get("whs"))
    if bad:
        res.update(status="timing_failed", failed_checks=bad, bitfile_unusable=bitfile)
        return _done(res, stamps, out_dir, t_total)
    hwh = os.path.join(out_dir, "resizer.hwh")
    if os.path.isfile(os.path.join(shell_dir, "top.hwh")):
        shutil.copy(os.path.join(shell_dir, "top.hwh"), hwh)
    else:
        hwh = None  # Vivado-only Alveo shell: no PYNQ hardware handoff
    res.update(status="ok", bitfile=bitfile, hwh=hwh)
    return _done(res, stamps, out_dir, t_total)


def overlay_links_dir(shell_lib):
    """Cache of the synthesized overlay link modules (per Vivado release and link source)."""
    import hashlib

    from finn.util.dynarapid.tools import vivado_version
    from finn.util.rwislands.links import LINK_RX, LINK_THRU, LINK_TX

    h = hashlib.sha1((LINK_TX + LINK_RX + LINK_THRU).encode()).hexdigest()[:8]
    return os.path.join(shell_lib, "links", "%s_%s" % (vivado_version(), h))


def _overlay_build(accel, g, dcps, synth, dev, work, part, shell_dir, shell_lib, out_dir, cpus, slots, res, stamps,
                   stamp, t_total):
    """Tile overlay (rwislands.overlay): the static overlay of the shell (cached), nodes to tiles,
    every used tile linked, implemented in its abstract shell and written as a partial bitstream,
    all tiles in parallel. No step processes the whole design."""
    from finn.util.rwislands import overlay as ov

    region, first = island_region(part, dev)
    anchor = shell_anchor(part, dev)
    kn = ov.overlay_knobs()
    t0 = time.time()
    odir, oinfo = ov.build_overlay(shell_dir, part, dev, region + list(first), anchor,
                                   os.path.join(os.path.dirname(shell_dir), "overlays"), kn)
    res["overlay"] = {k: v for k, v in oinfo.items() if k not in ("ranges",)}
    res["overlay_s"] = time.time() - t0
    stamp("overlay")
    if oinfo["status"] not in ("built", "cached"):
        res["status"] = "overlay_failed"
        return _done(res, stamps, out_dir, t_total)
    tiles = [tuple(t) for t in oinfo["tiles"]]
    names = [n.name for n in accel.graph.node]
    node_res = {n: synth[dcps[n]]["util"] for n in names}
    ports = json.load(open(os.path.join(shell_dir, "ports.json")))
    # compute nodes whose only shell ports are AXI-Lite slaves (runtime-writeable weights) may go
    # to any tile: the configuration chain (cfgnet) reaches them; it takes bundle bits on the edges
    # up to its last tile (the planner keeps them free on every edge)
    plan_dp = kn.get("plan", "dp") == "dp"
    cfg_nodes = {e["node"] for e in ports if not e["iodma"]} if plan_dp else set()
    boundary = {n for n in names if len(boundary_ports(g, [n])) > 1} - cfg_nodes
    kn_plan = dict(oinfo["kn"], pipe=kn["pipe"])
    if cfg_nodes:
        from finn.util.rwislands import cfgnet

        a_w = max(c["width"] for e in ports if e["node"] in cfg_nodes for c in e["in"] if c["name"].endswith("_AW"))
        rf, rb = cfgnet.reserved_bits(a_w, len(cfg_nodes))
        kn_plan.update(wf=kn_plan["wf"] - rf, wb=kn_plan["wb"] - rb)

    def extra(idx):
        tot = {}
        rest = [n for n in names if n not in boundary]
        for w in island_regslice_widths(g, [rest[i] for i in idx]):
            for k, v in regslice_res(w).items():
                tot[k] = tot.get(k, 0) + 2 * v
        return tot

    # incremental builds: the last plan of this model (same overlay) is kept while it stays
    # feasible, so that unchanged tiles keep their keys
    cache = build_cache()
    plan_key = hashlib.sha1(json.dumps([oinfo["key"], accel.get_metadata_prop("rwi_model_family") or
                                        sorted(n for n in names if "StreamingFIFO" not in n)[:50]]).encode()).hexdigest()[:12]
    prefer = None
    if cache and os.path.isfile(os.path.join(cache, "plans", plan_key + ".json")):
        prefer = json.load(open(os.path.join(cache, "plans", plan_key + ".json")))
    if os.environ.get("FINN_RWI_OVERLAY_PLAN"):
        # a given plan: <json file {node name: tile}>; every node not named (IODMAs, the width
        # converters next to them) is in tile 0, as the boundary nodes must be
        given = json.load(open(os.environ["FINN_RWI_OVERLAY_PLAN"]))
        short = {n: re.sub(r"^StreamingDataflowPartition_\d+_", "", n) for n in names}
        where = {n: 0 if n in boundary else int(given.get(n, given.get(short[n], 0))) for n in names}
        util = {"given": True, "nodes_per_tile": [sum(1 for v in where.values() if v == t) for t in range(len(tiles))]}
    elif plan_dp:
        where, util = ov.plan_overlay_dp(names, node_res, g, dev, tiles, boundary, hard=kn["hard"] / 100.0,
                                         tile0=bool(kn.get("tile0", 1)), kn=kn_plan, prefer=prefer)
    else:
        where, util = ov.plan_overlay(names, node_res, g, dev, tiles, boundary, extra=extra, hard=kn["hard"] / 100.0,
                                      tile0=bool(kn.get("tile0", 1)))
    if where is None:
        res.update(status="overlay_plan_failed", reason=util)
        return _done(res, stamps, out_dir, t_total)
    cfg = ov.cfg_plan(ports, where) if cfg_nodes else None
    try:
        links, usage = ov.link_plan(g, where, len(tiles), oinfo["kn"], reserved=cfg["reserved"] if cfg else None)
    except RuntimeError as e:
        res.update(status="overlay_plan_failed", reason=str(e))
        return _done(res, stamps, out_dir, t_total)
    # tiles with nodes and the tiles the links pass through (implemented as plain wires), and the
    # configuration chain's tiles
    used = sorted(set(where.values()) | {t for hops in links.values() for e, _, _, _ in hops for t in (e, e + 1)}
                  | (set(range(cfg["K"] + 1)) if cfg else set()))
    res["overlay_plan"] = {"util": util, "tiles_used": len(used), "tiles": len(tiles),
                           "cfg_chain": {"nodes": cfg["n"], "last_tile": cfg["K"]} if cfg else None,
                           "link_bits_max": {d: max([v for (e, dd), v in usage.items() if dd == d] or [0]) for d in ("f", "b")}}
    stamp("plan")
    lk_dir = overlay_links_dir(shell_lib)
    synth_dir = os.path.join(work, "synth")
    steps = profile(part)
    tdir = os.path.join(work, "tiles")
    infos = {}

    # all tile netlists first: every stream between tiles needs its transmitter in the producer's
    # tile and its receiver in the consumer's (cheap; a missing end only shows up in opt_design)
    gen = {}
    for k in used:
        members = [n for n in names if where[n] == k]
        # (the link pipelining is a per-model knob: the current one, not the overlay's)
        gen[k] = (members,) + ov.tile_verilog(k, len(tiles), dict(oinfo["kn"], pipe=kn["pipe"]), ports, g, members, dcps, links,
                                              cfg=cfg, where=where)
    for (src, j), hops in links.items():
        dstn, i = g[src]["dst"][j]
        if "tx_%s_%d " % (g[src]["id"], j) not in gen[where[src]][1] or "rx_%s_%d " % (g[dstn]["id"], i) not in gen[where[dstn]][1]:
            raise RuntimeError("overlay link %s.%d -> %s.%d has no transmitter or receiver" % (src, j, dstn, i))
    # receivers of links over more than one edge need deeper FIFOs (links.rx_depth): synthesized
    # here once (cached)
    need = sorted({m for v in gen.values() for m in v[2]})
    miss = [m for m in need if not os.path.isfile(os.path.join(lk_dir, m + "_synth.dcp"))]
    if miss:
        with ThreadPoolExecutor(max_workers=max(1, min(slots, len(miss)))) as ex:
            list(ex.map(lambda m: link_modules([m], lk_dir, work, part), miss))
        stamp("link_modules")

    def tile_job(k):
        members, v, widths = gen[k]
        d = os.path.join(tdir, "t%d" % k)
        os.makedirs(d, exist_ok=True)
        tv = os.path.join(d, "tile%d.v" % k)
        with open(tv, "w") as f:
            f.write(v)
        files = [os.path.join(synth_dir, dc + "_synth.dcp") for dc in sorted({dcps[n] for n in members})]
        files += [os.path.join(lk_dir, m + "_synth.dcp") for m in widths]
        tcl = os.path.join(d, "tile.tcl")
        with open(tcl, "w") as f:
            f.write(ov.tile_tcl(k, d, tv, files, part, odir, oinfo["rp"], steps, threads=max(1, min(8, cpus // max(1, n_build)))))
        outs = ("tile%d_partial.bit" % k, "tile%d_rm_routed.dcp" % k, "timing_summary.rpt", "route_status.rpt", "tile.log")
        key = keys[k]
        cdir = os.path.join(cache, "tiles", key) if cache else None
        if cdir and all(os.path.isfile(os.path.join(cdir, o)) for o in outs):
            for o in outs:
                _copy(os.path.join(cdir, o), os.path.join(d, o))
            rc, t = 0, 0.0
        else:
            rc, t = run_vivado(tcl, os.path.join(d, "tile.log"), d, timeout=island_time_limit(
                sum(island_cost(node_res[n]) for n in members)))
        info = {"members": len(members), "rc": rc, "s": t, "timed_out": rc == TIMEOUT_RC, "key": key,
                "cached": t == 0.0 and rc == 0}
        info["stamps"] = {kk: float(vv) for kk, vv in re.findall(r"^STAMP (\w+) ([\d.]+)", open(os.path.join(d, "tile.log")).read(), re.M)}
        info.update(timing_summary(os.path.join(d, "timing_summary.rpt")))
        rs = os.path.join(d, "route_status.rpt")
        if os.path.isfile(rs):
            m = re.search(r"# of nets with routing errors\.+ :\s+(\d+)", open(rs).read())
            info["routing_errors"] = int(m.group(1)) if m else None
        info["partial"] = os.path.join(d, "tile%d_partial.bit" % k)
        info["rm_dcp"] = os.path.join(d, "tile%d_rm_routed.dcp" % k)
        info["ok"] = (rc == 0 and os.path.isfile(info["partial"]) and info.get("routing_errors") == 0
                      and info.get("wns") is not None and info["wns"] >= 0
                      and info.get("whs") is not None and info["whs"] >= 0)
        if cdir and info["ok"] and not info["cached"]:
            os.makedirs(cdir, exist_ok=True)
            for o in outs:
                _copy(os.path.join(d, o), os.path.join(cdir, o))
        return k, info

    # incremental builds (build_cache): a tile's key covers its netlist (content-addressed
    # component and link module names, bit positions), the overlay, the directives and the tools;
    # the threads go to the tiles that are implemented
    cache = build_cache()
    keys = {}
    for k in used:
        members, v, widths = gen[k]
        fl = sorted({dcps[n] + "_synth.dcp" for n in members}) + sorted(m + "_synth.dcp" for m in widths)
        keys[k] = hashlib.sha1(json.dumps([v, fl, oinfo["key"], oinfo["rp"], k, steps, part, vivado_version()],
                                          sort_keys=True).encode()).hexdigest()[:16]
    n_build = sum(1 for k in used if not (cache and os.path.isfile(os.path.join(cache, "tiles", keys[k], "tile.log"))))
    res["tiles_built"] = n_build
    with ThreadPoolExecutor(max_workers=max(1, min(slots, len(used)))) as ex:
        for k, info in ex.map(tile_job, sorted(used, key=lambda k: -sum(island_cost(node_res[n]) for n in names if where[n] == k))):
            infos[k] = info
    stamp("tiles")
    res["tiles"] = {"t%d" % k: v for k, v in infos.items()}
    res["plan"] = where
    if cache:
        json.dump(where, open(os.path.join(cache, "plans", plan_key + ".json"), "w"), indent=0)
    bad = [k for k, v in infos.items() if not v["ok"]]
    if bad:
        res.update(status="tile_failed", failed=bad)
        return _done(res, stamps, out_dir, t_total)
    res["overlay_dir"] = odir
    res.update(status="ok", bitfile=os.path.join(odir, "static_full.bit"),
               partial_bitfiles=[infos[k]["partial"] for k in sorted(infos)], hwh=None,
               timing={"wns": min(v["wns"] for v in infos.values()), "whs": min(v["whs"] for v in infos.values())})
    return _done(res, stamps, out_dir, t_total)


def _global_build(accel, g, dcps, work, part, shell_dir, out_dir, cpus, res, stamps, stamp, t_total):
    """Baseline with everything shared except the islands (islands="global"): the island flow's
    parallel node synthesis and cached shell, then one Vivado run that links the nodes into the
    accelerator netlist, reads it into the shell's black box and places and routes it globally
    (the baseline's directives, no pblocks), with the same hold repair, bitstream and reports as
    the island assembly. Isolates what the parallel island place and route gains over FINN's
    regular flow, which also rebuilds the shell, writes many reports and checkpoints."""
    names = [n.name for n in accel.graph.node]
    d = os.path.join(work, "global")
    os.makedirs(d, exist_ok=True)
    isl = {"island_0": names}
    top = top_verilog(g, isl)
    # the single island is not a black box here: its module is read with the nodes
    top = re.sub(r"\(\* black_box \*\)\nmodule island_0 \(.*?\);\nendmodule\n", "", top, flags=re.S)
    tv, iv = os.path.join(d, "top.v"), os.path.join(d, "island_0.v")
    with open(tv, "w") as f:
        f.write(top)
    with open(iv, "w") as f:
        f.write(island_verilog("island_0", g, names, dcps, regslices=False))
    synth_dir = os.path.join(work, "synth")
    files = [os.path.join(synth_dir, dc + "_synth.dcp") for dc in sorted(set(dcps.values()))]
    rp = open(os.path.join(shell_dir, "rp_cell.txt")).read().strip()
    steps = profile(part)
    bitfile = os.path.join(out_dir, "resizer.bit")
    t = [
        "set_param general.maxThreads %d" % min(16, cpus),
        "set t0 [clock milliseconds]",
        'proc stamp {n} {global t0; puts "STAMP $n [expr ([clock milliseconds] - $t0) / 1000.0]"}',
        "read_verilog [list %s %s]" % (tv, iv),
    ]
    t += ["read_checkpoint %s" % f for f in files]
    t += [
        _LINK % (TOP_MODULE, part),
        "stamp link",
        "write_checkpoint -force %s/accel_synth.dcp" % d,
        "open_checkpoint %s/shell_routed.dcp" % shell_dir,
        "stamp open_shell",
        "set_property IS_ROUTE_FIXED 0 [get_nets -hier -quiet -filter {TYPE == POWER || TYPE == GROUND}]",
        "read_checkpoint -cell %s %s/accel_synth.dcp" % (rp, d),
        "stamp read_accel",
        "set rq [get_cells -quiet %s/island_*/rst_q0_reg]" % rp,
        "if {[llength $rq]} {set_multicycle_path -setup 3 -end -to $rq; set_multicycle_path -hold 2 -end -to $rq}",
        steps["opt"],
        "stamp opt",
        steps["place"],
        "stamp place",
        steps["phys_opt"],
        "stamp phys_opt",
        steps["route"],
        "stamp route",
        "for {set i 0} {$i < 3} {incr i} {",
        "  set hp [get_timing_paths -quiet -hold -slack_lesser_than 0 -max_paths 10000 -nworst 1]",
        "  if {![llength $hp]} {break}",
        "  set hn [get_nets -quiet -of $hp -filter {TYPE != GLOBAL_CLOCK}]",
        "  set_property IS_ROUTE_FIXED 0 $hn",
        "  route_design -unroute -nets $hn",
        "  %s" % steps["route"],
        "  stamp hold_repair",
        "}",
    ]
    if steps["post_route_phys_opt"]:
        t += [
            "set p [get_timing_paths -quiet -setup -max_paths 1]",
            "if {[llength $p] && [get_property SLACK $p] < 0} {%s}" % steps["post_route_phys_opt"],
            "stamp post_route_phys_opt",
        ]
    t += [
        "write_bitstream -force -no_partial_bitfile %s" % bitfile,
        "stamp bitstream",
        "report_route_status -file %s/route_status.rpt" % d,
        "report_timing_summary -file %s/timing_summary.rpt" % d,
        "report_utilization -hierarchical -hierarchical_depth 4 -format xml -file %s/synth_report.xml" % d,
        "stamp reports",
    ]
    tcl = os.path.join(d, "global.tcl")
    with open(tcl, "w") as f:
        f.write("\n".join(t) + "\n")
    log = os.path.join(d, "global.log")
    rc, _ = run_vivado(tcl, log, d)
    stamp("global")
    res["global_stamps"] = {kk: float(vv) for kk, vv in re.findall(r"^STAMP (\w+) ([\d.]+)", open(log).read(), re.M)}
    res.update(_reports(d))
    res["timing_rpt"] = os.path.join(d, "timing_summary.rpt")
    res["utilization_xml"] = os.path.join(d, "synth_report.xml")
    res["timing"] = timing_summary(res["timing_rpt"])
    if rc != 0 or not os.path.isfile(bitfile):
        res["status"] = "global_failed"
        return _done(res, stamps, out_dir, t_total)
    tm = res["timing"]
    bad = [k for k, v in (("routing", res.get("nets_with_routing_errors") != 0),
                          ("setup", tm.get("wns") is None or tm["wns"] < 0),
                          ("hold", tm.get("whs") is None or tm["whs"] < 0)) if v]
    if bad:
        res.update(status="timing_failed", failed_checks=bad, bitfile_unusable=bitfile)
        return _done(res, stamps, out_dir, t_total)
    hwh = os.path.join(out_dir, "resizer.hwh")
    if os.path.isfile(os.path.join(shell_dir, "top.hwh")):
        shutil.copy(os.path.join(shell_dir, "top.hwh"), hwh)
    else:
        hwh = None
    res.update(status="ok", bitfile=bitfile, hwh=hwh)
    return _done(res, stamps, out_dir, t_total)


def shell_anchor(part, dev):
    """(x, y) tile position of the shell's interface to the islands, or None: the Alveo shell
    sits in the clock regions right of SLR0's island rectangle (around the PCIe block); islands
    in other SLRs are two crossings away. On the Zynq parts every island is next to the shell
    strip anyway, and pulling the IODMA islands there made VGG10's packing worse (6 islands at
    80 % LUTs instead of 4 at 70 %)."""
    if part in VIVADO_ALVEO_REGION:
        x0, x1, y0, y1 = VIVADO_ALVEO_REGION[part][0]
        return (x1, (y0 + y1) // 2)
    if os.environ.get("FINN_RWI_ZYNQ_ANCHOR") == "1" and part in PS_BOUNDARY_INT_X:
        # (opt-in, high clocks: VGG10 at 250 MHz missed setup by 0.19 ns on the path from its
        # input IODMA's island, placed at the far end of the region, to the shell's AXI bridge)
        return (PS_BOUNDARY_INT_X[part] + ISLAND_SHELL_STRIP_COLS + ISLAND_MOAT_COLS, dev.ymax // 2)
    return None


def island_region(part, dev):
    """Island region of a part next to the island flow's shell: (main rectangles, extra
    rectangles), each (x0, x1, y0, y1) in tile coordinates. Alveo (Vivado-only shell around the
    PCIe block): one rectangle per SLR. Zynq: right of the shell strip, plus the fabric left of the
    shell above the PS."""
    if part in VIVADO_ALVEO_REGION:
        return list(VIVADO_ALVEO_REGION[part]), []
    x0 = PS_BOUNDARY_INT_X[part] + ISLAND_SHELL_STRIP_COLS + ISLAND_MOAT_COLS
    region = [(x0, dev.xmax, 0, dev.ymax)]
    sx0 = SHELL_X0.get(part, 0)
    first = []
    if sx0 > 0:
        # its rows are those with sites there
        ys = [st.y for st in dev.sites if st.x < sx0]
        first = [(0, sx0 - 1, min(ys) - min(ys) % 5, dev.ymax)]
    return region, first


def route_log_summary(log):
    """What the assembly's route_design had to do: nets failing and node overlaps when it starts,
    the slack it starts from, the rip-up and reroute phase (s), global iterations."""
    if not os.path.isfile(log):
        return {}
    txt = open(log, errors="ignore").read()
    i = txt.find("Command: route_design")
    if i < 0:
        return {}
    r = txt[i:]
    out = {}
    m = re.search(r"Number of Failed Nets\s+=\s+(\d+).*?Number of Node Overlaps\s+=\s+(\d+)", r, re.S)
    if m:
        out["failed_nets_at_start"], out["overlaps_at_start"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Intermediate Timing Summary \| WNS=\s*([-\d.]+)", r)
    if m:
        out["wns_at_start"] = float(m.group(1))

    def el(t):
        h, mm, x = t.split(":")
        return int(h) * 3600 + int(mm) * 60 + float(x)

    a = re.search(r"^Phase \d+ Initial Routing \| Checksum.*?elapsed = ([\d:.]+)", r, re.M | re.S)
    b = re.search(r"^Phase \d+ Rip-up And Reroute \| Checksum.*?elapsed = ([\d:.]+)", r, re.M | re.S)
    if a and b:
        out["ripup_s"] = round(el(b.group(1)) - el(a.group(1)), 1)
    out["ripup_global_iterations"] = len(re.findall(r"Global Iteration \d+$", r[: r.find("route_design: Time") + 1], re.M))
    return out


def _island_reports(d):
    """Routing errors and timing of an island. routing_errors: nets that are not completely and
    legally routed, the island's port nets excepted (island_errors.txt, written by island_tcl;
    older runs: the summary's counts with the port-related categories subtracted, which can
    count a net twice). wns/whs: the island's own timing, out of context."""
    res = {}
    el = os.path.join(d, "island_errors.txt")
    rs = os.path.join(d, "route_status.rpt")
    if os.path.isfile(el):
        lines = [x.split("\t") for x in open(el).read().splitlines() if x.strip()]
        res["routing_errors"] = len({x[-1] for x in lines})
        res["routing_error_kinds"] = {k: sum(1 for x in lines if x[0] == k) for k in {x[0] for x in lines}}
    elif os.path.isfile(rs):
        txt = open(rs).read()

        def count(what):
            m = re.search(r"# of nets with %s\.+ :\s+(\d+)" % what, txt)
            return int(m.group(1)) if m else 0

        if re.search(r"# of nets with routing errors", txt):
            res["routing_errors"] = max(
                count("resource conflicts"),
                count("routing errors") - count("antennas/islands") - count("some unplaced pins"),
            )
        else:
            res["routing_errors"] = None
    res.update(timing_summary(os.path.join(d, "timing_summary.rpt")))
    return res


def timing_summary(path):
    """WNS / WHS (ns) and failing endpoint counts from report_timing_summary, {} if missing."""
    if not os.path.isfile(path):
        return {}
    t = open(path, errors="ignore").read()
    t = t[t.find("Design Timing Summary"):]
    m = re.search(r"WNS\(ns\).*?\n[- ]+\n\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\S+)", t, re.S)
    if not m:
        return {}
    f = lambda v: None if v in ("NA", "inf") else float(v)
    return {"wns": f(m.group(1)), "setup_failing": int(m.group(2)), "whs": f(m.group(3)), "hold_failing": int(m.group(4))}


def _done(res, stamps, out_dir, t_total):
    res["stamps"] = stamps
    res["total_s"] = time.time() - t_total
    with open(os.path.join(out_dir, "rwislands_zynq.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res
