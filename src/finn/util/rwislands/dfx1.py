# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single reconfigurable partition (islands="dfx"): the whole accelerator is one island, a DFX
reconfigurable module in the accelerator cell of a pre-implemented shell.

  static (once per shell, cached in <shell lib>/../dfx/<key>):
      shell_routed.dcp + grey box in the accelerator cell, the cell reconfigurable in a pblock
      over the island region -> place, route, lock -> static_routed.dcp, the full bitstream
      (static_full.bit / .pdi); the cell a black box again in static_routed.dcp
  per model (the only part a model build pays for):
      node synthesis (rwislands.flow.synthesize) -> link the accelerator netlist -> open static_routed.dcp,
      read the netlist into the cell -> opt, place, phys_opt, route -> partial bitstream

Purpose: place-and-route time of a model as a function of its size without any shell cost in
the measurement (tests/benchmark/pnr_scaling): no step of the model build touches the static
design other than loading its locked checkpoint. Every step is stamped (STAMP lines in rm.log).
"""

import hashlib
import json
import os
import re
import time

from finn.util.dynarapid.shell import CORE_MODULE
from finn.util.dynarapid.tools import run_vivado, vivado_version
from finn.util.rwislands.device import load_device, load_laguna, pblock_ranges
from finn.util.rwislands.netlist import TOP_MODULE, island_verilog, top_verilog
from finn.util.rwislands.overlay import boundary_ports, grey_box
from finn.util.rwislands.profiles import profile

DFX1_VERSION = 5

# Versal parts: the reconfigurable partition's pblock as clock regions (the shell's CIPS sits in
# the PMC / PS corner; the partition takes the programmable logic of every other clock region)
VERSAL_RP_REGION = {
    # V80 (3 SLRs, fabric in clock regions X1..X9 x Y1..Y10; the shell in X1Y1:X1Y3 next to the PS)
    "xcv80-lsva4737-2mhp-e-s": ["CLOCKREGION_X2Y1:CLOCKREGION_X9Y10", "CLOCKREGION_X1Y4:CLOCKREGION_X1Y10"],
}


def is_versal_part(part):
    from finn.util.basic import is_versal

    return is_versal(part.lower())


def rp_fit():
    """FINN_RWI_RP_FIT=<utilization, e.g. 0.5> (opt-in, unset / 0: the partition spans the whole
    island region). The partition is sized to the module: the smallest rectangle of a fixed ladder
    (fit_rect) next to the shell that holds the module's synthesized resources at this LUT / FF
    utilization. Every rectangle is its own static design (cached, own key through its ranges);
    place, route and the partial bitstream of a small module then cost what a small partition
    costs, not what the device costs. The module is implemented in the partition's abstract
    shell (FINN_RWI_RP_ABSTRACT=0: in the full static checkpoint)."""
    v = os.environ.get("FINN_RWI_RP_FIT", "").strip()
    return float(v) if v else 0.0


# the ladder of fit_rect: widths in tile columns (growing away from the shell), heights in rows
# around the shell's middle (multiples of the 60-row clock regions of UltraScale+)
FIT_WIDTHS = (6, 8, 12, 16, 24, 32, 48, 64, 80)
FIT_CR_ROWS = 60


def fit_rect(part, dev, need, fit):
    """(rectangle (x0, x1, y0, y1), its capacity, index in the ladder) of the smallest ladder
    rectangle holding `need` ({"lut", "ff", "lutram", "bram", "dsp", "uram"}), None if none does
    (then the whole island region). First rectangle of the island region only (next to the
    shell, one SLR)."""
    from finn.util.rwislands.device import capacity
    from finn.util.rwislands.flow import island_region

    X0, X1, Y0, Y1 = island_region(part, dev)[0][0]
    mid = (Y0 + Y1 + 1) // 2
    spans = []
    lo = hi = mid - mid % FIT_CR_ROWS
    hi += FIT_CR_ROWS - 1
    while True:
        spans.append((max(lo, Y0), min(hi, Y1)))
        if lo <= Y0 and hi >= Y1:
            break
        if lo > Y0:
            lo -= FIT_CR_ROWS
        if len(spans) % 2 == 0 and hi < Y1:
            hi += FIT_CR_ROWS
        elif lo <= Y0:
            hi += FIT_CR_ROWS
    cands = []
    for y0, y1 in spans:
        for w in FIT_WIDTHS + (X1 - X0 + 1,):
            if w > X1 - X0 + 1:
                continue
            rect = (X1 - w + 1, X1, y0, y1)
            cap = capacity(dev.sites_in(*rect))
            ok = (need.get("lut", 0) <= fit * 8 * cap["slice"] and need.get("ff", 0) <= fit * 16 * cap["slice"]
                  and need.get("lutram", 0) <= fit * 8 * cap["slicem"] and 1.25 * need.get("bram", 0) <= cap["bram"]
                  and 1.25 * need.get("dsp", 0) <= cap["dsp"] and need.get("uram", 0) <= cap["uram"]
                  # the partition pins are placed one per slice (place_greybox)
                  and need.get("pins", 0) + 128 <= cap["slice"])
            if ok:
                cands.append((cap["slice"], w * (y1 - y0 + 1), rect, cap))
    if not cands:
        return None
    _, _, rect, cap = min(cands)
    return rect, cap


def rp_ranges(part, dev=None, need=None):
    """pblock ranges of the reconfigurable partition: every site of the island region (the
    rectangles next to the shell, rwislands.flow.island_region), plus the SLR crossings between
    its rectangles. With rp_fit() and the module's resources (need): the sites of fit_rect."""
    if part.lower() in VERSAL_RP_REGION:
        return list(VERSAL_RP_REGION[part.lower()])
    from finn.util.rwislands.flow import island_region

    dev = dev or load_device(part)
    if rp_fit() and need is not None:
        fr = fit_rect(part, dev, need, rp_fit())
        if fr is not None:
            return pblock_ranges(dev.sites_in(*fr[0]))
    region, first = island_region(part, dev)
    rects = list(region) + list(first)
    sites = [s for r in rects for s in dev.sites_in(*r)]
    lag = [s for s in load_laguna(part) if any(x0 <= s.x <= x1 and y0 <= s.y <= y1 for x0, x1, y0, y1 in rects)]
    return pblock_ranges(sites) + pblock_ranges(lag)


def static_margin():
    """FINN_RWI_STATIC_MARGIN=<ns> (opt-in static variant, unset / 0: the default static design).

    The grey box drives every partition output with a constant, and Vivado's timer propagates it:
    a static path through logic that a partition output also feeds (the IODMA register slices'
    clock enables behind the shell reset, V80) is not timed in the static build, and it is locked
    unseen. With a module (or the black box) in the partition the path is timed: on the V80 at
    300 MHz every model then failed at the same -0.368 ns on a static path. The variant: the grey
    box outputs are driven by an unclocked register during the static build, so those paths are
    timed; place / route / phys_opt run with <ns> extra setup uncertainty on the kernel clock; after
    place_design the shell's fabric placement and routing are unlocked and the nets of the static
    paths below the margin unrouted (re-routed; the post-route phys_opt_design may move cells); the uncertainty (before the reports) and the
    constant grey box outputs (before the bitstream) are restored, nothing is left in the locked
    checkpoint but the re-implemented static logic (static_timing_bb.rpt: its timing). The
    partition (pblock, ports, grey box placement) is that of the default; only static logic moves.
    Returns the margin in ns (0.0 = default)."""
    v = os.environ.get("FINN_RWI_STATIC_MARGIN", "").strip()
    return float(v) if v else 0.0


STATIC_MARGIN_VERSION = 5  # (1, 2: shell unlocked before place_design, never finished; 3, 4: every
# net of the paths below the margin / below MARGIN_TARGET re-routed, hung on shell38d26fc40d7b)
MARGIN_TARGET = 0.15  # ns at the nominal clock: static paths below it are re-routed


def static_variant(margin=None):
    """Name of the static variant ("" = default), e.g. "margin0.3"."""
    margin = static_margin() if margin is None else margin
    return "margin%g" % margin if margin else ""


def static_key(shell_dir, part, ranges, margin=0.0):
    sig = {"version": DFX1_VERSION, "vivado": vivado_version(), "shell": os.path.basename(shell_dir), "part": part,
           "ranges": ranges}
    if margin:
        # (only in the variant's key: the default keys stay those of the existing static designs)
        sig["static_margin"] = [margin, STATIC_MARGIN_VERSION]
    return "dfx" + hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]


# the grey box's cells next to the shell: they pull the partition pins (and with them the model's
# first / last registers) to the shell side of the partition. Left to the placer they end up
# anywhere in a partition that spans the device.
_PLACE_GREYBOX = r"""
proc site_xy {s} { regexp {X(\d+)Y(\d+)} $s - x y; list $x $y }
proc place_greybox {rp pb ref} {
    set t0 [clock milliseconds]
    set xs {}; set ys {}
    foreach s [get_sites -quiet -of [get_pblocks $ref] -filter {SITE_TYPE =~ SLICE*}] {
        lassign [site_xy $s] x y; lappend xs $x; lappend ys $y
    }
    if {![llength $xs]} { puts "place_greybox: no reference sites, cells left to the placer"; return }
    set xs [lsort -integer $xs]; set ys [lsort -integer $ys]
    set bx0 [lindex $xs 0]; set bx1 [lindex $xs end]; set by0 [lindex $ys 0]; set by1 [lindex $ys end]
    set dist {}
    foreach s [get_sites -of [get_pblocks $pb] -filter {SITE_TYPE =~ SLICE* && IS_USED == 0}] {
        lassign [site_xy $s] x y
        set dx [expr {$x < $bx0 ? $bx0 - $x : ($x > $bx1 ? $x - $bx1 : 0)}]
        set dy [expr {$y < $by0 ? $by0 - $y : ($y > $by1 ? $y - $by1 : 0)}]
        lappend dist [list $s [expr {$dx + $dy}]]
    }
    set order {}
    foreach e [lsort -integer -index 1 $dist] { lappend order [lindex $e 0] }
    set luts [get_cells -quiet -hier -filter "NAME =~ $rp/gb_* && REF_NAME == LUT1"]
    # one cell per slice (8 per slice put ~1800 partition pins into ~230 adjacent slices, and a
    # model's boundary nets then did not route there: 493 node overlaps left), each in the free
    # slice nearest to the static cell it talks to: among the slices next to the shell region the
    # pin of a bit otherwise lands anywhere along its edge, and the locked static part of that
    # net alone (3.9 ns measured for an IODMA data bit) then bounds every model's clock
    set ncand [expr {min([llength $order], 8 * [llength $luts] + 64)}]
    set cand {}
    foreach s [lrange $order 0 [expr {$ncand - 1}]] { lassign [site_xy $s] x y; lappend cand $s $x $y }
    set todo {}
    foreach l $luts {
        set pin [get_pins -quiet -of $l -filter {REF_PIN_NAME == I0}]
        set net [get_nets -quiet -of $pin]
        set dir OUT
        if {![llength $net] || [get_property TYPE $net] ne "SIGNAL"} {
            set net [get_nets -quiet -of [get_pins -quiet -of $l -filter {REF_PIN_NAME == O}]]
            set dir IN
        }
        set loc ""
        if {[llength $net]} {
            foreach c [get_cells -quiet -of [get_pins -quiet -leaf -of $net -filter "DIRECTION == $dir"]] {
                if {$c ne $l && [get_property LOC $c] ne "" && [regexp {X(\d+)Y(\d+)} [get_property LOC $c] - px py]} {
                    set loc [list $px $py]; break
                }
            }
        }
        lappend todo [list $l $loc]
    }
    set pairs {}
    set used [dict create]
    set far 0
    foreach e $todo {
        lassign $e l loc
        set best ""; set bd 1000000
        if {$loc ne ""} {
            lassign $loc px py
            foreach {s x y} $cand {
                set d [expr {abs($x - $px) + abs($y - $py)}]
                if {$d < $bd && ![dict exists $used $s]} { set bd $d; set best $s }
            }
        } else {
            incr far
            foreach {s x y} $cand { if {![dict exists $used $s]} { set best $s; break } }
        }
        dict set used $best 1
        lappend pairs $l $best/A6LUT
    }
    puts "place_greybox: [llength $luts] cells, $far without a placed static partner"
    set i 0
    set order {}
    foreach {s x y} $cand { if {![dict exists $used $s]} { lappend order $s } }
    set ff [get_cells -quiet $rp/gb_clk]
    if {[llength $ff]} { lappend pairs $ff [lindex $order [expr {$i + 1}]]/AFF }
    place_cell $pairs
    puts "placed [expr {[llength $pairs] / 2}] grey-box cells in [expr {([clock milliseconds] - $t0) / 1000.0}] s"
}
"""

_HDR = [
    "set t0 [clock milliseconds]",
    'proc stamp {n} {global t0; puts "STAMP $n [expr ([clock milliseconds] - $t0) / 1000.0]"}',
]


def _bitstream_cmd(part, path, cell=None):
    """Full (cell None) or partial bitstream command of the part's family."""
    if is_versal_part(part):
        return "write_device_image -force %s%s.pdi" % ("-cell %s " % cell if cell else "-no_partial_pdifile ", path)
    return "write_bitstream -force %s%s.bit" % ("-cell %s " % cell if cell else "-no_partial_bitfile ", path)


# static_margin(): before place_design. $rp = the partition cell, $kclk = the kernel clock net
_MARGIN_PRE = r"""
proc margin_pre {rp kclk m} {
    set t0 [clock milliseconds]
    # grey box outputs (LUT1 INIT 0 on a constant) driven by an unclocked register instead: not a
    # constant any more, so the timer sees the static logic behind them, and no path starts there.
    # (No timing exception: none can be removed again, and the checkpoint would keep it)
    set outs [get_cells -quiet -hier -filter "NAME =~ $rp/gb_* && REF_NAME == LUT1 && INIT == 2'h0"]
    set_property DONT_TOUCH 0 [get_cells -quiet $rp/gb_*]
    set gnd [get_nets -of [get_pins $rp/gb_clk/CE]]
    create_cell -reference FDCE $rp/gb_src
    connect_net -hier -net $gnd -objects [get_pins [list $rp/gb_src/C $rp/gb_src/CE $rp/gb_src/CLR $rp/gb_src/D]]
    set qn [create_net $rp/gb_q]
    connect_net -hier -net $qn -objects [get_pins $rp/gb_src/Q]
    set ip [get_pins -of $outs -filter {REF_PIN_NAME == I0}]
    disconnect_net -objects $ip
    connect_net -hier -net $qn -objects $ip
    set_property INIT 2'h2 $outs
    set clk [get_clocks -of_objects $kclk]
    set_clock_uncertainty -setup $m $clk
    puts "STATIC_MARGIN pre: [llength $outs] grey-box outputs, +$m ns on $clk, [expr {([clock milliseconds] - $t0) / 1000.0}] s"
    return [list $outs $clk]
}
# after place_design (the shell placed as locked, the kernel clock placed for the partition): the
# shell's fabric cells (not the PS, NoC, clock buffers, BRAMs, macros: IS_BEL_FIXED 0 on a LUT6_2
# fails, Vivado 12-1405) and routes are unlocked, for the post-route phys_opt_design; the nets of
# every static path below <target> ns at the nominal clock are unrouted (the router keeps routed
# ones, and routes these with the margin). (Shell unlocked before place_design: the placer moved
# its cells, CE pins became unroutable, the router hung in "Verifying routed nets"; the whole shell
# unrouted: the same; every path below the margin (shell38d26fc40d7b: 188 nets): three smartconnect
# CE / WE nets unroutable, the same hang)
proc margin_unroute {rp m target} {
    set t0 [clock milliseconds]
    set sc [get_cells -quiet -hier -filter "IS_PRIMITIVE && NAME !~ $rp/* && IS_LOC_FIXED && PRIMITIVE_LEVEL == LEAF && (PRIMITIVE_GROUP == CLB || PRIMITIVE_GROUP == REGISTER)"]
    set_property IS_BEL_FIXED 0 $sc
    set_property IS_LOC_FIXED 0 $sc
    set sn [get_nets -quiet -hier -filter "TYPE == SIGNAL && IS_ROUTE_FIXED"]
    set_property IS_ROUTE_FIXED 0 $sn
    puts "STATIC_MARGIN unlock: [llength $sc] static cells, [llength $sn] nets"
    set p [get_timing_paths -quiet -setup -max_paths 20000 -nworst 1 -slack_lesser_than [expr {$target - $m}]]
    set n [get_nets -quiet -of $p -filter {TYPE == SIGNAL && ROUTE_STATUS != UNROUTED}]
    # high-fanout clock enables / write enables stay routed unless a path through them fails at the
    # nominal clock: re-routed in the static design, one of them may not route again (smartconnect
    # r_shelf, shell38d26fc40d7b: "Unroutable connection ... CKEN", the router then hangs)
    set bad [dict create]
    foreach net [get_nets -quiet -of [get_timing_paths -quiet -setup -max_paths 20000 -nworst 1 -slack_lesser_than [expr {-$m}]]] {
        dict set bad $net 1
    }
    set keep {}
    set held {}
    foreach net $n {
        if {![dict exists $bad $net] && [get_property FLAT_PIN_COUNT $net] > 33 &&
            [llength [get_pins -quiet -leaf -of $net -filter {REF_PIN_NAME == CE || REF_PIN_NAME == WE}]]} {
            lappend held $net
        } else {
            lappend keep $net
        }
    }
    if {[llength $keep]} { route_design -unroute -nets $keep }
    puts "STATIC_MARGIN unroute: [llength $p] paths below $target ns, [llength $keep] nets unrouted, [llength $held] enable nets kept: $held, [expr {([clock milliseconds] - $t0) / 1000.0}] s"
}
# after the last route: the nominal clock (the reports then show the static design's own margin,
# with the grey box outputs still live)
proc margin_clock {state} {
    set_clock_uncertainty -setup 0 [lindex $state 1]
}
# before the bitstream: the grey box outputs constant low again, as in the default (the unclocked
# register and its net stay inside the partition and leave with the grey box at update_design)
proc margin_greybox {rp state} {
    set_property INIT 2'h0 [lindex $state 0]
    set_property DONT_TOUCH 1 [get_cells -quiet $rp/gb_*]
    puts "STATIC_MARGIN grey box restored"
}
"""


def static_tcl(shell_dir, part, odir, ranges, ports, threads=16, margin=0.0):
    rp = open(os.path.join(shell_dir, "rp_cell.txt")).read().strip()
    versal = is_versal_part(part)
    t = ["set_param general.maxThreads %d" % threads] + _HDR + [
        "read_verilog %s/greybox.v" % odir,
        "synth_design -top %s -part %s -mode out_of_context" % (CORE_MODULE, part),
        "write_checkpoint -force %s/greybox.dcp" % odir,
        "close_design",
        "stamp synth_greybox",
        "open_checkpoint %s/shell_routed.dcp" % shell_dir,
        "stamp open_shell",
        "read_checkpoint -cell %s %s/greybox.dcp" % (rp, odir),
        "stamp read_greybox",
        "set c [get_cells %s]" % rp,
        "set_property HD.RECONFIGURABLE 1 $c",
        "create_pblock pb_rm",
        "resize_pblock pb_rm -add {%s}" % " ".join(ranges),
        "add_cells_to_pblock pb_rm $c",
        "set_property SNAPPING_MODE ON [get_pblocks pb_rm]",
        "stamp partition",
    ]
    t += [_PLACE_GREYBOX, "place_greybox %s pb_rm pb_shell" % rp, "stamp place_greybox"]
    if not versal:
        t += [
            "set_property IS_ROUTE_FIXED 0 [get_nets -hier -quiet -filter {TYPE == POWER || TYPE == GROUND}]",
            # the shell's locked kernel clock spans only the clock regions of its old loads: unrouted
            # before placement, re-routed under DFX rules (rwislands.overlay.static_tcl)
            "set kbuf [get_cells -hier -filter {REF_NAME =~ BUFG* && NAME =~ *clk_kernel*}]",
            "set kclk [get_nets -of [get_pins -of $kbuf -filter {DIRECTION == OUT}]]",
            "set_property IS_ROUTE_FIXED 0 $kclk",
            "route_design -unroute -nets $kclk",
        ]
    else:
        t += [
            "set_property IS_ROUTE_FIXED 0 [get_nets -hier -quiet -filter {TYPE == POWER || TYPE == GROUND}]",
            # the kernel clock (the partition's clock pin) gets loads in every clock region of the
            # partition: its locked shell routing is released
            "set kclk [get_nets -segments -top_net_of_hierarchical_group [get_nets -of [get_pins %s/clk]]]" % rp,
            "set_property IS_ROUTE_FIXED 0 $kclk",
            "route_design -unroute -nets $kclk",
        ]
    m = []  # (static_margin(): the variant's extra steps; empty for the default)
    if margin:
        m = [_MARGIN_PRE, "set mstate [margin_pre %s $kclk %g]" % (rp, margin), "stamp margin_pre"]
    t += m + ["place_design", "stamp place"]
    if margin:
        t += ["margin_unroute %s %g %g" % (rp, margin, MARGIN_TARGET), "stamp margin_unroute"]
    t += ["route_design", "stamp route"]
    if margin:
        t += ["phys_opt_design", "stamp phys_opt_routed", "margin_clock $mstate"]
    t += [
        "report_route_status -file %s/static_route.rpt" % odir,
        "report_timing_summary -file %s/static_timing.rpt" % odir,
        "report_drc -ruledeck default -file %s/static_drc.rpt" % odir,
    ]
    if margin:
        t += ["margin_greybox %s $mstate" % rp]
    t += [
        # the full configuration with the grey box (programmed once; every model then as a partial)
        _bitstream_cmd(part, "%s/static_full" % odir),
        "stamp bitstream",
        # the grey box leaves before the static design is locked: locked with it, its GND / VCC /
        # clock routing stays in the partition (and in the abstract shell) as fixed static routing,
        # on the sites a model then uses (VGG10 0.25x: route_design ended with 496 node overlaps)
        "update_design -cell %s -black_box" % rp,
    ]
    if margin:
        # the static design as every model build sees it (partition a black box: nothing masked)
        t += ["report_timing_summary -file %s/static_timing_bb.rpt" % odir, "stamp report_bb"]
    t += [
        "lock_design -level routing",
        "write_checkpoint -force %s/static_routed.dcp" % odir,
        "stamp write",
    ]
    return "\n".join(t) + "\n", rp


def build_static(shell_dir, part, lib, threads=16, dev=None, need=None):
    """The static design of a shell with its single reconfigurable partition (cached in
    lib/<key>). Returns (dir, info); info["status"]: cached | built | static_failed.
    FINN_RWI_STATIC_MARGIN: the margin variant (static_margin), its own key."""
    import fcntl

    ranges = rp_ranges(part, dev, need)
    margin = static_margin()
    key = static_key(shell_dir, part, ranges, margin)
    odir = os.path.join(lib, key)
    os.makedirs(lib, exist_ok=True)
    with open(os.path.join(lib, key + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info_f = os.path.join(odir, "static.json")
        if os.path.isfile(info_f) and os.path.isfile(os.path.join(odir, "static_routed.dcp")):
            info = json.load(open(info_f))
            info["status"] = "cached"
            info["static_s"] = 0.0
            return odir, info
        os.makedirs(odir, exist_ok=True)
        ports = json.load(open(os.path.join(shell_dir, "ports.json")))
        with open(os.path.join(odir, "greybox.v"), "w") as f:
            f.write(grey_box(CORE_MODULE, ["input clk", "input rst"] + boundary_ports(ports)[0]) + "\n")
        tcl, rp = static_tcl(shell_dir, part, odir, ranges, ports, threads, margin)
        if rp_fit() and need is not None:
            # the partition's abstract shell: the static logic and routing a module build needs
            tcl += "write_abstract_shell -force -cell %s %s/abstract_shell.dcp\nstamp abstract\n" % (rp, odir)
        with open(os.path.join(odir, "static.tcl"), "w") as f:
            f.write(tcl)
        rc, sec = run_vivado(os.path.join(odir, "static.tcl"), os.path.join(odir, "static.log"), odir)
        log = open(os.path.join(odir, "static.log"), errors="ignore").read()
        info = {"key": key, "rp": rp, "rc": rc, "static_s": sec, "built_s": sec,
                "stamps": {k: float(v) for k, v in re.findall(r"^STAMP (\w+) ([\d.]+)", log, re.M)}}
        if margin:
            info.update(variant=static_variant(margin), margin_ns=margin, margin_version=STATIC_MARGIN_VERSION)
        ext = ".pdi" if is_versal_part(part) else ".bit"
        ok = rc == 0 and all(os.path.isfile(os.path.join(odir, f)) for f in ("static_routed.dcp", "static_full" + ext))
        info["status"] = "built" if ok else "static_failed"
        info["full_bitfile"] = os.path.join(odir, "static_full" + ext)
        if ok:
            json.dump(info, open(info_f, "w"), indent=1)
        return odir, info


def static_dcp(static_dir):
    """The checkpoint a module is implemented in: the partition's abstract shell where the static
    design has one (fitted partitions, rp_fit) and FINN_RWI_RP_ABSTRACT is not 0."""
    a = os.path.join(static_dir, "abstract_shell.dcp")
    if os.path.isfile(a) and os.environ.get("FINN_RWI_RP_ABSTRACT", "1") != "0":
        return a
    return os.path.join(static_dir, "static_routed.dcp")


def rm_tcl(d, files, part, static_dir, rp, steps, threads):
    """Link the accelerator netlist, implement it in the locked static design, partial bitstream."""
    cell = rp
    t = ["set_param general.maxThreads %d" % threads] + _HDR + [
        "read_verilog [list %s/top.v %s/island_0.v]" % (d, d),
    ]
    t += ["read_checkpoint %s" % f for f in files]
    t += [
        "if {[catch {link_design -top %s -part %s -mode out_of_context} err]} {" % (TOP_MODULE, part),
        "    if {[catch {current_design}] || [llength [get_cells -quiet -hier -filter {IS_BLACKBOX}]] > 0} {error $err}",
        "}",
        "write_checkpoint -force %s/rm_synth.dcp" % d,
        "close_design",
        "stamp link",
        # the locked static design with the partition as a black box. (Not the partition's abstract
        # shell: there the boundary nets between the shell's cells and the module could not be
        # routed, route_design ended with ~500 node overlaps inside the shell's region on the U55C;
        # for a partition of this size the abstract shell is hardly smaller anyway)
        "open_checkpoint %s" % static_dcp(static_dir),
        "stamp open_static",
        "read_checkpoint -cell %s %s/rm_synth.dcp" % (cell, d),
        "stamp read_rm",
        "set rq [get_cells -quiet %s/island_*/rst_q0_reg]" % cell,
        "if {[llength $rq]} {set_multicycle_path -setup 3 -end -to $rq; set_multicycle_path -hold 2 -end -to $rq}",
        # a large module's reset has enough loads for opt_design to put it on a global buffer, which
        # the partition's pblock does not range (DRC HDPR-18, VGG10 from 1x on): it stays on fabric
        "set rn [get_nets -quiet %s/island_*/rst_q1]" % cell,
        "if {[llength $rn]} {set_property CLOCK_BUFFER_TYPE NONE $rn}",
        # the same for any other high-fanout control net of the module (weight-stream enables of a
        # wide MVAU: Opt 31-129 inserted two BUFGs, then HDPR-18). No effect where there is none
        "catch {set hf [get_nets -quiet -hier -top_net_of_hierarchical_group -filter "
        "{NAME =~ %s/* && TYPE == SIGNAL && FLAT_PIN_COUNT >= 5000}]; "
        'puts "DFX1 hf_nets [llength $hf]"; '
        "if {[llength $hf]} {set_property CLOCK_BUFFER_TYPE NONE $hf}}" % cell,
        # and for a control net that only becomes high-fanout inside opt_design: synthesis leaves it
        # behind a few inverters of some thousand loads each, opt_design pushes the inverters into the
        # loads and then buffers the merged net (wide sliding window: 7 inverters, 29487 loads)
        "catch {set hi [get_nets -quiet -hier -top_net_of_hierarchical_group -filter "
        "{NAME =~ %s/* && TYPE == SIGNAL && FLAT_PIN_COUNT >= 1000}]; "
        "set iv [get_cells -quiet -of [get_pins -quiet -leaf -of $hi -filter {DIRECTION == OUT}] "
        "-filter {REF_NAME == LUT1}]; set un {}; "
        "if {[llength $iv]} {set un [get_nets -quiet -segments [get_nets -quiet -of "
        "[get_pins -quiet -of $iv -filter {DIRECTION == IN}]]]}; "
        'puts "DFX1 hf_inv_nets [llength $un]"; '
        "if {[llength $un]} {set_property CLOCK_BUFFER_TYPE NONE $un}}" % cell,
        # what the model build may change: nothing outside the partition
        'puts "DFX1 static_cells [llength [get_cells -quiet -hier -filter "IS_PRIMITIVE && NAME !~ %s/*"]]"' % cell,
        'puts "DFX1 rm_cells [llength [get_cells -quiet -hier -filter "IS_PRIMITIVE && NAME =~ %s/*"]]"' % cell,
        steps["opt"], "stamp opt",
        steps["place"], "stamp place",
        steps["phys_opt"], "stamp phys_opt",
        steps["route"], "stamp route",
        "report_route_status -file %s/route_status.rpt" % d,
        "report_timing_summary -file %s/timing_summary.rpt" % d,
    ] + ([
        # (static design variant: the module's own worst path too - with the static design's margin
        # the overall worst path of a small module can still be a static one)
        "report_timing -setup -max_paths 1 -nworst 1 -cells [get_cells %s] -file %s/module_timing.rpt" % (cell, d),
    ] if static_margin() else []) + [
        "report_utilization -file %s/utilization.rpt -cells [get_cells %s]" % (d, cell),
        "report_utilization -hierarchical -hierarchical_depth 4 -format xml -file %s/synth_report.xml" % d,
        "stamp reports",
        _bitstream_cmd(part, "%s/rm_partial" % d, cell),
        "stamp bitstream",
        "write_checkpoint -force -cell %s %s/rm_routed.dcp" % (cell, d),
        "stamp write",
    ]
    return "\n".join(t) + "\n"


def util_summary(rpt):
    """{"lut", "ff", "bram", "dsp", "uram"} of a report_utilization text report."""
    if not os.path.isfile(rpt):
        return {}
    txt = open(rpt, errors="ignore").read()
    out = {}
    for key, pat in (("lut", r"\|\s*(?:CLB LUTs|LUTs|Slice LUTs)\*?\s*\|\s*(\d+)"), ("ff", r"\|\s*(?:CLB Registers|Registers|Slice Registers)\s*\|\s*(\d+)"),
                     ("bram", r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)"), ("dsp", r"\|\s*DSPs?(?: Slices)?\s*\|\s*(\d+)"),
                     ("uram", r"\|\s*URAM\s*\|\s*(\d+)")):
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def dfx1_build(accel, g, dcps, synth, dev, work, part, shell_dir, shell_lib, out_dir, cpus, res, stamps, stamp, done):
    """Model build in the single reconfigurable partition (called by rw_islands_zynq_build after
    the shell and the node synthesis). res["dfx"]: the per-step times (s) of this model's own
    implementation; res["static"]: the cached static design (its build time is not part of them)."""
    from finn.util.rwislands.flow import timing_summary

    t0 = time.time()
    need = None
    if rp_fit():
        need = {}
        for n in accel.graph.node:
            for k, v in (synth[dcps[n.name]].get("util") or {}).items():
                need[k] = need.get(k, 0.0) + v
        _, bi, bo = boundary_ports(json.load(open(os.path.join(shell_dir, "ports.json"))))
        need["pins"] = float(sum(w for _, w in bi + bo) + 2)
        fr = fit_rect(part, dev, need, rp_fit()) if part.lower() not in VERSAL_RP_REGION else None
        res["rp_fit"] = {"fit": rp_fit(), "need": need, "rect": fr[0] if fr else None, "capacity": fr[1] if fr else None}
    sdir, sinfo = build_static(shell_dir, part, os.path.join(os.path.dirname(shell_dir), "dfx"),
                               threads=max(1, min(16, cpus)), dev=dev, need=need)
    res["static"] = sinfo
    res["static_dcp"] = os.path.basename(static_dcp(sdir))
    res["static_s"] = time.time() - t0
    stamp("static")
    if sinfo["status"] not in ("built", "cached"):
        res["status"] = "static_failed"
        return done()
    names = [n.name for n in accel.graph.node]
    d = os.path.join(work, "rm")
    os.makedirs(d, exist_ok=True)
    top = top_verilog(g, {"island_0": names})
    top = re.sub(r"\(\* black_box \*\)\nmodule island_0 \(.*?\);\nendmodule\n", "", top, flags=re.S)
    with open(os.path.join(d, "top.v"), "w") as f:
        f.write(top)
    with open(os.path.join(d, "island_0.v"), "w") as f:
        f.write(island_verilog("island_0", g, names, dcps, regslices=False))
    synth_dir = os.path.join(work, "synth")
    files = [os.path.join(synth_dir, dc + "_synth.dcp") for dc in sorted(set(dcps.values()))]
    steps = profile(part)
    threads = int(os.environ.get("FINN_RWI_PNR_THREADS", max(1, min(8, cpus))))
    tcl = os.path.join(d, "rm.tcl")
    with open(tcl, "w") as f:
        f.write(rm_tcl(d, files, part, sdir, sinfo["rp"], steps, threads))
    log = os.path.join(d, "rm.log")
    timeout = os.environ.get("FINN_RWI_RM_TIMEOUT")
    rc, sec = run_vivado(tcl, log, d, timeout=float(timeout) if timeout else None)
    stamp("rm")
    txt = open(log, errors="ignore").read()
    st = {k: float(v) for k, v in re.findall(r"^STAMP (\w+) ([\d.]+)", txt, re.M)}
    order = ["link", "open_static", "read_rm", "opt", "place", "phys_opt", "route", "reports", "bitstream", "write"]
    step_s, prev = {}, 0.0
    for k in order:
        if k in st:
            step_s[k] = round(st[k] - prev, 1)
            prev = st[k]
    ext = ".pdi" if is_versal_part(part) else ".bit"
    partial = os.path.join(d, "rm_partial" + ext)
    res["dfx"] = {
        "rc": rc, "vivado_s": round(sec, 1), "threads": threads, "steps_s": step_s,
        "synth_wall_s": round(stamps.get("synth", 0.0), 1),
        "synth_cpu_s": round(sum(v.get("synth_s", 0.0) for v in synth.values()), 1),
        "static_cells": int((re.search(r"^DFX1 static_cells (\d+)", txt, re.M) or [0, -1])[1]),
        "rm_cells": int((re.search(r"^DFX1 rm_cells (\d+)", txt, re.M) or [0, -1])[1]),
        "util": util_summary(os.path.join(d, "utilization.rpt")),
        "partial": partial, "full_bitfile": sinfo.get("full_bitfile"),
        "timed_out": rc == -9,
    }
    res["timing_rpt"] = os.path.join(d, "timing_summary.rpt")
    res["utilization_xml"] = os.path.join(d, "synth_report.xml")
    res["timing"] = timing_summary(res["timing_rpt"])
    rs = os.path.join(d, "route_status.rpt")
    if os.path.isfile(rs):
        m = re.search(r"# of nets with routing errors\.+ :\s+(\d+)", open(rs).read())
        res["nets_with_routing_errors"] = int(m.group(1)) if m else None
    if rc != 0 or not os.path.isfile(partial):
        res["status"] = "rm_failed"
        return done()
    tm = res["timing"]
    bad = [k for k, v in (("routing", res.get("nets_with_routing_errors") != 0),
                          ("setup", tm.get("wns") is None or tm["wns"] < 0),
                          ("hold", tm.get("whs") is None or tm["whs"] < 0)) if v]
    res["partial_bitfiles"] = [partial]
    if bad:
        # (the bitstream exists and every step was timed: a point of the scaling curve, flagged)
        res.update(status="timing_failed", failed_checks=bad, bitfile_unusable=partial)
        return done()
    res.update(status="ok", bitfile=sinfo.get("full_bitfile"), hwh=None)
    return done()
