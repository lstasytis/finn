# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pre-implemented Zynq shell for the DynaRapid bitfile flow.

The regular ZynqBuild implements the shell (PS, AXI interconnect, SmartConnect, IODMAs)
together with the accelerator in one global Vivado run. Here the shell is implemented on
its own, once, and cached:

  * the whole accelerator (IODMAs and compute layers, placed and routed by DynaRapid) is
    one cell of the shell: during the shell implementation a placeholder (DONT_TOUCH, so
    no shell logic around it is optimized away), afterwards a black box with unrouted
    boundary nets. (DFX partitions were tried first: snapping excludes several full-height
    columns next to clocking/configuration columns on the xczu7ev, which leaves too few
    relocation sites for components with BRAMs.)
  * the IODMAs keep their block-design names (idma0, odma0, ...) as thin pass-through
    modules between the interconnects and the black box, so that the hardware handoff
    (.hwh) of the shell has the address map the FINN driver expects;
  * the shell logic lives next to the PS (below it and in a narrow strip beside its
    fabric interface; pblock with EXCLUDE_PLACEMENT and CONTAIN_ROUTING), the rest of the
    device is left to DynaRapid.

The shell only depends on the board, the clock and the widths of the IODMA memory-mapped
interfaces, so it is shared by all models with the same interfaces.

Filling it (read_checkpoint -cell with the DynaRapid-routed accelerator), routing the
boundary and clock nets and writing the bitstream is assemble_tcl().
"""

import hashlib
import json
import os
import shutil
import time

from finn.util.dynarapid.tools import run_vivado, vivado_version

CORE_MODULE = "finn_accel_core"
CORE_CELL = "accel"

# AXI signals exposed on the bridge interfaces (AXI4 / AXI4-Lite subsets of what the HLS
# IODMA drives; the others are tied off / left open)
_MASTER_SIGS = {
    "AW": ["ADDR", "LEN", "SIZE", "BURST", "LOCK", "CACHE", "PROT", "QOS"],
    "W": ["DATA", "STRB", "LAST"],
    "B": ["RESP"],
    "AR": ["ADDR", "LEN", "SIZE", "BURST", "LOCK", "CACHE", "PROT", "QOS"],
    "R": ["DATA", "RESP", "LAST"],
}
_SLAVE_SIGS = {
    "AW": ["ADDR"],
    "W": ["DATA", "STRB"],
    "B": ["RESP"],
    "AR": ["ADDR"],
    "R": ["DATA", "RESP"],
}

# DynaRapid map columns (after MapBuilderFPGA drops the columns below the PS) that are
# left to the shell, next to the PS fabric interface: the PS AXI pins enter the fabric
# through the INT column right of the PS
SHELL_STRIP_COLS = 3
# INT column of the first map column (the PS boundary) per part
PS_BOUNDARY_INT_X = {
    "xczu7ev-ffvc1156-2-e": 27,
    # first full-height column right of the PS (sites in all rows from here on)
    "xczu9eg-ffvb1156-2-e": 24,
}


# Vivado-only shell for Alveo parts (no Vitis platform; study of the island flow's link time):
# XDMA PCIe endpoint (host access: AXI-Lite master for the IODMA / compute-node control, AXI
# master for host DMA), the kernel clock from an MMCM on the XDMA clock, a SmartConnect from the
# IODMAs and the host DMA to on-chip memory (AXI BRAM controller) instead of HBM. Not
# XRT-compatible. Per part: PCIe block, pins (from the card's board files) and the shell's
# clock regions (around the PCIe block and its transceivers).
ALVEO_SHELL = {
    "xcu55c-fsvh2892-2L-e": {
        "pcie_blk_locn": "PCIE4C_X1Y1",
        "refclk_p": "AR15",
        "perst": "BF41",
        "perst_iostandard": "LVCMOS18",
        "shell_crs": "CLOCKREGION_X6Y0:CLOCKREGION_X7Y3",
        # kernel clock root in the middle of the island region: fixed when the shell is built, so
        # that the accelerator's clock loads (added at assembly) change the skew of the shell's
        # locked paths as little as possible
        "kernel_clock_root": "X3Y5",
        "mem_kb": 256,
    }
}


# Vivado-only shell for Versal cards (V80: no Vitis / SLASH platform, same role as ALVEO_SHELL):
# CIPS (PMC / PS; M_AXI_FPD as the control master, pl0_ref_clk as the kernel clock), a control
# SmartConnect to the bridges' AXI-Lite slaves, a SmartConnect from the IODMAs to on-chip memory
# (AXI BRAM controller) instead of HBM. Per part: the shell's clock regions (next to the PS).
VERSAL_SHELL = {
    "xcv80-lsva4737-2MHP-e-s": {
        "board_part": "xilinx.com:v80:part0:1.0",
        "shell_crs": "CLOCKREGION_X1Y1:CLOCKREGION_X1Y3",
        "mem_kb": 256,
    }
}


def versal_shell(part):
    """VERSAL_SHELL entry of a part (part names differ in case between FINN and Vivado)."""
    for k, v in VERSAL_SHELL.items():
        if k.lower() == part.lower():
            return v
    return None


def shell_key(board, part, clk_ns, ports, shell_x0=0, strip_cols=SHELL_STRIP_COLS):
    sig = {
        "board": board,
        "part": part,
        "clk_ns": clk_ns,
        "dmas": [
            {
                "id": d["id"],
                "in": [(c["name"], c["signals"]) for c in d["in"]],
                "out": [(c["name"], c["signals"]) for c in d["out"]],
            }
            for d in ports
        ],
        "version": 4,
        "bridge_slices": BRIDGE_SLICES,
        # 2: registered s_ready
        "bridge_slice_version": 2 if BRIDGE_SLICES else 0,
        "vivado": vivado_version(),
    }
    if part in ALVEO_SHELL:
        # (2: kernel-domain nets left unlocked for the assembly's hold fixing; 3: kernel clock root)
        sig["alveo_shell"] = dict(ALVEO_SHELL[part], shell_version=3)
    if versal_shell(part):
        sig["versal_shell"] = dict(versal_shell(part), shell_version=1)
    if shell_x0:
        # shell confined to INT columns [shell_x0, PS boundary + strip) (island flow), routing
        # contained there with the PS (contained=1)
        sig["shell_x0"] = shell_x0
        sig["contained"] = 1
        sig["strip_cols"] = strip_cols
    h = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]
    return "shell%s" % h


def _bus(w):
    return "[%d:0] " % (w - 1) if w > 1 else ""


def core_verilog(ports):
    """Placeholder with the DynaRapid top-level ports of the accelerator, used while the
    shell is implemented: every input feeds a register driving all outputs, so that no
    shell logic around it is optimized away. Turned into a black box afterwards."""
    decl = ["    input clk", "    input rst"]
    ins, outs = ["rst"], []
    for d in ports:
        for c in d["in"]:
            decl += [
                "    input %s%s" % (_bus(c["width"]), c["data"]),
                "    input %s" % c["valid"],
                "    output %s" % c["ready"],
            ]
            ins += [c["data"], c["valid"]]
            outs.append((c["ready"], 1))
        for c in d["out"]:
            decl += [
                "    output %s%s" % (_bus(c["width"]), c["data"]),
                "    output %s" % c["valid"],
                "    input %s" % c["ready"],
            ]
            ins.append(c["ready"])
            outs += [(c["data"], c["width"]), (c["valid"], 1)]
    body = [
        '    (* DONT_TOUCH = "true" *) reg p = 0;',
        "    always @(posedge clk) p <= ^{%s};" % ", ".join(ins),
    ]
    # one register per output bit: outputs sharing a driver would share their routing,
    # which is invalid once the placeholder is removed and they become separate nets
    for k, (o, w) in enumerate(outs):
        body += [
            '    (* DONT_TOUCH = "true" *) reg %sq%d = 0;' % (_bus(w), k),
            "    always @(posedge clk) q%d <= {%d{p}};" % (k, w),
            "    assign %s = q%d;" % (o, k),
        ]
    return '(* keep_hierarchy = "yes" *)\nmodule %s (\n%s\n);\n%s\nendmodule\n' % (
        CORE_MODULE,
        ",\n".join(decl),
        "\n".join(body),
    )


# register slice (2-entry skid buffer, as rwislands.regslice) on every channel between the
# shell's AXI interconnects and the accelerator core: the shell side of every boundary net is then
# a plain flip-flop of the bridge instead of a signal deep inside encrypted IP (SmartConnect, AXI
# interconnect), which RapidWright cannot follow, and the boundary is registered for timing
BRIDGE_SLICES = os.environ.get("FINN_RWI_BRIDGE_SLICES", "1") == "1"
BRIDGE_SLICE_MODULE = """module rwi_bridge_slice #(parameter W = 1) (
    input clk,
    input rst,
    input [W-1:0] s_data,
    input s_valid,
    output s_ready,
    output [W-1:0] m_data,
    output m_valid,
    input m_ready
);
    // two-entry register slice; s_ready comes straight from a register (no reset or other logic
    // behind it: a combinational ~v1 & rst crossed two SLRs to a far DMA island, 6.7 ns)
    reg [W-1:0] d0, d1;
    reg v0 = 1'b0, v1 = 1'b0, rdy = 1'b0;
    wire take = !v0 || m_ready;
    wire acc = s_valid && rdy;
    assign s_ready = rdy;
    assign m_valid = v0;
    assign m_data = d0;
    always @(posedge clk) begin
        if (!rst) begin
            v0 <= 1'b0;
            v1 <= 1'b0;
            rdy <= 1'b0;
        end else begin
            if (take) begin
                if (v1) begin
                    d0 <= d1;
                    v0 <= 1'b1;
                end else begin
                    d0 <= s_data;
                    v0 <= acc;
                end
            end else if (acc) begin
                d1 <= s_data;
            end
            v1 <= take ? 1'b0 : (v1 | acc);
            rdy <= !(take ? 1'b0 : (v1 | acc));
        end
    end
endmodule
"""


def bridge_verilog(d):
    """Pass-through module named after the IODMA: AXI interfaces towards the interconnects,
    the packed elastic channels towards the accelerator core (ports core_<name>)."""
    chans = {}
    for c in d["in"] + d["out"]:
        chans[c["name"]] = c
    # IODMAs: AXI master + AXI-Lite control; compute nodes: only an AXI-Lite slave
    master = [c["name"] for c in d["in"] + d["out"] if c["name"].startswith("m_axi")]
    slave = [c["name"] for c in d["in"] + d["out"] if c["name"].startswith("s_axi")][0]
    m_if = master[0].rsplit("_", 1)[0] if master else None  # e.g. m_axi_gmem
    s_if = slave.rsplit("_", 1)[0]  # e.g. s_axi_control / s_axilite
    ports, body = [], []
    ports.append(
        '    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk CLK" *)\n'
        '    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF %s, ASSOCIATED_RESET ap_rst_n" *)\n'
        "    input ap_clk" % ":".join(x for x in (m_if, s_if) if x)
    )
    ports.append(
        '    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 ap_rst_n RST" *)\n'
        '    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)\n'
        "    input ap_rst_n"
    )
    ports += ["    output core_clk", "    output core_rst"]
    body += ["    assign core_clk = ap_clk;", "    assign core_rst = ap_rst_n;"]

    def axi(if_name, is_master, sigs):
        nonlocal ports
        first = True
        for ch in ("AW", "W", "B", "AR", "R"):
            c = chans["%s_%s" % (if_name, ch)]
            # direction of the channel payload at the bridge's AXI interface
            payload_out = (ch in ("AW", "W", "AR")) == is_master
            to_core = not payload_out  # payload flows from the interconnect into the core
            packed = {sig[len(c["name"]) :]: (off, w) for (sig, w), off in _offsets(c)}
            core_data = "core_" + c["data"]
            core_valid = "core_" + c["valid"]
            core_ready = "core_" + c["ready"]
            # core-side ports (named after the DynaRapid ports)
            if to_core:
                ports += [
                    "    output %s%s" % (_bus(c["width"]), core_data),
                    "    output %s" % core_valid,
                    "    input %s" % core_ready,
                ]
            else:
                ports += [
                    "    input %s%s" % (_bus(c["width"]), core_data),
                    "    input %s" % core_valid,
                    "    output %s" % core_ready,
                ]
            if BRIDGE_SLICES:
                # register slice between the AXI side and the core port (see bridge_verilog):
                # the AXI-side assigns below drive / read the slice's other end
                pd, pv, pr = core_data + "_s", core_valid + "_s", core_ready + "_s"
                body.extend([
                    "    wire %s%s;" % (_bus(c["width"]), pd),
                    "    wire %s, %s;" % (pv, pr),
                ])
                if to_core:
                    body.append(
                        "    rwi_bridge_slice #(.W(%d)) %s_slice (.clk(ap_clk), .rst(ap_rst_n), .s_data(%s), "
                        ".s_valid(%s), .s_ready(%s), .m_data(%s), .m_valid(%s), .m_ready(%s));"
                        % (c["width"], c["name"], pd, pv, pr, core_data, core_valid, core_ready)
                    )
                else:
                    body.append(
                        "    rwi_bridge_slice #(.W(%d)) %s_slice (.clk(ap_clk), .rst(ap_rst_n), .s_data(%s), "
                        ".s_valid(%s), .s_ready(%s), .m_data(%s), .m_valid(%s), .m_ready(%s));"
                        % (c["width"], c["name"], core_data, core_valid, core_ready, pd, pv, pr)
                    )
                core_data, core_valid, core_ready = pd, pv, pr
            # AXI side
            for s in ["VALID", "READY"] + sigs[ch]:
                full = "%s_%s%s" % (if_name, ch, s)
                if s == "VALID":
                    d_out = payload_out
                elif s == "READY":
                    d_out = not payload_out
                else:
                    d_out = payload_out
                if s in ("VALID", "READY"):
                    w = 1
                elif s in packed:
                    w = packed[s][1]
                    if s == "LOCK":
                        w = 1  # AXI4: single-bit lock (HLS drives an AXI3 2-bit lock)
                else:
                    continue
                attr = '    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 %s %s%s" *)' % (
                    if_name,
                    ch,
                    s,
                )
                if first:
                    attr += (
                        '\n    (* X_INTERFACE_PARAMETER = "PROTOCOL %s, MODE %s" *)'
                        % ("AXI4" if is_master else "AXI4LITE", "Master" if is_master else "Slave")
                    )
                    first = False
                ports.append(
                    "%s\n    %s %s%s" % (attr, "output" if d_out else "input", _bus(w), full)
                )
                # wiring
                if s == "VALID":
                    if to_core:
                        body.append("    assign %s = %s;" % (core_valid, full))
                    else:
                        body.append("    assign %s = %s;" % (full, core_valid))
                elif s == "READY":
                    if to_core:
                        body.append("    assign %s = %s;" % (full, core_ready))
                    else:
                        body.append("    assign %s = %s;" % (core_ready, full))
                else:
                    off, pw = packed[s]
                    if to_core:
                        body.append(
                            "    assign %s[%d:%d] = %s;" % (core_data, off + w - 1, off, full)
                            if c["width"] > 1
                            else "    assign %s = %s;" % (core_data, full)
                        )
                    else:
                        rng = "[%d:%d]" % (off + w - 1, off) if c["width"] > 1 else ""
                        body.append("    assign %s = %s%s;" % (full, core_data, rng))
            # payload bits of the core input that the bridge does not drive
            if to_core:
                for (sig, w), off in _offsets(c):
                    s = sig[len(c["name"]) :]
                    driven = s in sigs[ch]
                    lo = off + (1 if (driven and s == "LOCK") else (w if driven else 0))
                    if lo < off + w:
                        body.append(
                            "    assign %s[%d:%d] = 0;" % (core_data, off + w - 1, lo)
                            if c["width"] > 1
                            else "    assign %s = 0;" % core_data
                        )

    if m_if:
        axi(m_if, True, _MASTER_SIGS)
    axi(s_if, False, _SLAVE_SIGS)
    return "module %s_bridge (\n%s\n);\n%s\nendmodule\n" % (
        d["id"],
        ",\n".join(ports),
        "\n".join(body),
    )


def _offsets(c):
    off = 0
    for sig, w in c["signals"]:
        yield (sig, w), off
        off += w


def shell_tcl(board, part, clk_ns, ports, shell_dir, src_file, jobs, shell_x0=0, strip_cols=SHELL_STRIP_COLS):
    """Vivado script building and implementing the shell with the accelerator as a black box.
    Writes shell_routed.dcp (accelerator a black box, shell routing locked) and top.hwh into
    shell_dir. shell_x0 > 0 (island flow): the shell occupies INT columns [shell_x0, PS boundary
    + strip_cols) and its routing is contained there, PS8 included: every net between the PS
    and the shell logic has a pin outside a pblock without the PS8, which CONTAIN_ROUTING does not
    restrict, and the router took such nets through the islands' columns (VGG10: 434 of 12.4k
    shell nets with ~43k node uses in INT columns 30-34 and above the PS), where the islands,
    routed out of context, collide with them at assembly. shell_escape.txt reports the shell
    nets that still leave the shell region."""
    from finn.transformation.fpgadataflow import templates

    fclk_mhz = int(1 / (clk_ns * 0.001))
    ps_x = PS_BOUNDARY_INT_X[part] + strip_cols
    # AXI-Lite slaves: every entry (IODMA control, compute-node parameters); AXI masters: IODMAs
    n_axilite = len(ports)
    n_aximm = len([d for d in ports if d.get("iodma", True)])
    # board/PS setup from the regular Zynq shell template (up to the IP instantiations)
    head = templates.custom_zynq_shell_template.split("#custom IP instantiations")[0]
    for key, val in (
        ("@FREQ_MHZ@", fclk_mhz),
        ("@NUM_AXILITE@", n_axilite),
        ("@NUM_AXIMM@", n_aximm),
        ("@BOARD@", board),
        ("@FPGA_PART@", part),
    ):
        head = head.replace(key, str(val))
    # (the shell keeps its own project / block design names: top, top_wrapper)
    head = head.replace('create_bd_design "finn_link"', 'create_bd_design "top"')
    head = head.replace(
        "create_project finn_link ./finn_link -part $FPGA_PART",
        "create_project finn_zynq_link %s -part $FPGA_PART\nadd_files -norecurse %s\n"
        "update_compile_order -fileset sources_1" % (shell_dir, src_file),
    )
    t = [head]
    k_mm = 0
    for k, d in enumerate(ports):
        s_if = [c["name"] for c in d["in"] if c["name"].startswith("s_axi")][0].rsplit("_", 1)[0]
        t.append("create_bd_cell -type module -reference %s_bridge %s" % (d["id"], d["id"]))
        if d.get("iodma", True):
            t.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axi_gmem] "
                "[get_bd_intf_pins smartconnect_0/S%02d_AXI]" % (d["id"], k_mm)
            )
            k_mm += 1
        t += [
            "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
            "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]" % (d["id"], s_if, k),
            "assign_axi_addr_proc %s/%s" % (d["id"], s_if),
            "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins smartconnect_0/aclk]" % d["id"],
            "connect_bd_net [get_bd_pins %s/ap_rst_n] [get_bd_pins smartconnect_0/aresetn]"
            % d["id"],
        ]
    t.append("create_bd_cell -type module -reference %s %s" % (CORE_MODULE, CORE_CELL))
    t += [
        "connect_bd_net [get_bd_pins %s/core_clk] [get_bd_pins %s/clk]" % (ports[0]["id"], CORE_CELL),
        "connect_bd_net [get_bd_pins %s/core_rst] [get_bd_pins %s/rst]" % (ports[0]["id"], CORE_CELL),
    ]
    for d in ports:
        for c in d["in"] + d["out"]:
            for p in (c["data"], c["valid"], c["ready"]):
                t.append(
                    "connect_bd_net [get_bd_pins %s/core_%s] [get_bd_pins %s/%s]"
                    % (d["id"], p, CORE_CELL, p)
                )
    t += [
        "apply_bd_automation -rule xilinx.com:bd_rule:clkrst -config { Clk {/zynq_ps/pl_clk0} }"
        "  [get_bd_pins axi_interconnect_0/M*_ACLK]",
        "save_bd_design",
        "assign_bd_address",
        "validate_bd_design",
        'set_property SYNTH_CHECKPOINT_MODE "Hierarchical" [get_files top.bd]',
        "make_wrapper -files [get_files top.bd] -import -fileset sources_1 -top",
        "set_property top top_wrapper [current_fileset]",
        "update_compile_order -fileset sources_1",
        "launch_runs synth_1 -jobs %d" % jobs,
        "wait_on_run [get_runs synth_1]",
        "open_run synth_1",
        # the accelerator placeholder: kept as a hierarchy, black box after implementation
        "set rp [get_cells -hier -filter {ORIG_REF_NAME == %s || REF_NAME == %s}]"
        % (CORE_MODULE, CORE_MODULE),
        "set_property DONT_TOUCH true $rp",
        # the shell left of INT column X%d (below the PS and next to its fabric interface)
        "proc sites_by_int_x {type cmp x} {",
        "  set res {}",
        "  foreach s [get_sites -filter \"SITE_TYPE =~ $type\"] {",
        "    regexp {_X(\\d+)Y} [get_tiles -of $s] -> tx",
        "    if {[expr $tx $cmp $x] && $tx >= %d} {lappend res $s}" % shell_x0,
        "  }",
        "  return $res",
        "}",
        "proc site_range {sites prefix} {",
        "  set xs {}; set ys {}",
        "  foreach s $sites {",
        "    if {[regexp \"^${prefix}_X(\\\\d+)Y(\\\\d+)$\" $s -> x y]} {lappend xs $x; lappend ys $y}",
        "  }",
        "  if {[llength $xs] == 0} {return {}}",
        "  set xs [lsort -integer $xs]; set ys [lsort -integer $ys]",
        "  return \"${prefix}_X[lindex $xs 0]Y[lindex $ys 0]:${prefix}_X[lindex $xs end]Y[lindex $ys end]\"",
        "}",
        "set sh_ranges {}",
        "foreach {type prefix} {SLICE* SLICE DSP48E2 DSP48E2 RAMBFIFO36 RAMB36 RAMB18* RAMB18} {",
        "  set r [site_range [sites_by_int_x $type < %d] $prefix]" % ps_x,
        "  if {$r != {}} {lappend sh_ranges $r}",
        "}",
        "puts \"shell region: $sh_ranges\"",
        "create_pblock pb_shell",
        "set rpname [get_property NAME $rp]",
        "set sh_cells {}",
        "foreach c [get_cells -hier -filter {IS_PRIMITIVE && REF_NAME != PS8 && REF_NAME !~ BUFG*}] {",
        "  if {![string match \"$rpname/*\" $c]} {lappend sh_cells $c}",
        "}",
        "add_cells_to_pblock pb_shell $sh_cells",
        "resize_pblock pb_shell -add $sh_ranges",
    ]
    if shell_x0:
        t += [
            "set ps8 [get_cells -hier -filter {REF_NAME == PS8}]",
            "add_cells_to_pblock pb_shell $ps8",
            "resize_pblock pb_shell -add [get_sites -of $ps8]",
        ]
    t += [
        "set_property CONTAIN_ROUTING true [get_pblocks pb_shell]",
        "set_property EXCLUDE_PLACEMENT true [get_pblocks pb_shell]",
        "opt_design",
        "place_design",
        "route_design",
        "report_route_status -file %s/shell_route_status.rpt" % shell_dir,
        "report_timing_summary -file %s/shell_timing.rpt" % shell_dir,
        "report_utilization -file %s/shell_utilization.rpt" % shell_dir,
        # shell nets (the placeholder's excluded: removed below) routed outside the shell region
        "set esc {}",
        "foreach n [get_nets -hier -top_net_of_hierarchical_group -filter {ROUTE_STATUS == ROUTED && TYPE != POWER && TYPE != GROUND && TYPE != GLOBAL_CLOCK}] {",
        "  if {[llength [get_cells -quiet -of [get_pins -quiet -leaf -of $n] -filter \"NAME =~ $rpname/*\"]]} {continue}",
        "  foreach tl [get_tiles -quiet -of [get_nodes -quiet -of $n] -filter {TYPE == INT}] {",
        "    regexp {INT_X(\\d+)Y} $tl -> tx",
        "    if {$tx < %d || $tx >= %d} {lappend esc $n; break}" % (shell_x0, ps_x),
        "  }",
        "}",
        "set f [open %s/shell_escape.txt w]; puts $f [llength $esc]; foreach n $esc {puts $f $n}; close $f" % shell_dir,
        "update_design -cell $rp -black_box",
        # boundary nets are routed from scratch when the accelerator is inserted
        "route_design -unroute -nets [get_nets -of [get_pins $rpname/*] -filter {TYPE != GLOBAL_CLOCK}]",
        "lock_design -level routing",
        "write_checkpoint -force %s/shell_routed.dcp" % shell_dir,
        "set f [open %s/rp_cell.txt w]; puts $f [get_property NAME $rp]; close $f" % shell_dir,
        "foreach hwh [glob -nocomplain %s/finn_zynq_link.gen/sources_1/bd/top/hw_handoff/top.hwh "
        "%s/finn_zynq_link.srcs/sources_1/bd/top/hw_handoff/top.hwh] {file copy -force $hwh %s/top.hwh}"
        % (shell_dir, shell_dir, shell_dir),
    ]
    return "\n".join(t) + "\n"


def _alveo_pins_xdc(a, path):
    with open(path, "w") as f:
        f.write("set_property PACKAGE_PIN %s [get_ports pcie_refclk_clk_p]\n" % a["refclk_p"])
        f.write("set_property PACKAGE_PIN %s [get_ports pcie_perstn]\n" % a["perst"])
        f.write("set_property IOSTANDARD %s [get_ports pcie_perstn]\n" % a["perst_iostandard"])
        f.write("set_false_path -from [get_ports pcie_perstn]\n")


def _alveo_bd(a, fclk_mhz, n_axilite, n_mm, xdma_si):
    """Block design of the Vivado-only Alveo shell (shared by the island flow's shell and the
    global Vivado baseline): XDMA, kernel clock/reset, AXI interconnect (n_axilite masters),
    SmartConnect (n_mm IODMA slaves + the XDMA's AXI master at slave index xdma_si) to on-chip
    memory. Tcl variables kclk / krst: the kernel clock and reset pins."""
    return [
        "create_bd_design top",
        # PCIe endpoint with DMA: parameters one after the other (validated in order)
        "create_bd_cell -type ip -vlnv xilinx.com:ip:xdma xdma_0",
        "set x [get_bd_cells xdma_0]",
        "set_property CONFIG.mode_selection {Advanced} $x",
        "set_property CONFIG.pcie_blk_locn {%s} $x" % a["pcie_blk_locn"],
        "set_property -dict [list CONFIG.pl_link_cap_max_link_width {X16} "
        "CONFIG.pl_link_cap_max_link_speed {8.0_GT/s}] $x",
        "set_property -dict [list CONFIG.axi_data_width {512_bit} CONFIG.axisten_freq {250}] $x",
        "set_property -dict [list CONFIG.axilite_master_en {true} CONFIG.axilite_master_size {32}] $x",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf refclk_buf",
        "set_property CONFIG.C_BUF_TYPE {IBUFDSGTE} [get_bd_cells refclk_buf]",
        "create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 pcie_refclk",
        "set_property CONFIG.FREQ_HZ 100000000 [get_bd_intf_ports pcie_refclk]",
        "connect_bd_intf_net [get_bd_intf_ports pcie_refclk] [get_bd_intf_pins refclk_buf/CLK_IN_D]",
        "connect_bd_net [get_bd_pins refclk_buf/IBUF_DS_ODIV2] [get_bd_pins xdma_0/sys_clk]",
        "connect_bd_net [get_bd_pins refclk_buf/IBUF_OUT] [get_bd_pins xdma_0/sys_clk_gt]",
        "create_bd_port -dir I -type rst pcie_perstn",
        "set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports pcie_perstn]",
        "connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins xdma_0/sys_rst_n]",
        "create_bd_intf_port -mode Master -vlnv xilinx.com:interface:pcie_7x_mgt_rtl:1.0 pci_express",
        "connect_bd_intf_net [get_bd_intf_ports pci_express] [get_bd_intf_pins xdma_0/pcie_mgt]",
        # kernel clock and reset
        "create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk_kernel",
        "set_property -dict [list CONFIG.PRIM_IN_FREQ {250} CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {%d} "
        "CONFIG.USE_RESET {false}] [get_bd_cells clk_kernel]" % fclk_mhz,
        "connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins clk_kernel/clk_in1]",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_kernel",
        "connect_bd_net [get_bd_pins clk_kernel/clk_out1] [get_bd_pins rst_kernel/slowest_sync_clk]",
        "connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins rst_kernel/ext_reset_in]",
        "connect_bd_net [get_bd_pins clk_kernel/locked] [get_bd_pins rst_kernel/dcm_locked]",
        "set kclk [get_bd_pins clk_kernel/clk_out1]",
        "set krst [get_bd_pins rst_kernel/peripheral_aresetn]",
        # control: XDMA AXI-Lite master -> every bridge's AXI-Lite slave
        "create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect axi_interconnect_0",
        "set_property CONFIG.NUM_MI {%d} [get_bd_cells axi_interconnect_0]" % n_axilite,
        "connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE] [get_bd_intf_pins axi_interconnect_0/S00_AXI]",
        "connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins axi_interconnect_0/ACLK] "
        "[get_bd_pins axi_interconnect_0/S00_ACLK]",
        "connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins axi_interconnect_0/ARESETN] "
        "[get_bd_pins axi_interconnect_0/S00_ARESETN]",
        # memory: host DMA and IODMAs -> on-chip memory
        "create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smartconnect_0",
        "set_property -dict [list CONFIG.NUM_SI {%d} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {2}] "
        "[get_bd_cells smartconnect_0]" % (n_mm + 1),
        "connect_bd_net $kclk [get_bd_pins smartconnect_0/aclk]",
        "connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins smartconnect_0/aclk1]",
        "connect_bd_net $krst [get_bd_pins smartconnect_0/aresetn]",
        "connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI] [get_bd_intf_pins smartconnect_0/S%02d_AXI]" % xdma_si,
        "create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl mem_ctrl",
        "set_property -dict [list CONFIG.DATA_WIDTH {512} CONFIG.SINGLE_PORT_BRAM {1}] [get_bd_cells mem_ctrl]",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:blk_mem_gen mem",
        "connect_bd_intf_net [get_bd_intf_pins mem_ctrl/BRAM_PORTA] [get_bd_intf_pins mem/BRAM_PORTA]",
        "connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] [get_bd_intf_pins mem_ctrl/S_AXI]",
        "connect_bd_net $kclk [get_bd_pins mem_ctrl/s_axi_aclk]",
        "connect_bd_net $krst [get_bd_pins mem_ctrl/s_axi_aresetn]",
    ]


def alveo_shell_tcl(part, clk_ns, ports, shell_dir, src_file, jobs):
    """Vivado script building and implementing the Vivado-only Alveo shell (ALVEO_SHELL) with
    the accelerator placeholder; writes shell_routed.dcp (accelerator a black box with
    unrouted boundary nets, shell routing locked) like shell_tcl."""
    a = ALVEO_SHELL[part]
    fclk_mhz = int(round(1000.0 / clk_ns))
    n_axilite = len(ports)
    mm = [d for d in ports if d.get("iodma", True)]
    xdc = os.path.join(shell_dir, "shell_pins.xdc")
    _alveo_pins_xdc(a, xdc)
    t = [
        "create_project finn_alveo_link %s -part %s" % (shell_dir, part),
        "add_files -norecurse %s" % src_file,
        "add_files -fileset constrs_1 -norecurse %s" % xdc,
        "update_compile_order -fileset sources_1",
    ] + _alveo_bd(a, fclk_mhz, n_axilite, len(mm), 0)
    k_mm = 1
    for k, d in enumerate(ports):
        s_if = [c["name"] for c in d["in"] if c["name"].startswith("s_axi")][0].rsplit("_", 1)[0]
        t.append("create_bd_cell -type module -reference %s_bridge %s" % (d["id"], d["id"]))
        if d.get("iodma", True):
            t.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axi_gmem] "
                "[get_bd_intf_pins smartconnect_0/S%02d_AXI]" % (d["id"], k_mm)
            )
            k_mm += 1
        t += [
            "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
            "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]" % (d["id"], s_if, k),
            "connect_bd_net $kclk [get_bd_pins %s/ap_clk] [get_bd_pins axi_interconnect_0/M%02d_ACLK]"
            % (d["id"], k),
            "connect_bd_net $krst [get_bd_pins %s/ap_rst_n] [get_bd_pins axi_interconnect_0/M%02d_ARESETN]"
            % (d["id"], k),
        ]
    t.append("create_bd_cell -type module -reference %s %s" % (CORE_MODULE, CORE_CELL))
    t += [
        "connect_bd_net [get_bd_pins %s/core_clk] [get_bd_pins %s/clk]" % (ports[0]["id"], CORE_CELL),
        "connect_bd_net [get_bd_pins %s/core_rst] [get_bd_pins %s/rst]" % (ports[0]["id"], CORE_CELL),
    ]
    for d in ports:
        for c in d["in"] + d["out"]:
            for p in (c["data"], c["valid"], c["ready"]):
                t.append(
                    "connect_bd_net [get_bd_pins %s/core_%s] [get_bd_pins %s/%s]"
                    % (d["id"], p, CORE_CELL, p)
                )
    t += [
        "assign_bd_address",
        # on-chip memory size for both masters' views
        "foreach seg [get_bd_addr_segs -quiet -of_objects [get_bd_addr_spaces -quiet */*] -filter {NAME =~ *mem_ctrl*}] "
        "{catch {set_property range %dK $seg}}" % a["mem_kb"],
        "save_bd_design",
        "validate_bd_design",
        'set_property SYNTH_CHECKPOINT_MODE "Hierarchical" [get_files top.bd]',
        "make_wrapper -files [get_files top.bd] -import -fileset sources_1 -top",
        "set_property top top_wrapper [current_fileset]",
        "update_compile_order -fileset sources_1",
        "launch_runs synth_1 -jobs %d" % jobs,
        "wait_on_run [get_runs synth_1]",
        "open_run synth_1",
        "set rp [get_cells -hier -filter {ORIG_REF_NAME == %s || REF_NAME == %s}]" % (CORE_MODULE, CORE_MODULE),
        "set_property DONT_TOUCH true $rp",
        "set rpname [get_property NAME $rp]",
        # the shell around the PCIe block and its transceivers; I/O buffers (PERST#) stay at
        # their pins outside
        "create_pblock pb_shell",
        "set sh_cells {}",
        # all shell cells, the transceiver/PCIe/clock-buffer primitives included (they sit in the
        # shell's clock regions; with EXCLUDE_PLACEMENT a cell left out of the pblock cannot use
        # its sites, e.g. GT clock buffers next to their transceivers); not the PERST# input buffer
        # and the MMCM (no sites in the pblock)
        "foreach c [get_cells -hier -filter {IS_PRIMITIVE && REF_NAME != IBUFCTRL && REF_NAME != INBUF "
        "&& REF_NAME != IBUF && REF_NAME !~ OBUF* && REF_NAME !~ MMCM* && REF_NAME !~ PLL*}] {",
        '  if {![string match "$rpname/*" $c]} {lappend sh_cells $c}',
        "}",
        "add_cells_to_pblock pb_shell $sh_cells",
        "resize_pblock pb_shell -add {%s}" % a["shell_crs"],
        "set kbuf [get_cells -hier -filter {REF_NAME =~ BUFG* && NAME =~ *clk_kernel*}]",
        "set kclk_net [get_nets -of [get_pins -of $kbuf -filter {DIRECTION == OUT}]]",
        'puts "KERNEL_CLOCK_ROOT $kclk_net"',
        "set_property USER_CLOCK_ROOT %s $kclk_net" % a["kernel_clock_root"],
        "set_property CONTAIN_ROUTING true [get_pblocks pb_shell]",
        "set_property EXCLUDE_PLACEMENT true [get_pblocks pb_shell]",
        "opt_design",
        "place_design",
        "route_design",
        "report_route_status -file %s/shell_route_status.rpt" % shell_dir,
        "report_timing_summary -file %s/shell_timing.rpt" % shell_dir,
        "report_utilization -file %s/shell_utilization.rpt" % shell_dir,
        "update_design -cell $rp -black_box",
        "route_design -unroute -nets [get_nets -of [get_pins $rpname/*] -filter {TYPE != GLOBAL_CLOCK}]",
        "lock_design -level routing",
        # the kernel clock gets the accelerator's loads at assembly, which changes its skew:
        # the nets into the shell's kernel-clock flip-flops stay unlocked so that the
        # assembly's route_design can fix their hold (locked, a few missed hold by ~50 ps)
        "set kff [all_fanout -quiet -flat -endpoints_only -only_cells [get_pins -hier -filter {NAME =~ */clk_kernel/clk_out1}]]",
        "set kn [get_nets -quiet -of [get_pins -quiet -of $kff -filter {DIRECTION == IN && !IS_CLOCK}] "
        "-filter {TYPE == SIGNAL}]",
        'puts "KERNEL_DOMAIN_UNLOCKED [llength $kn] nets"',
        "if {[llength $kn]} {set_property IS_ROUTE_FIXED 0 $kn}",
        "write_checkpoint -force %s/shell_routed.dcp" % shell_dir,
        "set f [open %s/rp_cell.txt w]; puts $f [get_property NAME $rp]; close $f" % shell_dir,
    ]
    return "\n".join(t) + "\n"


def versal_shell_tcl(part, clk_ns, ports, shell_dir, src_file, jobs):
    """Vivado script building and implementing the Vivado-only Versal shell (VERSAL_SHELL) with the
    accelerator placeholder; writes shell_routed.dcp (accelerator a black box with unrouted
    boundary nets, shell routing locked) like alveo_shell_tcl."""
    a = versal_shell(part)
    fclk_mhz = int(round(1000.0 / clk_ns))
    n_axilite = len(ports)
    mm = [d for d in ports if d.get("iodma", True)]
    t = [
        "create_project finn_versal_link %s -part %s" % (shell_dir, part),
        "set_property board_part %s [current_project]" % a["board_part"],
        "add_files -norecurse %s" % src_file,
        "update_compile_order -fileset sources_1",
        "create_bd_design top",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:versal_cips versal_cips_0",
        # the board's PMC settings (boot, MIO), then the fabric interface: one PL clock at the
        # kernel frequency, one PL reset, the FPD AXI master for control
        "catch {apply_bd_automation -rule xilinx.com:bd_rule:cips -config { board_preset {Yes} boot_config {Custom} "
        "configure_noc {No} debug_config {JTAG} design_flow {Full System} mc_type {None} num_mc_ddr {None} "
        "num_mc_lpddr {None} pl_clocks {None} pl_resets {None}} [get_bd_cells versal_cips_0]} cips_auto",
        'puts "CIPS automation: $cips_auto"',
        "set_property -dict [list CONFIG.PS_PMC_CONFIG [list PMC_CRP_PL0_REF_CTRL_FREQMHZ %d PS_NUM_FABRIC_RESETS 1 "
        "PS_USE_PMCPL_CLK0 1 PS_USE_M_AXI_FPD 1 PS_M_AXI_FPD_DATA_WIDTH 32]] [get_bd_cells versal_cips_0]" % fclk_mhz,
        "set kclk [get_bd_pins versal_cips_0/pl0_ref_clk]",
        "connect_bd_net $kclk [get_bd_pins versal_cips_0/m_axi_fpd_aclk]",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_kernel",
        "connect_bd_net $kclk [get_bd_pins rst_kernel/slowest_sync_clk]",
        "connect_bd_net [get_bd_pins versal_cips_0/pl0_resetn] [get_bd_pins rst_kernel/ext_reset_in]",
        "set krst [get_bd_pins rst_kernel/peripheral_aresetn]",
        # control: FPD AXI master -> every bridge's AXI-Lite slave
        "create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_interconnect_0",
        "set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {%d} CONFIG.NUM_CLKS {1}] "
        "[get_bd_cells axi_interconnect_0]" % n_axilite,
        "connect_bd_intf_net [get_bd_intf_pins versal_cips_0/M_AXI_FPD] [get_bd_intf_pins axi_interconnect_0/S00_AXI]",
        "connect_bd_net $kclk [get_bd_pins axi_interconnect_0/aclk]",
        "connect_bd_net $krst [get_bd_pins axi_interconnect_0/aresetn]",
        # memory: IODMAs -> on-chip memory
        "create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smartconnect_0",
        "set_property -dict [list CONFIG.NUM_SI {%d} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {1}] "
        "[get_bd_cells smartconnect_0]" % max(1, len(mm)),
        "connect_bd_net $kclk [get_bd_pins smartconnect_0/aclk]",
        "connect_bd_net $krst [get_bd_pins smartconnect_0/aresetn]",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl mem_ctrl",
        "set_property -dict [list CONFIG.DATA_WIDTH {512} CONFIG.SINGLE_PORT_BRAM {1}] [get_bd_cells mem_ctrl]",
        "create_bd_cell -type ip -vlnv xilinx.com:ip:emb_mem_gen mem",
        "set_property CONFIG.MEMORY_TYPE {True_Dual_Port_RAM} [get_bd_cells mem]",
        "connect_bd_intf_net [get_bd_intf_pins mem_ctrl/BRAM_PORTA] [get_bd_intf_pins mem/BRAM_PORTA]",
        "connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] [get_bd_intf_pins mem_ctrl/S_AXI]",
        "connect_bd_net $kclk [get_bd_pins mem_ctrl/s_axi_aclk]",
        "connect_bd_net $krst [get_bd_pins mem_ctrl/s_axi_aresetn]",
    ]
    k_mm = 0
    for k, d in enumerate(ports):
        s_if = [c["name"] for c in d["in"] if c["name"].startswith("s_axi")][0].rsplit("_", 1)[0]
        t.append("create_bd_cell -type module -reference %s_bridge %s" % (d["id"], d["id"]))
        if d.get("iodma", True):
            t.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axi_gmem] "
                "[get_bd_intf_pins smartconnect_0/S%02d_AXI]" % (d["id"], k_mm)
            )
            k_mm += 1
        t += [
            "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
            "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]" % (d["id"], s_if, k),
            "connect_bd_net $kclk [get_bd_pins %s/ap_clk]" % d["id"],
            "connect_bd_net $krst [get_bd_pins %s/ap_rst_n]" % d["id"],
        ]
    t.append("create_bd_cell -type module -reference %s %s" % (CORE_MODULE, CORE_CELL))
    t += [
        "connect_bd_net [get_bd_pins %s/core_clk] [get_bd_pins %s/clk]" % (ports[0]["id"], CORE_CELL),
        "connect_bd_net [get_bd_pins %s/core_rst] [get_bd_pins %s/rst]" % (ports[0]["id"], CORE_CELL),
    ]
    for d in ports:
        for c in d["in"] + d["out"]:
            for p in (c["data"], c["valid"], c["ready"]):
                t.append(
                    "connect_bd_net [get_bd_pins %s/core_%s] [get_bd_pins %s/%s]"
                    % (d["id"], p, CORE_CELL, p)
                )
    t += [
        "assign_bd_address",
        "foreach seg [get_bd_addr_segs -quiet -of_objects [get_bd_addr_spaces -quiet */*] -filter {NAME =~ *mem_ctrl*}] "
        "{catch {set_property range %dK $seg}}" % a["mem_kb"],
        "save_bd_design",
        "validate_bd_design",
        'set_property SYNTH_CHECKPOINT_MODE "Hierarchical" [get_files top.bd]',
        "make_wrapper -files [get_files top.bd] -import -fileset sources_1 -top",
        "set_property top top_wrapper [current_fileset]",
        "update_compile_order -fileset sources_1",
        "launch_runs synth_1 -jobs %d" % jobs,
        "wait_on_run [get_runs synth_1]",
        "open_run synth_1",
        "set rp [get_cells -hier -filter {ORIG_REF_NAME == %s || REF_NAME == %s}]" % (CORE_MODULE, CORE_MODULE),
        "set_property DONT_TOUCH true $rp",
        "set rpname [get_property NAME $rp]",
        # the shell's fabric logic next to the PS; hard blocks, clock buffers and I/O stay where
        # they are (no sites in the pblock)
        "create_pblock pb_shell",
        "set sh_cells {}",
        "foreach c [get_cells -hier -filter {IS_PRIMITIVE && (PRIMITIVE_GROUP == CLB || PRIMITIVE_GROUP == REGISTER "
        "|| PRIMITIVE_GROUP == BLOCKRAM || PRIMITIVE_GROUP == ARITHMETIC || PRIMITIVE_GROUP == CARRY || PRIMITIVE_GROUP == MUXF "
        "|| PRIMITIVE_GROUP == LUT || PRIMITIVE_GROUP == FLOP_LATCH || PRIMITIVE_GROUP == RAM || PRIMITIVE_GROUP == SHIFT)}] {",
        '  if {![string match "$rpname/*" $c]} {lappend sh_cells $c}',
        "}",
        # (the PS clock buffers sit in the shell's clock regions next to the PS: with
        # EXCLUDE_PLACEMENT they must be pblock members to use those sites, Place 30-861)
        "foreach c [get_cells -quiet -hier -filter {IS_PRIMITIVE && REF_NAME =~ BUFG*}] {lappend sh_cells $c}",
        'puts "SHELL_CELLS [llength $sh_cells]"',
        "add_cells_to_pblock pb_shell $sh_cells",
        "resize_pblock pb_shell -add {%s}" % a["shell_crs"],
        "set_property CONTAIN_ROUTING true [get_pblocks pb_shell]",
        "set_property EXCLUDE_PLACEMENT true [get_pblocks pb_shell]",
        "opt_design",
        "place_design",
        "route_design",
        "report_route_status -file %s/shell_route_status.rpt" % shell_dir,
        "report_timing_summary -file %s/shell_timing.rpt" % shell_dir,
        "report_utilization -file %s/shell_utilization.rpt" % shell_dir,
        "update_design -cell $rp -black_box",
        "route_design -unroute -nets [get_nets -of [get_pins $rpname/*] -filter {TYPE != GLOBAL_CLOCK}]",
        # (Vivado 2024.2 segfaults in lock_design -level routing in the session that placed and
        # routed the xcv80 design; from the reopened checkpoint, placement then routing, it works)
        "write_checkpoint -force %s/shell_prelock.dcp" % shell_dir,
        "close_design",
        "open_checkpoint %s/shell_prelock.dcp" % shell_dir,
        "set rp [get_cells $rpname]",
        "lock_design -level placement",
        "lock_design -level routing",
        "write_checkpoint -force %s/shell_routed.dcp" % shell_dir,
        "set f [open %s/rp_cell.txt w]; puts $f [get_property NAME $rp]; close $f" % shell_dir,
    ]
    return "\n".join(t) + "\n"


def alveo_vivado_project_tcl(part, clk_ns, n_axilite, n_mm, ip_config, proj_dir, jobs):
    """Global Vivado baseline on the Vivado-only Alveo shell: the same block design as the island
    flow's shell (_alveo_bd) with FINN's stitched IPs (ip_config from MakeZYNQProject: IODMA
    partitions on SmartConnect slaves 0..n_mm-1 and AXI interconnect masters, compute partitions,
    streams), synthesized and implemented in one run with Vivado's default settings (as v++:
    opt, place, phys_opt, route; no post-route phys_opt). Project finn_zynq_link in proj_dir."""
    a = ALVEO_SHELL[part]
    fclk_mhz = int(round(1000.0 / clk_ns))
    xdc = os.path.join(proj_dir, "shell_pins.xdc")
    _alveo_pins_xdc(a, xdc)
    t = [
        "create_project finn_zynq_link %s -part %s" % (proj_dir, part),
        "add_files -fileset constrs_1 -norecurse %s" % xdc,
    ]
    t += _alveo_bd(a, fclk_mhz, n_axilite, n_mm, n_mm)
    t += [
        "set axi_peripheral_base 0x00000000",
        "proc assign_axi_addr_proc {axi_intf_path} {",
        "  global axi_peripheral_base",
        "  set range [expr 2**[get_property CONFIG.ADDR_WIDTH [get_bd_intf_pins $axi_intf_path]]]",
        "  set range [expr $range < 4096 ? 4096 : $range]",
        "  set offset [expr ($axi_peripheral_base + ($range-1)) & ~($range-1)]",
        "  assign_bd_address [get_bd_addr_segs $axi_intf_path/Reg*] -offset $offset -range $range",
        "  set axi_peripheral_base [expr $offset + $range]",
        "}",
        ip_config,
    ]
    for k in range(n_axilite):
        t += [
            "connect_bd_net $kclk [get_bd_pins axi_interconnect_0/M%02d_ACLK]" % k,
            "connect_bd_net $krst [get_bd_pins axi_interconnect_0/M%02d_ARESETN]" % k,
        ]
    t += [
        "assign_bd_address",
        "foreach seg [get_bd_addr_segs -quiet -of_objects [get_bd_addr_spaces -quiet */*] -filter {NAME =~ *mem_ctrl*}] "
        "{catch {set_property range %dK $seg}}" % a["mem_kb"],
        "save_bd_design",
        "validate_bd_design",
        "make_wrapper -files [get_files top.bd] -import -fileset sources_1 -top",
        "set_property top top_wrapper [current_fileset]",
        "update_compile_order -fileset sources_1",
        # Vivado defaults = the v++ implementation steps (phys_opt on, post-route phys_opt off)
        "set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]",
        "set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED false [get_runs impl_1]",
        "launch_runs synth_1 -jobs %d" % jobs,
        "wait_on_run [get_runs synth_1]",
        "launch_runs impl_1 -to_step write_bitstream -jobs %d" % jobs,
        "wait_on_run [get_runs impl_1]",
        "open_run impl_1",
        "report_route_status -file %s/route_status.rpt" % proj_dir,
        "report_timing_summary -file %s/timing_summary.rpt" % proj_dir,
        "report_utilization -hierarchical -hierarchical_depth 4 -format xml -file %s/synth_report.xml" % proj_dir,
    ]
    return "\n".join(t) + "\n"


def build_shell(board, part, clk_ns, ports, shell_lib, jobs=8, shell_x0=0, strip_cols=SHELL_STRIP_COLS):
    """Build (or reuse) the pre-implemented shell. Returns (shell_dir, result dict).
    shell_x0: lowest INT column of the shell region (0: all columns left of the strip);
    strip_cols: INT columns right of the PS boundary that belong to the shell."""
    import fcntl

    key = shell_key(board, part, clk_ns, ports, shell_x0, strip_cols)
    # concurrent builds needing the same shell: one builds it, the others wait and reuse it
    os.makedirs(shell_lib, exist_ok=True)
    with open(os.path.join(shell_lib, key + ".lock"), "w") as lock:
        t_wait = time.time()
        fcntl.flock(lock, fcntl.LOCK_EX)
        shell_dir, res = _build_shell(
            board, part, clk_ns, ports, shell_lib, jobs, shell_x0, strip_cols, key
        )
        res["shell_lock_wait_s"] = round(time.time() - t_wait - res.get("shell_s", 0.0), 1)
        return shell_dir, res


def _build_shell(board, part, clk_ns, ports, shell_lib, jobs, shell_x0, strip_cols, key):
    shell_dir = os.path.join(shell_lib, key)
    done = os.path.join(shell_dir, "shell_routed.dcp")
    res = {"shell": key, "shell_dir": shell_dir}
    esc = os.path.join(shell_dir, "shell_escape.txt")
    no_hwh = part in ALVEO_SHELL or versal_shell(part) is not None
    if os.path.isfile(done) and (no_hwh or os.path.isfile(os.path.join(shell_dir, "top.hwh"))):
        res.update(status="cached", shell_s=0.0)
        if os.path.isfile(esc):
            res["escaped_nets"] = int(open(esc).readline())
        return shell_dir, res
    if os.path.isdir(shell_dir):
        shutil.rmtree(shell_dir)
    os.makedirs(shell_dir)
    src = os.path.join(shell_dir, "shell_sources.v")
    with open(src, "w") as f:
        f.write("// generated by finn.util.dynarapid.shell\n")
        f.write(core_verilog(ports))
        for d in ports:
            f.write(bridge_verilog(d))
        if BRIDGE_SLICES:
            f.write(BRIDGE_SLICE_MODULE)
    with open(os.path.join(shell_dir, "ports.json"), "w") as f:
        json.dump(ports, f, indent=2)
    tcl = os.path.join(shell_dir, "shell.tcl")
    alveo = no_hwh
    with open(tcl, "w") as f:
        if versal_shell(part) is not None:
            f.write(versal_shell_tcl(part, clk_ns, ports, shell_dir, src, jobs))
        elif alveo:
            f.write(alveo_shell_tcl(part, clk_ns, ports, shell_dir, src, jobs))
        else:
            f.write(shell_tcl(board, part, clk_ns, ports, shell_dir, src, jobs, shell_x0, strip_cols))
    rc, res["shell_s"] = run_vivado(tcl, os.path.join(shell_dir, "shell.log"), shell_dir)
    # (no PYNQ hardware handoff for the Alveo shell)
    ok = rc == 0 and os.path.isfile(done) and (alveo or os.path.isfile(os.path.join(shell_dir, "top.hwh")))
    res["status"] = "built" if ok else "shell_failed"
    if os.path.isfile(esc):
        res["escaped_nets"] = int(open(esc).readline())
    # the project (IP output products, runs) is not needed any more
    if ok:
        for sub in ("finn_zynq_link.runs", "finn_zynq_link.cache", "finn_zynq_link.ip_user_files",
                    "finn_alveo_link.runs", "finn_alveo_link.cache", "finn_alveo_link.ip_user_files",
                    "finn_versal_link.runs", "finn_versal_link.cache", "finn_versal_link.ip_user_files"):
            shutil.rmtree(os.path.join(shell_dir, sub), ignore_errors=True)
    return shell_dir, res


def assemble_tcl(
    shell_dir,
    accel_dcp,
    out_dir,
    bitfile,
    threads=16,
    keep_dcp=False,
    reports="full",
    trigger=None,
    unfix_static="after_read",
    hold_margin_ns=0.0,
    route_cmd="route_design",
    post_route=None,
):
    """Fill the shell's accelerator cell with the DynaRapid-routed accelerator, route the
    remaining (boundary and clock) nets and write the bitstream. trigger: the script opens the
    shell right away and then waits for this file ("go": accelerator ready, else abort), so
    that Vivado's start and the shell load overlap with the accelerator build."""
    rp = open(os.path.join(shell_dir, "rp_cell.txt")).read().strip()
    t = [
        "set_param general.maxThreads %d" % threads,
        "set t0 [clock milliseconds]",
        "proc stamp {name} {global t0; puts \"STAMP $name [expr ([clock milliseconds] - $t0) / 1000.0]\"}",
        "open_checkpoint %s/shell_routed.dcp" % shell_dir,
        "stamp open_shell",
    ]
    # the shell's routing is locked, its static (VCC/GND) nets included; the accelerator's
    # static pins join these nets, so the router must be able to change them. unfix_static:
    # "shell" = only the shell's static nets, before the accelerator is read (fast: small
    # design; the island flow's stitcher unlocks the accelerator's own static routing),
    # "after_read" = all static nets after reading the accelerator (DynaRapid: relocated
    # components' static routing comes in fixed; slow on large designs)
    unfix = "set_property IS_ROUTE_FIXED 0 [get_nets -hier -quiet -filter {TYPE == POWER || TYPE == GROUND}]"
    if unfix_static == "shell":
        t.append(unfix)
    if trigger is not None:
        t += [
            "while {![file exists %s]} {after 200}" % trigger,
            "after 200",
            "set f [open %s]; set go [string trim [read $f]]; close $f" % trigger,
            'if {$go != "go"} {puts "ABORT: accelerator not built"; exit 1}',
            "set t0 [clock milliseconds]",
            "stamp wait",
        ]
    t += [
        "read_checkpoint -cell %s %s" % (rp, accel_dcp),
        "stamp read_accel",
    ]
    if unfix_static == "after_read":
        t.append(unfix)
    t += [
        # hold margin for the router only (removed again before the reports): the shell's
        # interconnect paths see a different clock skew once the accelerator loads the clock
        "set_clock_uncertainty -hold %s [get_clocks]" % hold_margin_ns if hold_margin_ns else "",
        route_cmd,
        "stamp route",
        "set_clock_uncertainty -hold 0 [get_clocks]" if hold_margin_ns else "",
        # hold repair: the shell's routing was locked with its own clock tree; with the
        # accelerator's loads on the clock the skew changes and a few locked shell paths miss
        # hold (Alveo shell: encrypted interconnect IP in the kernel clock domain). Their nets
        # are unlocked, unrouted and routed again (hold-aware); nothing happens if hold is met.
        # (up to three passes, each only while violations remain)
        "for {set i 0} {$i < 3} {incr i} {",
        "  set hp [get_timing_paths -quiet -hold -slack_lesser_than 0 -max_paths 10000 -nworst 1]",
        "  if {![llength $hp]} {break}",
        "  set hn [get_nets -quiet -of $hp -filter {TYPE != GLOBAL_CLOCK}]",
        '  puts "HOLD_REPAIR [llength $hp] paths [llength $hn] nets"',
        "  set_property IS_ROUTE_FIXED 0 $hn",
        "  route_design -unroute -nets $hn",
        "  %s" % route_cmd,
        "  stamp hold_repair",
        "}",
    ]
    if post_route:
        # the baseline's post-route phys_opt
        t += [post_route, "stamp post_route_phys_opt"]
    if reports == "min":
        # bitstream first (the result); the reports follow in the same session
        t += [
            "write_bitstream -force -no_partial_bitfile %s" % bitfile,
            "stamp bitstream",
        ]
    t += [
        "report_route_status -file %s/route_status.rpt" % out_dir,
        "report_timing_summary -file %s/timing_summary.rpt" % out_dir,
        # the same hierarchical report as the regular Zynq flow (post-synthesis resources)
        "report_utilization -hierarchical -hierarchical_depth 4 -format xml -file %s/synth_report.xml"
        % out_dir,
    ]
    if reports == "full":
        t += [
            "report_utilization -file %s/utilization.rpt" % out_dir,
            # per-cell resources in the format of FINN's synthesis report (post_synth_res)
            "report_utilization -hierarchical -hierarchical_depth 6 -format xml -file %s/utilization.xml"
            % out_dir,
        ]
    t.append("stamp reports")
    if reports != "min":
        t += [
            "write_bitstream -force -no_partial_bitfile %s" % bitfile,
            "stamp bitstream",
        ]
    if keep_dcp:
        t.append("write_checkpoint -force %s/final_routed.dcp" % out_dir)
    return "\n".join(t) + "\n"