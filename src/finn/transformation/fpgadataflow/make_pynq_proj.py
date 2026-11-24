# Copyright (C) 2020, Xilinx, Inc.
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import json
import multiprocessing as mp
import os
import shutil
import warnings
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.util.basic import get_num_default_workers
from shutil import copy

from finn.transformation.fpgadataflow.create_dataflow_partition import (
    CreateDataflowPartition,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.dynarapid_pnr import DynaRapidPnR
from finn.transformation.fpgadataflow.floorplan import Floorplan
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.insert_iodma import InsertIODMA
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.basic import (
    get_pynq_golden_dir,
    is_versal,
    make_build_dir,
    pynq_golden_files,
    pynq_native_port_width,
    pynq_part_map,
)
from finn.util.dynarapid.graph import external_ports, kernel_wrapper_verilog
from finn.util.fpgadataflow import find_clk2x_nodes
from finn.util.launcher import run_tool

from . import templates


def collect_ip_dirs(model, ipstitch_path):
    # collect list of all IP dirs
    ip_dirs = []
    need_memstreamer = False
    for node in model.graph.node:
        node_inst = getCustomOp(node)
        ip_dir_value = node_inst.get_nodeattr("ip_path")
        assert os.path.isdir(
            ip_dir_value
        ), """The directory that should
        contain the generated ip blocks doesn't exist."""
        ip_dirs += [ip_dir_value]
        if node.op_type.startswith("MVAU") or node.op_type == "Thresholding_hls":
            if node_inst.get_nodeattr("mem_mode") == "internal_decoupled":
                need_memstreamer = True
        if node.op_type == "FINNLoop":
            loop_body = node_inst.get_nodeattr("body")
            loop_body_ipstitch_path = loop_body.get_metadata_prop("vivado_stitch_proj")
            assert loop_body_ipstitch_path is not None, (
                "No stitched IPI design found for the body of %s, " % node.name
            )
            ip_dirs += collect_ip_dirs(loop_body, loop_body_ipstitch_path)
    ip_dirs += [ipstitch_path + "/ip"]
    if need_memstreamer:
        # add RTL streamer IP
        ip_dirs.append("$::env(FINN_ROOT)/finn-rtllib/memstream")
    return ip_dirs


def _hls_synth_partition(model_file):
    """HLS synthesis of the HLS nodes of a partition model (in place)."""
    model = ModelWrapper(model_file)
    model = model.transform(HLSSynthIP())
    model.save(model_file)


_HLS_IP_ATTRS = ("ipgen_path", "ip_path", "ip_vlnv")


def _hls_synth_node(task):
    """HLS synthesis of one node of a partition model file (module level: runs in a spawned
    process). Returns (model file, node name, {attribute: value}) for the caller to set."""
    model_file, name = task
    model = ModelWrapper(model_file)
    inst = getCustomOp(model.get_node_from_name(name))
    inst.ipgen_singlenode_code()
    return model_file, name, {a: inst.get_nodeattr(a) for a in _HLS_IP_ATTRS}


def _hls_synth_partitions(model_files, workers):
    """HLS synthesis of all HLS nodes of several partition models in one flat pool of spawned
    processes (one node each), instead of a process per partition with HLSSynthIP's own pool
    inside (nested pools; and the slowest node of a partition no longer holds up the others)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from finn.util.fpgadataflow import is_hls_node

    tasks = []
    for f in model_files:
        m = ModelWrapper(f)
        for n in m.graph.node:
            if not is_hls_node(n):
                continue
            inst = getCustomOp(n)
            ipp = inst.get_nodeattr("ipgen_path")
            if os.path.exists(ipp) and inst.get_nodeattr("code_gen_dir_ipgen") in ipp:
                continue  # (HLSSynthIP's rule: existing IP of this code generation is kept)
            tasks.append((f, n.name))
    if not tasks:
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=ctx) as ex:
        results = list(ex.map(_hls_synth_node, tasks))
    for f in model_files:
        m = ModelWrapper(f)
        for mf, name, attrs in results:
            if mf == f:
                inst = getCustomOp(m.get_node_from_name(name))
                for a, v in attrs.items():
                    inst.set_nodeattr(a, v)
        m.save(f)


def check_versal_shell_clk2x(model: ModelWrapper, platform: str | None):
    """Reject double-pumped designs for the Versal (golden reference) shell.

    That shell clocks the whole overlay from pl0_ref_clk and has no phase-aligned
    2x clock for ap_clk2x. The internal clock generator of the stitched IP
    (CreateStitchedIP clk2x_gen) is the intended path, but has not been verified
    with this shell.
    """
    clk2x_nodes = find_clk2x_nodes(model)
    if clk2x_nodes:
        raise Exception(
            "The Versal shell for %s does not support double-pumped kernels yet (a "
            "kernel-internal ap_clk2x generator is the intended path, but unverified), "
            "but these nodes need ap_clk2x (pumpedCompute/pumpedMemory): %s. Disable "
            "clock pumping for this board." % (platform, ", ".join(clk2x_nodes))
        )


class MakePYNQProject(Transformation):
    """Create a Vivado overlay project (including the shell infrastructure)
    from the already-stitched IP block for this graph.
    All nodes in the graph must have the fpgadataflow backend attribute,
    and the CreateStitchedIP transformation must have been previously run on
    the graph. For Zynq this creates a fully custom block design. For Versal
    it builds on the PYNQ golden reference (requires FINN_VCK190_GOLDEN=1).
    However, this transform requires DMAs in the accelerator design.

    The shells provide no double-speed clock ap_clk2x: kernels with
    double-pumped nodes must derive it internally (CreateStitchedIP clk2x_gen).
    The Versal shell rejects double-pumped designs altogether.

    Outcome if successful: sets the vivado_pynq_proj attribute in the ONNX
    ModelProto's metadata_props field, with the created project dir as the
    value.
    """

    def __init__(self, platform, period_ns, enable_debug=False):
        super().__init__()
        self.platform = platform
        if platform in pynq_part_map:
            self.fpga_part = pynq_part_map[platform]
        else:
            # Alveo card with the island flow's Vivado-only shell (rwislands baseline)
            from finn.util.basic import vitis_part_map

            self.fpga_part = vitis_part_map[platform]
        self.period_ns = period_ns
        self.enable_debug = 1 if enable_debug else 0

    def apply(self, model):
        versal = is_versal(self.fpga_part)
        golden_dir = None
        if versal:
            clk_pin = "versal_cips_0/pl0_ref_clk"
            rst_pin = "rst_pl0/peripheral_aresetn"
            golden_dir = get_pynq_golden_dir(self.platform)
            missing = [
                f for f in pynq_golden_files if not os.path.isfile(os.path.join(golden_dir, f))
            ]
            if missing:
                raise Exception(
                    "Golden reference files missing from %s: %s." % (golden_dir, ", ".join(missing))
                )
            template = templates.custom_versal_shell_template
            check_versal_shell_clk2x(model, self.platform)
        else:
            clk_pin = "smartconnect_0/aclk"
            rst_pin = "smartconnect_0/aresetn"
            template = templates.custom_zynq_shell_template

        # create a config file and empty list of xo files
        config = []
        idma_idx = 0
        odma_idx = 0
        aximm_idx = 0
        axilite_idx = 0
        instance_names = {}
        dr_hooks = []
        for node in model.graph.node:
            assert node.op_type == "StreamingDataflowPartition", "Invalid link graph"
            sdp_node = getCustomOp(node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)

            dr_dcp = kernel_model.get_metadata_prop("dynarapid_routed_dcp")
            if dr_dcp is not None:
                # kernel pre-implemented by DynaRapid (legacy kernel-only mode): instantiate its
                # interface wrapper (black-box core) and fill the core with the routed checkpoint
                # before opt_design, locking its placement and routing
                instance_names[node.name] = node.name
                wrapper_file = kernel_model.get_metadata_prop("dynarapid_wrapper_file")
                wrapper_name = kernel_model.get_metadata_prop("dynarapid_wrapper_name")
                core_name = kernel_model.get_metadata_prop("dynarapid_core_name")
                config.append("add_files -norecurse %s" % wrapper_file)
                config.append("update_compile_order -fileset sources_1")
                config.append(
                    "create_bd_cell -type module -reference %s %s" % (wrapper_name, node.name)
                )
                dr_hooks.append(
                    "set c [get_cells -hier -filter {ORIG_REF_NAME == %s || REF_NAME == %s}]\n"
                    "read_checkpoint -cell $c %s\n"
                    "lock_design -level routing $c" % (core_name, core_name, dr_dcp)
                )
                sdp_node.set_nodeattr("instance_name", instance_names[node.name])
                config.append(
                    "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s]" % (node.name, clk_pin)
                )
                config.append(
                    "connect_bd_net [get_bd_pins %s/ap_rst_n] [get_bd_pins %s]"
                    % (node.name, rst_pin)
                )
                for i in range(len(node.input)):
                    producer = model.find_producer(node.input[i])
                    if producer is not None:
                        j = list(producer.output).index(node.input[i])
                        config.append(
                            "connect_bd_intf_net [get_bd_intf_pins %s/s_axis_%d] "
                            "[get_bd_intf_pins %s/m_axis_%d]"
                            % (node.name, i, instance_names[producer.name], j)
                        )
                continue

            ipstitch_path = kernel_model.get_metadata_prop("vivado_stitch_proj")
            if ipstitch_path is None or (not os.path.isdir(ipstitch_path)):
                raise Exception(
                    "No stitched IPI design found for %s, apply CreateStitchedIP first." % node.name
                )

            vivado_stitch_vlnv = kernel_model.get_metadata_prop("vivado_stitch_vlnv")
            if vivado_stitch_vlnv is None:
                raise Exception("No vlnv found for %s, apply CreateStitchedIP first." % node.name)

            ip_dirs = ["list"]
            ip_dirs += collect_ip_dirs(kernel_model, ipstitch_path)
            ip_dirs_str = "[%s]" % (" ".join(ip_dirs))
            # the repositories collected in a Tcl variable: reading the property back returns
            # a truncated value ("...") once it is long, which dropped a partition's stitched
            # IP from the catalog (ResNet50, ~600 nodes: "IP definition not found", BD 5-336)
            config.append("lappend ::finn_ip_repos {*}%s" % ip_dirs_str)
            config.append("set_property ip_repo_paths $::finn_ip_repos [current_project]")
            config.append("update_ip_catalog -rebuild -scan_changes")

            ifnames = eval(kernel_model.get_metadata_prop("vivado_stitch_ifnames"))
            if ifnames.get("clk2x"):
                raise Exception(
                    "Kernel %s has an ap_clk2x input, which the shell cannot drive: "
                    "stitch it with the internal clock generator (clk2x_gen)." % node.name
                )

            # gather info on connectivity
            # assume each node connected to outputs/inputs is DMA:
            # has axis, aximm and axilite
            # everything else is axis-only
            # assume only one connection from each ip to the next
            # all aximm allocated to DDR[0]
            # all kernels allocated to SLR0
            if len(node.input) == 0:
                producer = None
            else:
                producer = model.find_producer(node.input[0])
            consumer = model.find_consumers(node.output[0])
            # define kernel instances
            # name kernels connected to graph inputs as idmaxx
            # name kernels connected to graph outputs as odmaxx
            if (producer is None) or (consumer == []):
                # TODO not a good way of checking for external inp&out
                # should look at the list of top-level in/out instead
                if producer is None:
                    instance_names[node.name] = "idma" + str(idma_idx)
                    idma_idx += 1
                elif consumer == []:
                    instance_names[node.name] = "odma" + str(odma_idx)
                    odma_idx += 1
                config.append(
                    "create_bd_cell -type ip -vlnv %s %s"
                    % (vivado_stitch_vlnv, instance_names[node.name])
                )
                config.append(
                    "connect_bd_intf_net [get_bd_intf_pins %s/m_axi_gmem0] "
                    "[get_bd_intf_pins smartconnect_0/S%02d_AXI]"
                    % (instance_names[node.name], aximm_idx)
                )
                assert len(ifnames["axilite"]) == 1, "Must have 1 AXI lite interface on IODMA nodes"
                axilite_intf_name = ifnames["axilite"][0]
                assert axilite_intf_name is not None
                config.append(
                    "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                    "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]"
                    % (instance_names[node.name], axilite_intf_name, axilite_idx)
                )
                # assign_bd_address with appropriate range/offset
                config.append(
                    "assign_axi_addr_proc %s/%s" % (instance_names[node.name], axilite_intf_name)
                )

                aximm_idx += 1
                axilite_idx += 1
            else:
                instance_names[node.name] = node.name
                config.append(
                    "create_bd_cell -type ip -vlnv %s %s"
                    % (vivado_stitch_vlnv, instance_names[node.name])
                )
                for axilite_intf_name in ifnames["axilite"]:
                    config.append(
                        "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                        "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]"
                        % (instance_names[node.name], axilite_intf_name, axilite_idx)
                    )
                    # assign_bd_address with appropriate range/offset
                    config.append(
                        "assign_axi_addr_proc %s/%s"
                        % (instance_names[node.name], axilite_intf_name)
                    )
                    axilite_idx += 1
            sdp_node.set_nodeattr("instance_name", instance_names[node.name])

            config.append(
                "connect_bd_net [get_bd_pins %s/ap_clk] "
                "[get_bd_pins %s]" % (instance_names[node.name], clk_pin)
            )
            config.append(
                "connect_bd_net [get_bd_pins %s/ap_rst_n] "
                "[get_bd_pins %s]" % (instance_names[node.name], rst_pin)
            )
            # connect streams
            if producer is not None:
                for i in range(len(node.input)):
                    producer = model.find_producer(node.input[i])
                    if producer is not None:
                        j = list(producer.output).index(node.input[i])
                        config.append(
                            "connect_bd_intf_net [get_bd_intf_pins %s/s_axis_%d] "
                            "[get_bd_intf_pins %s/m_axis_%d]"
                            % (
                                instance_names[node.name],
                                i,
                                instance_names[producer.name],
                                j,
                            )
                        )

        # create a temporary folder for the project
        vivado_pynq_proj_dir = make_build_dir(prefix="vivado_pynq_proj_")
        model.set_metadata_prop("vivado_pynq_proj", vivado_pynq_proj_dir)

        fclk_mhz = int(1 / (self.period_ns * 0.001))

        # create a TCL recipe for the project
        ipcfg = vivado_pynq_proj_dir + "/ip_config.tcl"
        config = "\n".join(config) + "\n"
        num_workers = get_num_default_workers()
        assert num_workers >= 0, "Number of workers must be nonnegative."
        if num_workers == 0:
            num_workers = mp.cpu_count()
        run_settings = ""
        if dr_hooks:
            hook_file = vivado_pynq_proj_dir + "/dynarapid_insert_kernels.tcl"
            with open(hook_file, "w") as f:
                f.write("\n".join(dr_hooks) + "\n")
            model.set_metadata_prop("dynarapid_hook", hook_file)
            # the added wrapper sources must not become the design top
            run_settings = "set_property top finn_link_wrapper [current_fileset]\n"
            run_settings += "update_compile_order -fileset sources_1\n"
            run_settings += "set_property STEPS.OPT_DESIGN.TCL.PRE %s [get_runs impl_1]" % hook_file
        alveo = self.platform not in pynq_part_map
        if alveo:
            # Alveo card with the island flow's Vivado-only shell (the global Vivado baseline of
            # finn.util.rwislands on Alveo: same shell block design, one implementation)
            from finn.util.basic import vitis_part_map
            from finn.util.dynarapid.shell import alveo_vivado_project_tcl

            template = alveo_vivado_project_tcl(
                vitis_part_map[self.platform],
                self.period_ns,
                axilite_idx,
                aximm_idx,
                config,
                vivado_pynq_proj_dir,
                num_workers,
            )
        template_repl = {
            "@FREQ_MHZ@": fclk_mhz,
            "@NUM_AXILITE@": axilite_idx,
            "@NUM_AXIMM@": aximm_idx,
            "@BOARD@": self.platform,
            "@FPGA_PART@": self.fpga_part,
            "@CONFIG@": config,
            "@ENABLE_DEBUG@": self.enable_debug,
            "@NUM_WORKERS@": num_workers,
            "@RUN_SETTINGS@": run_settings,
            "@GOLDEN_DIR@": golden_dir,
        }
        for key, val in template_repl.items():
            if val is not None:
                template = template.replace(key, str(val))
        with open(ipcfg, "w") as f:
            f.write(template)

        # launch the synthesis; synth_project.sh repeats the run by hand
        run_tool(
            ["vivado", "-mode", "batch", "-source", ipcfg],
            cwd=vivado_pynq_proj_dir,
            replay=vivado_pynq_proj_dir + "/synth_project.sh",
        )
        if alveo:
            # no PYNQ hardware handoff for the Alveo shell; reports written by the project script
            bitfile_name = vivado_pynq_proj_dir + "/finn_zynq_link.runs/impl_1/top_wrapper.bit"
            if not os.path.isfile(bitfile_name):
                raise Exception(
                    "Synthesis failed, no bitfile found. Check logs under %s" % vivado_pynq_proj_dir
                )
            deploy_bitfile_name = vivado_pynq_proj_dir + "/resizer.bit"
            copy(bitfile_name, deploy_bitfile_name)
            model.set_metadata_prop("bitfile", deploy_bitfile_name)
            model.set_metadata_prop("hw_handoff", "")
            model.set_metadata_prop("vivado_synth_rpt", vivado_pynq_proj_dir + "/synth_report.xml")
            model.set_metadata_prop(
                "vivado_timing_rpt", vivado_pynq_proj_dir + "/timing_summary.rpt"
            )
            return (model, False)
        deliverables = [
            vivado_pynq_proj_dir + "/finn_link/finn_link.runs/impl_1/finn_link_wrapper.bit",
            vivado_pynq_proj_dir + "/finn_link/finn_link.runs/impl_1/finn_link_wrapper_pld.pdi",
        ]
        bitfile_name = next((f for f in deliverables if os.path.isfile(f)), None)
        if bitfile_name is None:
            raise Exception(
                "Synthesis failed, no deliverable (bitfile/pdi) found. Check logs under %s"
                % vivado_pynq_proj_dir
            )
        deploy_bitfile_name = vivado_pynq_proj_dir + "/resizer" + os.path.splitext(bitfile_name)[1]
        copy(bitfile_name, deploy_bitfile_name)
        # set bitfile attribute
        model.set_metadata_prop("bitfile", deploy_bitfile_name)
        hwh_name_alts = [
            vivado_pynq_proj_dir
            + "/finn_link/finn_link.gen/sources_1/bd/finn_link/hw_handoff/finn_link.hwh",
            vivado_pynq_proj_dir
            + "/finn_link/finn_link.srcs/sources_1/bd/finn_link/hw_handoff/finn_link.hwh",
        ]
        hwh_name = None
        for hwh_name_cand in hwh_name_alts:
            if os.path.isfile(hwh_name_cand):
                hwh_name = hwh_name_cand
        if hwh_name is None or not os.path.isfile(hwh_name):
            raise Exception(
                "Synthesis failed, no hwh found. Check logs under %s" % vivado_pynq_proj_dir
            )
        deploy_hwh_name = vivado_pynq_proj_dir + "/resizer.hwh"
        copy(hwh_name, deploy_hwh_name)
        model.set_metadata_prop("hw_handoff", deploy_hwh_name)
        # filename for the synth utilization report
        synth_report_filename = vivado_pynq_proj_dir + "/synth_report.xml"
        model.set_metadata_prop("vivado_synth_rpt", synth_report_filename)
        # filename for the post-route timing summary report
        timing_report_filename = vivado_pynq_proj_dir + "/timing_summary_routed.rpt"
        model.set_metadata_prop("vivado_timing_rpt", timing_report_filename)
        return (model, False)


class PYNQBuild(Transformation):
    """Best-effort attempt at building the accelerator for Pynq.
    It assumes the model has only fpgadataflow nodes. Kernels with double-pumped
    nodes derive their ap_clk2x from the PL clock by an internal clock generator
    (CreateStitchedIP clk2x_gen); the Versal shell rejects them.
    """

    def __init__(
        self,
        platform,
        period_ns,
        enable_debug=False,
        partition_model_dir=None,
        dynarapid=None,
    ):
        super().__init__()
        # dynarapid: None (regular Vivado implementation) or a dict of options of the DynaRapid /
        # RapidWright island flows (finn.util.dynarapid, finn.util.rwislands): {"flow": "islands"}
        # builds the whole accelerator by parallel island P&R into a pre-implemented shell
        self.dynarapid = dynarapid
        if platform in pynq_part_map:
            self.fpga_part = pynq_part_map[platform]
        else:
            # Alveo card with the island flow's Vivado-only shell (no Vitis platform): the island
            # flow, or the global Vivado baseline on the same shell (dynarapid=None)
            from finn.util.basic import vitis_part_map

            assert dynarapid is None or dynarapid.get("flow") == "islands", (
                "%s: PYNQBuild supports Alveo parts with the island flow or plain Vivado" % platform
            )
            self.fpga_part = vitis_part_map[platform]
        # Alveo (Vivado-only shell): 512-bit IODMAs as in FINN's Vitis flow
        self.axi_port_width = pynq_native_port_width.get(platform, 512)
        self.period_ns = period_ns
        self.platform = platform
        self.enable_debug = enable_debug
        self.partition_model_dir = partition_model_dir

    def dynarapid_kernel(self, kernel_model, name):
        """Place and route a kernel with DynaRapid and generate its interface wrapper."""
        opts = dict(self.dynarapid)
        out_dir = opts.pop("out_dir", None) or make_build_dir("dynarapid_%s_" % name)
        kernel_model = kernel_model.transform(
            DynaRapidPnR(
                self.fpga_part,
                self.period_ns,
                out_dir=out_dir,
                no_clock=True,
                check=False,
                **opts,
            )
        )
        ins, outs = external_ports(kernel_model)
        core_name = "%s_dynarapid_core" % name
        wrapper_name = "%s_dynarapid" % name
        wrapper_file = os.path.join(out_dir, wrapper_name + ".v")
        with open(wrapper_file, "w") as f:
            f.write(kernel_wrapper_verilog(wrapper_name, core_name, ins, outs))
        kernel_model.set_metadata_prop("dynarapid_wrapper_file", wrapper_file)
        kernel_model.set_metadata_prop("dynarapid_wrapper_name", wrapper_name)
        kernel_model.set_metadata_prop("dynarapid_core_name", core_name)
        return kernel_model

    def apply_dynarapid_shell(self, model, sdp_nodes):
        """The whole accelerator (IODMAs and compute layers) is placed and routed by
        DynaRapid and inserted into a pre-implemented shell (finn.util.dynarapid.zynq):
        no stitched IP, no accelerator block design, no Vivado P&R of the accelerator."""

        from finn.util.dynarapid.components import (
            component_name,
            reuse_ip_attrs,
            save_ip_attrs,
        )
        from finn.util.dynarapid.zynq import default_library_dir, dynarapid_zynq_build
        from finn.util.fpgadataflow import is_hls_node

        opts = dict(self.dynarapid)
        library_dir = opts.get("library_dir") or default_library_dir(self.fpga_part)

        def prepare(sdp_node):
            prefix = sdp_node.name + "_"
            sdp_inst = getCustomOp(sdp_node)
            dataflow_model_filename = sdp_inst.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)
            if opts.get("split"):
                # island flow: dominant MVAUs split into parallel parts (smaller islands); before
                # the FIFOs, which the parts' branches need
                from finn.transformation.fpgadataflow.split_large_mvau import (
                    SplitLargeMVAU,
                )

                if opts["split"] == "tiles":
                    # every part fits an overlay tile (rwislands.overlay)
                    from finn.util.rwislands.overlay import tile_split_limits

                    kernel_model = kernel_model.transform(
                        SplitLargeMVAU(
                            n_parts=16,
                            k_max=64,
                            fpgapart=self.fpga_part,
                            max_res=tile_split_limits(self.fpga_part),
                        )
                    )
                else:
                    kernel_model = kernel_model.transform(
                        SplitLargeMVAU(n_parts=int(opts["split"]))
                    )
            kernel_model = kernel_model.transform(InsertFIFO())
            kernel_model = kernel_model.transform(SpecializeLayers(self.fpga_part))
            kernel_model = kernel_model.transform(GiveUniqueNodeNames(prefix))
            # HLS nodes identical to ones of an earlier build reuse their IP
            dcps = {
                n.name: component_name(kernel_model, n, self.fpga_part, self.period_ns)
                for n in kernel_model.graph.node
            }
            for n in kernel_model.graph.node:
                if is_hls_node(n) and getCustomOp(n).get_nodeattr("ip_path") == "":
                    reuse_ip_attrs(n, dcps[n.name], library_dir)
            kernel_model = kernel_model.transform(PrepareIP(self.fpga_part, self.period_ns))
            kernel_model.save(dataflow_model_filename)
            return dataflow_model_filename, dcps

        def finish(dataflow_model_filename, dcps):
            kernel_model = ModelWrapper(dataflow_model_filename)
            for n in kernel_model.graph.node:
                if is_hls_node(n):
                    save_ip_attrs(n, dcps[n.name], library_dir)
            kernel_model.set_metadata_prop("platform", "pynq-iodma")
            kernel_model.save(dataflow_model_filename)
            return kernel_model

        # the partition models as they were before, for the fallback to the regular flow
        for n in sdp_nodes:
            f = getCustomOp(n).get_nodeattr("model")
            shutil.copy(f, f + ".pre_dynarapid.onnx")
        # code generation one partition after the other; the HLS synthesis of all partitions
        # (e.g. the input and the output IODMA, ~50 s each) concurrently, each partition in its
        # own spawned process: HLSSynthIP forks a multiprocessing pool, which can deadlock when
        # forked from several threads of one process (MobileNet hung this way)
        prepared = [prepare(n) for n in sdp_nodes]
        if opts.get("flow") == "islands" and len(prepared) > 1:
            from qonnx.util.basic import get_num_default_workers

            _hls_synth_partitions([f for f, _ in prepared], get_num_default_workers())
        else:
            for f, _ in prepared:
                _hls_synth_partition(f)
        kernel_models = [finish(f, dcps) for f, dcps in prepared]
        out_dir = opts.get("out_dir") or make_build_dir("dynarapid_zynq_")
        if opts.get("flow") == "islands":
            # island flow (finn.util.rwislands): no component library, RapidWright stitching
            from finn.util.rwislands.flow import rw_islands_zynq_build

            res = rw_islands_zynq_build(
                kernel_models,
                self.platform,
                self.fpga_part,
                self.period_ns,
                out_dir,
                shell_lib=opts.get("shell_lib")
                or os.path.join(os.environ["FINN_BUILD_DIR"], "rwislands", "shells"),
                islands=opts.get("islands", "auto"),
                workers=opts.get("workers"),
            )
        else:
            res = dynarapid_zynq_build(
                kernel_models,
                self.platform,
                self.fpga_part,
                self.period_ns,
                out_dir,
                library_dir=library_dir,
                shell_lib=opts.get("shell_lib"),
                workers=opts.get("workers"),
            )
        model.set_metadata_prop("dynarapid_result", json.dumps(res))
        if res["status"] != "ok":
            msg = "DynaRapid bitfile flow failed (%s), see %s" % (res["status"], out_dir)
            # fallback (default): FINN's regular flow on the original partition models, so that
            # a build never ends with a bitfile that failed (or without one)
            assert opts.get("fallback", True), msg
            warnings.warn(msg + "; falling back to the regular Vivado flow")
            for n in sdp_nodes:
                f = getCustomOp(n).get_nodeattr("model")
                shutil.copy(f + ".pre_dynarapid.onnx", f)
            model.set_metadata_prop("dynarapid_fallback", res["status"])
            return self.apply_native(model, sdp_nodes, dynarapid_kernels=False)
        model.set_metadata_prop("vivado_pynq_proj", out_dir)
        model.set_metadata_prop("bitfile", res["bitfile"])
        model.set_metadata_prop("hw_handoff", res["hwh"] or "")
        model.set_metadata_prop(
            "vivado_synth_rpt",
            res.get("utilization_xml") or os.path.join(out_dir, "assembly", "utilization.rpt"),
        )
        # (a tile overlay has no global timing report: one per tile, timing in the result)
        model.set_metadata_prop("vivado_timing_rpt", res.get("timing_rpt") or "")
        if res.get("partial_bitfiles"):
            model.set_metadata_prop("partial_bitfiles", json.dumps(res["partial_bitfiles"]))
        model.set_metadata_prop("platform", "pynq-iodma")
        return (model, False)

    def apply(self, model):
        if is_versal(self.fpga_part):
            check_versal_shell_clk2x(model, self.platform)
        # first infer layouts
        model = model.transform(InferDataLayouts())
        # prepare at global level, then break up into kernels
        prep_transforms = [
            InsertIODMA(self.axi_port_width),
            InsertDWC(),
            SpecializeLayers(self.fpga_part),
            Floorplan(),
            CreateDataflowPartition(partition_model_dir=self.partition_model_dir),
        ]
        for trn in prep_transforms:
            model = model.transform(trn)
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(GiveReadableTensorNames())
        # Build each kernel individually
        sdp_nodes = model.get_nodes_by_op_type("StreamingDataflowPartition")
        if self.dynarapid is not None and self.dynarapid.get("shell", True):
            return self.apply_dynarapid_shell(model, sdp_nodes)
        return self.apply_native(model, sdp_nodes, dynarapid_kernels=self.dynarapid is not None)

    def apply_native(self, model, sdp_nodes, dynarapid_kernels):
        """FINN's regular flow: stitched IP per partition, shell block design, Vivado
        implementation (dynarapid_kernels: legacy kernel-only DynaRapid mode)."""
        for sdp_node in sdp_nodes:
            prefix = sdp_node.name + "_"
            sdp_node = getCustomOp(sdp_node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)
            kernel_model = kernel_model.transform(InsertFIFO())
            kernel_model = kernel_model.transform(SpecializeLayers(self.fpga_part))
            kernel_model = kernel_model.transform(GiveUniqueNodeNames(prefix))
            kernel_model.save(dataflow_model_filename)
            kernel_model = kernel_model.transform(PrepareIP(self.fpga_part, self.period_ns))
            kernel_model = kernel_model.transform(HLSSynthIP())
            is_dma = any(n.op_type.startswith("IODMA") for n in kernel_model.graph.node)
            if dynarapid_kernels and not is_dma:
                kernel_model = self.dynarapid_kernel(kernel_model, sdp_node.onnx_node.name)
            else:
                kernel_model = kernel_model.transform(
                    CreateStitchedIP(
                        self.fpga_part, self.period_ns, sdp_node.onnx_node.name, clk2x_gen=True
                    )
                )
            kernel_model.set_metadata_prop("platform", "pynq-iodma")
            kernel_model.save(dataflow_model_filename)
        # Assemble design from IPs
        model = model.transform(
            MakePYNQProject(self.platform, self.period_ns, enable_debug=self.enable_debug)
        )

        # set platform attribute for correct remote execution
        model.set_metadata_prop("platform", "pynq-iodma")

        return (model, False)
