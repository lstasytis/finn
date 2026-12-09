# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-layer points of the place-and-route scalability benchmark: one hardware layer, scaled in
two dimensions, parallelism (PE x SIMD) and data width (bits), built and timed exactly like the
full models (pnr_scaling.build_model: one DFX island in the cached shell; IODMAs, width
converters and FIFOs around the layer as in any FINN accelerator).

  LAYERS[kind] = {"par": [labels], "width": [labels], "make": f(i_par, i_width) -> ModelWrapper}
  layer_model(kind, i_par, i_width)                 the (cached) model file of a cell
  build_layer_point(kind, i_par, i_width, board, mhz)  the timed build, one results row

The largest cell of every layer is meant to take on the order of 20 % of the device.
"""

import numpy as np
import os
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import pnr_scaling as ps

WIDTHS = (2, 4, 6, 8)


def _finish(model, impl="rtl", **attrs):
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    for n in model.graph.node:
        inst = getCustomOp(n)
        inst.set_nodeattr("preferred_impl_style", impl)
        for k, v in attrs.items():
            inst.set_nodeattr(k, v)
    return model


def _acc_dt(idt, wdt, n):
    """Accumulator type of n products of idt x wdt values."""
    lo = n * min(idt.min() * wdt.max(), idt.max() * wdt.min(), 0)
    hi = n * max(idt.max() * wdt.max(), idt.min() * wdt.min())
    return DataType.get_smallest_possible(lo) if abs(lo) > hi else DataType.get_smallest_possible(-hi - 1)


# --- MVAU: MW x MH matrix, PE x SIMD multipliers ----------------------------------------------
MVAU_DIM = 128
MVAU_FOLD = ((16, 16), (32, 32), (64, 32), (64, 64), (128, 64))  # (PE, SIMD); the last: ~2000 DSPs


def make_mvau(i_par, i_width):
    pe, simd = MVAU_FOLD[i_par]
    b = WIDTHS[i_width]
    mw = mh = MVAU_DIM
    idt, wdt = DataType["UINT%d" % b], DataType["INT%d" % b]
    odt = _acc_dt(idt, wdt, mw)
    W = gen_finn_dt_tensor(wdt, (mw, mh))
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, mw])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, mh])
    node = helper.make_node(
        "MVAU", ["inp", "weights"], ["outp"], domain="finn.custom_op.fpgadataflow", backend="fpgadataflow",
        MW=mw, MH=mh, SIMD=simd, PE=pe, inputDataType=idt.name, weightDataType=wdt.name, outputDataType=odt.name,
        ActVal=0, noActivation=1, mem_mode="internal_decoupled",
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "mvau", [inp], [outp]), producer_name="layer"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", odt)
    model.set_tensor_datatype("weights", wdt)
    model.set_initializer("weights", W)
    return _finish(model)


# --- VVAU: depthwise 3x3 over CH channels, PE channels x SIMD kernel positions in parallel ------
VVAU_CH, VVAU_K, VVAU_DIM = 256, 3, 16
VVAU_FOLD = ((16, 1), (64, 1), (128, 3), (256, 3), (256, 9))


def make_vvau(i_par, i_width):
    pe, simd = VVAU_FOLD[i_par]
    b = WIDTHS[i_width]
    ch, k, dim = VVAU_CH, VVAU_K, VVAU_DIM
    idt, wdt = DataType["UINT%d" % b], DataType["INT%d" % b]
    odt = _acc_dt(idt, wdt, k * k)
    W = gen_finn_dt_tensor(wdt, (ch, 1, k, k))
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, dim, dim, k * k * ch])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, dim, dim, ch])
    node = helper.make_node(
        "VVAU", ["inp", "weights"], ["outp"], domain="finn.custom_op.fpgadataflow", backend="fpgadataflow",
        PE=pe, SIMD=simd, Dim=[dim, dim], Channels=ch, Kernel=[k, k], resType="dsp", ActVal=0,
        inputDataType=idt.name, weightDataType=wdt.name, outputDataType=odt.name, noActivation=1,
        mem_mode="internal_decoupled",
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "vvau", [inp], [outp]), producer_name="layer"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", odt)
    model.set_tensor_datatype("weights", wdt)
    model.set_initializer("weights", W)
    model.set_tensor_shape("weights", (ch, 1, k, k))
    return _finish(model)


# --- Thresholding: CH channels with their own thresholds, PE channels in parallel ---------------
THR_CH = 1024
THR_PE = (16, 64, 256, 512, 1024)


def make_thresholding(i_par, i_width):
    """width = bits of the activation (2^b - 1 thresholds per channel); input 2b + 4 bits wide."""
    from finn.transformation.fpgadataflow.convert_to_hw_layers import InferThresholdingLayer

    pe, b, ch = THR_PE[i_par], WIDTHS[i_width], THR_CH
    idt, odt = DataType["INT%d" % (2 * b + 4)], DataType["UINT%d" % b]
    rng = np.random.default_rng(b * 1000 + ch)
    T = np.sort(rng.integers(idt.min(), idt.max(), size=(ch, 2**b - 1)), axis=1).astype(np.float32)
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, ch])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, ch])
    thr = helper.make_tensor_value_info("thresh", TensorProto.FLOAT, T.shape)
    node = helper.make_node("MultiThreshold", ["inp", "thresh"], ["outp"], domain="qonnx.custom_op.general",
                            out_dtype=odt.name, out_bias=0.0, out_scale=1.0, data_layout="NC")
    model = ModelWrapper(helper.make_model(helper.make_graph([node], "thr", [inp], [outp], value_info=[thr]),
                                           producer_name="layer"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", odt)
    model.set_tensor_datatype("thresh", idt)
    model.set_initializer("thresh", T)
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferThresholdingLayer())
    assert model.graph.node[0].op_type == "Thresholding", "MultiThreshold not converted"
    return _finish(model, PE=pe)


# --- sliding window generator: 3x3 window over CH channels, SIMD channels per word --------------
SWG_CH, SWG_K, SWG_DIM = 512, 3, 32
SWG_SIMD = (32, 128, 256, 512, 512)  # the last one with parallel_window (all 9 positions at once)


def make_swg(i_par, i_width):
    from finn.transformation.fpgadataflow.convert_to_hw_layers import InferConvInpGen

    simd, b = SWG_SIMD[i_par], WIDTHS[i_width]
    ch, k, dim = SWG_CH, SWG_K, SWG_DIM
    od = dim - k + 1
    idt = DataType["UINT%d" % b]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, dim, dim, ch])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, od, od, k * k * ch])
    node = helper.make_node("Im2Col", ["inp"], ["outp"], domain="finn.custom_op.general", stride=[1, 1],
                            kernel_size=[k, k], input_shape=str((1, dim, dim, ch)), dilations=[1, 1],
                            pad_amount=[0, 0, 0, 0], pad_value=0, depthwise=0)
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "swg", [inp], [outp]), producer_name="layer"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", idt)
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferConvInpGen())
    assert model.graph.node[0].op_type == "ConvolutionInputGenerator", "Im2Col not converted"
    attrs = {"SIMD": simd}
    if i_par == len(SWG_SIMD) - 1:
        attrs["parallel_window"] = 1
    return _finish(model, **attrs)


LAYERS = {
    "mvau": {"make": make_mvau, "par": ["PE %d x SIMD %d" % f for f in MVAU_FOLD], "width": ["%d bit" % w for w in WIDTHS],
             "what": "MVAU\\_rtl, %d x %d matrix, weights and inputs b bits" % (MVAU_DIM, MVAU_DIM)},
    "vvau": {"make": make_vvau, "par": ["PE %d x SIMD %d" % f for f in VVAU_FOLD], "width": ["%d bit" % w for w in WIDTHS],
             "what": "VVAU (RTL on Versal, HLS on UltraScale+), depthwise 3x3, %d channels, weights and inputs b bits" % VVAU_CH},
    "thresholding": {"make": make_thresholding, "par": ["PE %d" % p for p in THR_PE], "width": ["%d bit" % w for w in WIDTHS],
                     "what": "Thresholding\\_rtl, %d channels, b-bit activation, (2b+4)-bit input" % THR_CH},
    "swg": {"make": make_swg, "par": ["SIMD %d" % s for s in SWG_SIMD[:-1]] + ["SIMD %d, par. window" % SWG_SIMD[-1]],
            "width": ["%d bit" % w for w in WIDTHS],
            "what": "ConvolutionInputGenerator\\_rtl, 3x3 window, %d channels, b-bit inputs" % SWG_CH},
}


def layer_file(kind, i_par, i_width, board):
    return os.path.join(ps.base_dir(), "layers", "models", board, "%s_p%d_w%d.onnx" % (kind, i_par, i_width))


def layer_model(kind, i_par, i_width, board):
    """The cell's model file, specialized for the board's part (the IODMA insertion asks the
    layer for its folded shapes, which e.g. the sliding window generator only knows once it is
    specialized)."""
    from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
    from finn.util.basic import part_map

    f = layer_file(kind, i_par, i_width, board)
    if not os.path.isfile(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        m = LAYERS[kind]["make"](i_par, i_width)
        m = m.transform(SpecializeLayers(part_map[board]))
        m = m.transform(GiveUniqueNodeNames())
        m.save(f + ".tmp.onnx")
        os.replace(f + ".tmp.onnx", f)
    return f


def layer_dir(kind, i_par, i_width, board, mhz, tag=""):
    """tag: suffix of the run directory (a repeat or a variant; the untagged run stays)."""
    return os.path.join(ps.base_dir(), "layers", "runs", board, "clk%d" % mhz, "%s_p%d_w%d%s" % (kind, i_par, i_width, tag))


def build_layer_point(kind, i_par, i_width, board, mhz, workers=16, timeout=None, tag=""):
    rec = ps.build_model(layer_model(kind, i_par, i_width, board), layer_dir(kind, i_par, i_width, board, mhz, tag), board,
                         mhz, workers, timeout=timeout)
    rec.update(layer=kind, i_par=i_par, i_width=i_width, par=LAYERS[kind]["par"][i_par],
               width=LAYERS[kind]["width"][i_width], board=board, mhz=mhz, tag=tag)
    return rec


def layer_results(suffix=""):
    """suffix: the results of a variant (results_<suffix>.jsonl), kept apart from the sweep's."""
    return os.path.join(ps.results_dir(), "layers", "results%s.jsonl" % ("_" + suffix if suffix else ""))
