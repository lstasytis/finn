# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""ExtractSubgraph: reduce a dataflow model to a set of its nodes (one node, the first k nodes,
any connected or unconnected selection), as a QONNX transformation."""

from onnx import TensorProto, helper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import RemoveUnusedTensors

# attributes of generated IP: a piece is generated and synthesized again in its own build
IP_ATTRS = ("code_gen_dir_ipgen", "ipgen_path", "ip_path", "ip_vlnv", "code_gen_dir_cppsim", "executable_path",
            "rtlsim_so")


class ExtractSubgraph(Transformation):
    """Keep only the nodes `keep` (node names, or indices into graph.node) of the graph.

    Every other node is removed. A tensor that enters the kept nodes from outside (and is not an
    initializer) becomes a graph input, a tensor that leaves them (read by a removed node, or a
    graph output) a graph output; any number of each. The value infos of tensors that no longer
    exist are dropped, initializers of the kept nodes stay. The new graph inputs / outputs get
    the data types the kept nodes declare for them. With clear_ip (default) the generated-IP
    attributes of the kept nodes are emptied.

    After apply: self.inputs, self.outputs (tensor names)."""

    def __init__(self, keep, clear_ip=True):
        super().__init__()
        self.keep = list(keep)
        self.clear_ip = clear_ip
        self.inputs, self.outputs = [], []

    def apply(self, model):
        graph = model.graph
        keep = {graph.node[k].name if isinstance(k, int) else k for k in self.keep}
        kept = [n for n in graph.node if n.name in keep]
        assert len(kept) == len(keep), "unknown nodes: %s" % sorted(keep - {n.name for n in kept})
        inits = {i.name for i in graph.initializer}
        produced = {o for n in kept for o in n.output}
        read_outside = {i for n in graph.node if n.name not in keep for i in n.input}
        graph_out = {o.name for o in graph.output}
        ins, outs = [], []
        for n in kept:
            for i in n.input:
                if i and i not in produced and i not in inits and i not in ins:
                    ins.append(i)
            for o in n.output:
                if (o in read_outside or o in graph_out) and o not in outs:
                    outs.append(o)

        def info(t):
            return helper.make_tensor_value_info(t, TensorProto.FLOAT, model.get_tensor_shape(t))

        new_in, new_out = [info(t) for t in ins], [info(t) for t in outs]
        # delete all other nodes
        for n in [n for n in graph.node if n.name not in keep]:
            graph.node.remove(n)
        # the cut tensors are the graph's inputs / outputs now (and no longer intermediate tensors)
        del graph.input[:]
        del graph.output[:]
        graph.input.extend(new_in)
        graph.output.extend(new_out)
        for v in [v for v in graph.value_info if v.name in ins or v.name in outs]:
            graph.value_info.remove(v)
        # tensor infos, annotations and initializers of tensors that are no longer present
        model = model.transform(RemoveUnusedTensors())
        for n in model.graph.node:
            try:
                inst = getCustomOp(n)
            except Exception:  # noqa: BLE001 (a standard ONNX node: nothing to annotate)
                continue
            for k, t in enumerate(n.input):
                if t in ins:
                    model.set_tensor_datatype(t, inst.get_input_datatype(k))
            for k, t in enumerate(n.output):
                if t in outs:
                    model.set_tensor_datatype(t, inst.get_output_datatype(k))
            if self.clear_ip:
                have = {a.name for a in n.attribute}
                for a in IP_ATTRS:
                    if a in have:
                        inst.set_nodeattr(a, "")
        self.inputs, self.outputs = ins, outs
        return (model, False)  # applied once
