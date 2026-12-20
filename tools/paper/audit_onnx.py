"""Inspect actual ONNX files; no inference or model mutation."""
import argparse
from collections import Counter
from pathlib import Path
from common import sha256, write_json


def inspect(path):
    import onnx
    m = onnx.load(path)
    onnx.checker.check_model(m)
    m = onnx.shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
              for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info)}
    constants = {v.name for v in m.graph.initializer}
    # Constant-only subgraphs are also static, even if they are not initializers.
    for n in m.graph.node:
        if n.op_type == 'Constant' or (n.input and all(v in constants for v in n.input if v)):
            constants.update(n.output)
    dynamic_conv = []
    for n in m.graph.node:
        if n.op_type == 'Conv' and n.input[1] not in constants:
            dynamic_conv.append({'name': n.name, 'inputs': list(n.input),
                                 'shapes': [shapes.get(v) for v in n.input],
                                 'attributes': {a.name: onnx.helper.get_attribute_value(a)
                                                for a in n.attribute}})
    return {'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size,
            'opset': {o.domain: o.version for o in m.opset_import},
            'inputs': {v.name: shapes[v.name] for v in m.graph.input},
            'outputs': {v.name: shapes[v.name] for v in m.graph.output},
            'input_types': {v.name: onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)
                            for v in m.graph.input},
            'operators': dict(Counter(n.op_type for n in m.graph.node)),
            'runtime_weight_convolutions': dynamic_conv,
            'matmul': [{'name': n.name, 'shapes': [shapes.get(v) for v in n.input]}
                       for n in m.graph.node if n.op_type == 'MatMul'],
            'notes': ['Runtime-weight Conv needs backend/version-specific validation; '
                      'OpenCV 4.10 CUDA convolution expects constant blobs.'] if dynamic_conv else []}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('graphs', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, [inspect(path) for path in a.graphs])


if __name__ == '__main__':
    main()
