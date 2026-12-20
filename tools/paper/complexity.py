"""Record parameters, file sizes and counted Conv/Gemm/MatMul MACs.

MAC counts are a transparent lower bound: activation, reshape, transfer and
tracker operations are excluded. Template and per-frame work are separate.
"""
import argparse
import math
from pathlib import Path
import onnx
from common import load_model, sha256, write_csv, write_json


def dims(value):
    return [d.dim_value if d.dim_value > 0 else None for d in value.type.tensor_type.shape.dim]


def graph_macs(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    shape = {v.name: dims(v) for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)}
    shape.update({v.name: list(v.dims) for v in model.graph.initializer})
    counts = {'Conv': 0, 'Gemm': 0, 'MatMul': 0}
    unknown = []
    for node in model.graph.node:
        if node.op_type not in counts:
            continue
        inp = shape.get(node.input[0])
        weight = shape.get(node.input[1])
        out = shape.get(node.output[0])
        if not inp or not weight or not out or any(x is None for x in inp + weight + out):
            unknown.append(node.name)
            continue
        if node.op_type == 'Conv':
            counts['Conv'] += math.prod(out) * math.prod(weight[1:])
        elif node.op_type == 'MatMul':
            counts['MatMul'] += math.prod(out) * inp[-1]
        else:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            m = inp[0] if attrs.get('transA', 0) == 0 else inp[1]
            k = inp[1] if attrs.get('transA', 0) == 0 else inp[0]
            n = weight[1] if attrs.get('transB', 0) == 0 else weight[0]
            counts['Gemm'] += int(m * k * n)
    return counts, unknown


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    model, cfg, metadata = load_model(a.config, a.checkpoint, 'cpu')
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    graphs = []
    for path in sorted(a.export.glob('*.onnx')):
        counts, unknown = graph_macs(path)
        graphs.append({'graph': path.name, 'bytes': path.stat().st_size,
                       'sha256': sha256(path), **{k + '_macs': v for k, v in counts.items()},
                       'counted_macs': sum(counts.values()), 'unknown_nodes': unknown})
    variant = a.export.joinpath('export.json')
    if not variant.exists():
        raise FileNotFoundError('Expected export.json from export_variants.py')
    search = next(g for g in graphs if g['graph'] == 'prediction.onnx')
    if any(g['graph'] == 'search.onnx' for g in graphs):
        search_macs = next(g['counted_macs'] for g in graphs if g['graph'] == 'search.onnx')
    else:
        search_macs = 0
    write_csv(a.output / 'complexity.csv', [{'model_id': a.model_id,
        'checkpoint_id': sha256(a.checkpoint), 'params': params,
        'trainable_params': trainable, 'checkpoint_bytes': Path(a.checkpoint).stat().st_size,
        'template_counted_macs': next(g['counted_macs'] for g in graphs if g['graph'] == 'template.onnx'),
        'per_frame_counted_macs': search_macs + search['counted_macs'],
        'onnx_total_bytes': sum(g['bytes'] for g in graphs),
        'mac_definition': 'Conv/Gemm/MatMul only; lower bound, batch 1 static input'}])
    write_json(a.output / 'graphs.json', graphs)


if __name__ == '__main__':
    main()
