# Copyright (c) SenseTime. All Rights Reserved.
import argparse
import json
import os
import sys

import torch
import numpy as np

sys.path.append(os.getcwd())

from nanotrack.core.config import cfg
from nanotrack.models.export import (AsymPredictionExport,
                                     AsymSearchEncoderExport,
                                     AsymTemplateEncoderExport,
                                     BackboneNeckExport,
                                     MultiBANHeadExport)
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.utils.model_load import load_pretrain


def as_feature_tuple(features):
    if isinstance(features, (list, tuple)):
        return tuple(features)
    return (features,)


def _positive_score(cls):
    shifted = cls - np.max(cls, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    return probabilities[:, 1]


def _decoded_bbox(loc, flat_index):
    score_size = loc.shape[-1]
    y, x = divmod(flat_index, score_size)
    origin = -(score_size // 2) * cfg.POINT.STRIDE
    point_x = origin + x * cfg.POINT.STRIDE
    point_y = origin + y * cfg.POINT.STRIDE
    distances = loc[0, :, y, x]
    return np.asarray([
        point_x - distances[0], point_y - distances[1],
        point_x + distances[2], point_y + distances[3],
    ], dtype=np.float32)


def verify_asym_export(template_path, search_path, prediction_path,
                       template_net, search_net, prediction_net,
                       template_image, search_image):
    try:
        import cv2
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            '--verify requires opencv-python and onnxruntime') from error

    template_array = template_image.detach().cpu().numpy()
    search_array = search_image.detach().cpu().numpy()
    with torch.no_grad(), torch.autocast(
            device_type=template_image.device.type, enabled=False):
        pt_template = tuple(template_net(template_image))
        pt_search = search_net(search_image, *pt_template[1:])
        pt_cls, pt_loc = prediction_net(pt_template[0], pt_search)
    pt_cls = pt_cls.detach().cpu().numpy()
    pt_loc = pt_loc.detach().cpu().numpy()

    providers = ['CPUExecutionProvider']
    ort_template = ort.InferenceSession(template_path, providers=providers)
    ort_search = ort.InferenceSession(search_path, providers=providers)
    ort_prediction = ort.InferenceSession(
        prediction_path, providers=providers)
    ort_template_outputs = ort_template.run(
        ['raw_z9', 'k8', 'v8', 'k9', 'v9'],
        {'image': template_array})
    ort_raw_x9 = ort_search.run(
        ['raw_x9'], dict(zip(
            ['image', 'k8', 'v8', 'k9', 'v9'],
            [search_array] + ort_template_outputs[1:])))[0]
    ort_outputs = ort_prediction.run(
        ['cls', 'loc'], {
            'raw_z9': ort_template_outputs[0],
            'raw_x9': ort_raw_x9,
        })

    cv_template = cv2.dnn.readNetFromONNX(template_path)
    cv_search = cv2.dnn.readNetFromONNX(search_path)
    cv_prediction = cv2.dnn.readNetFromONNX(prediction_path)
    cv_template.setInput(template_array, 'image')
    cv_template_outputs = cv_template.forward(
        ['raw_z9', 'k8', 'v8', 'k9', 'v9'])
    for name, array in zip(
            ['image', 'k8', 'v8', 'k9', 'v9'],
            [search_array] + list(cv_template_outputs[1:])):
        cv_search.setInput(array, name)
    cv_raw_x9 = cv_search.forward('raw_x9')
    cv_prediction.setInput(cv_template_outputs[0], 'raw_z9')
    cv_prediction.setInput(cv_raw_x9, 'raw_x9')
    cv_outputs = cv_prediction.forward(['cls', 'loc'])

    pt_argmax = int(np.argmax(_positive_score(pt_cls)[0]))
    pt_bbox = _decoded_bbox(pt_loc, pt_argmax)
    results = {}
    for runtime, outputs in (
            ('onnxruntime', ort_outputs), ('opencv_dnn', cv_outputs)):
        cls, loc = outputs
        argmax = int(np.argmax(_positive_score(cls)[0]))
        bbox = _decoded_bbox(loc, argmax)
        cls_error = float(np.max(np.abs(cls - pt_cls)))
        loc_error = float(np.max(np.abs(loc - pt_loc)))
        bbox_error = np.abs(bbox - pt_bbox)
        result = {
            'positive_score_argmax': argmax,
            'argmax_matches': argmax == pt_argmax,
            'cls_max_abs': cls_error,
            'loc_max_abs': loc_error,
            'decoded_bbox_abs_error': bbox_error.tolist(),
            'decoded_bbox_max_abs': float(np.max(bbox_error)),
        }
        result['passed'] = bool(
            result['argmax_matches'] and cls_error < 1e-4 and
            loc_error < 1e-4 and np.all(bbox_error < 1.0))
        results[runtime] = result
    report = {
        'pytorch_positive_score_argmax': pt_argmax,
        'runtimes': results,
        'passed': all(value['passed'] for value in results.values()),
    }
    print('Asym parity:', json.dumps(report, indent=2))
    if not report['passed']:
        raise RuntimeError('Asym PyTorch/ONNX Runtime/OpenCV parity failed')
    return report


def validate_static_asym_graphs(template_path, search_path, prediction_path):
    import onnx

    expected = {
        template_path: {
            'image': [1, 3, 127, 127],
            'raw_z9': [1, 96, 8, 8],
            'k8': [1, 4, 64, 8],
            'v8': [1, 4, 64, 8],
            'k9': [1, 4, 64, 8],
            'v9': [1, 4, 64, 8],
        },
        search_path: {
            'image': [1, 3, 255, 255],
            'k8': [1, 4, 64, 8],
            'v8': [1, 4, 64, 8],
            'k9': [1, 4, 64, 8],
            'v9': [1, 4, 64, 8],
            'raw_x9': [1, 96, 16, 16],
        },
        prediction_path: {
            'raw_z9': [1, 96, 8, 8],
            'raw_x9': [1, 96, 16, 16],
            'cls': [1, 2, 15, 15],
            'loc': [1, 4, 15, 15],
        },
    }
    for path, expected_values in expected.items():
        graph = onnx.load(path).graph
        values = list(graph.input) + list(graph.output)
        actual_names = {value.name for value in values}
        if actual_names != set(expected_values):
            raise ValueError(
                '{} input/output names differ: {} != {}'.format(
                    path, sorted(actual_names), sorted(expected_values)))
        for value in values:
            tensor_type = value.type.tensor_type
            if tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise TypeError('{}:{} is not FP32'.format(path, value.name))
            dimensions = []
            for dimension in tensor_type.shape.dim:
                if dimension.dim_param:
                    raise ValueError(
                        '{}:{} has dynamic axis {}'.format(
                            path, value.name, dimension.dim_param))
                dimensions.append(dimension.dim_value)
            if dimensions != expected_values[value.name]:
                raise ValueError(
                    '{}:{} has shape {}; expected {}'.format(
                        path, value.name, dimensions,
                        expected_values[value.name]))


def export_asym(model, output_dir, opset, device, verbose, verify,
                parity_report=''):
    if cfg.TRACK.EXEMPLAR_SIZE != 127 or cfg.TRACK.INSTANCE_SIZE != 255:
        raise ValueError('Asym export requires fixed 127/255 image sizes')
    for name, parameter in model.named_parameters():
        if parameter.dtype != torch.float32:
            raise TypeError('{} is not FP32'.format(name))

    template_net = AsymTemplateEncoderExport(model.backbone).eval()
    search_net = AsymSearchEncoderExport(model.backbone).eval()
    prediction_net = AsymPredictionExport(
        model.neck if cfg.ADJUST.ADJUST else None,
        model.ban_head).eval()
    template_path = os.path.join(output_dir, 'template_encoder.onnx')
    search_path = os.path.join(output_dir, 'search_encoder.onnx')
    prediction_path = os.path.join(output_dir, 'prediction.onnx')
    template_image = torch.randn(
        1, 3, 127, 127, dtype=torch.float32, device=device)
    search_image = torch.randn(
        1, 3, 255, 255, dtype=torch.float32, device=device)

    with torch.no_grad(), torch.autocast(
            device_type=device.type, enabled=False):
        template_outputs = tuple(template_net(template_image))
        expected_kv_shape = (1, 4, 64, 8)
        for name, tensor in zip(
                ('k8', 'v8', 'k9', 'v9'), template_outputs[1:]):
            if tuple(tensor.shape) != expected_kv_shape:
                raise ValueError(
                    '{} must have shape {}; got {}'.format(
                        name, expected_kv_shape, tuple(tensor.shape)))
        raw_x9 = search_net(search_image, *template_outputs[1:])
        cls, loc = prediction_net(template_outputs[0], raw_x9)
        if tuple(cls.shape) != (1, 2, 15, 15):
            raise ValueError('unexpected cls shape: {}'.format(tuple(cls.shape)))
        if tuple(loc.shape) != (1, 4, 15, 15):
            raise ValueError('unexpected loc shape: {}'.format(tuple(loc.shape)))

        torch.onnx.export(
            template_net, template_image, template_path,
            input_names=['image'],
            output_names=['raw_z9', 'k8', 'v8', 'k9', 'v9'],
            verbose=verbose, opset_version=opset)
        torch.onnx.export(
            search_net,
            (search_image,) + template_outputs[1:], search_path,
            input_names=['image', 'k8', 'v8', 'k9', 'v9'],
            output_names=['raw_x9'], verbose=verbose,
            opset_version=opset)
        torch.onnx.export(
            prediction_net, (template_outputs[0], raw_x9), prediction_path,
            input_names=['raw_z9', 'raw_x9'],
            output_names=['cls', 'loc'], verbose=verbose,
            opset_version=opset)

    validate_static_asym_graphs(
        template_path, search_path, prediction_path)

    print('exported Asym template encoder:', template_path)
    print('exported Asym search encoder:', search_path)
    print('exported Asym prediction graph:', prediction_path)
    if verify:
        report = verify_asym_export(
            template_path, search_path, prediction_path,
            template_net, search_net, prediction_net,
            template_image, search_image)
        if parity_report:
            report_directory = os.path.dirname(parity_report)
            if report_directory:
                os.makedirs(report_directory, exist_ok=True)
            with open(parity_report, 'w', encoding='utf-8') as report_file:
                json.dump(report, report_file, indent=2)
            print('saved Asym parity report:', parity_report)


def verify_export(backbone_path, template_backbone_path, head_path,
                  backbone_net, head_net,
                  template_x, backbone_x, backbone_output_names,
                  head_input_names, device):
    try:
        import cv2
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            '--verify requires opencv-python and onnxruntime') from error

    def ort_backbone(session, tensor):
        outputs = session.run(
            backbone_output_names, {'input': tensor.cpu().numpy()})
        return tuple(outputs)

    def cv_backbone(net, tensor):
        net.setInput(tensor.cpu().numpy())
        if len(backbone_output_names) == 1:
            return (net.forward(),)
        return tuple(net.forward(backbone_output_names))

    def ort_head(session, z_features, x_features):
        arrays = tuple(z_features) + tuple(x_features)
        feeds = dict(zip(head_input_names, arrays))
        return session.run(['output1', 'output2'], feeds)

    def cv_head(net, z_features, x_features):
        arrays = tuple(z_features) + tuple(x_features)
        for name, array in zip(head_input_names, arrays):
            net.setInput(array, name)
        return net.forward(['output1', 'output2'])

    backbone_session = ort.InferenceSession(
        backbone_path, providers=['CPUExecutionProvider'])
    template_backbone_session = ort.InferenceSession(
        template_backbone_path, providers=['CPUExecutionProvider'])
    head_session = ort.InferenceSession(
        head_path, providers=['CPUExecutionProvider'])
    cv_backbone_net = cv2.dnn.readNetFromONNX(backbone_path)
    cv_template_backbone_net = cv2.dnn.readNetFromONNX(
        template_backbone_path)
    cv_head_net = cv2.dnn.readNetFromONNX(head_path)

    template_cpu = template_x.detach().cpu()
    search_cpu = backbone_x.detach().cpu()
    with torch.no_grad():
        pt_z = as_feature_tuple(backbone_net(template_x))
        pt_x = as_feature_tuple(backbone_net(backbone_x))
        pt_outputs = head_net(*(pt_z + pt_x)) if \
            isinstance(head_net, MultiBANHeadExport) else \
            head_net(pt_z[0], pt_x[0])
    pt_outputs = [output.detach().cpu().numpy() for output in pt_outputs]

    ort_z = ort_backbone(template_backbone_session, template_cpu)
    ort_x = ort_backbone(backbone_session, search_cpu)
    ort_outputs = ort_head(head_session, ort_z, ort_x)
    cv_z = cv_backbone(cv_template_backbone_net, template_cpu)
    cv_x = cv_backbone(cv_backbone_net, search_cpu)
    cv_outputs = cv_head(cv_head_net, cv_z, cv_x)

    def compare(name, outputs):
        cls, loc = outputs
        raw_cls = float(np.max(np.abs(cls - pt_outputs[0])))
        raw_loc = float(np.max(np.abs(loc - pt_outputs[1])))
        pt_cell = int(np.argmax(pt_outputs[0][0, 1]))
        cell = int(np.argmax(cls[0, 1]))
        y, x = divmod(pt_cell, pt_outputs[0].shape[-1])
        bbox_error = float(np.max(np.abs(
            loc[0, :, y, x] - pt_outputs[1][0, :, y, x])))
        result = {
            'cls_max_abs': raw_cls,
            'loc_max_abs': raw_loc,
            'cls_cell_matches': cell == pt_cell,
            'bbox_distance_max_abs': bbox_error,
        }
        print('{} verification: {}'.format(name, result))
        if (not result['cls_cell_matches'] or
                raw_cls >= 1e-4 or raw_loc >= 1e-4):
            raise RuntimeError(
                '{} ONNX verification failed (required cls/loc max_abs '
                '< 1e-4 and matching classification argmax)'.format(name))

    compare('ONNX Runtime', ort_outputs)
    compare('OpenCV DNN', cv_outputs)


def main():
    parser = argparse.ArgumentParser(description='Export NanoTrack to ONNX')
    parser.add_argument('--config', default='./models/config/configv3.yaml')
    parser.add_argument('--snapshot', default='',
                        help='Optional full-model checkpoint')
    parser.add_argument('--output-dir', default='./models/onnx')
    parser.add_argument('--opset', type=int, default=14)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--verify', action='store_true',
                        help='Compare PyTorch, ONNX Runtime, and OpenCV DNN')
    parser.add_argument('--parity-report', default='',
                        help='Optional JSON report path (requires --verify)')
    args = parser.parse_args()
    if args.parity_report and not args.verify:
        parser.error('--parity-report requires --verify')

    cfg.merge_from_file(args.config)
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    model = ModelBuilder()
    if args.snapshot:
        model = load_pretrain(model, args.snapshot)
    model.eval().to(device).float()
    os.makedirs(args.output_dir, exist_ok=True)
    if getattr(model.backbone, 'is_template_conditioned', False):
        export_asym(
            model, args.output_dir, args.opset, device,
            args.verbose, args.verify, args.parity_report)
        return
    backbone_net = BackboneNeckExport(
        model.backbone, model.neck if cfg.ADJUST.ADJUST else None).eval()

    backbone_path = os.path.join(
        args.output_dir, 'nanotrack_backbone.onnx')
    template_backbone_path = os.path.join(
        args.output_dir, 'nanotrack_backbone_template.onnx')
    head_path = os.path.join(args.output_dir, 'nanotrack_head.onnx')

    backbone_x = torch.randn(1, 3, cfg.TRACK.INSTANCE_SIZE,
                             cfg.TRACK.INSTANCE_SIZE, device=device)
    with torch.no_grad():
        x_features = as_feature_tuple(backbone_net(backbone_x))
        template_x = torch.randn(1, 3, cfg.TRACK.EXEMPLAR_SIZE,
                                 cfg.TRACK.EXEMPLAR_SIZE, device=device)
        z_features = as_feature_tuple(backbone_net(template_x))

    backbone_output_names = [
        'output{}'.format(index) for index in range(len(x_features))]
    torch.onnx.export(
        backbone_net, backbone_x, backbone_path,
        input_names=['input'], output_names=backbone_output_names,
        verbose=args.verbose, opset_version=args.opset)
    torch.onnx.export(
        backbone_net, template_x, template_backbone_path,
        input_names=['input'], output_names=backbone_output_names,
        verbose=args.verbose, opset_version=args.opset)

    if hasattr(model.ban_head, 'num_branches'):
        head_net = MultiBANHeadExport(model.ban_head).eval()
        head_inputs = z_features + x_features
        head_input_names = (
            ['template{}'.format(index)
             for index in range(len(z_features))] +
            ['search{}'.format(index)
             for index in range(len(x_features))])
    else:
        if len(z_features) != 1 or len(x_features) != 1:
            raise ValueError(
                'single-branch BAN requires exactly one backbone output')
        head_net = model.ban_head.eval()
        head_inputs = (z_features[0], x_features[0])
        head_input_names = ['input1', 'input2']

    torch.onnx.export(
        head_net, head_inputs, head_path,
        input_names=head_input_names, output_names=['output1', 'output2'],
        verbose=args.verbose, opset_version=args.opset)

    print('exported backbone:', backbone_path)
    print('exported template backbone:', template_backbone_path)
    print('backbone outputs:', backbone_output_names)
    print('exported head:', head_path)
    print('head inputs:', head_input_names)
    if args.verify:
        verify_export(
            backbone_path, template_backbone_path, head_path,
            backbone_net, head_net,
            template_x, backbone_x, backbone_output_names,
            head_input_names, device)


if __name__ == '__main__':
    main()
