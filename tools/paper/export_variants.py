"""Export controlled split/merged/cached/correlation variants for Jetson experiments."""
import argparse
import copy
from pathlib import Path
from common import load_model, sha256, write_json
import numpy as np
import torch
from torch import nn
from nanotrack.models.export import BackboneNeckExport
from nanotrack.models.head import ban_v3


def features(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def apply_head(head, z, x):
    return head(list(z), list(x)) if hasattr(head, 'num_branches') else head(z[0], x[0])


def correlation_matmul(x, kernel):
    # Exact depthwise cross correlation: pad=1, stride=1, no kernel reversal.
    b, c, h, w = x.shape
    kh, kw = kernel.shape[-2:]
    # TensorRT 10.3 can fail to lower ONNX Pad to an FP16 Slice for MultiBAN
    # (fill-value/input dtype mismatch). Equivalent zero borders need no Pad.
    # Keep zero borders data-dependent. OpenCV 4.10's Concat importer can
    # register the same Constant layer twice when zeros_like is reused here.
    # Tracker inputs/features must be finite (checked by preflight/parity).
    row = x[:, :, :1, :] * 0.0
    vertical = torch.cat((row, x, row), dim=2)
    column = vertical[:, :, :, :1] * 0.0
    padded = torch.cat((column, vertical, column), dim=3)
    oh, ow = h + 3 - kh, w + 3 - kw
    windows = torch.stack([padded[:, :, y:y + oh, z:z + ow]
                           for y in range(kh) for z in range(kw)], dim=2)
    return torch.matmul(kernel.reshape(b, c, 1, kh * kw),
                        windows.reshape(b, c, kh * kw, oh * ow)).reshape(b, c, oh, ow)


class KernelSlot(nn.Module):
    def forward(self, unused):
        return self.value


class Template(nn.Module):
    def __init__(self, backbone, head, cache):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.cache = cache
        self.kernel_names = [name for name, m in head.named_modules()
                             if isinstance(m, (ban_v3.DepthwiseXCorr, ban_v3.PixelwiseXCorr))]

    def forward(self, image):
        z = features(self.backbone(image))
        return self.project(z)

    def project(self, z):
        result = list(z)
        if self.cache:
            for name in self.kernel_names:
                module = self.head.get_submodule(name)
                branch = int(name.split('.')[1]) if name.startswith('branches.') else 0
                feature = z[branch]
                if isinstance(module, ban_v3.DepthwiseXCorr):
                    head = self.head.branches[branch] if hasattr(self.head, 'branches') else self.head
                    feature = head.crop(feature)
                result.append(module.conv_kernel(feature))
        return tuple(result)


class AsymTemplate(Template):
    def __init__(self, backbone, neck, head, cache):
        super().__init__(backbone, head, cache)
        self.neck = neck

    def forward(self, image):
        raw_z, *context = self.backbone.encode_template(image)
        z = self.neck(raw_z)
        return self.project(features(z)) + tuple(context)


class AsymSearch(nn.Module):
    def __init__(self, backbone, neck):
        super().__init__()
        self.backbone, self.neck = backbone, neck

    def forward(self, image, k8, v8, k9, v9):
        return self.neck(self.backbone.encode_search(image, k8, v8, k9, v9))


class AsymPrediction(nn.Module):
    def __init__(self, search, prediction):
        super().__init__()
        self.search, self.prediction = search, prediction

    def forward(self, image, *template):
        x = features(self.search(image, *template[-4:]))
        return self.prediction.predict(x, template[:-4])


class Prediction(nn.Module):
    def __init__(self, backbone, head, branches, kernel_names, merged):
        super().__init__()
        self.backbone, self.head = backbone, copy.deepcopy(head)
        self.branches, self.merged = branches, merged
        self.slots = []
        for name in kernel_names:
            slot = KernelSlot()
            self.head.get_submodule(name).conv_kernel = slot
            self.slots.append(slot)

    def forward(self, search, *template):
        x = features(self.backbone(search)) if self.merged else features(search)
        # Split variants for MultiBAN use a separate wrapper below.
        return self.predict(x, template)

    def predict(self, x, template):
        for slot, value in zip(self.slots, template[self.branches:]):
            slot.value = value
        return apply_head(self.head, template[:self.branches], x)


class SplitPrediction(nn.Module):
    def __init__(self, prediction):
        super().__init__()
        self.prediction = prediction

    def forward(self, *inputs):
        n = self.prediction.branches
        return self.prediction.predict(inputs[:n], inputs[n:])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--variant', choices=['split', 'merged', 'cached', 'cached_matmul'], required=True)
    p.add_argument('--verify-samples', type=int, default=5)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--crops', type=Path, help='Optional NPZ: template/search NCHW FP32 BGR, raw 0..255')
    a = p.parse_args()
    if a.verify_samples < 1:
        p.error('--verify-samples must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    model, cfg, metadata = load_model(a.config, a.checkpoint, 'cpu')
    asym = bool(getattr(model.backbone, 'is_template_conditioned', False))
    backbone = BackboneNeckExport(model.backbone, model.neck if cfg.ADJUST.ADJUST else None).eval()
    cache = a.variant in ('cached', 'cached_matmul')
    template_net = Template(backbone, model.ban_head, cache).eval()
    if asym:
        neck = model.neck if cfg.ADJUST.ADJUST else nn.Identity()
        template_net = AsymTemplate(model.backbone, neck, model.ban_head, cache).eval()
        backbone = AsymSearch(model.backbone, neck).eval()
    z = torch.rand(1, 3, cfg.TRACK.EXEMPLAR_SIZE, cfg.TRACK.EXEMPLAR_SIZE) * 255
    x = torch.rand(1, 3, cfg.TRACK.INSTANCE_SIZE, cfg.TRACK.INSTANCE_SIZE) * 255
    # These tensors are reused as ONNX trace inputs. Keep them ordinary
    # no-grad tensors: inference_mode tensors cannot be saved by autograd
    # when the tracer invokes a parameterized prediction/search module.
    n = 1 if asym else len(features(backbone(z)))
    template = template_net(z)
    prediction = Prediction(backbone, model.ban_head, n,
                            template_net.kernel_names if cache else [], a.variant != 'split').eval()
    template_names = ['template{}'.format(i) for i in range(len(template))]
    context_names = ['k8', 'v8', 'k9', 'v9'] if asym else []
    if asym:
        template_names[-4:] = context_names
    graphs = {}

    def export(net, inputs, filename, names, outputs):
        path = a.output / filename
        # The legacy exporter restores the wrapper's original training mode
        # recursively. Every wrapper must already be in eval mode, including
        # those sharing the reference model's backbone/neck.
        net.eval()
        torch.onnx.export(net, inputs, str(path), input_names=names,
                          output_names=outputs, opset_version=14, dynamo=False)
        import onnx
        onnx.checker.check_model(onnx.load(path))
        graphs[filename] = {'sha256': sha256(path), 'bytes': path.stat().st_size}

    original_correlation = ban_v3.xcorr_depthwise
    try:
        if a.variant == 'cached_matmul':
            ban_v3.xcorr_depthwise = correlation_matmul
        export(template_net, (z,), 'template.onnx', ['image'], template_names)
        if a.variant == 'split':
            search_names = ['search{}'.format(i) for i in range(n)]
            search_args = (x,) + template[-4:] if asym else (x,)
            export(backbone, search_args, 'search.onnx', ['image'] + context_names, search_names)
            inference_net = SplitPrediction(prediction).eval()
            inputs = features(backbone(*search_args)) + (template[:-4] if asym else template)
            export(inference_net, inputs, 'prediction.onnx', search_names +
                   (template_names[:-4] if asym else template_names), ['cls', 'loc'])
        else:
            inference_net = AsymPrediction(backbone, prediction).eval() if asym else prediction
            export(inference_net, (x,) + template, 'prediction.onnx', ['image'] + template_names, ['cls', 'loc'])
    finally:
        ban_v3.xcorr_depthwise = original_correlation

    training_modules = [name for name, module in model.named_modules() if module.training]
    if training_modules:
        raise RuntimeError('Export changed reference modules to training mode: ' + ', '.join(training_modules))

    import onnxruntime as ort
    sessions = {name: ort.InferenceSession(str(a.output / name), providers=['CPUExecutionProvider'])
                for name in graphs}
    results = []
    crops = np.load(a.crops) if a.crops else None
    with torch.inference_mode():
        for sample in range(a.verify_samples):
            if crops is not None:
                z = torch.from_numpy(crops['template'].astype(np.float32))
                x = torch.from_numpy(crops['search'].astype(np.float32))
            else:
                z = torch.rand_like(z) * 255
                x = torch.rand_like(x) * 255
            model.template(z)
            reference = model.track(x)
            expected = (reference['cls'], reference['loc'])
            zs = sessions['template.onnx'].run(None, {'image': z.numpy()})
            feeds = dict(zip(template_names, zs))
            if a.variant == 'split':
                search_feeds = dict(feeds, image=x.numpy())
                search_feeds = {i.name: search_feeds[i.name] for i in sessions['search.onnx'].get_inputs()}
                xs = sessions['search.onnx'].run(None, search_feeds)
                feeds.update(dict(zip(search_names, xs)))
            else:
                feeds['image'] = x.numpy()
            # Export prunes unused raw template tensors in cached variants.
            feeds = {i.name: feeds[i.name] for i in sessions['prediction.onnx'].get_inputs()}
            actual = sessions['prediction.onnx'].run(None, feeds)
            row = {'sample': sample}
            for name, ref, out in zip(('cls', 'loc'), expected, actual):
                ref = ref.numpy()
                row[name + '_max_abs'] = float(np.max(np.abs(ref - out)))
                np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)
            results.append(row)
    write_json(a.output / 'export.json', {'variant': a.variant, 'config': a.config,
               'checkpoint_sha256': sha256(a.checkpoint), 'metadata': metadata,
               'graphs': graphs, 'parity': results, 'precision': 'FP32',
               'template_conditioned': asym,
               'note': 'CPU numerical parity only; GPU performance and dataset quality require separate runs.'})


if __name__ == '__main__':
    main()
