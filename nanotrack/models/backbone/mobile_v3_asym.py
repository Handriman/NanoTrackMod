"""Template-conditioned MobileNetV3 backbone for AsymNanoTrack-BAN.

The ``features`` module is intentionally identical to
``mobilenetv3_small_v3``.  In particular, all ImageNet-compatible tensors keep
their original ``features.*`` state-dict names.  The two modulation stages are
kept outside that sequential module so they never change the baseline key
space.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import math

import torch
import torch.nn as nn

from nanotrack.models.backbone.mobile_v3 import MobileNetV3


class TemplateConditionedModulation(nn.Module):
    """Four-head cross-attention followed by a linear spatial projection."""

    def __init__(self, channels, query_dim=32, num_heads=4,
                 alpha_init=0.1):
        super(TemplateConditionedModulation, self).__init__()
        if query_dim % num_heads != 0:
            raise ValueError('query_dim must be divisible by num_heads')
        self.channels = channels
        self.query_dim = query_dim
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        if self.head_dim != 8:
            raise ValueError('AsymNanoTrack requires head_dim=8')

        self.q = nn.Conv2d(channels, query_dim, kernel_size=1)
        self.k = nn.Conv2d(channels, query_dim, kernel_size=1)
        self.v = nn.Conv2d(channels, query_dim, kernel_size=1)
        self.pw = nn.Conv2d(query_dim, channels, kernel_size=1)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels)
        self.alpha = nn.Parameter(
            torch.full((1, 1, 1, 1), float(alpha_init)))

        self._diagnostics = {}

    def _tokens(self, projection):
        batch, _, height, width = projection.shape
        tokens = projection.contiguous().view(
            batch, self.num_heads, self.head_dim, height * width)
        return tokens.permute(0, 1, 3, 2).contiguous()

    def template_kv(self, template_feature):
        # NanoTrack consumes raw 0..255 BGR crops.  Under AMP their feature
        # magnitudes can make FP16 QK accumulation overflow before softmax.
        # Keep the complete modulation branch in FP32 while the baseline
        # backbone, neck, and BAN remain eligible for autocast.
        with torch.autocast(
                device_type=template_feature.device.type, enabled=False):
            template_feature = template_feature.float()
            k = self._tokens(self.k(template_feature))
            v = self._tokens(self.v(template_feature))
        if not torch.jit.is_tracing() and \
                not torch.onnx.is_in_onnx_export() and \
                k.shape[2:] != (64, self.head_dim):
            raise ValueError(
                'template K/V must contain exactly 64 tokens of width {}; '
                'got {}'.format(self.head_dim, tuple(k.shape)))
        return k, v

    def forward(self, search_feature, k, v):
        batch, _, height, width = search_feature.shape
        expected = (batch, self.num_heads, 64, self.head_dim)
        if not torch.jit.is_tracing() and \
                not torch.onnx.is_in_onnx_export() and \
                (tuple(k.shape) != expected or tuple(v.shape) != expected):
            raise ValueError(
                'K/V shapes must both be {}; got {} and {}'.format(
                    expected, tuple(k.shape), tuple(v.shape)))

        with torch.autocast(
                device_type=search_feature.device.type, enabled=False):
            search_float = search_feature.float()
            q = self._tokens(self.q(search_float))
            k_float = k.float()
            v_float = v.float()
            logits = torch.matmul(
                q, k_float.transpose(-2, -1).contiguous())
            softmax_logits = logits / math.sqrt(self.head_dim)
            attention = torch.softmax(softmax_logits, dim=-1)
            attended = torch.matmul(attention, v_float)
            attended = attended.permute(0, 1, 3, 2).contiguous().view(
                batch, self.query_dim, height, width)
            modulation = self.dw(self.pw(attended))
            output = search_float + self.alpha.float() * modulation

        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            with torch.no_grad():
                probability = attention.detach().float().clamp_min(1e-20)
                diagnostic_logits = softmax_logits.detach().float()
                entropy = -(probability * probability.log()).sum(dim=-1)
                normalized_entropy = entropy / math.log(
                    probability.shape[-1])
                feature_rms = search_feature.detach().float().square().mean().sqrt()
                scaled_modulation = self.alpha.detach().float() * \
                    modulation.detach().float()
                self._diagnostics = {
                    'alpha_abs': self.alpha.detach().float().abs().mean(),
                    'modulation_rms':
                        modulation.detach().float().square().mean().sqrt(),
                    'scaled_modulation_ratio':
                        scaled_modulation.square().mean().sqrt() /
                        (feature_rms + 1e-12),
                    'attention_entropy': normalized_entropy.mean(),
                    'attention_mean_max_probability':
                        probability.max(dim=-1).values.mean(),
                    'attention_logits_abs_max':
                        diagnostic_logits.abs().max(),
                    'attention_logits_rms':
                        diagnostic_logits.square().mean().sqrt(),
                }
                head_entropy = normalized_entropy.mean(dim=(0, 2))
                head_max_probability = probability.max(
                    dim=-1).values.mean(dim=(0, 2))
                head_logits_abs_max = diagnostic_logits.abs().amax(
                    dim=(0, 2, 3))
                head_logits_rms = diagnostic_logits.square().mean(
                    dim=(0, 2, 3)).sqrt()
                for head in range(self.num_heads):
                    prefix = 'attention_head{}'.format(head)
                    self._diagnostics[
                        '{}_entropy'.format(prefix)] = head_entropy[head]
                    self._diagnostics[
                        '{}_mean_max_probability'.format(prefix)] = \
                        head_max_probability[head]
                    self._diagnostics[
                        '{}_logits_abs_max'.format(prefix)] = \
                        head_logits_abs_max[head]
                    self._diagnostics[
                        '{}_logits_rms'.format(prefix)] = \
                        head_logits_rms[head]
        return output

    def diagnostics(self):
        return dict(self._diagnostics)


class AsymMobileNetV3SmallV3(MobileNetV3):
    """MobileNetV3-small-v3 with template-conditioned levels 8 and 9."""

    is_template_conditioned = True

    def __init__(self, used_layers=(4,), query_dim=32, num_heads=4,
                 alpha_init=0.1, qk_init_scale=0.1,
                 qk_lr_mult=0.1, alpha_lr_mult=0.01, **kwargs):
        cfgs = [
            [3, 1, 16, 1, 0, 2],
            [3, 4.5, 24, 0, 0, 2],
            [3, 3.67, 24, 0, 0, 1],
            [5, 4, 40, 1, 1, 2],
            [5, 6, 40, 1, 1, 1],
            [5, 6, 40, 1, 1, 1],
            [5, 3, 48, 1, 1, 1],
            [5, 3, 48, 1, 1, 1],
            [5, 6, 96, 1, 1, 1],
        ]
        super(AsymMobileNetV3SmallV3, self).__init__(
            cfgs, mode='small', used_layers=list(used_layers), **kwargs)
        self.mod8 = TemplateConditionedModulation(
            48, query_dim=query_dim, num_heads=num_heads,
            alpha_init=alpha_init)
        self.mod9 = TemplateConditionedModulation(
            96, query_dim=query_dim, num_heads=num_heads,
            alpha_init=alpha_init)
        if qk_init_scale <= 0:
            raise ValueError('qk_init_scale must be positive')
        if qk_lr_mult <= 0:
            raise ValueError('qk_lr_mult must be positive')
        if alpha_lr_mult <= 0:
            raise ValueError('alpha_lr_mult must be positive')
        self.qk_init_scale = float(qk_init_scale)
        self.qk_lr_mult = float(qk_lr_mult)
        self.alpha_lr_mult = float(alpha_lr_mult)
        # Raw 0..255 tracker crops make default Conv2d Q/K initialization
        # almost one-hot before learning starts.  A smaller initialization
        # preserves the specified QK^T/sqrt(d) attention while placing its
        # initial logits in a trainable, non-saturated range.
        with torch.no_grad():
            for module in (self.mod8, self.mod9):
                for projection in (module.q, module.k):
                    projection.weight.mul_(self.qk_init_scale)
                    if projection.bias is not None:
                        projection.bias.mul_(self.qk_init_scale)

    @property
    def alpha8(self):
        return self.mod8.alpha

    @property
    def alpha9(self):
        return self.mod9.alpha

    def _feature8(self, image):
        feature = image
        for index in range(9):
            feature = self.features[index](feature)
        return feature

    def encode_template(self, image):
        """Return raw level-9 template features and fixed-size K/V tensors."""
        feature8 = self._feature8(image)
        k8, v8 = self.mod8.template_kv(feature8)
        raw_z9 = self.features[9](feature8)
        k9, v9 = self.mod9.template_kv(raw_z9)
        return raw_z9, k8, v8, k9, v9

    def encode_search(self, image, k8, v8, k9, v9):
        feature8 = self._feature8(image)
        feature8 = self.mod8(feature8, k8, v8)
        raw_x9 = self.features[9](feature8)
        raw_x9 = self.mod9(raw_x9, k9, v9)
        return raw_x9

    def modulation_diagnostics(self):
        diagnostics = {}
        for level, module in ((8, self.mod8), (9, self.mod9)):
            for name, value in module.diagnostics().items():
                diagnostics['mod{}/{}'.format(level, name)] = value
        return diagnostics


def mobilenetv3_small_v3_asym(**kwargs):
    return AsymMobileNetV3SmallV3(**kwargs)


__all__ = [
    'AsymMobileNetV3SmallV3',
    'TemplateConditionedModulation',
    'mobilenetv3_small_v3_asym',
]
