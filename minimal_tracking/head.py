# Adapted from NanoTrack: inference heads only; checkpoint tensor names preserved.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BAN(nn.Module):
    def __init__(self):
        super(BAN, self).__init__()

    def forward(self, z_f, x_f):
        raise NotImplementedError


def xcorr_depthwise(x, kernel):
    """depthwise cross correlation
    """
    batch = kernel.size(0)
    channel = kernel.size(1)
    x = x.view(1, batch*channel, x.size(2), x.size(3))
    kernel = kernel.view(batch*channel, 1, kernel.size(2), kernel.size(3))
    out = F.conv2d(x, kernel,padding=1,groups=batch*channel)
    out = out.view(batch, channel, out.size(2), out.size(3))

    return out


class DepthwiseXCorr(nn.Module):
    def __init__(self, in_channels,  out_channels, kernel_size=3):
        super(DepthwiseXCorr, self).__init__()

        self.conv_kernel = nn.Sequential(
                # pw
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels)
                )

        self.conv_search = nn.Sequential(
                # pw
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels),
                )

        for modules in [self.conv_kernel, self.conv_search]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear):
                    m.weight.data.normal_(0, 0.01)
                    m.bias.data.zero_()

    def forward(self, kernel, search):
        kernel = self.conv_kernel(kernel) #
        search = self.conv_search(search) # 1,96, 16, 16
        feature = xcorr_depthwise(search, kernel)
        return feature


class CAModule(nn.Module):
    """Channel attention module"""

    def __init__(self, channels=64, reduction=1):
        super(CAModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1,
                             padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1,
                             padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x


def xcorr_pixelwise(x,kernel): #z=kernel
    """Pixel-wise correlation (implementation by matrix multiplication)
    The speed is faster because the computation is vectorized"""
    b, c, h, w = x.size()
    kernel_mat = kernel.view((b, c, -1)).transpose(1, 2)  # (b, hz * wz, c) # 1,64,96
    x_mat = x.view((b, c, -1))  # (b, c, hx * wx) # 1, 96, 256
    return torch.matmul(kernel_mat, x_mat).view((b, -1, h, w))  # (b, hz * wz, hx * wx) --> (b, hz * wz, hx, wx)


class PixelwiseXCorr(nn.Module):
    def __init__(self, in_channels,  out_channels, kernel_size=3):
        super(PixelwiseXCorr, self).__init__()

        channels = 64

        self.CA_layer = CAModule(channels)

        self.conv_kernel = nn.Sequential(
                #  pw
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels)
                )

        self.conv_search = nn.Sequential(
                # pw
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels),
                )

        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(channels, channels, kernel_size=2, groups=channels,bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
            # pw
            nn.Conv2d(channels, channels, kernel_size=1, stride=1),
            nn.BatchNorm2d(channels),
        )

        for modules in [self.conv_kernel, self.conv_search, self.conv]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear):
                    m.weight.data.normal_(0, 0.01)
                    m.bias.data.zero_()

    def forward(self, kernel, search):

        kernel=self.conv_kernel(kernel)
        search=self.conv_search(search)

        feature = xcorr_pixelwise(search,kernel) #

        corr = self.CA_layer(feature)

        corr=self.conv(corr)

        return corr


class DepthwiseBAN(BAN):
    def __init__(self, in_channels=96, out_channels=96, weighted=False):
        super(DepthwiseBAN, self).__init__()

        self.corr_dw_reg = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_reg = PixelwiseXCorr(in_channels, out_channels)

        self.corr_dw_cls = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_cls = PixelwiseXCorr(in_channels, out_channels)

        cls_tower = []
        bbox_tower = []

        # Classification tower.
        for i in range(6):  #
            # dw
            cls_tower.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False))
            cls_tower.append(nn.BatchNorm2d(in_channels))
            cls_tower.append(nn.ReLU6(inplace=True))

            # pw-linear
            cls_tower.append(nn.Conv2d(in_channels,in_channels, kernel_size=1, stride=1, padding=0, bias=False))
            cls_tower.append(nn.BatchNorm2d(in_channels))

        # Box regression tower.
        for i in range(6):
            # dw
            bbox_tower.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False))
            bbox_tower.append(nn.BatchNorm2d(in_channels))
            bbox_tower.append(nn.ReLU6(inplace=True))

            # pw-linear
            bbox_tower.append(nn.Conv2d(in_channels,in_channels, kernel_size=1, stride=1, padding=0, bias=False))
            bbox_tower.append(nn.BatchNorm2d(in_channels))

        self.add_module('cls_tower', nn.Sequential(*cls_tower))
        self.add_module('bbox_tower', nn.Sequential(*bbox_tower))

        self.cls_logits =nn.Sequential(
            nn.Conv2d(in_channels,  2, kernel_size=1, stride=1, padding=0),
        )

        self.bbox_pred =nn.Sequential(
            nn.Conv2d(in_channels, 4, kernel_size=1, stride=1, padding=0),
        )

        self.down_reg = nn.Sequential(
            nn.Conv2d(in_channels+64, in_channels, kernel_size=1, stride=1, padding=0),
        )

        self.down_cls = nn.Sequential(
            nn.Conv2d(in_channels+64, in_channels, kernel_size=1, stride=1, padding=0),
        )

        for modules in [self.cls_tower, self.bbox_tower,
                        self.cls_logits, self.bbox_pred,self.down_cls,self.down_reg]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear):
                    m.weight.data.normal_(0, 0.01)
                    m.bias.data.zero_()

    def crop(self,x):
        if x.size(3) >4:
            l = 2
            r = l + 4
            x = x[:, :, l:r, l:r]
        return x

    def forward(self, z_f, x_f):

        crop_z_f=self.crop(z_f)

        x_pw_reg = self.corr_pw_reg(z_f, x_f) #
        x_pw_cls = self.corr_pw_cls(z_f, x_f) #

        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg,x_dw_reg), 1))
        x_cls = self.down_cls(torch.cat((x_pw_cls,x_dw_cls), 1))

        cls_tower = self.cls_tower(x_cls)
        logits = self.cls_logits(cls_tower)

        bbox_tower=self.bbox_tower(x_reg)
        bbox_reg=self.bbox_pred(bbox_tower)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))

        return logits, bbox_reg


def _make_dwconv_tower(channels, num_blocks):
    """Build the same DWConv block used by the original DepthwiseBAN."""
    layers = []
    for _ in range(num_blocks):
        layers.extend([
            nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                      padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1,
                      padding=0, bias=False),
            nn.BatchNorm2d(channels),
        ])
    return nn.Sequential(*layers)


class LiteDepthwiseBAN(BAN):
    """A narrow two-block DepthwiseBAN branch for the level-8 feature."""

    def __init__(self, in_channels=48, out_channels=48, num_blocks=2):
        super(LiteDepthwiseBAN, self).__init__()
        if in_channels != out_channels:
            raise ValueError('LiteDepthwiseBAN does not expand channels')
        if num_blocks < 1:
            raise ValueError('num_blocks must be at least 1')

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_blocks = int(num_blocks)
        self.corr_dw_reg = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_reg = PixelwiseXCorr(in_channels, out_channels)
        self.corr_dw_cls = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_cls = PixelwiseXCorr(in_channels, out_channels)

        # PixelwiseXCorr always emits 64 channels; the depthwise path emits
        # out_channels. For the intended 48-channel branch this is 112 -> 48.
        combined_channels = out_channels + 64
        self.down_reg = nn.Sequential(nn.Conv2d(
            combined_channels, out_channels, kernel_size=1))
        self.down_cls = nn.Sequential(nn.Conv2d(
            combined_channels, out_channels, kernel_size=1))
        self.cls_tower = _make_dwconv_tower(out_channels, num_blocks)
        self.bbox_tower = _make_dwconv_tower(out_channels, num_blocks)
        self.cls_aux = nn.Conv2d(out_channels, 2, kernel_size=1)
        self.loc_aux = nn.Conv2d(out_channels, 4, kernel_size=1)

        for module in (self.down_reg, self.down_cls, self.cls_tower,
                       self.bbox_tower, self.cls_aux, self.loc_aux):
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    n = layer.kernel_size[0] * layer.kernel_size[1] * \
                        layer.out_channels
                    layer.weight.data.normal_(0, math.sqrt(2. / n))
                    if layer.bias is not None:
                        layer.bias.data.zero_()
                elif isinstance(layer, nn.BatchNorm2d):
                    layer.weight.data.fill_(1)
                    layer.bias.data.zero_()

    @staticmethod
    def crop(x):
        if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
            return x[:, :, 2:6, 2:6]
        if x.size(3) > 4:
            return x[:, :, 2:6, 2:6]
        return x

    def forward(self, z_f, x_f):
        crop_z_f = self.crop(z_f)
        x_pw_reg = self.corr_pw_reg(z_f, x_f)
        x_pw_cls = self.corr_pw_cls(z_f, x_f)
        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg, x_dw_reg), dim=1))
        x_cls = self.down_cls(torch.cat((x_pw_cls, x_dw_cls), dim=1))
        logits = self.cls_aux(self.cls_tower(x_cls))
        bbox_reg = self.loc_aux(self.bbox_tower(x_reg))
        # Keep bbox arithmetic byte-for-byte equivalent to DepthwiseBAN.
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))
        return logits, bbox_reg


class MultiBAN(BAN):
    """Late fusion over fully independent DepthwiseBAN branches."""

    def __init__(self, in_channels=96, out_channels=96, num_branches=2,
                 cls_init_logits=None, loc_init_logits=None,
                 fusion_temperature=1.0, loc_fusion_mode='linear',
                 loc_fusion_epsilon=1e-6,
                 equal_fusion_warmup_epochs=0):
        super(MultiBAN, self).__init__()
        if num_branches < 1:
            raise ValueError('num_branches must be at least 1')
        if fusion_temperature <= 0:
            raise ValueError('fusion_temperature must be positive')
        if loc_fusion_mode not in ('linear', 'log'):
            raise ValueError("loc_fusion_mode must be 'linear' or 'log'")
        if loc_fusion_epsilon <= 0:
            raise ValueError('loc_fusion_epsilon must be positive')
        if equal_fusion_warmup_epochs < 0:
            raise ValueError('equal_fusion_warmup_epochs cannot be negative')

        self.num_branches = num_branches
        self.fusion_temperature = float(fusion_temperature)
        self.loc_fusion_mode = loc_fusion_mode
        self.loc_fusion_epsilon = float(loc_fusion_epsilon)
        self.equal_fusion_warmup_epochs = int(equal_fusion_warmup_epochs)
        self.training_epoch = 0
        self.fusion_mode = 'learned'
        self.branches = nn.ModuleList([
            DepthwiseBAN(in_channels=in_channels, out_channels=out_channels)
            for _ in range(num_branches)
        ])

        if cls_init_logits is None:
            cls_init_logits = [0.0] * num_branches
        if loc_init_logits is None:
            loc_init_logits = [0.0] * num_branches
        if len(cls_init_logits) != num_branches:
            raise ValueError('cls_init_logits must match num_branches')
        if len(loc_init_logits) != num_branches:
            raise ValueError('loc_init_logits must match num_branches')

        self.cls_fusion_logits = nn.Parameter(torch.tensor(
            cls_init_logits, dtype=torch.float32))
        self.loc_fusion_logits = nn.Parameter(torch.tensor(
            loc_init_logits, dtype=torch.float32))

    def _validate_features(self, name, features):
        if torch.is_tensor(features):
            features = [features]
        if not isinstance(features, (list, tuple)):
            raise TypeError('{} features must be a tensor, list, or tuple'.format(
                name))
        if len(features) != self.num_branches:
            raise ValueError('expected {} {} features, got {}'.format(
                self.num_branches, name, len(features)))
        return features

    def fusion_weights(self):
        return (
            torch.softmax(self.cls_fusion_logits / self.fusion_temperature, dim=0),
            torch.softmax(self.loc_fusion_logits / self.fusion_temperature, dim=0),
        )

    def forward_branches(self, z_features, x_features):
        z_features = self._validate_features('template', z_features)
        x_features = self._validate_features('search', x_features)

        cls_outputs = []
        loc_outputs = []
        output_size = None
        for index, (branch, z_feature, x_feature) in enumerate(zip(
                self.branches, z_features, x_features)):
            cls_i, loc_i = branch(z_feature, x_feature)
            if output_size is None:
                output_size = cls_i.size()[-2:]
            if not torch.jit.is_tracing() and (
                    cls_i.size()[-2:] != output_size or
                    loc_i.size()[-2:] != output_size):
                raise ValueError(
                    'MultiBAN branch {} output size does not match {}'.format(
                        index, output_size))
            cls_outputs.append(cls_i)
            loc_outputs.append(loc_i)
        return cls_outputs, loc_outputs

    def _fuse(self, cls_outputs, loc_outputs):
        cls_weights, loc_weights = self.fusion_weights()
        cls = cls_outputs[0] * cls_weights[0]
        for index in range(1, self.num_branches):
            cls = cls + cls_outputs[index] * cls_weights[index]

        if self.loc_fusion_mode == 'linear':
            loc = loc_outputs[0] * loc_weights[0]
            for index in range(1, self.num_branches):
                loc = loc + loc_outputs[index] * loc_weights[index]
        else:
            loc = torch.log(loc_outputs[0] + self.loc_fusion_epsilon) * \
                loc_weights[0]
            for index in range(1, self.num_branches):
                loc = loc + torch.log(
                    loc_outputs[index] + self.loc_fusion_epsilon) * \
                    loc_weights[index]
            loc = torch.exp(loc)
        return cls, loc

    def forward(self, z_features, x_features):
        cls_outputs, loc_outputs = self.forward_branches(
            z_features, x_features)
        return self._fuse(cls_outputs, loc_outputs)


class MultiBANLite(MultiBAN):
    """Level-8 Lite branch followed by an unchanged level-9 full branch."""

    def __init__(self, aux_width=48, aux_blocks=2, main_width=96,
                 cls_init_logits=None, loc_init_logits=None,
                 fusion_temperature=1.0, loc_fusion_mode='linear',
                 loc_fusion_epsilon=1e-6):
        if cls_init_logits is None:
            cls_init_logits = [-0.42364893, 0.42364893]
        if loc_init_logits is None:
            loc_init_logits = [-0.42364893, 0.42364893]
        super(MultiBANLite, self).__init__(
            in_channels=main_width, out_channels=main_width,
            num_branches=2, cls_init_logits=cls_init_logits,
            loc_init_logits=loc_init_logits,
            fusion_temperature=fusion_temperature,
            loc_fusion_mode=loc_fusion_mode,
            loc_fusion_epsilon=loc_fusion_epsilon,
            equal_fusion_warmup_epochs=0)
        self.aux_width = int(aux_width)
        self.aux_blocks = int(aux_blocks)
        self.main_width = int(main_width)
        # branch1 created by MultiBAN remains the ordinary, unmodified
        # DepthwiseBAN(main_width, main_width).
        self.branches[0] = LiteDepthwiseBAN(
            in_channels=aux_width, out_channels=aux_width,
            num_blocks=aux_blocks)
