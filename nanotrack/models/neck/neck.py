# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdjustLayer(nn.Module):
    def __init__(self, in_channels, out_channels, crop=False,
                 identity_if_same=False):
        super(AdjustLayer, self).__init__()

        self.in_channels=in_channels

        self.out_channels=out_channels 
        self.crop = crop

        if identity_if_same and in_channels == out_channels:
            self.downsample = nn.Identity()
        else:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          bias=False),
                nn.BatchNorm2d(out_channels),
                )

    def forward(self, x):

        if self.in_channels != self.out_channels:
            x = self.downsample(x) 

        if self.crop and x.size(3) < 16:
            l = 2
            r = l + 4 
            x = x[:, :, l:r, l:r]
        return x 

class AdjustAllLayer(nn.Module):
    def __init__(self, in_channels, out_channels, crop=False,
                 identity_if_same=False):
        super(AdjustAllLayer, self).__init__()
        if len(in_channels) != len(out_channels):
            raise ValueError('in_channels and out_channels must have equal length')
        self.num = len(out_channels)
        if self.num == 1:
            self.downsample = AdjustLayer(
                in_channels[0], out_channels[0], crop=crop,
                identity_if_same=identity_if_same)
        else:
            for i in range(self.num):
                self.add_module('downsample'+str(i+2),
                                AdjustLayer(
                                    in_channels[i], out_channels[i],
                                    crop=crop,
                                    identity_if_same=identity_if_same))

    def forward(self, features):
        if self.num > 1:
            if not isinstance(features, (list, tuple)):
                raise TypeError('AdjustAllLayer expects a list of feature maps')
            if len(features) != self.num:
                raise ValueError('expected {} feature maps, got {}'.format(
                    self.num, len(features)))
        if self.num == 1:
            return self.downsample(features)
        else:
            out = []
            for i in range(self.num):
                adj_layer = getattr(self, 'downsample'+str(i+2))
                out.append(adj_layer(features[i]))
            return out 


class MultiScaleFusionNeck(nn.Module):
    def __init__(self, in_channels, out_channels, init_logits=None, resize=True):
        super(MultiScaleFusionNeck, self).__init__()
        if not isinstance(in_channels, (list, tuple)):
            raise TypeError('in_channels must be a list or tuple')
        if len(in_channels) < 2:
            raise ValueError('MultiScaleFusionNeck expects at least two feature maps')

        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self.resize = resize
        self.num_scales = len(self.in_channels)

        projections = []
        deepest_idx = self.num_scales - 1
        for i, channels in enumerate(self.in_channels):
            if i == deepest_idx and channels == out_channels:
                projections.append(nn.Identity())
            else:
                projections.append(nn.Sequential(
                    nn.Conv2d(channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU6(inplace=True),
                ))
        self.projections = nn.ModuleList(projections)

        if init_logits is None:
            init_logits = [-4.0] * (self.num_scales - 1) + [4.0]
        if len(init_logits) != self.num_scales:
            raise ValueError('init_logits must match number of input feature maps')
        self.scale_logits = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features):
        if not isinstance(features, (list, tuple)):
            raise TypeError('MultiScaleFusionNeck expects a list of feature maps')
        if len(features) != self.num_scales:
            raise ValueError('expected {} feature maps, got {}'.format(
                self.num_scales, len(features)))

        target_size = features[-1].size()[-2:]
        weights = torch.softmax(self.scale_logits, dim=0)
        fused = None
        for feature, projection, weight in zip(features, self.projections, weights):
            feature = projection(feature)
            if feature.size()[-2:] != target_size:
                if not self.resize:
                    raise ValueError('feature spatial sizes do not match')
                feature = F.interpolate(feature, size=target_size,
                                        mode='bilinear', align_corners=False)
            feature = feature * weight.view(1, 1, 1, 1)
            fused = feature if fused is None else fused + feature
        return fused
