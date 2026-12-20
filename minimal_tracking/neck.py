# Copyright (c) SenseTime. All Rights Reserved.
# Adapted from NanoTrack: only necks required for inference.
import torch.nn as nn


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
