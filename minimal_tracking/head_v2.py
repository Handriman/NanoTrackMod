"""NanoTrack v2 pixelwise head, adapted from nanotrack/models/head/ban_v2.py.

Repeated tower blocks are built in a loop; original checkpoint names are kept.
"""

import torch
from torch import nn

from head import CAModule, xcorr_pixelwise


class PixelwiseXCorrV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.CA_layer = CAModule(channels=64)
        self.conv_kernel = nn.Sequential(nn.Conv2d(48, 48, 1), nn.BatchNorm2d(48))
        self.conv_search = nn.Sequential(nn.Conv2d(48, 48, 1), nn.BatchNorm2d(48))

    def forward(self, template, search):
        template = self.conv_kernel(template)
        search = self.conv_search(search)
        return self.CA_layer(xcorr_pixelwise(search, template))


def make_tower():
    layers = []
    for index in range(6):
        channels = 64 if index == 0 else 96
        layers.extend([
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, 96, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU6(inplace=True),
        ])
    return nn.Sequential(*layers)


class DepthwiseBANV2(nn.Module):
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        if (in_channels, out_channels) != (64, 64):
            raise ValueError('NanoTrack v2 requires the original 64-channel head')
        self.corr_pw_reg = PixelwiseXCorrV2()
        self.corr_pw_cls = PixelwiseXCorrV2()
        self.cls_pw_tower = make_tower()
        self.bbox_pw_tower = make_tower()
        self.cls_pred = nn.Sequential(nn.Conv2d(96, 2, 1))
        self.bbox_pred = nn.Sequential(nn.Conv2d(96, 4, 1))

    def forward(self, template, search):
        cls = self.cls_pred(self.cls_pw_tower(self.corr_pw_cls(template, search)))
        loc = self.bbox_pred(self.bbox_pw_tower(self.corr_pw_reg(template, search)))
        return cls, torch.exp(torch.clamp(loc, min=-10, max=10))
