from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch.nn as nn


class BackboneNeckExport(nn.Module):
    def __init__(self, backbone, neck=None):
        super(BackboneNeckExport, self).__init__()
        self.backbone = backbone
        self.neck = neck

    def forward(self, image):
        features = self.backbone(image)
        if self.neck is not None:
            features = self.neck(features)
        if isinstance(features, list):
            return tuple(features)
        return features


class MultiBANHeadExport(nn.Module):
    """Flatten MultiBAN feature lists into ONNX-friendly tensor inputs."""

    def __init__(self, head):
        super(MultiBANHeadExport, self).__init__()
        self.head = head
        self.num_branches = head.num_branches

    def forward(self, *features):
        expected = self.num_branches * 2
        if len(features) != expected:
            raise ValueError('expected {} inputs, got {}'.format(
                expected, len(features)))
        z_features = features[:self.num_branches]
        x_features = features[self.num_branches:]
        return self.head(z_features, x_features)


class AsymTemplateEncoderExport(nn.Module):
    def __init__(self, backbone):
        super(AsymTemplateEncoderExport, self).__init__()
        self.backbone = backbone

    def forward(self, image):
        return self.backbone.encode_template(image)


class AsymSearchEncoderExport(nn.Module):
    def __init__(self, backbone):
        super(AsymSearchEncoderExport, self).__init__()
        self.backbone = backbone

    def forward(self, image, k8, v8, k9, v9):
        return self.backbone.encode_search(image, k8, v8, k9, v9)


class AsymPredictionExport(nn.Module):
    """Shared neck for template/search followed by the unchanged BAN."""

    def __init__(self, neck, head):
        super(AsymPredictionExport, self).__init__()
        self.neck = neck
        self.head = head

    def forward(self, raw_z9, raw_x9):
        zf = self.neck(raw_z9) if self.neck is not None else raw_z9
        xf = self.neck(raw_x9) if self.neck is not None else raw_x9
        return self.head(zf, xf)
