# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from nanotrack.models.backbone.mobile_v3 import mobilenetv3_large_s16, mobilenetv3_small, mobilenetv3_small_v3
from nanotrack.models.backbone.mobile_v3_asym import mobilenetv3_small_v3_asym

BACKBONES = {
              'mobilenetv3_large_s16': mobilenetv3_large_s16,
              'mobilenetv3_small': mobilenetv3_small,
              'mobilenetv3_small_v3': mobilenetv3_small_v3,
              'mobilenetv3_small_v3_asym': mobilenetv3_small_v3_asym,
            }

def get_backbone(name, **kwargs):
    return BACKBONES[name](**kwargs) 
