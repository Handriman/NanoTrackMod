"""Build an inference model and load an existing NanoTrack checkpoint."""

import torch
from torch import nn

from asym_backbone import AsymMobileNetV3SmallV3
from backbone import mobilenetv3_small, mobilenetv3_small_v3
from head import DepthwiseBAN, MultiBAN, MultiBANLite
from head_v2 import DepthwiseBANV2
from neck import AdjustAllLayer, AdjustLayer


class TrackingModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        backbones = {
            'mobilenetv3_small': mobilenetv3_small,
            'mobilenetv3_small_v3': mobilenetv3_small_v3,
            'mobilenetv3_small_v3_asym': AsymMobileNetV3SmallV3,
        }
        necks = {'AdjustLayer': AdjustLayer, 'AdjustAllLayer': AdjustAllLayer}
        heads = {'DepthwiseBAN': DepthwiseBAN, 'DepthwiseBANV2': DepthwiseBANV2,
                 'MultiBAN': MultiBAN, 'MultiBANLite': MultiBANLite}
        self.backbone = backbones[config['BACKBONE']['TYPE']](
            **config['BACKBONE']['KWARGS'])
        # Preserve module names, including unused neck tensors in checkpoints.
        adjust = config['ADJUST']
        self.neck = (necks[adjust['TYPE']](**adjust['KWARGS'])
                     if adjust['ADJUST'] else nn.Identity())
        self.ban_head = heads[config['BAN']['TYPE']](**config['BAN']['KWARGS'])
        self.is_asym = getattr(self.backbone, 'is_template_conditioned', False)

    @torch.inference_mode()
    def template(self, image):
        """Cache the object features once, from the first frame."""
        if self.is_asym:
            feature, *self.template_kv = self.backbone.encode_template(image)
        else:
            feature = self.backbone(image)
        self.template_feature = self.neck(feature)

    @torch.inference_mode()
    def track(self, image):
        """Predict foreground logits and left/top/right/bottom distances."""
        if self.is_asym:
            feature = self.backbone.encode_search(image, *self.template_kv)
        else:
            feature = self.backbone(image)
        return self.ban_head(self.template_feature, self.neck(feature))


def load_model(config, checkpoint_path, device):
    model = TrackingModel(config)
    # Project training snapshots include optimizer and NumPy RNG metadata.
    # Use only checkpoints from a trusted source.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    # Fail on a wrong architecture instead of leaving random weights in the model.
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
