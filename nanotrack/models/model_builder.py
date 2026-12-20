# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch 
import torch.nn as nn
import torch.nn.functional as F

from nanotrack.core.config import cfg
from nanotrack.models.loss import select_cross_entropy_loss, select_iou_loss
from nanotrack.models.backbone import get_backbone
from nanotrack.models.head import get_ban_head
from nanotrack.models.neck import get_neck 

class ModelBuilder(nn.Module):
    def __init__(self):
        super(ModelBuilder, self).__init__()
        self.collect_multiban_diagnostics = False
        self._multiban_feature_stats = {}

        # build backbone
        self.backbone = get_backbone(cfg.BACKBONE.TYPE,
                                     **cfg.BACKBONE.KWARGS)

        # build adjust layer
        if cfg.ADJUST.ADJUST:
            self.neck = get_neck(cfg.ADJUST.TYPE,
                                 **cfg.ADJUST.KWARGS)

        # build ban head
        if cfg.BAN.BAN:
            self.ban_head = get_ban_head(cfg.BAN.TYPE,
                                     **cfg.BAN.KWARGS)

    def _capture_multiban_feature_stats(self, zf, xf):
        self._multiban_feature_stats = {}
        if not self.collect_multiban_diagnostics or \
                not hasattr(self.ban_head, 'fusion_weights'):
            return
        if not isinstance(zf, (list, tuple)) or \
                not isinstance(xf, (list, tuple)):
            return
        for prefix, features in (('template', zf), ('search', xf)):
            for index, feature in enumerate(features):
                detached = feature.detach().float()
                self._multiban_feature_stats[
                    '{}_branch{}_mean'.format(prefix, index)] = \
                    detached.mean()
                self._multiban_feature_stats[
                    '{}_branch{}_std'.format(prefix, index)] = \
                    detached.std(unbiased=False)

    def multiban_diagnostics(self):
        if not hasattr(self.ban_head, 'diagnostics'):
            return {}
        diagnostics = self.ban_head.diagnostics()
        diagnostics.update(self._multiban_feature_stats)
        return diagnostics

    def et_diagnostics(self):
        diagnostics = {}
        if hasattr(self.ban_head, 'et_diagnostics'):
            diagnostics.update(self.ban_head.et_diagnostics())
        if hasattr(self.backbone, 'modulation_diagnostics'):
            diagnostics.update(self.backbone.modulation_diagnostics())
        return diagnostics

    def _template_conditioned(self):
        return bool(getattr(
            self.backbone, 'is_template_conditioned', False))

    def predict_raw(self, raw_z9, raw_x9):
        """Run the shared neck and unchanged BAN on raw level-9 features."""
        zf = raw_z9
        xf = raw_x9
        if cfg.ADJUST.ADJUST:
            zf = self.neck(zf)
            xf = self.neck(xf)
        self._capture_multiban_feature_stats(zf, xf)
        return self.ban_head(zf, xf)

    def template(self, z):
        if self._template_conditioned():
            encoded = self.backbone.encode_template(z)
            # The first-frame cache is an inference boundary.  Training uses
            # forward() below and deliberately keeps the complete graph.
            encoded = tuple(value.detach() for value in encoded)
            self.raw_z9, self.k8, self.v8, self.k9, self.v9 = encoded
            self.zf = self.neck(self.raw_z9) if cfg.ADJUST.ADJUST else \
                self.raw_z9
            return encoded
        zf = self.backbone(z)
        if cfg.ADJUST.ADJUST:
            zf = self.neck(zf)
        self.zf = zf

    def track(self, x):
        if self._template_conditioned():
            raw_x9 = self.backbone.encode_search(
                x, self.k8, self.v8, self.k9, self.v9)
            cls, loc = self.predict_raw(self.raw_z9, raw_x9)
            return {
                'cls': cls,
                'loc': loc,
            }
        xf = self.backbone(x)
        if cfg.ADJUST.ADJUST:
            xf = self.neck(xf)

        cls, loc = self.ban_head(self.zf, xf)

        return {
                'cls': cls,
                'loc': loc,
               } 

    def log_softmax(self, cls):

        if cfg.BAN.BAN:
            cls = cls.permute(0, 2, 3, 1).contiguous()

            cls = F.log_softmax(cls, dim=3)

        return cls 

    #  forward
    def forward(self, data):
        """ only used in training
        """
        # train mode
        if len(data)>=4: 
            device = next(self.parameters()).device
            non_blocking = cfg.TRAIN.NON_BLOCKING and device.type == 'cuda'
            template = data['template'].to(device, non_blocking=non_blocking)
            search = data['search'].to(device, non_blocking=non_blocking)
            label_cls = data['label_cls'].to(device, non_blocking=non_blocking)
            label_loc = data['label_loc'].to(device, non_blocking=non_blocking)

            # get feature
            if self._template_conditioned():
                raw_z9, k8, v8, k9, v9 = \
                    self.backbone.encode_template(template)
                raw_x9 = self.backbone.encode_search(
                    search, k8, v8, k9, v9)
                cls, loc = self.predict_raw(raw_z9, raw_x9)
            else:
                zf = self.backbone(template)
                xf = self.backbone(search)
                if cfg.ADJUST.ADJUST:
                    zf = self.neck(zf)
                    xf = self.neck(xf)

                self._capture_multiban_feature_stats(zf, xf)
                cls, loc = self.ban_head(zf, xf)

            # cls loss with cross entropy loss 
            # Keep reductions and IoU arithmetic in FP32 under autocast. Loc
            # distances can be large enough for FP16 area products to overflow.
            cls = self.log_softmax(cls.float())

            cls_loss = select_cross_entropy_loss(cls, label_cls) 

            # loc loss with iou loss
            loc_loss = select_iou_loss(loc.float(), label_loc.float(),
                                       label_cls)
            outputs = {} 

            outputs['total_loss'] = cfg.TRAIN.CLS_WEIGHT * cls_loss + cfg.TRAIN.LOC_WEIGHT * loc_loss 
            outputs['cls_loss'] = cls_loss
            outputs['loc_loss'] = loc_loss
            if hasattr(self.backbone, 'modulation_diagnostics'):
                for name, value in \
                        self.backbone.modulation_diagnostics().items():
                    outputs['asym_{}'.format(
                        name.replace('/', '_'))] = value.detach()
            if hasattr(self.ban_head, 'fusion_weights') and \
                    hasattr(self.ban_head, 'diagnostics'):
                diagnostics = self.ban_head.diagnostics()
                for prefix in ('cls', 'loc'):
                    weights = diagnostics['{}_weights'.format(prefix)]
                    for index, weight in enumerate(weights):
                        outputs['{}_fusion_w{}'.format(prefix, index)] = \
                            weight.detach()
                    outputs['{}_fusion_entropy'.format(prefix)] = \
                        diagnostics['{}_entropy'.format(prefix)].detach()
                    outputs['{}_fusion_logit_gap'.format(prefix)] = \
                        diagnostics['{}_logit_gap'.format(prefix)].detach()

            return outputs  
        
        # test speed 
        else: 
            if self._template_conditioned():
                return self.track(data)
            xf = self.backbone(data)  
            if cfg.ADJUST.ADJUST:
                xf = self.neck(xf)
            cls, loc = self.ban_head(self.zf, xf) 

            return {
                    'cls': cls,
                    'loc': loc,
                }
