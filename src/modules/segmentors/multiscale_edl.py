"""Pass paired images to newA1acfg's true-resolution neck."""

import torch
from mmseg.models.segmentors.siamencoder_decoder_cd_edl import SiamEncoderDecoderCD_EDL
from opencd.registry import MODELS


@MODELS.register_module()
class SiamEncoderDecoderCD_EDL_MultiScale(SiamEncoderDecoderCD_EDL):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # OpenCD RVSA keeps these unused pyramid layers in old checkpoints.
        # Preserve their keys while excluding them from this model's optimizer.
        for name in ('fpn1', 'fpn2', 'fpn3', 'fpn4'):
            adapter = getattr(self.backbone, name, None)
            if adapter is not None:
                adapter.requires_grad_(False)

    def extract_feat(self, inputs):
        img_from, img_to = torch.split(inputs, self.backbone_inchannels, dim=1)
        feat_from = self.backbone(img_from)
        feat_to = self.backbone(img_to)
        if not self.with_neck:
            raise ValueError('newA1acfg requires a bitemporal neck')
        return self.neck(feat_from, feat_to, img_from, img_to)
