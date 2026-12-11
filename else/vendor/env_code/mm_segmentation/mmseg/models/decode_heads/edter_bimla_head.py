import torch
import torch.nn as nn

from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead




class BIMLAHead(nn.Module):
    def __init__(self, bimla_channels=256, bimlahead_channels=64, norm_cfg=None):
        super(BIMLAHead, self).__init__()
        self.head2_1 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head3_1 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head4_1 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head5_1 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head2 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head3 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head4 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))
        
        self.head5 = nn.Sequential(ConvModule(bimla_channels, bimlahead_channels, 4, stride=2, padding=1, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')),
                                     ConvModule(bimlahead_channels, bimlahead_channels, 16, stride=8, padding=4, bias=False, norm_cfg=norm_cfg, conv_cfg=dict(type='deconv')))

    def forward(self, mla_b2, mla_b3, mla_b4, mla_b5, mla_p2, mla_p3, mla_p4, mla_p5):
        head2 = self.head2(mla_p2)
        head3 = self.head3(mla_p3)
        head4 = self.head4(mla_p4)
        head5 = self.head5(mla_p5)

        head2_1 = self.head2_1(mla_b2)
        head3_1 = self.head3_1(mla_b3)
        head4_1 = self.head4_1(mla_b4)
        head5_1 = self.head5_1(mla_b5)

        return torch.cat([head2, head3, head4, head5, head2_1, head3_1, head4_1, head5_1], dim=1)



@MODELS.register_module()
class EDTERBiMLAHead(BaseDecodeHead):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """
    def __init__(self, bimla_channels=256, bimlahead_channels=128, 
                norm_cfg=None, **kwargs):
        super(EDTERBiMLAHead, self).__init__(input_transform='multiple_select', **kwargs)
        self.norm_cfg = norm_cfg
        self.bimla_channels = bimla_channels
        self.bimlahead_channels = bimlahead_channels

        self.bimlahead = BIMLAHead(bimla_channels=self.bimla_channels, bimlahead_channels=self.bimlahead_channels, norm_cfg=self.norm_cfg)
        self.global_features = nn.Sequential(
            ConvModule(8 * self.bimlahead_channels, self.bimlahead_channels, 3, padding=1, norm_cfg=norm_cfg),
            ConvModule(self.bimlahead_channels, self.bimlahead_channels, 3, padding=1, norm_cfg=norm_cfg),
            ConvModule(self.bimlahead_channels, self.bimlahead_channels, 3, padding=1, norm_cfg=norm_cfg),
            ConvModule(self.bimlahead_channels, self.bimlahead_channels, 1, norm_cfg=norm_cfg)
        )
        self.edge = nn.Conv2d(self.bimlahead_channels, 1, 1)

    def forward(self, inputs):
        x = self._transform_inputs(inputs)
        x = self.bimlahead(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7])
        x = self.global_features(x)
        edge = self.edge(x)
        # edge = torch.sigmoid(edge)
        return edge


@MODELS.register_module()
class EDTERAUXIHead(BaseDecodeHead):
    def __init__(self, img_size=768, **kwargs):
        super(EDTERAUXIHead, self).__init__(**kwargs)
        self.img_size = img_size
        if self.in_channels==1024:
            self.aux_0 = nn.Conv2d(self.in_channels, 256, kernel_size=1, bias=False)
            self.aux_1 = nn.Conv2d(256, self.num_classes, kernel_size=1, bias=False)
        elif self.in_channels==256:
            self.aux = nn.Sequential(
                nn.ConvTranspose2d(self.in_channels, self.in_channels, 4, stride=2, padding=1, bias=False),
                nn.ConvTranspose2d(self.in_channels, 1, 16, stride=8, padding=4, bias=False),
            )


    def forward(self, x):
        x = self._transform_inputs(x)

        if self.in_channels==1024:
            x = self.aux_0(x)
            x = self.aux_1(x)
        elif self.in_channels==256:
            x = self.aux(x)
            x = torch.sigmoid(x)
        return x