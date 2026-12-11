from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.norm import build_norm_layer
from torch import Tensor

from mmseg.models.losses import accuracy
from mmseg.models.decode_heads.decode_head import BaseDecodeHead

from opencd.registry import MODELS

from mmseg.models.utils import resize
from mmseg.utils import SampleList

# try:
#     from inplace_abn import InPlaceABN
# except ImportError:
InPlaceABN = None

from mmengine import MessageHub

class SegmentationHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, activation=None, upsampling=1):
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        activation = Activation(activation)
        super().__init__(conv2d, upsampling, activation)


class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
            norm_cfg=None,
    ):

        if use_batchnorm == "inplace" and InPlaceABN is None:
            raise RuntimeError(
                "In order to use `use_batchnorm='inplace'` inplace_abn package must be installed. "
                + "To install see: https://github.com/mapillary/inplace_abn"
            )

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        if use_batchnorm == "inplace":
            bn = InPlaceABN(out_channels, activation="leaky_relu", activation_param=0.0)
            relu = nn.Identity()

        elif use_batchnorm and use_batchnorm != "inplace":
            # bn = nn.BatchNorm2d(out_channels)
            _, bn = build_norm_layer(norm_cfg, out_channels)
        else:
            bn = nn.Identity()

        super(Conv2dReLU, self).__init__(conv, bn, relu)


class SCSEModule(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(nn.Conv2d(in_channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class ArgMax(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.argmax(x, dim=self.dim)


class Clamp(nn.Module):
    def __init__(self, min=0, max=1):
        super().__init__()
        self.min, self.max = min, max

    def forward(self, x):
        return torch.clamp(x, self.min, self.max)


class Activation(nn.Module):
    def __init__(self, name, **params):

        super().__init__()

        if name is None or name == "identity":
            self.activation = nn.Identity(**params)
        elif name == "sigmoid":
            self.activation = nn.Sigmoid()
        elif name == "softmax2d":
            self.activation = nn.Softmax(dim=1, **params)
        elif name == "softmax":
            self.activation = nn.Softmax(**params)
        elif name == "logsoftmax":
            self.activation = nn.LogSoftmax(**params)
        elif name == "tanh":
            self.activation = nn.Tanh()
        elif name == "argmax":
            self.activation = ArgMax(**params)
        elif name == "argmax2d":
            self.activation = ArgMax(dim=1, **params)
        elif name == "clamp":
            self.activation = Clamp(**params)
        elif callable(name):
            self.activation = name(**params)
        else:
            raise ValueError(
                f"Activation should be callable/sigmoid/softmax/logsoftmax/tanh/"
                f"argmax/argmax2d/clamp/None; got {name}"
            )

    def forward(self, x):
        return self.activation(x)


class Attention(nn.Module):
    def __init__(self, name, **params):
        super().__init__()

        if name is None:
            self.attention = nn.Identity(**params)
        elif name == "scse":
            self.attention = SCSEModule(**params)
        else:
            raise ValueError("Attention {} is not implemented".format(name))

    def forward(self, x):
        return self.attention(x)


class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            skip_channels,
            out_channels,
            use_batchnorm=True,
            attention_type=None,
            norm_cfg=None,
    ):
        super().__init__()
        self.conv1 = Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
            norm_cfg=norm_cfg
        )
        self.attention1 = Attention(attention_type, in_channels=in_channels + skip_channels)
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
            norm_cfg=norm_cfg
        )
        self.attention2 = Attention(attention_type, in_channels=out_channels)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear')
            x = torch.cat([x, skip], dim=1)
            x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        return x


class CenterBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, use_batchnorm=True, norm_cfg=None):
        conv1 = Conv2dReLU(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
            norm_cfg=norm_cfg
        )
        conv2 = Conv2dReLU(
            norm_cfg,
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
            norm_cfg=norm_cfg
        )
        super().__init__(conv1, conv2)


@MODELS.register_module()
class UNetEDLHead(BaseDecodeHead):
    def __init__(
            self,
            encoder_channels=None,
            decoder_channels=None,
            n_blocks=5,
            use_batchnorm=True,
            attention_type=None,
            center=False,
            norm_cfg=None,
            **kwargs
    ):
        super().__init__(input_transform='multiple_select', norm_cfg=norm_cfg, **kwargs)

        if n_blocks != len(decoder_channels):
            raise ValueError(
                "Model depth is {}, but you provide `decoder_channels` for {} blocks.".format(
                    n_blocks, len(decoder_channels)
                )
            )

        # remove first skip with same spatial resolution
        # encoder_channels = encoder_channels[1:] # (64, 256, 512, 1024, 2048); (64, 128, 256, 512)
        # reverse channels to start from head of encoder
        encoder_channels = encoder_channels[::-1]  # (2048, 1024, 512, 256, 64); (512, 256, 128 ,64)

        # computing blocks input and output channels
        head_channels = encoder_channels[0]  # 2048; 512
        in_channels = [head_channels] + list(decoder_channels[:-1])  # [2048, 256, 128, 64, 32]; [512, 256, 128, 64]
        skip_channels = list(encoder_channels[1:]) + [0]  # [1024, 512, 256, 64, 0]; [256, 128, 64, 0]
        out_channels = decoder_channels  # (256, 128, 64, 32, 16) # (256, 128, 64, 32)

        if center:
            self.center = CenterBlock(head_channels, head_channels, use_batchnorm=use_batchnorm, **kwargs)
        else:
            self.center = nn.Identity()

        # combine decoder keyword arguments
        kwargs = dict(use_batchnorm=use_batchnorm, attention_type=attention_type, norm_cfg=norm_cfg)
        blocks = [
            DecoderBlock(in_ch, skip_ch, out_ch, **kwargs)
            for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
        ]
        self.blocks = nn.ModuleList(blocks)

    def cls_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
        output = self.conv_seg(feat)
        e = F.softplus(output)  # [B,2,H,W], e>=0
        alpha = e[:, 0:1, :, :] + 1.0  # 确保alpha>1
        beta = e[:, 1:2, :, :] + 1.0  # 确保beta>1
        S = alpha + beta
        p_hat = alpha / (S + 1e-8)
        # 拼接成tensor of shape [B, 4, H, W]
        output = torch.cat([alpha, beta, p_hat, S], dim=1)
        return output

    def forward(self, features):

        features = features[::-1]  # reverse channels to start from head of encoder

        head = features[0]
        skips = features[1:]

        x = self.center(head)
        for i, decoder_block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = decoder_block(x, skip)

        x = F.interpolate(x, scale_factor=2, mode="bilinear")

        x = self.cls_seg(x)

        return x

    def loss_by_feat(self, seg_logits: Tensor,
                     batch_data_samples: SampleList) -> dict:
        """Compute segmentation loss.

        Args:
            seg_logits (Tensor): The output from decode head forward function.
            batch_data_samples (List[:obj:`SegDataSample`]): The seg
                data samples. It usually includes information such
                as `metainfo` and `gt_sem_seg`.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        hub = MessageHub.get_current_instance()

        cur_iter = hub.get_info('cur_iter')
        max_iters = hub.get_info('max_iters')

        seg_label = self._stack_batch_gt(batch_data_samples)
        # p = seg_logits[:, 0:2, :, :]  # 预测的类别概率分布
        # S = seg_logits[:, 3:4, :, :]  # 预测的总信念质量
        loss = dict()
        seg_logits = resize(
            input=seg_logits,
            size=seg_label.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        if self.sampler is not None:
            seg_weight = self.sampler.sample(seg_logits, seg_label)
        else:
            seg_weight = None
        seg_label = seg_label.squeeze(1)
        # seg_label = seg_label / 255.0  # 归一化到[0,1]
        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name], loss['kl_weight'], loss['nll_los'], loss['kl_los'], loss['dice_los'] = loss_decode(
                    seg_logits,
                    seg_label,
                    curr_step=cur_iter,
                    max_step=max_iters,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logits,
                    seg_label,
                    curr_step=cur_iter,
                    max_step=max_iters,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)['loss_edl']
        # p /= S  # 归一化概率
        # 通道倒序logits 因为 accuracy函数默认第0类为背景，第1类为前景
        p_logits = torch.cat([seg_logits[:, 1:2, :, :], seg_logits[:, 0:1, :, :]], dim=1).detach()

        loss['acc_seg'] = accuracy(
            p_logits, seg_label, ignore_index=self.ignore_index)

        return loss

    def predict_by_feat(self, seg_logits: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        """Predict by features.

        Args:
            seg_logits (Tensor): The output from decode head forward function.
            batch_img_metas (List[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.

        Returns:
            Tensor: Output segmentation map.
        """
        if isinstance(batch_img_metas[0]['img_shape'], torch.Size):
            # slide inference
            size = batch_img_metas[0]['img_shape']
        elif 'pad_shape' in batch_img_metas[0]:
            size = batch_img_metas[0]['pad_shape'][:2]
        else:
            size = batch_img_metas[0]['img_shape']

        seg_logits = resize(
            input=seg_logits,
            size=size,
            mode='bilinear',
            align_corners=self.align_corners)
        return seg_logits