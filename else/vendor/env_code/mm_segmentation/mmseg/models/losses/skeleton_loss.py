import torch
import torch.nn.functional as F
from typing import Callable, Any, Optional, Tuple
from mmseg.registry import MODELS
from torch import nn, Tensor


class AllGatherGrad(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        group: Optional["torch.distributed.ProcessGroup"] = None) -> torch.Tensor:
        ctx.group = group
        gathered_tensor = [torch.zeros_like(tensor) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered_tensor, tensor, group=group)
        gathered_tensor = torch.stack(gathered_tensor, dim=0)
        return gathered_tensor
    @staticmethod
    def backward(ctx: Any, *grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        grad_output = torch.cat(grad_output)
        torch.distributed.all_reduce(grad_output, op=torch.distributed.ReduceOp.SUM, async_op=False, group=ctx.group)
        return grad_output[torch.distributed.get_rank()], None


def softmax_helper_dim1(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, 1)


# class RobustCrossEntropyLoss(nn.CrossEntropyLoss):
#     """
#     this is just a compatibility layer because my target tensor is float and has an extra dimension
#     input must be logits, not probabilities!
#     """
#     def forward(self, input: Tensor, target: Tensor) -> Tensor:
#         assert input.ndim == target.ndim + 1, "input should have one more dimension than target"
#         assert target.min() >= 0 and target.max() < input.size(1), "target values should be in the range [0, num_classes)"
#         if target.ndim == input.ndim:
#             assert target.shape[1] == 1
#             target = target[:, 0]
#         return super().forward(input, target.long())


# class MemoryEfficientSoftDiceLoss(nn.Module):
#     def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
#                  ddp: bool = True):
#         super(MemoryEfficientSoftDiceLoss, self).__init__()
#         self.do_bg = do_bg
#         self.batch_dice = batch_dice
#         self.apply_nonlin = apply_nonlin
#         self.smooth = smooth
#         self.ddp = ddp

#     def forward(self, x, y, loss_mask=None):
#         x = torch.softmax(x, 1)
#         # print(f'x.min(): {x.min()}, x.max(): {x.max()}')
#         if self.apply_nonlin is not None:
#             x = self.apply_nonlin(x)

#         axes = tuple(range(2, x.ndim))

#         with torch.no_grad():
#             if x.ndim != y.ndim:
#                 y = y.view((y.shape[0], 1, *y.shape[1:]))

#             if x.shape == y.shape:
#                 y_onehot = y
#             else:
#                 y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
#                 y_onehot.scatter_(1, y.long(), 1)

#             if not self.do_bg:
#                 y_onehot = y_onehot[:, 1:]

#             sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

#         if not self.do_bg:
#             x = x[:, 1:]

#         if loss_mask is None:
#             intersect = (x * y_onehot).sum(axes)
#             sum_pred = x.sum(axes)
#         else:
#             intersect = (x * y_onehot * loss_mask).sum(axes)
#             sum_pred = (x * loss_mask).sum(axes)

#         if self.batch_dice:
#             if self.ddp:
#                 intersect = AllGatherGrad.apply(intersect).sum(0)
#                 sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
#                 sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

#             intersect = intersect.sum(0)
#             sum_pred = sum_pred.sum(0)
#             sum_gt = sum_gt.sum(0)

#         dc = (2 * intersect + self.smooth) / (torch.clip(sum_gt + sum_pred + self.smooth, 1e-8))
#         dc = dc.mean()
#         return -dc


# class SoftSkeletonRecallLoss(nn.Module):
#     def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
#                  ddp: bool = True):
#         super(SoftSkeletonRecallLoss, self).__init__()
#         if do_bg:
#             raise RuntimeError("skeleton recall does not work with background")
#         self.batch_dice = batch_dice
#         self.apply_nonlin = apply_nonlin
#         self.smooth = smooth
#         self.ddp = ddp

#     def forward(self, x, y, loss_mask=None):
#         shp_x, shp_y = x.shape, y.shape

#         if self.apply_nonlin is not None:
#             x = self.apply_nonlin(x)
#         x = torch.softmax(x, 1)
#         x = x[:, 1:]

#         # make everything shape (b, c)
#         axes = list(range(2, len(shp_x)))

#         with torch.no_grad():
#             if len(shp_x) != len(shp_y):
#                 y = y.view((shp_y[0], 1, *shp_y[1:]))

#             if all([i == j for i, j in zip(shp_x, shp_y)]):
#                 # if this is the case then gt is probably already a one hot encoding
#                 y_onehot = y[:, 1:]
#             else:
#                 gt = y.long()
#                 y_onehot = torch.zeros(shp_x, device=x.device, dtype=y.dtype)
#                 y_onehot.scatter_(1, gt, 1)
#                 y_onehot = y_onehot[:, 1:]
    
#             sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

#         inter_rec = (x * y_onehot).sum(axes) if loss_mask is None else (x * y_onehot * loss_mask).sum(axes)

#         if self.ddp and self.batch_dice:
#             inter_rec = AllGatherGrad.apply(inter_rec).sum(0)
#             sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

#         if self.batch_dice:
#             inter_rec = inter_rec.sum(0)
#             sum_gt = sum_gt.sum(0)

#         rec = (inter_rec + self.smooth) / (torch.clip(sum_gt+self.smooth, 1e-8))

#         rec = rec.mean()
#         return -rec


# @MODELS.register_module()
# class DC_SkelREC_and_CE_loss(nn.Module):
#     def __init__(self, soft_dice_kwargs, soft_skelrec_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_srec=1, loss_name='dc_skelrec_ce_loss',
#                  ignore_label=None, dice_class=MemoryEfficientSoftDiceLoss):
#         """
#         Weights for CE and Dice do not need to sum to one. You can set whatever you want.
#         :param soft_dice_kwargs:
#         :param soft_skelrec_kwargs:
#         :param ce_kwargs:
#         :param aggregate:
#         :param square_dice:
#         :param weight_ce:
#         :param weight_dice:
#         """
#         super(DC_SkelREC_and_CE_loss, self).__init__()
#         if ignore_label is not None:
#             ce_kwargs['ignore_index'] = ignore_label
#         self._loss_name = loss_name
#         self.weight_dice = weight_dice
#         self.weight_ce = weight_ce
#         self.weight_srec = weight_srec
#         self.ignore_label = ignore_label
#         self.ce = RobustCrossEntropyLoss(**ce_kwargs)
#         self.dc = dice_class(**soft_dice_kwargs)
#         self.srec = SoftSkeletonRecallLoss(**soft_skelrec_kwargs)
#     def forward(self, net_output: torch.Tensor, target: torch.Tensor, weight=None, **kwargs):
#         # print(f'target max: {target.max()}, target min: {target.min()}')
#         target[target == 255] = 0
#         # target = target.view((target.shape[0], 1, *target.shape[1:]))
#         skel = target.clone()
#         # net_output = F.sigmoid(net_output)

#         if self.ignore_label is not None:
#             assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
#                                          '(DC_and_CE_loss)'
#             mask = target != self.ignore_label
#             # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
#             # ignore gradients in those areas anyway
#             target_dice = torch.where(mask, target, 0)
#             target_skel = torch.where(mask, skel, 0)
#             num_fg = mask.sum()
#             # print(f'target max: {target.max()}, target min: {target.min()}')
#         else:
#             target_dice = target
#             target_skel = skel
#             mask = None
#         # print(f'net_output shape: {net_output.shape}, target_dice shape: {target_dice.shape}, target_skel shape: {target_skel.shape}')
#         dc_loss = self.dc(net_output, target_dice, loss_mask=mask) if self.weight_dice != 0 else torch.tensor(0.0)
#         srec_loss = self.srec(net_output, target_skel, loss_mask=mask) if self.weight_srec != 0 else torch.tensor(0.0)
#         ce_loss = self.ce(net_output, target_skel) if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else torch.tensor(0.0)
#         # print(f'ce_loss dtype: {ce_loss.dtype}, dc_loss dtype: {dc_loss.dtype}, srec_loss dtype: {srec_loss.dtype}')
#         result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_srec * srec_loss
#         # print(f'ce_loss, dc_loss, srec_loss: {self.weight_ce * ce_loss, self.weight_dice * dc_loss, self.weight_srec * srec_loss}')
#         # print(f'result: {result}')
#         return result
    
#     @property
#     def loss_name(self):
#         return self._loss_name

class MemoryEfficientSoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True):
        """
        saves 1.6 GB on Dataset017 3d_lowres
        """
        super(MemoryEfficientSoftDiceLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        # make everything shape (b, c)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                # if this is the case then gt is probably already a one hot encoding
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

        # this one MUST be outside the with torch.no_grad(): context. Otherwise no gradients for you
        if not self.do_bg:
            x = x[:, 1:]

        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes)
            sum_pred = x.sum(axes)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes)
            sum_pred = (x * loss_mask).sum(axes)

        if self.batch_dice:
            if self.ddp:
                intersect = AllGatherGrad.apply(intersect).sum(0)
                sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
                sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

            intersect = intersect.sum(0)
            sum_pred = sum_pred.sum(0)
            sum_gt = sum_gt.sum(0)

        dc = (2 * intersect + self.smooth) / (torch.clip(sum_gt + sum_pred + self.smooth, 1e-8))

        dc = dc.mean()
        return -dc


class RobustCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]
        return super().forward(input, target.long())


class SoftSkeletonRecallLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True):
        """
        saves 1.6 GB on Dataset017 3d_lowres
        """
        super(SoftSkeletonRecallLoss, self).__init__()

        if do_bg:
            raise RuntimeError("skeleton recall does not work with background")
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp

    def forward(self, x, y, loss_mask=None):
        shp_x, shp_y = x.shape, y.shape

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        x = x[:, 1:]

        # make everything shape (b, c)
        axes = list(range(2, len(shp_x)))

        with torch.no_grad():
            if len(shp_x) != len(shp_y):
                y = y.view((shp_y[0], 1, *shp_y[1:]))

            if all([i == j for i, j in zip(shp_x, shp_y)]):
                # if this is the case then gt is probably already a one hot encoding
                y_onehot = y[:, 1:]
            else:
                gt = y.long()
                y_onehot = torch.zeros(shp_x, device=x.device, dtype=y.dtype)
                y_onehot.scatter_(1, gt, 1)
                y_onehot = y_onehot[:, 1:]
    
            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

        inter_rec = (x * y_onehot).sum(axes) if loss_mask is None else (x * y_onehot * loss_mask).sum(axes)

        if self.ddp and self.batch_dice:
            inter_rec = AllGatherGrad.apply(inter_rec).sum(0)
            sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

        if self.batch_dice:
            inter_rec = inter_rec.sum(0)
            sum_gt = sum_gt.sum(0)

        rec = (inter_rec + self.smooth) / (torch.clip(sum_gt+self.smooth, 1e-8))

        rec = rec.mean()
        return -rec


@MODELS.register_module()
class DC_SkelREC_and_CE_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, soft_skelrec_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_srec=1, 
                 ignore_label=255, dice_class=MemoryEfficientSoftDiceLoss, loss_name='dc_skelrec_ce_loss',):
        """
        Weights for CE and Dice do not need to sum to one. You can set whatever you want.
        :param soft_dice_kwargs:
        :param soft_skelrec_kwargs:
        :param ce_kwargs:
        :param aggregate:
        :param square_dice:
        :param weight_ce:
        :param weight_dice:
        """
        super(DC_SkelREC_and_CE_loss, self).__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label

        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.weight_srec = weight_srec
        self.ignore_label = ignore_label
        self._loss_name = loss_name

        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = dice_class(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)
        self.srec = SoftSkeletonRecallLoss(apply_nonlin=softmax_helper_dim1, **soft_skelrec_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor, **kwargs):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        target = target.unsqueeze(1)
        if net_output.shape[1] == 1:
            net_output = F.sigmoid(net_output)
            net_output = torch.cat([1 - net_output, net_output], dim=1)
        # print(f'net_output max: {net_output.max()}, net_output min: {net_output.min()}')
        # print(f'net_output shape: {net_output.shape}, target shape: {target.shape}')

        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label is not implemented for one hot encoded target variables ' \
                                         '(DC_and_CE_loss)'
            mask = target != self.ignore_label
            # remove ignore label from target, replace with one of the known labels. It doesn't matter because we
            # ignore gradients in those areas anyway
            target_dice = torch.where(mask, target, 0)
            skel = target.clone()
            target_skel = torch.where(mask, skel, 0)
            num_fg = mask.sum()
        else:
            skel = target.clone()
            target_dice = target
            target_skel = skel
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) \
            if self.weight_dice != 0 else 0
        srec_loss = self.srec(net_output, target_skel, loss_mask=mask) \
            if self.weight_srec != 0 else 0
        ce_loss = self.ce(net_output, target) \
            if self.weight_ce != 0 and (self.ignore_label is None or num_fg > 0) else 0

        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_srec * srec_loss
        # print(f'ce_loss, dc_loss, srec_loss: {self.weight_ce * ce_loss, self.weight_dice * dc_loss, self.weight_srec * srec_loss}')
        return result
    @property
    def loss_name(self):
        return self._loss_name
    

if __name__ == '__main__':
    # 假设你已经有 net_output, target 和 skel 这三个张量
    net_output = torch.randn(2, 2, 256, 256)  # 示例张量
    target = torch.randint(0, 2, (2, 256, 256)).float()  # 示例标签
    skel = torch.randint(0, 2, (2, 256, 256)).float()  # 示例骨架标签

    # 创建损失函数实例
    soft_dice_kwargs = {'batch_dice': False, 'smooth': 1e-5, 'do_bg': True, 'ddp': False}
    soft_skelrec_kwargs = {'batch_dice': False, 'smooth': 1e-5, 'do_bg': False, 'ddp': False}
    ce_kwargs = {}
    loss_fn = DC_SkelREC_and_CE_loss(soft_dice_kwargs, soft_skelrec_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_srec=1)

    # 调用 forward 方法
    # loss = loss_fn(net_output, target, skel)
    loss = loss_fn(net_output, target)
    print(f'loss: {loss}')  # 输出损失值
