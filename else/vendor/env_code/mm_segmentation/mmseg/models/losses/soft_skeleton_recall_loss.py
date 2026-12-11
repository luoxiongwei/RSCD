import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Any, Optional, Tuple

from mmseg.registry import MODELS

def softmax_helper_dim1(x: torch.Tensor) -> torch.Tensor:
    # print(f'x: {x.shape}')
    return torch.softmax(x, 1)


class AllGatherGrad(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        group: Optional["torch.distributed.ProcessGroup"] = None,
    ) -> torch.Tensor:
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

def soft_skeleton_recall_loss(pred,
                              label,
                              weight=None,
                              reduction='mean',
                              avg_factor=None,
                              class_weight=None):
    """Calculate the Soft Skeleton Recall loss.
    Args:
        pred (torch.Tensor): The prediction with shape (N, C, ...).
        label (torch.Tensor): The learning label of the prediction.
        weight (torch.Tensor, optional): Sample-wise loss weight.
        reduction (str, optional): The method used to reduce the loss.
            Options are "none", "mean" and "sum".
        avg_factor (int, optional): Average factor that is used to average
            the loss. Defaults to None.
        class_weight (list[float], optional): The weight for each class.

    Returns:
        torch.Tensor: The calculated loss
    """
    shp_x, shp_y = pred.shape, label.shape
    # print(f'shp_x: {shp_x}')
    # print(f'shp_y: {shp_y}')

    if weight is not None:
        weight = weight.float()

    if class_weight is not None:
        class_weight = pred.new_tensor(class_weight)

    # 确保 label 的形状与 pred 的形状一致
    if len(shp_x) != len(shp_y):
        label = label.view((shp_y[0], 1, *shp_y[1:]))

    # 确保 label 的值在 pred 的通道数范围内
    num_classes = pred.shape[1]
    # print(f'num_classes: {num_classes}')
    label = torch.clamp(label, 0, num_classes)

    # 将 label 转换为独热编码格式
    if num_classes > 1:
        y_onehot = torch.zeros_like(pred, device=pred.device, dtype=pred.dtype)
        y_onehot.scatter_(1, label.long(), 1)
    else:
        y_onehot = label

    # 打印 y_onehot 和 pred 的值以进行调试
    # print(f'y_onehot: {y_onehot.max(), y_onehot.min()}')
    # print(f'pred: {pred.max(), pred.min()}')
    # print(f'y_onehot: {y_onehot.shape}')
    # print(f'pred: {pred.shape}')

    pred1 = torch.softmax(pred, 1)
    # print(f'pred1: {pred1.shape}')

    # pred1 = torch.argmax(pred1, dim=1)
    # # print(f'pred1: {pred1.shape}')

    # pred1 = pred.unsqueeze(1)
    # # print(f'pred1: {pred1.shape}')

    sum_gt = y_onehot.sum(dim=list(range(2, len(shp_x))))
    inter_rec = (pred1 * y_onehot).sum(dim=list(range(2, len(shp_x))))

    # 打印中间值以进行调试
    print(f'sum_gt: {sum_gt}')
    print(f'inter_rec: {inter_rec}')

    # 计算召回率
    rec = (inter_rec + 1.0) / (sum_gt + 1.0)

    if reduction == 'mean':
        rec = rec.mean()
    elif reduction == 'sum':
        rec = rec.sum()

    # 打印召回率以进行调试
    print(f'rec: {rec}')

    return rec  # 返回正值


@MODELS.register_module()
class SoftSkeletonRecallLoss(nn.Module):
    """SoftSkeletonRecallLoss.
    Args:
        apply_nonlin (Callable, optional): Non-linearity to apply to the input.
            Defaults to softmax_helper_dim1.
        batch_dice (bool, optional): Whether to compute Dice over the batch.
            Defaults to False.
        do_bg (bool, optional): Whether to include background class.
            Defaults to False.
        smooth (float, optional): Smoothing factor to avoid division by zero.
            Defaults to 1.0.
        ddp (bool, optional): Whether to use Distributed Data Parallel.
            Defaults to True.
        loss_weight (float, optional): Weight of the loss. Defaults to 1.0.
        loss_name (str, optional): Name of the loss. Defaults to 'soft_skeleton_recall_loss'.
    """

    def __init__(self,
                 apply_nonlin: Callable = None,  # softmax_helper_dim1
                 batch_dice: bool = False,
                 do_bg: bool = False,
                 smooth: float = 1.0,
                 ddp: bool = True,
                 loss_weight=1.0,
                 loss_name='soft_skeleton_recall_loss'):
        super(SoftSkeletonRecallLoss, self).__init__()

        if do_bg:
            raise RuntimeError("skeleton recall does not work with background")
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp
        self.loss_weight = loss_weight
        self._loss_name = loss_name

        self.cls_criterion = soft_skeleton_recall_loss

    def forward(self,
                cls_score,
                label,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function."""
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else 'mean')
        # print(f'loss_weight: {self.loss_weight}')
        # print(f'cls_score: {cls_score.max(), cls_score.min()}')
        if self.apply_nonlin is not None:
            cls_score = self.apply_nonlin(cls_score)
        # print(f'cls_score: {cls_score.max(), cls_score.min()}')
        loss_cls = self.loss_weight * self.cls_criterion(
            cls_score,
            label,
            weight,
            reduction=reduction,
            avg_factor=avg_factor)
        # print(f'loss_cls: {loss_cls.item()}')
        return loss_cls

    @property
    def loss_name(self):
        return self._loss_name
