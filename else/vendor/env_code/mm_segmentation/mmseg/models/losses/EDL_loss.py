import torch
from torch import nn
from torch.special import digamma, gammaln

from mmseg.registry import MODELS
try:
    from opencd.registry import MODELS as OPENCD_MODELS
except Exception:
    OPENCD_MODELS = MODELS


def beta_nll(alpha, beta, y, ignore_index=255):
    """
    Expected negative log-likelihood for Beta-Bernoulli.
    alpha,beta,y: [B,1,H,W]
    mask: optional [B,1,H,W] binary mask for valid pixels
    Beta-Bernoulli的预期负对数似然。
    alpha、beta、y：[B,1,H,W]
    mask：可选的[B,1,H,W]二进制掩码，用于有效像素
    """
    # 统一维度为[B,1,H,W]
    if y.dim() == 3:
        y_i = y.unsqueeze(1)  # [8,256,256] -> [8,1,256,256]
    else:
        y_i = y
    # 忽略ignore_index
    mask = (y_i != ignore_index).float()

    S = alpha + beta

    # per-pixel loss
    loss = digamma(S) - (y_i * digamma(alpha) + (1 - y_i) * digamma(beta))
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom


def kl_beta_uniform(alpha, beta, eps=1e-6):
    """
    KL(Beta(alpha,beta) || Beta(1,1))
    = -log B(a,b) + (a-1)(psi(a)-psi(S)) + (b-1)(psi(b)-psi(S))
    """
    # 忽略ignore_index

    S = alpha + beta
    logB = gammaln(alpha) + gammaln(beta) - gammaln(S)
    kl = -logB + (alpha - 1) * (digamma(alpha) - digamma(S)) + (beta - 1) * (digamma(beta) - digamma(S))
    # if mask is not None:
    #     kl = kl * mask
    #     denom = mask.sum().clamp_min(1.0)
    #     return kl.sum() / denom
    return kl.mean()


def symmetric_dice_loss(p_hat, y, ignore_index=255, eps=1e-6):
    """
    Dice on both foreground and background, then average.
    p_hat,y: [B,1,H,W] in [0,1]
    mask: optional [B,1,H,W] to zero-out invalid pixels

    对前景和背景都进行采样，然后取平均值。
    p_hat,y：[B,1,H,W]，范围在[0,1]内
    mask（可选）：[B,1,H,W]，用于将无效像素置零
    """
    # 统一维度为[B,1,H,W]
    if y.dim() == 3:
        y_i = y.unsqueeze(1)  # [8,256,256] -> [8,1,256,256]
    else:
        y_i = y
    # 忽略ignore_index
    mask = (y_i != ignore_index).float()
    y_i = (y_i == 1).float() # 用于保证y中只有0和1
    p_hat = p_hat * mask
    y_i = y_i * mask
    inter_fg = (p_hat * y_i).sum()
    dice_fg = (2 * inter_fg + eps) / (p_hat.sum() + y_i.sum() + eps)
    inter_bg = ((1 - p_hat) * (1 - y_i)).sum()
    dice_bg = (2 * inter_bg + eps) / ((1 - p_hat).sum() + (1 - y_i).sum() + eps)
    return 1.0 - 0.5 * (dice_fg + dice_bg)



def get_dynamic_ratio(current_iter, max_iters):
    """动态调整采样比例的策略"""
    # # 方案1：线性增长 (从0.3到0.7)
    # min_ratio = 0.3
    # max_ratio = 0.7
    # ratio = min_ratio + (max_ratio - min_ratio) * (current_iter / max_iters)

    # 方案2：阶梯式增长
    if current_iter < max_iters // 3:
        ratio = 0.4
    elif current_iter < 2 * max_iters // 3:
        ratio = 0.6
    else:
        ratio = 0.7

    return ratio


def kl_warmup_lambda(global_step, total_steps, kl_max=1.0, warmup_ratio=0.4):
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps <= 0:
        return kl_max
    w = min(1.0, global_step / max(1, warmup_steps))
    return kl_max * w


def evidential_sampling_mask(alpha, beta, ratio=0.7):
    """
    Select top-k uncertain pixels per batch based on small S (=low evidence)
    Returns a binary mask [B,1,H,W] selecting pixels.
    根据较小的S（低证据）选择每批次top-k不确定像素
    """
    B, _, H, W = alpha.shape
    # 计算总证据强度 S = α + β [B,1,H,W]
    S = (alpha + beta).detach()
    # uncertainty score: inverse evidence     # 不确定性分数 = 1/(S + ε)（避免除零）
    score = 1.0 / (S + 1e-8)
    # 展平分数矩阵 [B, H*W]
    score_flat = score.view(B, -1)
    k = (score_flat.shape[1] * ratio)
    # 计算每张图需要选择的像素数（总数×ratio，至少选1个）
    k = max(1, int(k))
    # 初始化全零掩码
    mask = torch.zeros_like(score_flat)
    # select top-k per sample     # 每张图选择top-k不确定像素
    topk = torch.topk(score_flat, k=k, dim=1).indices
    for b in range(B):
        mask[b].scatter_(0, topk[b], 1.0)
    # 恢复原始尺寸 [B,1,H,W]
    return mask.view(B, 1, H, W)


@MODELS.register_module()
class EDLLoss(nn.Module):
    """EDLLoss.

    Args:
        warmup_ratio (float): The warmup ratio for KL divergence weight.
        kl_max (float): The maximum weight for KL divergence.
        max_epochs (int): The maximum number of epochs for training.
        max_step_per_epoch (int): The maximum number of steps per epoch.
        dice_weight (float): The weight for the Dice loss component.
        loss_weight (float): The overall weight for this loss.
        loss_name (str): The name of this loss item.


    """

    def __init__(self,
                 warmup_ratio=0.4,
                 kl_max=0.5,
                 dice_weight=0.5,
                 loss_weight=1.0,
                 loss_name='edl_loss',
                 ignore_index=255,
                 ):
        super().__init__()
        self.warmup_ratio = warmup_ratio
        self.kl_max = kl_max
        self.dice_weight = dice_weight
        self._loss_name = loss_name
        self.loss_weight = loss_weight

    def extra_repr(self):
        """Extra repr."""
        s = f'avg_non_ignore={self.avg_non_ignore}'
        return s

    def forward(self,
                outputs,
                label,
                curr_epoch=None,
                curr_step=None,
                max_step=None,
                ignore_index=255,
                **kwargs):
        """Forward function."""

        # 按照通道拆解outputs
        alpha, beta, p_hat, S = outputs.chunk(4, dim=1)
        # 计算NLL损失
        nll = beta_nll(alpha, beta, label, ignore_index=ignore_index)
        # 计算KL损失
        kl = kl_beta_uniform(alpha, beta)
        # 计算Dice损失
        dice = symmetric_dice_loss(p_hat, label, ignore_index=ignore_index, eps=1e-6)
        # 计算动态kl权重
        if self.warmup_ratio <= 0:
            lam = self.kl_max
        else:
            lam = kl_warmup_lambda(curr_step, max_step, kl_max=self.kl_max,
                                   warmup_ratio=self.warmup_ratio)

        # 组合总损失
        final_loss = nll + lam * kl + self.dice_weight * dice
        # lam 转成tensor
        lam = torch.tensor(lam, device=final_loss.device)
        # return final_loss
        return final_loss, lam, nll, kl, dice

    @property
    def loss_name(self):
        """Loss Name.

        This function must be implemented and will return the name of this
        loss function. This name will be used to combine different loss items
        by simple sum operation. In addition, if you want this loss item to be
        included into the backward graph, `loss_` must be the prefix of the
        name.

        Returns:
            str: The name of this loss item.
        """
        return self._loss_name


@OPENCD_MODELS.register_module()
class RecallAwareEDLLoss(EDLLoss):
    """EDL loss with a small FN-aware focal-Tversky term for A3."""
    def __init__(self, tversky_weight=0.10, tversky_alpha=0.30,
                 tversky_beta=0.70, tversky_gamma=1.0, **kwargs):
        super().__init__(**kwargs)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)

    def forward(self, outputs, label, **kwargs):
        final_loss, lam, nll, kl, dice = super().forward(outputs, label, **kwargs)
        _, _, p_hat, _ = outputs.chunk(4, dim=1)
        y = label.unsqueeze(1).float() if label.dim() == 3 else label.float()
        valid = (y != float(self.ignore_index if hasattr(self, 'ignore_index') else 255)).float()
        y = y.clamp(0, 1)
        tp = (p_hat * y * valid).sum()
        fp = (p_hat * (1 - y) * valid).sum()
        fn = ((1 - p_hat) * y * valid).sum()
        score = (tp + 1e-6) / (tp + self.tversky_alpha * fp
                               + self.tversky_beta * fn + 1e-6)
        tv = (1 - score).clamp_min(0).pow(self.tversky_gamma)
        return final_loss + self.tversky_weight * tv, lam, nll, kl, dice


@OPENCD_MODELS.register_module()
class HardRegionRecallEDLLoss(EDLLoss):
    """EDL with targeted hard-region supervision for A3-R2.

    The previous A3 applied a global FN-heavy Tversky penalty.  That raises
    recall by treating every positive pixel equally, including already easy
    positives, and can therefore turn uncertain unchanged pixels into false
    changes.  This variant keeps the R0/A2 EDL objective intact and adds a
    small, warm-started correction only where the model is currently unsure:
    low-confidence ground-truth changes and high-confidence unchanged pixels.
    The detached weights make the selection a mining signal rather than a
    second classifier, following hard-region mining practice.
    """
    def __init__(self, hard_positive_weight=0.05, hard_negative_weight=0.02,
                 warmup_ratio=0.10, **kwargs):
        super().__init__(**kwargs)
        self.hard_positive_weight = float(hard_positive_weight)
        self.hard_negative_weight = float(hard_negative_weight)
        self.hard_warmup_ratio = float(warmup_ratio)

    def forward(self, outputs, label, curr_step=None, max_step=None, **kwargs):
        final_loss, lam, nll, kl, dice = super().forward(
            outputs, label, curr_step=curr_step, max_step=max_step, **kwargs)
        _, _, p_hat, _ = outputs.chunk(4, dim=1)
        y = label.unsqueeze(1).float() if label.dim() == 3 else label.float()
        ignore = float(kwargs.get('ignore_index', 255))
        valid = (y != ignore).float()
        y = y.clamp(0, 1)
        p = p_hat.clamp(1e-5, 1.0 - 1e-5)

        # Mine false-negative candidates and uncertain negatives.  The
        # detached confidence weights prevent selection from changing the
        # gradient direction and keep the correction numerically stable.
        pos_weight = ((1.0 - p).detach() * y * valid)
        neg_weight = (p.detach() * (1.0 - y) * valid)
        pos_denom = pos_weight.sum().clamp_min(1.0)
        neg_denom = neg_weight.sum().clamp_min(1.0)
        hard_pos = -(pos_weight * torch.log(p)).sum() / pos_denom
        hard_neg = -(neg_weight * torch.log1p(-p)).sum() / neg_denom

        # Let the base EDL representation settle before mining drives the
        # decision boundary; this avoids the early all-positive failure mode.
        if self.hard_warmup_ratio <= 0 or max_step is None:
            warm = 1.0
        else:
            warm_steps = max(1, int(float(max_step) * self.hard_warmup_ratio))
            warm = min(1.0, float(curr_step or 0) / warm_steps)
        correction = warm * (self.hard_positive_weight * hard_pos
                             + self.hard_negative_weight * hard_neg)
        return final_loss + correction, lam, nll, kl, dice


@OPENCD_MODELS.register_module()
class EvidenceAwareHardRegionEDLLoss(EDLLoss):
    """A3-E: hard-region supervision weighted by EDL evidence.

    This keeps the A3-R2 hard-positive/hard-negative objective, but uses the
    predicted total evidence ``S`` to down-weight well-supported predictions
    and focus the correction on low-evidence errors.  The batch median makes
    the factor scale-free across training stages; clipping keeps the loss
    bounded and avoids an early all-positive collapse.
    """
    def __init__(self, hard_positive_weight=0.03, hard_negative_weight=0.03,
                 warmup_ratio=0.10, evidence_min=0.5, evidence_max=2.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.hard_positive_weight = float(hard_positive_weight)
        self.hard_negative_weight = float(hard_negative_weight)
        self.hard_warmup_ratio = float(warmup_ratio)
        self.evidence_min = float(evidence_min)
        self.evidence_max = float(evidence_max)

    def forward(self, outputs, label, curr_step=None, max_step=None, **kwargs):
        final_loss, lam, nll, kl, dice = super().forward(
            outputs, label, curr_step=curr_step, max_step=max_step, **kwargs)
        _, _, p_hat, S = outputs.chunk(4, dim=1)
        y = label.unsqueeze(1).float() if label.dim() == 3 else label.float()
        ignore = float(kwargs.get('ignore_index', 255))
        valid = (y != ignore).float()
        y = y.clamp(0, 1)
        p = p_hat.clamp(1e-5, 1.0 - 1e-5)

        # Low total evidence means high epistemic/vacuity uncertainty.  Use a
        # detached, batch-relative factor so the loss selects evidence-poor
        # errors without introducing a new trainable branch.
        evidence = S.detach().clamp_min(1e-6)
        reference = torch.median(evidence[valid > 0]).clamp_min(1e-6)
        uncertainty = (reference / evidence).clamp(
            min=self.evidence_min, max=self.evidence_max)

        pos_weight = ((1.0 - p).detach() * y * valid * uncertainty)
        neg_weight = (p.detach() * (1.0 - y) * valid * uncertainty)
        pos_denom = pos_weight.sum().clamp_min(1.0)
        neg_denom = neg_weight.sum().clamp_min(1.0)
        hard_pos = -(pos_weight * torch.log(p)).sum() / pos_denom
        hard_neg = -(neg_weight * torch.log1p(-p)).sum() / neg_denom

        if self.hard_warmup_ratio <= 0 or max_step is None:
            warm = 1.0
        else:
            warm_steps = max(1, int(float(max_step) * self.hard_warmup_ratio))
            warm = min(1.0, float(curr_step or 0) / warm_steps)
        correction = warm * (self.hard_positive_weight * hard_pos
                             + self.hard_negative_weight * hard_neg)
        return final_loss + correction, lam, nll, kl, dice


@OPENCD_MODELS.register_module()
class CalibratedEvidenceHardRegionEDLLoss(EDLLoss):
    """A3-E2: calibrated hard-region EDL correction.

    The A3-E experiment showed that applying evidence weighting to both
    classes improves recall but costs too much precision.  E3 keeps the
    positive mining term confidence-based, gates only the unchanged/hard
    negative term by low evidence, and calibrates both auxiliary terms
    relative to the detached base EDL loss.  ``rho_*`` therefore specify the
    intended fraction of the base loss rather than an arbitrary raw scale.
    """
    def __init__(self, rho_positive=0.05, rho_negative=0.05,
                 warmup_ratio=0.10, evidence_min=0.5, evidence_max=2.0,
                 max_relative_weight=0.20, **kwargs):
        super().__init__(**kwargs)
        self.rho_positive = float(rho_positive)
        self.rho_negative = float(rho_negative)
        self.hard_warmup_ratio = float(warmup_ratio)
        self.evidence_min = float(evidence_min)
        self.evidence_max = float(evidence_max)
        self.max_relative_weight = float(max_relative_weight)

    def forward(self, outputs, label, curr_step=None, max_step=None, **kwargs):
        base_loss, lam, nll, kl, dice = super().forward(
            outputs, label, curr_step=curr_step, max_step=max_step, **kwargs)
        _, _, p_hat, S = outputs.chunk(4, dim=1)
        y = label.unsqueeze(1).float() if label.dim() == 3 else label.float()
        ignore = float(kwargs.get('ignore_index', 255))
        valid = (y != ignore).float()
        y = y.clamp(0, 1)
        p = p_hat.clamp(1e-5, 1.0 - 1e-5)

        # Positive mining remains the A3-R2 signal.  Evidence gates only
        # hard unchanged pixels, which are the dominant pseudo-change source.
        pos_weight = ((1.0 - p).detach() * y * valid)
        evidence = S.detach().clamp_min(1e-6)
        reference = torch.median(evidence[valid > 0]).clamp_min(1e-6)
        uncertainty = (reference / evidence).clamp(
            min=self.evidence_min, max=self.evidence_max)
        neg_weight = (p.detach() * (1.0 - y) * valid * uncertainty)

        pos_denom = pos_weight.sum().clamp_min(1.0)
        neg_denom = neg_weight.sum().clamp_min(1.0)
        hard_pos = -(pos_weight * torch.log(p)).sum() / pos_denom
        hard_neg = -(neg_weight * torch.log1p(-p)).sum() / neg_denom

        if self.hard_warmup_ratio <= 0 or max_step is None:
            warm = 1.0
        else:
            warm_steps = max(1, int(float(max_step) * self.hard_warmup_ratio))
            warm = min(1.0, float(curr_step or 0) / warm_steps)

        # Relative calibration prevents a raw 0.03/0.05 coefficient from
        # becoming dominant when the mined term is numerically large.
        base_ref = base_loss.detach().clamp_min(1e-6)
        pos_scale = (self.rho_positive * base_ref /
                     hard_pos.detach().clamp_min(1e-6)).clamp_max(
                         self.max_relative_weight)
        neg_scale = (self.rho_negative * base_ref /
                     hard_neg.detach().clamp_min(1e-6)).clamp_max(
                         self.max_relative_weight)
        correction = warm * (pos_scale * hard_pos + neg_scale * hard_neg)
        return base_loss + correction, lam, nll, kl, dice


@OPENCD_MODELS.register_module()
class EvidenceBalancedBPEDLLoss(EDLLoss):
    """Native EDL with an evidence-gated pseudo-error balance term.

    The EDL objective remains the main objective.  The auxiliary branch is
    based on the two errors that matter for change detection: a labelled
    unchanged pixel predicted as changed (pseudo-change/FP) and a labelled
    changed pixel predicted as unchanged (pseudo-unchanged/FN).  Error
    weights are computed from the current batch, so the loss does not contain
    a hand-picked FP/FN coefficient.  Total Dirichlet evidence gates the
    statistics: uncertain weak-label pixels do not determine the balance.

    The two error rates are normalized to sum to one and weight their own
    focused BCE terms.  The resulting BP term is put on the detached scale of
    the native EDL loss; this makes the relative contribution reproducible
    across batches and avoids a raw loss coefficient whose meaning changes as
    the evidence grows.
    """
    def __init__(self, warmup_ratio=0.10, evidence_floor=0.0,
                 loss_weight=1.0, **kwargs):
        super().__init__(loss_weight=loss_weight, **kwargs)
        self.bp_warmup_ratio = float(warmup_ratio)
        self.evidence_floor = float(evidence_floor)

    def forward(self, outputs, label, curr_step=None, max_step=None, **kwargs):
        base_loss, lam, nll, kl, dice = super().forward(
            outputs, label, curr_step=curr_step, max_step=max_step, **kwargs)
        _, _, p_hat, S = outputs.chunk(4, dim=1)
        y = label.unsqueeze(1).float() if label.dim() == 3 else label.float()
        ignore = float(kwargs.get('ignore_index', 255))
        valid = (y != ignore).float()
        y = y.clamp(0, 1)
        p = p_hat.clamp(1e-5, 1.0 - 1e-5)

        # Beta evidence S>=2.  The factor approaches one as evidence grows
        # and suppresses uncertain weak-label pixels in the FP/FN statistics.
        evidence = S.detach().clamp_min(1e-6)
        evidence_conf = ((evidence - self.evidence_floor) /
                         (evidence + 2.0)).clamp(0.0, 1.0)
        confidence = evidence_conf * valid

        # Continuous confidence of the two wrong decisions.  Detached masks
        # select errors; p and log terms retain the training gradient.
        fp_select = (p.detach() * confidence * (1.0 - y))
        fn_select = ((1.0 - p).detach() * confidence * y)
        fp_mass = fp_select.sum().detach()
        fn_mass = fn_select.sum().detach()
        total_mass = (fp_mass + fn_mass).clamp_min(1e-6)
        fp_share = (fp_mass / total_mass).clamp(0.0, 1.0)
        fn_share = (fn_mass / total_mass).clamp(0.0, 1.0)

        fp_term = (-(fp_select * torch.log1p(-p)).sum() /
                   fp_select.sum().clamp_min(1.0))
        fn_term = (-(fn_select * torch.log(p)).sum() /
                   fn_select.sum().clamp_min(1.0))
        bp_term = fp_share * fp_term + fn_share * fn_term

        # Start from native EDL, then let the error-balance branch ramp in.
        if self.bp_warmup_ratio <= 0 or max_step is None:
            warm = 1.0
        else:
            warm_steps = max(1, int(float(max_step) * self.bp_warmup_ratio))
            warm = min(1.0, float(curr_step or 0) / warm_steps)

        # No arbitrary raw coefficient: match BP's detached value scale to
        # the current native EDL loss.  If no confident error exists, BP is 0.
        bp_scale = base_loss.detach() / bp_term.detach().clamp_min(1e-6)
        bp_term = bp_term * bp_scale
        final_loss = base_loss + warm * bp_term
        return final_loss, lam, nll, kl, dice
