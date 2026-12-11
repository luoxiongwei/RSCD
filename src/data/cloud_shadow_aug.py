"""独立版：随机"云影 / 云团"双时相增强（自包含，不依赖也不修改既有代码）。

与 `paired_transforms.py` 的关系
--------------------------------
* 本文件**不 import** `paired_transforms`，也不改动它；
* 覆盖范围（validate / exchange / photometric / geometric / pad-crop）全部不涉及；
* 只提供一个新 transform：`PairCloudShadowOrCloud`，可单独插入任意 train_pipeline。

行为
----
1. 形状：metaball 随机场（若干各向异性高斯叠加 → 分位数阈值），有机团块，
   没有平行边 / 固定顶点数这类可被模型当作捷径的几何约束。
2. 二选一：同一张 tile 只出现一种，默认 50% 云影 + 50% 云团。
   - 云影：单期乘性衰减，纹理按比例保留；
   - 云团：局部对比度下降 + 带低频纹理的近白亮幕。
3. 羽化：高斯软边，sigma = feather_frac × 团块等效半径（随尺寸缩放），
   避免固定核把薄/小阴影稀释成几乎看不见。
4. 保护：候选团块若碰到标签变化区则重采，不在云影内部挖出硬边洞。
5. 单期生效：只改随机一期，另一期不动。

审计：生效时写入 results['aug_record']['weather']。

用法
----
训练配置参见 configs/newr0_weather.py：custom_imports 增加
'data.cloud_shadow_aug'，并在 train_pipeline 中插入：
    dict(type='PairCloudShadowOrCloud', prob=0.3, p_shadow=0.5)
也可以在独立脚本里实例化，用于离线预览。

注意
----
* 依赖 `mmcv.transforms.BaseTransform` 与 `opencd.registry.TRANSFORMS`；
* 随机数走 `random`（与管线其它 transform 一致），
  需要可复现时在外部 `random.seed(...)` 即可；
* 云幕纹理用局部 `np.random.default_rng`，不会污染全局 numpy 随机流。
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from opencd.registry import TRANSFORMS


# --------------------------------------------------------------------------- #
# 内部工具（本文件自带，刻意不引用 paired_transforms）
# --------------------------------------------------------------------------- #
def _iter_seg_arrays(results: dict) -> List[Tuple[str, np.ndarray]]:
    """收集 results 中全部语义标签数组（兼容 gt_seg_map / seg_fields）。"""
    items: List[Tuple[str, np.ndarray]] = []
    for key in results.get('seg_fields', []) or []:
        arr = results.get(key)
        if isinstance(arr, np.ndarray):
            items.append((key, arr))
    if 'gt_seg_map' in results and all(k != 'gt_seg_map' for k, _ in items):
        items.append(('gt_seg_map', results['gt_seg_map']))
    return items


def _audit(results: dict, **kwargs) -> None:
    results.setdefault('aug_record', {}).update(kwargs)


def _odd_kernel(sigma: float) -> int:
    if sigma <= 0:
        return 1
    k = int(2 * round(3.0 * sigma) + 1)
    return max(3, k if k % 2 == 1 else k + 1)


def build_blob_mask(
    h: int,
    w: int,
    area_frac: float,
    n_gauss: int = 3,
    sigma_frac_range: Sequence[float] = (0.10, 0.22),
    anisotropy_range: Sequence[float] = (0.55, 1.80),
    feather_frac: float = 0.10,
    normalize_peak: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float, float]:
    """有机团块遮罩。

    Returns
    -------
    (mask, equivalent_radius_px, feather_sigma_px)
        mask 为 float32，取值 [0, 1]，核心为 1，边缘按高斯软化。
    """
    gen = rng if rng is not None else np.random.default_rng(
        random.randint(0, 2 ** 31 - 1))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    field = np.zeros((h, w), np.float32)
    for _ in range(max(1, int(n_gauss))):
        cx = gen.uniform(0, w)
        cy = gen.uniform(0, h)
        sigma = gen.uniform(*sigma_frac_range) * min(h, w)
        ratio = gen.uniform(*anisotropy_range)
        theta = gen.uniform(0, np.pi)
        ct, st = np.cos(theta), np.sin(theta)
        dx, dy = xx - cx, yy - cy
        u = ct * dx + st * dy
        v = -st * dx + ct * dy
        field += np.exp(-0.5 * ((u / sigma) ** 2 + (v / (sigma * ratio)) ** 2))

    # 面积由分位数决定，形状由高斯场决定，两者解耦
    threshold = np.quantile(field, float(np.clip(1.0 - area_frac, 0.0, 1.0)))
    hard = (field >= threshold).astype(np.float32)
    radius = float(np.sqrt(max(float(hard.sum()), 1.0) / np.pi))
    sigma_px = max(1.5, float(feather_frac) * radius)

    k = _odd_kernel(sigma_px)
    soft = cv2.GaussianBlur(hard, (k, k), sigmaX=sigma_px, sigmaY=sigma_px,
                            borderType=cv2.BORDER_REPLICATE)
    if normalize_peak:
        peak = float(soft.max())
        if peak > 0:
            soft = np.clip(soft / peak, 0.0, 1.0)
    return soft, radius, sigma_px


def _render_shadow(img: np.ndarray, mask: np.ndarray, gain: float) -> np.ndarray:
    """乘性衰减：阴影内保留 gain 倍亮度。"""
    scale = 1.0 - mask * (1.0 - float(gain))
    return np.clip(img.astype(np.float32) * scale[..., None], 0, 255).astype(img.dtype)


def _render_cloud(
    img: np.ndarray,
    mask: np.ndarray,
    alpha: float,
    grey: int,
    rng: np.random.Generator,
    contrast_loss: float = 0.45,
    texture_amp: float = 22.0,
) -> np.ndarray:
    """云团：局部对比度下降（散射）+ 带低频纹理的近白亮幕。"""
    base = img.astype(np.float32)
    blurred = cv2.GaussianBlur(base, (0, 0), sigmaX=3.0, sigmaY=3.0)
    under = (base * (1.0 - contrast_loss * mask[..., None])
             + blurred * (contrast_loss * mask[..., None]))

    h, w = img.shape[:2]
    tex = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=9.0, sigmaY=9.0)
    tex = tex / (np.abs(tex).max() + 1e-6) * float(texture_amp)
    veil = np.array([grey + 10, grey, grey - 10], np.float32)[None, None, :] + tex[..., None]

    a = (mask * float(alpha))[..., None]
    return np.clip(under * (1.0 - a) + veil * a, 0, 255).astype(img.dtype)


# --------------------------------------------------------------------------- #
# Transform
# --------------------------------------------------------------------------- #
@TRANSFORMS.register_module()
class PairCloudShadowOrCloud(BaseTransform):
    """单期随机"云影或云团"，同一 tile 只出现一种（默认各占 50%）。

    Parameters
    ----------
    prob : 施加干扰的样本比例，其余原样返回。
    p_shadow : 施加强扰样本中"云影"的比例，其余为"云团"。
    area_range : 团块覆盖面积占图幅比例（羽化后仍须满足像素上限）。
    shadow_gain_range : 云影内保留亮度倍数（越小越暗）。
    cloud_alpha_range : 云幕不透明度（越大越白）。
    cloud_grey_range : 云幕基础灰度。
    feather_frac : 羽化 sigma = feather_frac × 等效半径。
    n_gauss_range : metaball 高斯个数，控制团块破碎程度。
    max_pixels / min_pixels : 面积上下限，超限重采。
    protect_changed : 是否拒绝触及标签变化区的候选遮罩。
    normalize_peak : 是否把羽化峰值归一化回 1（默认否，保持物理乘性语义）。
    """

    def __init__(
        self,
        prob: float = 0.3,
        p_shadow: float = 0.5,
        area_range: Sequence[float] = (0.03, 0.12),
        shadow_gain_range: Sequence[float] = (0.22, 0.42),
        cloud_alpha_range: Sequence[float] = (0.65, 0.92),
        cloud_grey_range: Sequence[int] = (238, 255),
        feather_frac: float = 0.10,
        n_gauss_range: Sequence[int] = (2, 5),
        sigma_frac_range: Sequence[float] = (0.10, 0.22),
        anisotropy_range: Sequence[float] = (0.55, 1.80),
        max_pixels: int = 9000,
        min_pixels: int = 300,
        protect_changed: bool = True,
        protection_margin_px: int = 3,
        normalize_peak: bool = False,
        max_retries: int = 24,
    ) -> None:
        assert 0.0 <= prob <= 1.0, f'prob 应在 [0,1]，收到 {prob}'
        assert 0.0 <= p_shadow <= 1.0
        for name, rng_ in (('area_range', area_range),
                           ('shadow_gain_range', shadow_gain_range),
                           ('cloud_alpha_range', cloud_alpha_range)):
            assert len(rng_) == 2 and rng_[0] <= rng_[1], f'{name} 需为 (low, high)'
        assert 0.0 < shadow_gain_range[0] <= shadow_gain_range[1] <= 1.0
        assert 0.0 < cloud_alpha_range[0] <= cloud_alpha_range[1] <= 1.0
        assert 0.0 < area_range[0] <= area_range[1] < 1.0
        assert len(cloud_grey_range) == 2 and 0 <= cloud_grey_range[0] <= cloud_grey_range[1] <= 255
        assert len(n_gauss_range) == 2 and 1 <= n_gauss_range[0] <= n_gauss_range[1]
        assert len(sigma_frac_range) == 2 and 0 < sigma_frac_range[0] <= sigma_frac_range[1]
        assert len(anisotropy_range) == 2 and 0 < anisotropy_range[0] <= anisotropy_range[1]
        assert feather_frac > 0
        assert 0 < min_pixels <= max_pixels
        assert protection_margin_px >= 0
        self.prob = float(prob)
        self.p_shadow = float(p_shadow)
        self.area_range = (float(area_range[0]), float(area_range[1]))
        self.shadow_gain_range = (float(shadow_gain_range[0]),
                                  float(shadow_gain_range[1]))
        self.cloud_alpha_range = (float(cloud_alpha_range[0]),
                                  float(cloud_alpha_range[1]))
        self.cloud_grey_range = (int(cloud_grey_range[0]), int(cloud_grey_range[1]))
        self.feather_frac = float(feather_frac)
        self.n_gauss_range = (int(n_gauss_range[0]), int(n_gauss_range[1]))
        self.sigma_frac_range = tuple(float(v) for v in sigma_frac_range)
        self.anisotropy_range = tuple(float(v) for v in anisotropy_range)
        self.max_pixels = int(max_pixels)
        self.min_pixels = int(min_pixels)
        self.protect_changed = bool(protect_changed)
        self.protection_margin_px = int(protection_margin_px)
        self.normalize_peak = bool(normalize_peak)
        self.max_retries = max(1, int(max_retries))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _changed_mask(results: dict, h: int, w: int) -> np.ndarray:
        changed = np.zeros((h, w), bool)
        for key, seg in _iter_seg_arrays(results):
            if seg.shape[:2] != (h, w):
                continue
            if key == 'gt_seg_map':
                changed |= (seg > 0) & (seg != 255)
            else:
                changed |= (seg == 1)
        return changed

    def _sample_mask(self, h: int, w: int, changed: np.ndarray):
        protected = changed
        if self.protect_changed and changed.any() and self.protection_margin_px:
            radius = self.protection_margin_px
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            protected = cv2.dilate(changed.astype(np.uint8), kernel).astype(bool)
        for _ in range(self.max_retries):
            area_frac = random.uniform(*self.area_range)
            rng = np.random.default_rng(random.randint(0, 2 ** 31 - 1))
            mask, radius, sigma = build_blob_mask(
                h, w, area_frac,
                n_gauss=random.randint(*self.n_gauss_range),
                sigma_frac_range=self.sigma_frac_range,
                anisotropy_range=self.anisotropy_range,
                feather_frac=self.feather_frac,
                normalize_peak=self.normalize_peak,
                rng=rng,
            )
            # Gaussian tails below 1% are visually irrelevant but can still
            # alter uint8 pixels. Remove them before checking label protection.
            mask[mask < 0.01] = 0.0
            area_px = int((mask > 0.05).sum())
            if not self.min_pixels <= area_px <= self.max_pixels:
                continue
            if self.protect_changed and protected.any() and np.any(
                    mask[protected] > 0):
                continue
            return mask, radius, sigma, area_px
        return None

    # ------------------------------------------------------------------ #
    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        if not isinstance(imgs, (list, tuple)) or len(imgs) < 2:
            return results
        if random.random() >= self.prob:
            _audit(results, weather=None)
            return results

        imgs = list(imgs)
        h, w = imgs[0].shape[:2]
        changed = self._changed_mask(results, h, w)
        sampled = self._sample_mask(h, w, changed)
        if sampled is None or sampled[3] <= 0:
            _audit(results, weather=None, weather_skip='no_valid_mask')
            return results
        mask, radius, sigma, area_px = sampled

        period = random.randint(0, 1)
        kind = 'shadow' if random.random() < self.p_shadow else 'cloud'
        rng = np.random.default_rng(random.randint(0, 2 ** 31 - 1))

        if kind == 'shadow':
            gain = random.uniform(*self.shadow_gain_range)
            augmented = _render_shadow(imgs[period], mask, gain)
            params = {'gain': round(gain, 4)}
        else:
            alpha = random.uniform(*self.cloud_alpha_range)
            grey = random.randint(*self.cloud_grey_range)
            augmented = _render_cloud(imgs[period], mask, alpha, grey, rng)
            params = {'alpha': round(alpha, 4), 'grey': int(grey)}

        diff = np.abs(augmented.astype(np.int16) -
                      imgs[period].astype(np.int16)).max(axis=2)
        visible_px = int((diff >= 4).sum())
        if visible_px < self.min_pixels:
            _audit(results, weather=None, weather_skip='not_visible')
            return results
        imgs[period] = augmented

        results['img'] = imgs
        results['img_shape'] = imgs[period].shape[:2]
        _audit(results, weather={
            'type': kind,
            'period': int(period),
            'params': params,
            'area_px': int(area_px),
            'area_frac': round(area_px / float(h * w), 4),
            'visible_px': visible_px,
            'peak_delta': int(diff.max()),
            'blob_radius': round(float(radius), 2),
            'feather_sigma': round(float(sigma), 2),
            'normalize_peak': bool(self.normalize_peak),
        })
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'p_shadow={self.p_shadow}, area_range={self.area_range}, '
                f'shadow_gain={self.shadow_gain_range}, '
                f'cloud_alpha={self.cloud_alpha_range}, '
                f'feather_frac={self.feather_frac}, '
                f'max_pixels={self.max_pixels})')


__all__ = ['PairCloudShadowOrCloud', 'build_blob_mask']
