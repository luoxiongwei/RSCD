"""成对（双时相）预处理：RSCD 主线 A 线专用。

固定执行顺序（加载后先校验，再按 1→5 增强）：
  0. PairValidateShapes        A/B/标签一致性断言（尺寸/通道/dtype/标签值）
  1. PairExchangeTime          时相交换（p=0.5）
  2. PairPhotoMetricDistortion 单期光度扰动（p=0.3；沿用原始幅度：亮度±10/对比0.8~1.2/
                               饱和0.8~1.2/色相±10，每项独立 50%）
  3. PairShadowParallelogram   局部软边乘性阴影（单期、保护变化区，p≈0.3）
  4. PairGeometricAug          旋转或翻转（二选一，A/B/标签同步）
                               + 配准平移（p=0.2，±10px，仅单期，黑边置 ignore）
  5. PairPadCropLast           最后裁黑边：pad 32（图像0/标签255）后随机裁 256，
                               不按类别比例筛选

相对 vendor 初始实现的修正：
  1. 原始 MultiImgRandomAffine 的共享仿射调用被注释（旋转/缩放失效），且其
     RandomAffine 本体按单图编写（results['img'] 是 list，恢复即崩）→ 本模块
     重写为原生支持双图 + 标签同步。
  2. 原始仅对 B 期平移、prob=0.9、黑边被标"不变" → 这里 prob=0.2、±10px，
     且平移产生的黑边写 255（ignore）。
  3. 原始旋转/翻转互斥（rotate 命中则 flip 跳过）→ 这里显式随机二选一。
  4. 原始光度只有全局均匀变换 → 新增多边形软边阴影（乘性、局部、单期）。
  5. 统一黑边语义：只产生"原始域 0"，标签一律 255（不参与损失）。

运行时放置（二选一）：
  a) else/vendor/env_code/opencd/opencd/datasets/transforms/paired_transforms.py
     并在同目录 __init__.py 中 import；
  b) 任意 PYTHONPATH 目录，配置里 custom_imports 写模块名。

审计：每个 transform 把实际参数写入 results['aug_record']。
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
# Register in Open-CD's child registry so the default_scope=opencd dataset
# Compose can resolve the transforms during remote training.
from opencd.registry import TRANSFORMS


def _seg_items(results: dict) -> List[Tuple[str, np.ndarray]]:
    """收集全部语义标签数组（兼容 gt_seg_map / _from / _to）。"""
    items: List[Tuple[str, np.ndarray]] = []
    for key in results.get('seg_fields', []) or []:
        arr = results.get(key)
        if isinstance(arr, np.ndarray):
            items.append((key, arr))
    if 'gt_seg_map' in results and all(k != 'gt_seg_map' for k, _ in items):
        items.append(('gt_seg_map', results['gt_seg_map']))
    return items


def _record(results: dict, **kwargs) -> None:
    rec = results.setdefault('aug_record', {})
    rec.update(kwargs)


def _warp(arr: np.ndarray, M: np.ndarray, out_hw: Tuple[int, int],
          interp: int, border: int) -> np.ndarray:
    return cv2.warpAffine(arr, M, dsize=(int(out_hw[1]), int(out_hw[0])),
                          flags=interp, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


def _valid_mask(h: int, w: int, M: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """warp 全 1 掩膜，得到有效区（0 = 黑边）。"""
    return _warp(np.ones((h, w), np.uint8), M, out_hw, cv2.INTER_NEAREST, 0)

@TRANSFORMS.register_module()
class PairValidateShapes(BaseTransform):
    """几何/通道一致性断言（加载后立即执行）。

    初始 loader 完全不校验 A/B 一致性：尺寸不同会静默错位、或在拼 batch
    时才崩溃。这里在管线最前面强制检查，坏数据立刻失败：

      - 两期 H/W 相同、通道数相同、dtype 相同；
      - 通道数在 allowed_channels 内（默认只允许 3）；
      - 标签 H/W 与图像一致，且取值在 label_values 内
        （语义变化数据集可置 None 关闭）；
      - 记录校验结果到 aug_record['validated']。
    """

    def __init__(self,
                 allowed_channels: Sequence[int] = (3,),
                 label_values: Optional[Sequence[int]] = (0, 1, 255),
                 strict_dtype: bool = True) -> None:
        self.allowed_channels = tuple(allowed_channels)
        self.label_values = (None if label_values is None
                             else tuple(label_values))
        self.strict_dtype = strict_dtype

    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        assert isinstance(imgs, (list, tuple)) and len(imgs) >= 2, \
            '双时相管线需要 img 为长度>=2 的列表'
        first = imgs[0]
        h0, w0 = first.shape[:2]
        c0 = first.shape[2] if first.ndim == 3 else 1
        assert c0 in self.allowed_channels, \
            f'通道数 {c0} 不在允许范围 {self.allowed_channels}'
        for i, im in enumerate(imgs[1:], 1):
            ci = im.shape[2] if im.ndim == 3 else 1
            assert im.shape[:2] == (h0, w0), \
                f'第{i}期尺寸 {im.shape[:2]} != {(h0, w0)}'
            assert ci == c0, f'第{i}期通道 {ci} != {c0}'
            if self.strict_dtype:
                assert im.dtype == first.dtype, \
                    f'第{i}期 dtype {im.dtype} != {first.dtype}'
        for key, seg in _seg_items(results):
            assert seg.shape[:2] == (h0, w0), \
                f'{key} 尺寸 {seg.shape[:2]} != {(h0, w0)}'
            if self.label_values is not None:
                illegal = [int(v) for v in np.unique(seg)
                           if int(v) not in self.label_values]
                assert not illegal, f'{key} 含非法标签值 {illegal}'
        _record(results, validated={'shape': (int(h0), int(w0)),
                                    'channels': int(c0)})
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}('
                f'allowed_channels={self.allowed_channels}, '
                f'label_values={self.label_values})')


@TRANSFORMS.register_module()
class PairExchangeTime(BaseTransform):
    """交换 A/B 两期，消除时相角色偏置。

    单一 gt_seg_map 表示"变化/未变化"，交换时无需改动；
    若提供 gt_seg_map_from / gt_seg_map_to（语义变化数据集），一并交换。
    """

    def __init__(self, prob: float = 0.5) -> None:
        self.prob = prob

    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        if isinstance(imgs, (list, tuple)) and len(imgs) >= 2:
            if random.random() < self.prob:
                results['img'] = [imgs[1], imgs[0]]
                # 同步交换路径，避免 img_metas 里记录的时相顺序与张量不一致
                paths = results.get('img_path')
                if isinstance(paths, (list, tuple)) and len(paths) >= 2:
                    results['img_path'] = [paths[1], paths[0]]
                if 'gt_seg_map_from' in results and 'gt_seg_map_to' in results:
                    results['gt_seg_map_from'], results['gt_seg_map_to'] = (
                        results['gt_seg_map_to'], results['gt_seg_map_from'])
                _record(results, exchange=True)
            else:
                _record(results, exchange=False)
        return results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(prob={self.prob})'

@TRANSFORMS.register_module()
class PairPhotoMetricDistortion(BaseTransform):
    """对每一期独立做光度扰动（亮度/对比度/饱和度/色相）。

    幅度沿用初始代码：brightness_delta=10、contrast=(0.8,1.2)、
    saturation=(0.8,1.2)、hue_delta=10（OpenCV 色相 0~179 → ±20°）。
    每个子操作独立 50% 触发。

    "独立采样"是刻意保留的：迫使模型学习"外观差异 ≠ 语义变化"。
    必须与第 3 步的局部阴影配合，并保留一定比例不扰动的样本，
    否则会连真实的材料/颜色变化一起压制（A3 系列已证实的召回代价）。
    """

    def __init__(self,
                 brightness_delta: int = 10,
                 contrast_range: Sequence[float] = (0.8, 1.2),
                 saturation_range: Sequence[float] = (0.8, 1.2),
                 hue_delta: int = 10,
                 prob: float = 0.3,
                 fixed_hue: bool = False,
                 min_hue_delta: int = 0) -> None:
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta
        self.prob = prob
        self.fixed_hue = fixed_hue
        if not 0 <= min_hue_delta <= hue_delta:
            raise ValueError("min_hue_delta must be between 0 and hue_delta")
        self.min_hue_delta = min_hue_delta

    @staticmethod
    def _convert(img: np.ndarray, alpha: float = 1.0,
                 beta: float = 0.0) -> np.ndarray:
        out = img.astype(np.float32) * alpha + beta
        return np.clip(out, 0, 255).astype(np.uint8)

    def _brightness(self, img: np.ndarray):
        if random.randint(0, 1):
            beta = random.uniform(-self.brightness_delta, self.brightness_delta)
            return self._convert(img, beta=beta), beta
        return img, None

    def _contrast(self, img: np.ndarray):
        if random.randint(0, 1):
            alpha = random.uniform(self.contrast_lower, self.contrast_upper)
            return self._convert(img, alpha=alpha), alpha
        return img, None

    def _saturation(self, img: np.ndarray):
        if random.randint(0, 1):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            alpha = random.uniform(self.saturation_lower, self.saturation_upper)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * alpha, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), alpha
        return img, None

    def _hue(self, img: np.ndarray):
        if random.randint(0, 1):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            delta = (random.choice((-self.hue_delta, self.hue_delta))
                     if self.fixed_hue else (random.choice((-1, 1)) * random.randint(self.min_hue_delta, self.hue_delta)
                         if self.min_hue_delta else random.randint(-self.hue_delta, self.hue_delta)))
            hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + delta) % 180
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), delta
        return img, None

    def _distort_one(self, img: np.ndarray):
        img, b = self._brightness(img)
        img, c = self._contrast(img)
        img, s = self._saturation(img)
        img, h = self._hue(img)
        return img, {'brightness': b, 'contrast': c,
                     'saturation': s, 'hue': h}

    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        if not isinstance(imgs, (list, tuple)):
            return results
        if random.random() >= self.prob:
            _record(results, photo=[None] * len(imgs))
            return results
        # 只扰动一个随机时相，模拟单期光照/季节/天气差异。
        idx = random.randrange(len(imgs))
        out = list(imgs)
        params = [None] * len(imgs)
        out[idx], params[idx] = self._distort_one(imgs[idx])
        results['img'] = out
        _record(results, photo={'period': idx, 'params': params})
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}('
                f'brightness_delta={self.brightness_delta}, '
                f'contrast=({self.contrast_lower},{self.contrast_upper}), '
                f'saturation=({self.saturation_lower},{self.saturation_upper}), '
                f'hue_delta={self.hue_delta}, prob={self.prob}, '
                f'fixed_hue={self.fixed_hue}, min_hue_delta={self.min_hue_delta})')

@TRANSFORMS.register_module()
class PairShadowParallelogram(BaseTransform):
    """局部平行四边形阴影（软边、乘性衰减、单期）。

    模拟太阳阴影 / 云影：先生成平滑的软边遮罩，再对随机一期做乘性衰减。
    不直接写入纯黑块，避免模型学到硬边黑色多边形这一增强伪特征。

    - 形状：随机中心 + 两条邻边（长度、夹角随机），每样本的覆盖范围与
      倾斜方向都不同，避免模型学到固定的"黑块位置"；
    - 单期生效：另一期保持不变 → 制造"单期变黑"的伪变化样本；
    - 保护变化区：默认把平行四边形内与真变化重叠的像素恢复原值，并限制
      与变化区的重叠比例（max_changed_overlap），避免教出"黑=变化"。
    """

    def __init__(self,
                 prob: float = 0.3,
                 size_ratio: Sequence[float] = (0.03, 0.08),
                 angle_range: Sequence[float] = (0.0, 180.0),
                 skew_range: Sequence[float] = (30.0, 150.0),
                 attenuation_range: Sequence[float] = (0.35, 0.70),
                 blur_kernel: int = 31,
                 max_shadow_pixels: int = 500,
                 protect_changed: bool = True,
                 max_changed_overlap: float = 0.3,
                 max_retries: int = 5) -> None:
        self.prob = prob
        self.size_ratio = size_ratio
        self.angle_range = angle_range
        self.skew_range = skew_range
        if isinstance(attenuation_range, (list, tuple)):
            assert len(attenuation_range) == 2
            self.attenuation_range = (float(attenuation_range[0]),
                                      float(attenuation_range[1]))
        else:
            self.attenuation_range = (float(attenuation_range),
                                      float(attenuation_range))
        assert 0.0 < self.attenuation_range[0] <= self.attenuation_range[1] <= 1.0
        self.blur_kernel = max(3, int(blur_kernel))
        if self.blur_kernel % 2 == 0:
            self.blur_kernel += 1
        self.protect_changed = protect_changed
        self.max_shadow_pixels = int(max_shadow_pixels)
        assert self.max_shadow_pixels > 0
        self.max_changed_overlap = max_changed_overlap
        self.max_retries = max_retries

    @staticmethod
    def _sample_parallelogram(h: int, w: int,
                              size_ratio: Sequence[float],
                              angle_range: Sequence[float],
                              skew_range: Sequence[float]) -> np.ndarray:
        """随机平行四边形四顶点（以短边为基准缩放，允许越界后由 fillPoly 裁切）。"""
        base = min(h, w)
        l1 = random.uniform(*size_ratio) * base
        l2 = random.uniform(*size_ratio) * base
        th = np.radians(random.uniform(*angle_range))
        phi = np.radians(random.uniform(*skew_range))
        u = np.array([l1 * np.cos(th), l1 * np.sin(th)])
        v = np.array([l2 * np.cos(th + phi), l2 * np.sin(th + phi)])
        center = np.array([random.uniform(0, w), random.uniform(0, h)])
        p0 = center - (u + v) / 2.0
        pts = np.array([p0, p0 + u, p0 + u + v, p0 + v], dtype=np.int32)
        return pts

    @staticmethod
    def _changed_mask(results: dict, h: int, w: int) -> np.ndarray:
        changed = np.zeros((h, w), bool)
        for key, seg in _seg_items(results):
            if seg.shape[:2] != (h, w):
                continue
            if key == 'gt_seg_map':
                changed |= (seg > 0) & (seg != 255)
            else:
                changed |= (seg == 1)
        return changed

    def transform(self, results: dict) -> dict:
        imgs = list(results.get('img') or [])
        if len(imgs) < 2:
            return results
        if random.random() >= self.prob:
            _record(results, shadow=None)
            return results

        h, w = imgs[0].shape[:2]
        idx = random.randint(0, 1)
        changed = self._changed_mask(results, h, w)

        pts = None
        mask = None
        accepted = False
        for _ in range(max(1, self.max_retries)):
            pts = self._sample_parallelogram(
                h, w, self.size_ratio, self.angle_range, self.skew_range)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            mask = m.astype(bool)
            if not mask.any():
                continue
            if int(mask.sum()) > self.max_shadow_pixels:
                continue
            if changed.any():
                overlap = float((mask & changed).sum()) / float(mask.sum())
                if overlap > self.max_changed_overlap:
                    continue
            accepted = True
            break

        if not accepted or mask is None or not mask.any():
            _record(results, shadow=None)
            return results

        if self.protect_changed and changed.any():
            mask = mask & (~changed)
            if not mask.any():
                _record(results, shadow=None)
                return results

        # Feather the polygon boundary, then apply a multiplicative attenuation.
        feather = cv2.GaussianBlur(
            mask.astype(np.float32),
            (self.blur_kernel, self.blur_kernel),
            sigmaX=0,
            sigmaY=0,
            borderType=cv2.BORDER_REPLICATE)
        attenuation = random.uniform(*self.attenuation_range)
        img = imgs[idx].copy()
        scale = 1.0 - feather * (1.0 - attenuation)
        img = np.clip(img.astype(np.float32) * scale[..., None], 0, 255).astype(
            imgs[idx].dtype)
        imgs[idx] = img
        results['img'] = imgs
        results['img_shape'] = img.shape[:2]
        _record(results, shadow={
            'period': idx, 'attenuation': round(float(attenuation), 4),
            'covered_pixels': int(mask.sum()),
            'covered_frac': round(float(mask.mean()), 4),
            'pts': pts.tolist()})
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'size_ratio={self.size_ratio}, '
                f'angle_range={self.angle_range}, '
                f'skew_range={self.skew_range}, '
                f'attenuation_range={self.attenuation_range}, '
                f'blur_kernel={self.blur_kernel})')

@TRANSFORMS.register_module()
class PairGeometricAug(BaseTransform):
    """几何增强：仅 prob 比例样本进入；进入后 平移 / 旋转 / 翻转 三选一（互斥）。

    - prob=0.3：约 70% 样本完全不做几何增强，避免训练分布偏离验证集，
      也避免"每一步都变几何"导致收敛变慢；
    - 三选一（不是叠加）：
        * translate：随机单期平移 dx,dy ∈ [-max_shift_px, max_shift_px]；
                     平移产生的黑边在**所有标签**上写 255（黑边不是变化）
        * rotate：A/B/标签共享旋转 rotate_degree（默认 ±5°）；
                  图像 border=0，标签 border=255（INTER_NEAREST）
        * flip：水平翻转（flip_axis=1；设 None 则每次随机 0/1 轴），无损
    - op_weights=(translate, rotate, flip) 控制三者相对概率，默认均等。
    """

    OPS = ('translate', 'rotate', 'flip')

    def __init__(self,
                 prob: float = 0.3,
                 op_weights: Sequence[float] = (1.0, 1.0, 1.0),
                 rotate_degree: Sequence[float] = (-5, 5),
                 flip_axis: Optional[int] = 1,
                 max_shift_px: int = 10,
                 img_pad_val: int = 0,
                 seg_pad_val: int = 255,
                 fixed_shift: bool = False,
                 min_shift_px: int = 0,
                 shift_axes: str = "both") -> None:
        assert 0.0 <= prob <= 1.0, f'prob 应在 [0,1]，收到 {prob}'
        assert len(op_weights) == 3 and sum(op_weights) > 0, \
            'op_weights 需为 (translate, rotate, flip) 三个非负权重'
        self.prob = prob
        self.op_weights = tuple(float(v) for v in op_weights)
        self.rotate_degree = rotate_degree
        # 固定为水平翻转(axis=1)：保留方向多样性，同时不颠倒"上下光照/阴影方向"先验
        self.flip_axis = flip_axis
        self.max_shift_px = max_shift_px
        self.fixed_shift = fixed_shift
        if not 0 <= min_shift_px <= max_shift_px:
            raise ValueError("min_shift_px must be between 0 and max_shift_px")
        if shift_axes not in ("both", "independent"):
            raise ValueError("unsupported shift_axes")
        self.min_shift_px = min_shift_px
        self.shift_axes = shift_axes
        self.img_pad_val = img_pad_val
        self.seg_pad_val = seg_pad_val

    # ---- 三个互斥算子 ---------------------------------------------------- #
    def _apply_translate(self, imgs: list, results: dict, h: int, w: int,
                         out_hw: Tuple[int, int], rec: dict) -> list:
        idx = random.randint(0, 1)
        if self.fixed_shift:
            dx = random.choice((-self.max_shift_px, self.max_shift_px))
            dy = random.choice((-self.max_shift_px, self.max_shift_px))
        else:
            def sample_shift():
                return (random.choice((-1, 1)) * random.randint(self.min_shift_px, self.max_shift_px)
                        if self.min_shift_px else random.randint(-self.max_shift_px, self.max_shift_px))
            dx, dy = sample_shift(), sample_shift()
        if self.shift_axes == "independent":
            if random.random() >= 0.5:
                dx = 0
            if random.random() >= 0.5:
                dy = 0
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        imgs[idx] = _warp(imgs[idx], M, out_hw, cv2.INTER_LINEAR,
                          self.img_pad_val)
        invalid = _valid_mask(h, w, M, out_hw) == 0
        if invalid.any():
            for key, seg in _seg_items(results):
                seg = np.asarray(seg).copy()
                seg[invalid] = self.seg_pad_val
                results[key] = seg
        rec.update(op='translate', period=idx, dx=int(dx), dy=int(dy))
        return imgs

    def _apply_rotate(self, imgs: list, results: dict, h: int, w: int,
                      out_hw: Tuple[int, int], rec: dict) -> list:
        angle = random.uniform(*self.rotate_degree)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        imgs = [_warp(img, M, out_hw, cv2.INTER_LINEAR, self.img_pad_val)
                for img in imgs]
        for key, seg in _seg_items(results):
            results[key] = _warp(seg, M, out_hw, cv2.INTER_NEAREST,
                                 self.seg_pad_val)
        rec.update(op='rotate', angle=round(angle, 2))
        return imgs

    def _apply_flip(self, imgs: list, results: dict, rec: dict) -> list:
        axis = (self.flip_axis if self.flip_axis is not None
                else random.randint(0, 1))
        imgs = [np.flip(img, axis=axis).copy() for img in imgs]
        for key, seg in _seg_items(results):
            results[key] = np.flip(seg, axis=axis).copy()
        rec.update(op='flip', flip_axis=axis)
        return imgs

    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        if not isinstance(imgs, (list, tuple)) or len(imgs) < 2:
            return results
        imgs = list(imgs)  # 防御：loader 可能给 tuple，后续需要按下标写回
        if random.random() >= self.prob:
            _record(results, geom=None)   # 70% 样本完全不做几何增强
            return results
        h, w = imgs[0].shape[:2]
        out_hw = (h, w)
        rec: dict = {}

        op = random.choices(self.OPS, weights=self.op_weights, k=1)[0]

        if op == 'translate':
            imgs = self._apply_translate(imgs, results, h, w, out_hw, rec)
        elif op == 'rotate':
            imgs = self._apply_rotate(imgs, results, h, w, out_hw, rec)
        else:
            imgs = self._apply_flip(imgs, results, rec)

        results['img'] = list(imgs)
        results['img_shape'] = imgs[0].shape[:2]
        _record(results, geom=rec)
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'op_weights={self.op_weights}, '
                f'rotate_degree={self.rotate_degree}, '
                f'max_shift_px={self.max_shift_px}, fixed_shift={self.fixed_shift}, '
                f'min_shift_px={self.min_shift_px}, shift_axes={self.shift_axes})')

@TRANSFORMS.register_module()
class PairPadCropLast(BaseTransform):
    """最后一步：pad 黑边 + 随机裁剪，只负责避开无效黑边。

    - 四边各 pad `padding`（图像 0，标签 255/ignore）
    - 随机裁 `crop_size`；仅按有效像素占比拒绝明显落在黑边上的窗口。
      不按标签类别比例筛选，避免弱标签把裁剪分布强行改成必须有变化。
    """

    def __init__(self,
                 crop_size: Sequence[int] = (256, 256),
                 padding: int = 32,
                 img_pad_val: int = 0,
                 seg_pad_val: int = 255,
                 cat_max_ratio: float = 0.75,
                 min_valid_ratio: float = 0.6,
                 max_retries: int = 10) -> None:
        self.crop_size = tuple(crop_size)
        self.padding = padding
        self.img_pad_val = img_pad_val
        self.seg_pad_val = seg_pad_val
        self.cat_max_ratio = cat_max_ratio
        self.min_valid_ratio = min_valid_ratio
        self.max_retries = max_retries

    def _pad(self, arr: np.ndarray, val: int) -> np.ndarray:
        v = val if arr.ndim == 2 else (val,) * arr.shape[2]
        return cv2.copyMakeBorder(arr, self.padding, self.padding,
                                  self.padding, self.padding,
                                  cv2.BORDER_CONSTANT, value=v)

    def transform(self, results: dict) -> dict:
        imgs = results.get('img')
        if not isinstance(imgs, (list, tuple)) or len(imgs) < 1:
            return results

        if self.padding > 0:
            imgs = [self._pad(np.asarray(img), self.img_pad_val) for img in imgs]
            for key, seg in _seg_items(results):
                results[key] = self._pad(np.asarray(seg), self.seg_pad_val)

        ch, cw = self.crop_size
        ph, pw = imgs[0].shape[:2]
        max_y, max_x = max(0, ph - ch), max(0, pw - cw)
        y = x = 0
        for _ in range(max(1, self.max_retries)):
            y = random.randint(0, max_y)
            x = random.randint(0, max_x)
            ok = True
            for key, seg in _seg_items(results):
                crop = seg[y:y + ch, x:x + cw]
                valid = crop != self.seg_pad_val
                if valid.sum() == 0:
                    ok = False
                    break
                if float(valid.mean()) < self.min_valid_ratio:
                    ok = False
                    break
            if ok:
                break

        results['img'] = [img[y:y + ch, x:x + cw] for img in imgs]
        for key, seg in _seg_items(results):
            results[key] = seg[y:y + ch, x:x + cw]
        results['img_shape'] = results['img'][0].shape[:2]
        _record(results, crop={'y': int(y), 'x': int(x)})
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(crop_size={self.crop_size}, '
                f'padding={self.padding}, '
                f'cat_max_ratio={self.cat_max_ratio}, '
                f'min_valid_ratio={self.min_valid_ratio})')

# --------------------------------------------------------------------------- #
# 管线构造函数（固定顺序：交换 → 光度(+阴影) → 几何 → 裁黑边）
# --------------------------------------------------------------------------- #
def build_train_pipeline(crop_size: Sequence[int] = (256, 256),
                         padding: int = 10,
                         exchange_prob: float = 0.5,
                         photo_prob: float = 0.3,
                         shadow_prob: float = 0.3,
                         geom_prob: float = 0.7,
                         geom_op_weights: Sequence[float] = (1.0, 0.0, 0.0),
                         rotate_degree: Sequence[float] = (-5, 5),
                         max_shift_px: int = 10):
    """构造主线训练管线。

    photo_prob=0.3：保留 70% 样本完全不做辐射扰动，避免模型学成"颜色完全不重要"
    （会把真实的材料/颜色变化一起压掉）。若要严格沿用初始实现，设为 1.0。
    """
    return [
        dict(type='MultiImgLoadImageFromFile'),
        dict(type='MultiImgLoadAnnotations'),
        dict(type='PairValidateShapes'),
        dict(type='PairExchangeTime', prob=exchange_prob),
        dict(type='PairPhotoMetricDistortion', prob=photo_prob,
             brightness_delta=10, contrast_range=(0.8, 1.2),
             saturation_range=(0.8, 1.2), hue_delta=10),
        dict(type='PairShadowParallelogram', prob=shadow_prob,
             max_shadow_pixels=500),
        dict(type='PairGeometricAug', prob=geom_prob,
             op_weights=geom_op_weights,
             rotate_degree=rotate_degree, max_shift_px=max_shift_px),
        dict(type='PairPadCropLast', crop_size=crop_size, padding=padding),
        dict(type='MultiImgPackSegInputs'),
    ]


def build_val_pipeline(crop_size: Sequence[int] = (256, 256)):
    """验证/推理管线：只做确定性尺寸处理，无任何随机增强。"""
    return [
        dict(type='MultiImgLoadImageFromFile'),
        dict(type='MultiImgResize', scale=crop_size, keep_ratio=True),
        dict(type='MultiImgLoadAnnotations'),
        dict(type='MultiImgPackSegInputs'),
    ]


__all__ = [
    'PairValidateShapes',
    'PairExchangeTime',
    'PairPhotoMetricDistortion',
    'PairShadowParallelogram',
    'PairGeometricAug',
    'PairPadCropLast',
    'build_train_pipeline',
    'build_val_pipeline',
]
