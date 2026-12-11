# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


# @DATASETS.register_module()
# class HT_CLASS_2(BaseSegDataset):
#     """LoveDA dataset.

#     In segmentation map annotation for LoveDA, 0 is the ignore index.
#     ``reduce_zero_label`` should be set to True. The ``img_suffix`` and
#     ``seg_map_suffix`` are both fixed to '.png'.
#     """
#     METAINFO = dict(
#         classes=('background','gengdi'),
#         palette=[[0, 0, 0],[255, 0, 0]])

#     def __init__(self,
#                  img_suffix='.tif',
#                  seg_map_suffix='.png',
#                  reduce_zero_label=False,
#                  **kwargs) -> None:
#         super().__init__(
#             img_suffix=img_suffix,
#             seg_map_suffix=seg_map_suffix,
#             reduce_zero_label=reduce_zero_label,
#             **kwargs)



import numpy as np
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
import mmengine
from PIL import Image
import os

@DATASETS.register_module()
class HT_CLASS_2(BaseSegDataset):
    METAINFO: dict = dict(
        classes=('background', 'gengdi'),
        palette=[[0, 0, 0], [255, 0, 0]]
    )

    def __init__(self,
                 img_suffix: str = '.tif',
                #  seg_map_suffix: str = '.tif',
                 seg_map_suffix: list = ['.tif', '.png'],
                 reduce_zero_label: bool = False,
                 backend_args: dict = None,** kwargs) -> None:
        
        # 保存支持的标签后缀列表
        self.seg_map_suffixes = seg_map_suffix

        super().__init__(
            img_suffix=img_suffix,
            # seg_map_suffix=seg_map_suffix,
            seg_map_suffix=seg_map_suffix[0],
            reduce_zero_label=reduce_zero_label,
            backend_args=backend_args,
            **kwargs
        )
        self.label_map = {0: 0, 255: 1}  # 标签映射规则

    def load_seg_map(self, seg_map_path: str) -> np.ndarray:
        """直接读取标签并转换，修复覆盖标签的错误"""
        try:
            # 读取原始标签
            seg_map = np.array(Image.open(seg_map_path), dtype=np.int64)
            orig_unique = np.unique(seg_map)
            # print(f"原始标签值（{seg_map_path}）：{orig_unique}")

            # 检查原始标签是否仅含0和255（未转换前）
            if not set(orig_unique).issubset({0, 255}):
                print(f"⚠️ 警告：{seg_map_path}包含异常原始值：{orig_unique}，将强制替换")
                # 强制将非0/255的值设为背景（0）
                seg_map[~np.isin(seg_map, [0, 255])] = 0
            
            # 执行标签映射（仅定义一次mapped_seg_map）
            mapped_seg_map = np.zeros_like(seg_map)
            for orig_label, new_label in self.label_map.items():
                mapped_seg_map[seg_map == orig_label] = new_label
            
            # 打印转换后标签值（此时已正确映射）
            new_unique = np.unique(mapped_seg_map)
            # print(f"转换后标签值（{seg_map_path}）：{new_unique}")

            if not set(new_unique).issubset({0, 1}):
                print(f"⚠️ 警告：{seg_map_path}转换后仍有异常值：{new_unique}，将强制清理")
                mapped_seg_map = np.clip(mapped_seg_map, 0, 1)  # 强制截断到0-1
            
            # # 统计gengdi类像素占比（基于正确的映射结果）
            # total_pixels = mapped_seg_map.size
            # gengdi_pixels = np.sum(mapped_seg_map == 1)
            # ratio = (gengdi_pixels / total_pixels) * 100 if total_pixels > 0 else 0
            # print(f"gengdi类像素占比（{seg_map_path}）：{ratio:.2f}%")
            
            return mapped_seg_map  # 返回正确的映射结果
        except Exception as e:
            raise RuntimeError(f"读取标签文件失败：{seg_map_path}，错误：{str(e)}")

    def load_data_list(self) -> list:
        data_list = []
        lines = mmengine.list_from_file(self.ann_file, backend_args=self.backend_args)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                img_path, seg_map_path = line.split(' ', 1)
            except ValueError:
                raise ValueError(f"txt格式错误，行：{line}")
            if not mmengine.exists(img_path, backend_args=self.backend_args):
                raise FileNotFoundError(f"图像不存在：{img_path}")
            if not mmengine.exists(seg_map_path, backend_args=self.backend_args):
                raise FileNotFoundError(f"标签不存在：{seg_map_path}")
            
            # 检查标签文件后缀是否在支持的列表中
            seg_ext = os.path.splitext(seg_map_path)[1].lower()
            if seg_ext not in self.seg_map_suffixes:  # 这里修改为使用正确的列表变量
                print(f"⚠️ 警告：标签文件{seg_map_path}的格式{seg_ext}不在支持的格式列表{self.seg_map_suffixes}中")

            data_info = dict(
                img_path=img_path,
                seg_map_path=seg_map_path,
                reduce_zero_label=self.reduce_zero_label,
                seg_fields=[],
                # label_map=self.label_map,
            )
            data_list.append(data_info)
        return data_list



# import numpy as np
# from mmseg.registry import DATASETS
# from mmseg.datasets import BaseSegDataset
# import mmengine
# from PIL import Image

# @DATASETS.register_module()
# class HT_CLASS_2(BaseSegDataset):
#     """希望同时支持0-1和0-255的二值标签，还未测试。"""
#     METAINFO: dict = dict(
#         classes=('background', 'gengdi'),
#         palette=[[0, 0, 0], [255, 0, 0]]
#     )

#     def __init__(self,
#                  img_suffix: str = '.tif',
#                  seg_map_suffix: str = '.tif',
#                  reduce_zero_label: bool = False,
#                  backend_args: dict = None,** kwargs) -> None:
#         super().__init__(
#             img_suffix=img_suffix,
#             seg_map_suffix=seg_map_suffix,
#             reduce_zero_label=reduce_zero_label,
#             backend_args=backend_args,
#             **kwargs
#         )

#     def load_seg_map(self, seg_map_path: str) -> np.ndarray:
#         """读取标签并自动识别格式进行转换，支持0-1和0-255混合标签"""
#         try:
#             # 读取原始标签
#             seg_map = np.array(Image.open(seg_map_path), dtype=np.int64)
#             orig_unique = np.unique(seg_map)
#             # print(f"原始标签值（{seg_map_path}）：{orig_unique}")

#             # 确定标签格式：0-1二值或0-255二值
#             max_val = seg_map.max() if seg_map.size > 0 else 0
#             if max_val == 1:
#                 # 0-1二值标签，无需映射，直接使用
#                 mapped_seg_map = seg_map.copy()
#                 print(f"识别为0-1二值标签（{seg_map_path}）")
#             elif max_val == 255:
#                 # 0-255二值标签，需要映射255→1
#                 mapped_seg_map = np.zeros_like(seg_map)
#                 mapped_seg_map[seg_map == 255] = 1
#                 print(f"识别为0-255二值标签（{seg_map_path}）")
#             else:
#                 # 未知格式，进行处理
#                 print(f"⚠️ 警告：{seg_map_path}包含异常值{orig_unique}，最大值为{max_val}，将强制处理")
#                 # 将大于0的值都视为前景
#                 mapped_seg_map = (seg_map > 0).astype(np.int64)

#             # 确保最终只有0和1两个值
#             mapped_seg_map = np.clip(mapped_seg_map, 0, 1)
            
#             # 打印转换后标签值
#             new_unique = np.unique(mapped_seg_map)
#             # print(f"转换后标签值（{seg_map_path}）：{new_unique}")

#             # 统计gengdi类像素占比
#             total_pixels = mapped_seg_map.size
#             gengdi_pixels = np.sum(mapped_seg_map == 1)
#             ratio = (gengdi_pixels / total_pixels) * 100 if total_pixels > 0 else 0
#             print(f"gengdi类像素占比（{seg_map_path}）：{ratio:.2f}%")
            
#             return mapped_seg_map
#         except Exception as e:
#             raise RuntimeError(f"读取标签文件失败：{seg_map_path}，错误：{str(e)}")

#     def load_data_list(self) -> list:
#         data_list = []
#         lines = mmengine.list_from_file(self.ann_file, backend_args=self.backend_args)
#         for line in lines:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 img_path, seg_map_path = line.split(' ', 1)
#             except ValueError:
#                 raise ValueError(f"txt格式错误，行：{line}")
#             if not mmengine.exists(img_path, backend_args=self.backend_args):
#                 raise FileNotFoundError(f"图像不存在：{img_path}")
#             if not mmengine.exists(seg_map_path, backend_args=self.backend_args):
#                 raise FileNotFoundError(f"标签不存在：{seg_map_path}")
#             data_info = dict(
#                 img_path=img_path,
#                 seg_map_path=seg_map_path,
#                 reduce_zero_label=self.reduce_zero_label,
#                 seg_fields=[],
#             )
#             data_list.append(data_info)
#         return data_list
