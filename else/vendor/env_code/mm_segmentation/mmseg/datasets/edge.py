import os.path as osp

from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


# @DATASETS.register_module()
# class EDGEDataset(BaseSegDataset):
#     """BSDS dataset.

#     Args:
#         split (str): Split txt file for BSDS.
#     """
#     METAINFO = dict(
#         classes=('background','edge'),
#         palette=[[0, 0, 0],[255, 255, 255]])
   
#     def __init__(self,
#                  img_suffix='.tif',
#                  seg_map_suffix='.tif',
#                  reduce_zero_label=False,
#                  **kwargs) -> None:
#         super().__init__(
#             img_suffix=img_suffix,
#             seg_map_suffix=seg_map_suffix,
#             reduce_zero_label=reduce_zero_label,
#             **kwargs)


# import numpy as np
# from mmseg.registry import DATASETS
# from mmseg.datasets import BaseSegDataset
# import mmengine
# from PIL import Image

# @DATASETS.register_module()
# class EDGEDataset(BaseSegDataset):
#     """Edge dataset that loads data from txt annotation file without label conversion.

#     Args:
#         split (str): Split txt file for edge dataset.
#     """
#     METAINFO = dict(
#         classes=('background', 'edge'),
#         palette=[[0, 0, 0], [255, 255, 255]]
#     )

#     def __init__(self,
#                  img_suffix='.tif',
#                  seg_map_suffix='.tif',
#                  reduce_zero_label=False,
#                  backend_args: dict = None,** kwargs) -> None:
#         super().__init__(
#             img_suffix=img_suffix,
#             seg_map_suffix=seg_map_suffix,
#             reduce_zero_label=reduce_zero_label,
#             backend_args=backend_args,
#             **kwargs
#         )

#     def load_seg_map(self, seg_map_path: str) -> np.ndarray:
#         """Load segmentation map without label conversion (will be handled in pipeline)."""
#         try:
#             # 直接读取原始标签，不进行转换
#             seg_map = np.array(Image.open(seg_map_path), dtype=np.int64)
#             orig_unique = np.unique(seg_map)
            
#             # 仅打印标签信息，不做转换处理
#             print(f"标签文件 {seg_map_path} 包含的值: {orig_unique}")
            
#             return seg_map
#         except Exception as e:
#             raise RuntimeError(f"读取标签文件失败：{seg_map_path}，错误：{str(e)}")

#     def load_data_list(self) -> list:
#         """Load annotation from ann_file (txt file) which contains image and label paths."""
#         data_list = []
#         # 从txt文件中读取数据
#         lines = mmengine.list_from_file(self.ann_file, backend_args=self.backend_args)
        
#         for line in lines:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 # 分割图像路径和标签路径，假设用空格分隔
#                 img_path, seg_map_path = line.split(' ', 1)
#             except ValueError:
#                 raise ValueError(f"txt格式错误，行：{line}，请确保格式为'图像路径 标签路径'")
            
#             # 检查文件是否存在
#             if not mmengine.exists(img_path, backend_args=self.backend_args):
#                 raise FileNotFoundError(f"图像不存在：{img_path}")
#             if not mmengine.exists(seg_map_path, backend_args=self.backend_args):
#                 raise FileNotFoundError(f"标签不存在：{seg_map_path}")
            
#             # 构造数据信息字典
#             data_info = dict(
#                 img_path=img_path,
#                 seg_map_path=seg_map_path,
#                 reduce_zero_label=self.reduce_zero_label,
#                 seg_fields=[],
#             )
#             data_list.append(data_info)
        
#         return data_list


import numpy as np
import os
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
import mmengine
from PIL import Image
# 导入形态学膨胀所需的库
import cv2

@DATASETS.register_module()
class EDGEDataset(BaseSegDataset):
    """Edge dataset that loads data from txt annotation file, supports 0/1 binary labels.
    新增：支持对边缘标签进行形态学膨胀，扩大边缘像素的范围。

    Args:
        split (str): Split txt file for edge dataset.
        convert_255_to_1 (bool): Whether to convert 255 to 1 in labels, default True.
        dilate_edge (bool): Whether to dilate edge pixels, default True.
        dilate_kernel_size (int): Kernel size for dilation (odd number), default 3.
    """
    METAINFO = dict(
        classes=('background', 'edge'),
        palette=[[0, 0, 0], [255, 255, 255]]
    )

    def __init__(self,
                 img_suffix='.tif',
                 seg_map_suffix='.tif',
                 reduce_zero_label=False,
                 convert_255_to_1: bool = True,
                 dilate_edge: bool = False,  # 新增：是否膨胀边缘
                 dilate_kernel_size: int = 0,  # 新增：膨胀核大小（奇数，3对应3像元宽）
                 backend_args: dict = None,** kwargs) -> None:
        # 处理标签后缀为列表形式，兼容单个字符串输入
        if isinstance(seg_map_suffix, str):
            self.seg_map_suffixes = [seg_map_suffix]
        else:
            self.seg_map_suffixes = seg_map_suffix
        # 父类初始化时使用第一个后缀（保持兼容）
        seg_map_suffix_init = self.seg_map_suffixes[0] if self.seg_map_suffixes else seg_map_suffix

        # 保存标签转换配置
        self.convert_255_to_1 = convert_255_to_1

        # 新增：膨胀相关配置
        self.dilate_edge = dilate_edge
        self.dilate_kernel_size = dilate_kernel_size
        # 创建膨胀核（正方形结构元素）
        if self.dilate_edge:
            self.dilate_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, 
                (self.dilate_kernel_size, self.dilate_kernel_size)
            )

        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix_init,
            reduce_zero_label=reduce_zero_label,
            backend_args=backend_args,** kwargs
        )

    def dilate_edge_map(self, seg_map: np.ndarray) -> np.ndarray:
        """对边缘标签进行形态学膨胀，扩大边缘范围。"""
        # 只对边缘像素（值为1）进行膨胀
        edge_mask = seg_map == 1
        if np.sum(edge_mask) == 0:
            return seg_map  # 无边缘像素，直接返回
        
        # 执行膨胀操作
        dilated_edge = cv2.dilate(
            edge_mask.astype(np.uint8),
            self.dilate_kernel,
            iterations=1  # 膨胀次数（1次对应3x3核的膨胀效果）
        )
        
        # 将膨胀后的边缘像素赋值为1
        seg_map[dilated_edge == 1] = 1
        return seg_map

    def load_seg_map(self, seg_map_path: str) -> np.ndarray:
        """Load segmentation map, support 0/1 binary labels with dilation."""
        try:
            # 直接读取原始标签
            seg_map = np.array(Image.open(seg_map_path), dtype=np.int64)
            orig_unique = np.unique(seg_map)

            # 标签值校验和转换
            if self.convert_255_to_1:
                # 将255转换为1，保证标签为0/1二值
                seg_map[seg_map == 255] = 1
                # 强制将非0/1的值设为背景（0），增强鲁棒性
                seg_map[~np.isin(seg_map, [0, 1])] = 0
            else:
                # 不转换时，检查是否为0/1二值（如果是预期的话）
                if not set(orig_unique).issubset({0, 1}):
                    print(f"⚠️ 警告：标签文件 {seg_map_path} 包含非0/1的异常值: {orig_unique}")

            # 新增：对边缘进行膨胀
            if self.dilate_edge:
                seg_map = self.dilate_edge_map(seg_map)

            # 打印标签信息（可选，可注释）
            new_unique = np.unique(seg_map)
            edge_pixel_count = np.sum(seg_map == 1)
            print(f"标签文件 {seg_map_path} 处理后的值: {new_unique}，边缘像素数：{edge_pixel_count}")

            return seg_map
        except Exception as e:
            raise RuntimeError(f"读取标签文件失败：{seg_map_path}，错误：{str(e)}")

    def load_data_list(self) -> list:
        """Load annotation from ann_file (txt file) which contains image and label paths.
        增强鲁棒性：遍历分割点，通过文件存在性验证解析正确的路径（支持路径含空格）
        """
        data_list = []
        # 从txt文件中读取数据
        lines = mmengine.list_from_file(self.ann_file, backend_args=self.backend_args)
        
        for line_idx, line in enumerate(lines):
            line = line.strip()
            # 忽略空行和注释行（以#开头）
            if not line or line.startswith('#'):
                continue
            
            # 按所有空格分割成列表
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"第{line_idx+1}行格式错误：{line}，至少包含两个路径部分")
            
            img_path = None
            seg_map_path = None
            # 遍历所有可能的分割点（从1到len(parts)-1），找到有效的图像和标签路径
            for split_idx in range(1, len(parts)):
                # 拼接前split_idx个部分作为图像路径
                candidate_img = ' '.join(parts[:split_idx])
                # 拼接剩余部分作为标签路径
                candidate_seg = ' '.join(parts[split_idx:])
                
                # 结合data_prefix拼接路径（如果配置了data_prefix）
                final_img = candidate_img
                final_seg = candidate_seg
                if self.data_prefix.get('img_path', ''):
                    final_img = os.path.join(self.data_prefix['img_path'], candidate_img)
                if self.data_prefix.get('seg_map_path', ''):
                    final_seg = os.path.join(self.data_prefix['seg_map_path'], candidate_seg)
                
                # 验证路径是否存在
                if mmengine.exists(final_img, backend_args=self.backend_args) and mmengine.exists(final_seg, backend_args=self.backend_args):
                    img_path = final_img
                    seg_map_path = final_seg
                    break
            
            # 若未找到有效路径，抛出异常
            if img_path is None or seg_map_path is None:
                raise FileNotFoundError(f"第{line_idx+1}行{line}无法解析为有效的图像和标签路径，请检查路径是否存在")
            
            # 检查标签文件后缀是否在支持的列表中
            seg_ext = os.path.splitext(seg_map_path)[1].lower()
            if seg_ext not in [s.lower() for s in self.seg_map_suffixes]:
                print(f"⚠️ 警告：标签文件{seg_map_path}的格式{seg_ext}不在支持的格式列表{self.seg_map_suffixes}中")
            
            # 构造数据信息字典
            data_info = dict(
                img_path=img_path,
                seg_map_path=seg_map_path,
                reduce_zero_label=self.reduce_zero_label,
                seg_fields=[],
            )
            data_list.append(data_info)
        
        return data_list