# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset

import numpy as np
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
import mmengine
from PIL import Image
import os

@DATASETS.register_module()
class HT_CLASS_4(BaseSegDataset):

    METAINFO = dict(
        classes=('Background', 'Open space', 'Engineering facility', 'Waste dumping'),
        palette=[[0, 0, 0], [255, 255, 255], [0, 0, 255], [255, 0, 0]])

    # def __init__(self,
    #              img_suffix='.tif',
    #              seg_map_suffix='.png',
    #              reduce_zero_label=False,  # False， True
    #              **kwargs) -> None:
    #     super().__init__(
    #         img_suffix=img_suffix,
    #         seg_map_suffix=seg_map_suffix,
    #         reduce_zero_label=reduce_zero_label,
    #         **kwargs)
    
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
        # self.label_map = {0: 0, 255: 1}  # 标签映射规则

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
