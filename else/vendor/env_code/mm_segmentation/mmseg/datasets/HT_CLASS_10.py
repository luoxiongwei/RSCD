# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class HT_CLASS_10(BaseSegDataset):

    METAINFO = dict(
        classes=('Background', 'Farmland', 'Forest', 'Garden', 'Water', 'Building', 'Road', 'Greenhouse', 'Bare',
                 'Construction_site'),
        palette=[[0, 0, 0], [102, 255, 102], [255, 0, 124], [184, 61, 245], [51, 221, 255], [204, 153, 51],
                 [89, 134, 179], [170, 240, 209], [245, 147, 49], [140, 120, 240]])

    def __init__(self,
                 img_suffix='.tif',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,  # False， True
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)


@DATASETS.register_module()
class EVLab_SS(BaseSegDataset):

    METAINFO = dict(
        classes=('Background', 'Farmland', 'Garden', 'Forest','Grass', 'Build', 'Road', 'Structure','Digging-pile', 'Desert',
                 'Water'),
        palette=[[0, 0, 0], [102, 255, 102], [255, 0, 124], [184, 61, 245], [51, 221, 255], [204, 153, 51],
                 [89, 134, 179], [170, 240, 209], [245, 147, 49], [140, 120, 240], [0, 0, 255]])

    def __init__(self,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,  # False， True
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)