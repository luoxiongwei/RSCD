# torch>=2.6 默认 weights_only=True，旧 mmengine checkpoint（含 HistoryBuffer 等
# 非 tensor 对象）加载失败；经此 PYTHONPATH 前缀启动的进程恢复旧默认。仅评估运行使用。
import torch

_orig_load = torch.load

def _load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)

torch.load = _load
