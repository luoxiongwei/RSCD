# FSF 变化检测独立训练包 · E50/E90

复制整个目录到目标机器，准备 Python/CUDA 环境、成对影像和标签、RVSA 预训练权重，即可用包内 `train.py` 启动。配置、预处理、模型、评测和框架兼容代码均随包交付。

## 目录

| 位置 | 内容 |
|---|---|
| `configs/fsf.py`、`configs/fsf_resume.py` | 独立训练及同版本续训配置 |
| `src/data/` | prev3 双时相数据预处理 |
| `src/modules/` | RVSA、FDM、SDM、FSF、解码头、监督及训练记录 |
| `else/vendor/` | 包内 Open-CD、MMSeg、MMPretrain 及其兼容源码 |
| `project_code/scripts/train.py`、`train.py` | 框架训练入口及统一启动器 |
| `requirements-reference.txt` | 通用 Python 依赖及 CUDA 参考版本 |
| `scripts/remote/test_fsf_joint_scnp_5090.py` | 阶段、梯度转移、续训及完整模型自检 |
| `SOURCE_SHA256.txt` | 运行 `sha256sum -c SOURCE_SHA256.txt` 校验源码 |

## 环境

部署环境采用 Linux x86-64 和 NVIDIA CUDA GPU。参考环境为 Python **3.10.20**、PyTorch **2.8.0+cu128**、TorchVision **0.23.0+cu128**、MMEngine **0.10.7**、带 CUDA ops 的 MMCV **2.1.0**。

先装支持目标 GPU 的 CUDA 版 PyTorch/TorchVision，再安装以对应 Python、PyTorch、CUDA 和目标 GPU 架构构建的 MMCV，最后执行 `python -m pip install -r requirements-reference.txt`。MMCV 需要带 CUDA 扩展。依赖清单中的 PyTorch/TorchVision/MMCV 版本是参考环境，由部署方选择兼容构建。系统需能运行 `nvidia-smi`，OpenCV 导入缺少 `libGL.so.1` 时安装系统 OpenGL 运行库。Open-CD、MMSeg、MMPretrain 从本包加载。

```bash
python -c 'import torch, torchvision, mmcv; import mmcv.ops; print(torch.__version__, torchvision.__version__, torch.version.cuda, mmcv.__version__, torch.cuda.is_available())'
nvidia-smi
```

## 数据和权重

```text
<DATA_ROOT>/
├── train/{A,B,label}/
└── val/{A,B,label}/
```

两期 RGB 和单通道标签使用同名 PNG，例如 `train/A/0001.png`、`train/B/0001.png`、`train/label/0001.png`。同一对影像与标签应空间对齐。标签值 0 表示未变化、1 表示变化、255 表示忽略。若数据以 255 表示前景，需先把这些前景值转换为 1。训练保留双时相交换、光度扰动、云影、几何变换以及 256×256 裁切或填充。验证读取 `val`，按配置整理至 256×256。

初始化权重是 RVSA-MTP 编码器文件 `last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth`。可放在 `weights/`，也可由 `--pretrained` 指定本机路径。复现实验从该预训练初始化。历史 E30/E70 成品权重对应旧监督。

## 架构和监督

```text
双时相 RGB → 共享上下文增强 RVSA → 第 4/6/8/12 层语义，均为 16×16
      ├─ RVSA → FDM · 特征域 Haar → 子带差异与错配抑制 ───┐
      └─ RVSA + 轻量双时相 CNN → SDM · 多尺度空间差异 ────┤
                                                        ↓
           FSF · 16² 局部注意力，32²/64² 受控注入，128² 门控
                         ↓ J16 / J32 / J64 / J128
              原始 U-Net 解码块 → 256² 双通道 logits
                         ↓ FP32 Softplus + 1
                    α、β → p=α/(α+β)，u=2/(α+β)
```

FDM 对 RVSA 四层特征分别做 Haar 分解。LL 表达低频区域变化，LH/HL 分别处理方向结构，HH 表达纹理差异并限制配准误差响应。SDM 以绝对差为基础，结合 RVSA 语义和 CNN 多分辨率细节。两路在 FSF 处合流，解码器消费四级 FSF 输出。

Fit 为 Re-EDL 双类别平方拟合，标注前景固定加权 3 倍。Region 为批次聚合的双类 Tversky，变化类 FP/FN 系数为 0.3/0.7，背景类互换。

| 阶段 | 监督 |
|---|---|
| E1–50 | `Fit + 0.5 × Region`。E10 后平滑放开 Region 梯度保护，名义系数保持 0.5。 |
| E51–90 | 主损失保留完整系数。加入 `λ × (SCNP-Fit + 0.5 × SCNP-Region)`，λ 从 0 平滑升至 1。SCNP 用 3×3 同标签邻域的证据极值重算辅助概率。 |
| E91 起 | 主辅继续求和。在每张图的有效前景、背景内分别归一化不确定性，再双向调整完整 Fit 和 Region。高 u 偏向 Region，低 u 偏向 Fit，两组的原始项与 SCNP 项使用同一张像素偏好图。E120 达到满幅，两侧梯度调整等范数，合计受基础梯度范数的 10% 约束。 |

第三阶段的像素偏好为同图同类的相对偏差 `q=(n−1)/n × (u−mean(u))/(u+mean(u))`，忽略像素取零。整体更新幅度由梯度预算控制。

KL 和边界辅助系数均为零。验证损失读取冻结的控制系数 EMA，预测读取原始概率与不确定性。比较跨阶段验证损失可用 `val_fixed_raw_objective`，训练梯度转移见 `dynamic_scnp.jsonl`。

## 启动和续训

在已激活的 Python 环境中进入包根目录，替换以下路径和 GPU 卡号。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python train.py --data-root /data/ht_illegal --pretrained /models/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth --work-dir runs/fsf_5090 --min-gpus 3 --batch-size 32 --val-batch-size 8 --smoke-first
```

三卡每卡 32 的有效 batch 为 96，学习率为 9e-5。启动器以双卡 6e-5 为参考按卡数缩放。训练继承 AdamW、混合精度、5 轮预热和余弦调度，最长 200 轮，每 10 轮验证。全局 mIoU、逐像素 IoU、逐图 IoU 各自选优，同轮权重去重。

- **只烟测**可将 `--smoke-first` 改为 `--smoke-only`，并指定单独的工作目录。烟测完成少量训练批次后执行一次微量验证。
- **续训**沿用原工作目录、源代码、数据、预训练路径和卡数，把 `--smoke-first` 改为 `--resume --resume-config configs/fsf_resume.py`。工作目录需保留 `last_checkpoint`、训练断点及 `run_contract.json`。在新机器用任意路径发起新训练。迁移已有断点仍需满足启动器校验的原训练契约。
- **评测权重**使用 `python infer_dataset_tree.py --input-root /data/ht_illegal --checkpoint /path/to/checkpoint.pth --output-root runs/eval --cuda-devices 0`。

数据、模型权重、环境和训练产物由使用方提供。E50/E90 版的指标以实际训练为准。
