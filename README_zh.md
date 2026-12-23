<div align="center">

<h1 align="center"><img src="assets/copper.png" width="32" height="32" align="absmiddle" alt="Copper-Policy 标志"> Copper-Policy [ICLR 2027]</h1>

### Focus on the Representation for Robust Robot Manipulation

**Zexin Feng · Yixu Feng · Lingyu Xiao · Shang Su · Kexin Zheng**<br>
**Chang Xu · Mengkai Shi · Shuo Feng · Xintao Yan**

The University of Hong Kong · The University of Sydney · Tsinghua University · DenseAI

[English](README.md) | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2609.32779-b31b1b?logo=arxiv)](https://arxiv.org/abs/2609.32779)
[![Project Page](https://img.shields.io/badge/Project-Page-2563eb?logo=googlechrome&logoColor=white)](https://zexinfeng-cn.github.io/works/copper-policy/)
[![Hugging Face Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Mark455/Copper-Policy)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**高效训练，强大控制。**

[发布内容](#-发布内容) · [安装](#安装) · [评测](#评测权重) · [八卡训练](#八卡训练) · [常见问题](Q&A_zh.md)

</div>

![Copper-Policy 概览：用于鲁棒操作的紧凑世界表征](assets/teaser.png)

## 📢 最新动态

- **2026 年 12 月 24 日** · 我们修复了 BF16 训练精度问题，并更新了 [LIBERO 和 RoboTwin 权重](https://huggingface.co/Mark455/Copper-Policy)。使用 `--public` 即可评测。
- **2026 年 12 月 18 日** · 🎉 我们的论文 [Copper-Policy](https://arxiv.org/abs/2609.32779) 已被 **ICLR 2027** 录用！
- **2026 年 10 月 5 日** · 首次发布 Copper-Policy，公开 [LIBERO 和 RoboTwin 权重](https://huggingface.co/Mark455/Copper-Policy/tree/495d72442f4d210c5a01176df81dd81c54930dc8)。

## ✨ 项目简介

Copper-Policy 联合学习紧凑的世界表征与机器人策略。通过任务条件下的未来嵌入预测塑造表征，并保留当前帧的空间细节用于动作执行。

- **紧凑世界建模：** 预测未来嵌入，无需重建像素。
- **高效学习：** 2B 参数模型，在 8 张 RTX 5090 上训练耗时 9.67 小时。
- **鲁棒操作：** 在 LIBERO、LIBERO-Plus、RoboTwin 和三个真实机器人任务上评测。

<div align="center">

| LIBERO | LIBERO-Plus | RoboTwin clean | RoboTwin randomized | 真实机器人 |
| :---: | :---: | :---: | :---: | :---: |
| **97.25%** | **80.85%** | **70.84%** | **12.98%** | **96.3%** |

</div>

*以上为[论文](https://arxiv.org/abs/2609.32779)与[项目页面](https://zexinfeng-cn.github.io/works/copper-policy/#main-result)报告的结果。重新训练后的表现见[常见问题](Q&A_zh.md#评测)。*

![Copper-Policy 模型架构](assets/method.png)

## 📦 发布内容

- [x] 策略推理与基准评测
- [x] 编码器下载与模拟器安装
- [x] [真机策略服务端](https://github.com/Mark4551124015/Copper-Policy/blob/23d1a9461c55b917546b5c0a92eaae5e857109e5/README.md#-real-robot)（上一版）
- [x] **训练代码**
- [x] [模型权重](https://huggingface.co/Mark455/Copper-Policy)
- [x] 训练数据 · [LIBERO (FastWAM)](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91) · [RoboTwin Clean](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1)

## 安装

- 运行环境为 Linux x86_64、原生支持 BF16 的 NVIDIA GPU，以及兼容 CUDA 13.0 的驱动。
- 请先安装 [uv](https://docs.astral.sh/uv/)、Git、FFmpeg、C++ 编译器和 unzip。

在仓库根目录按基准选择一条安装命令。后续脚本会自动选择对应环境。

```bash
bash scripts/setup.sh  # LIBERO / LIBERO-Plus
```

```bash
BENCHMARK=robotwin bash scripts/setup.sh  # RoboTwin
```

训练默认启用 SwanLab。安装后用 `.venv-swanlab/bin/swanlab login` 登录。只保留本地日志时，在安装和训练前执行 `export ENABLE_SWANLAB=0`。

## 评测权重

用 `--public` 自动下载公开权重，或用 `--ckpt /path/to/checkpoint.pt` 评测本地权重。评测无需训练数据。

每个基准任选一条命令。**单局**用 GPU 0 跑一个任务，适合检查环境。**全量**用八张卡跑所有任务。单卡全量评测、断点续跑和查看分数见[评测常见问题](Q&A_zh.md#评测)。

### LIBERO

首次运行时，脚本会自动准备模拟器。

**单局 · `libero_10`，任务 ID 为 0**

```bash
CUDA_VISIBLE_DEVICES=0 bash eval.sh --public --suite libero_10 --task-range 0 1 --num-trials 1
```

**全量 · 40 个任务，每个任务 50 局，共 2,000 局**

```bash
bash eval.sh --public \
  --suites "libero_spatial libero_object libero_goal libero_10" --num-trials 50
```

### LIBERO-Plus

首次运行前请安装 ImageMagick 的 MagickWand 库。LIBERO-Plus 与 LIBERO 共用权重。

**单局 · `libero_10`，任务 ID 为 0**

```bash
CUDA_VISIBLE_DEVICES=0 bash eval.sh --plus --public --suite libero_10 --task-range 0 1 --num-trials 1
```

**全量 · 10,030 个扰动任务，每个任务 1 局，共 10,030 局**

```bash
bash eval.sh --plus --public \
  --suites "libero_spatial libero_object libero_goal libero_10" --num-trials 1
```

### RoboTwin

评测需要 Vulkan、[RoboTwin 2.0 源码](https://github.com/RoboTwin-Platform/RoboTwin/tree/c3ddfa8b97d5519efa828b075999bd0006778e5e) 和带 `nvcc` 的 CUDA 13.0 工具链。编译 cuRobo 时默认使用计算能力 8.0。如果 GPU 的计算能力不同，请在安装模拟器前设置 `TORCH_CUDA_ARCH_LIST`。

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin CUDA_HOME=/usr/local/cuda-13.0
bash scripts/setup_robotwin_sim.sh
```

**单局 · `adjust_bottle`**

```bash
bash eval_robotwin.sh --public --tasks adjust_bottle --gpu-id 0 --num-episodes 1
```

**全量 · clean 场景，50 个任务，每个任务 50 局，共 2,500 局**

```bash
bash eval_robotwin.sh --public --tasks all --num-episodes 50 \
  --gpu-ids 0,1,2,3,4,5,6,7
```

评测随机场景时，在任一 RoboTwin 评测命令后加上 `--task-config demo_randomized`。

## 八卡训练

### 梯度检查点（Gradient Checkpointing）

训练前按**单卡显存**设置 [copper_config.py](copper_config.py) 中的 `_COMMON.gradient_checkpointing_interval`，LIBERO 和 RoboTwin 共用此设置。

| GPU | 推荐间隔 | 对显存和速度的影响 |
| --- | --- | --- |
| RTX 5090（32 GB） | `1` | MoT 每层都启用梯度检查点，节省显存，反向传播时需要更多重算。 |
| 单卡显存 40 GB 及以上 | `4`（默认） | MoT 每 4 层启用一次，显存占用更高，重算更少，训练通常更快。 |

### 可选的 LMDB 和 V-JEPA 缓存

以下命令默认使用 `MODE=cached`，同时开启两种缓存。LMDB 保存视频帧，减少重复解码。V-JEPA 缓存预先计算的特征，减少训练时的 GPU 计算量。两者都需要额外的磁盘空间和预处理时间。

如需跳过两种缓存，在预处理前执行 `export MODE=online`，训练时保持该设置。训练会直接解码视频并在线计算 V-JEPA 特征。仍需运行预处理脚本生成文本向量和动作统计量。

最新权重路径见 `train_out/<run-name>/latest_checkpoint.json`。数据格式和缓存空间估算见[训练数据](Q&A_zh.md#训练数据)。

### LIBERO 训练

预处理脚本会从 FastWAM 团队发布的 [yuanty/LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) 自动下载四套 LeRobot v2.1 训练数据。该数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。

```bash
bash preprocess.sh
bash train.sh --run-name copper-libero
```

### RoboTwin 训练

我们从 [hxma/RoboTwin-LeRobot-v3.0](https://huggingface.co/datasets/hxma/RoboTwin-LeRobot-v3.0) 中选取 ALOHA AgileX 的 clean 示范，导出为 [RoboTwin Clean v2.1](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1)。请将数据解压到空目录。已有这份数据时，直接指定 `ROBOTWIN_DATASET_DIR` 并从预处理开始。

```bash
.venv291-robotwin/bin/hf download Mark455/RoboTwin-Clean-LeRobot-v2.1 \
  robotwin_clean_v21.tar SHA256SUMS --repo-type dataset --local-dir data/downloads \
  --revision a27f42a8d9f0d3359b96602ebc1348b8dc956c72
export ROBOTWIN_DATASET_DIR="$PWD/data/robotwin"
(cd data/downloads && sha256sum -c SHA256SUMS) &&
  mkdir -p "$ROBOTWIN_DATASET_DIR" &&
  tar -xf data/downloads/robotwin_clean_v21.tar -C "$ROBOTWIN_DATASET_DIR"

bash preprocess_robotwin.sh
BENCHMARK=robotwin bash train.sh --run-name copper-robotwin
```

## 📚 引用

```bibtex
@inproceedings{feng2027copper,
  title={Copper-Policy: Focus on the Representation for Robust Robot Manipulation},
  author={Feng, Zexin and Feng, Yixu and Xiao, Lingyu and Su, Shang and Zheng, Kexin and Xu, Chang and Shi, Mengkai and Feng, Shuo and Yan, Xintao},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2609.32779}
}
```

<details>
<summary>数据引用</summary>

```bibtex
@misc{yuan2026fastwam,
  title={Fast-WAM: Do World Action Models Need Test-time Future Imagination?},
  author={Tianyuan Yuan and Zibin Dong and Yicheng Liu and Hang Zhao},
  year={2026},
  eprint={2603.16666},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2603.16666}
}

@article{liu2023libero,
  title={LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author={Liu, Bo and Zhu, Yifeng and Gao, Chongkai and Feng, Yihao and Liu, Qiang and Zhu, Yuke and Stone, Peter},
  journal={arXiv preprint arXiv:2306.03310},
  year={2023},
  url={https://arxiv.org/abs/2306.03310}
}

@misc{hxma2026robotwinlerobot,
  author={{hxma}},
  title={{RoboTwin-LeRobot-v3.0}},
  year={2026},
  publisher={Hugging Face},
  url={https://huggingface.co/datasets/hxma/RoboTwin-LeRobot-v3.0}
}
```

</details>

## 🙏 致谢

本项目基于 [FastWAM](https://github.com/yuantianyuan01/FastWAM) 与 [LingBot-VA](https://github.com/robbyant/lingbot-va) 的代码。感谢这些项目的作者，以及 [V-JEPA](https://github.com/facebookresearch/vjepa2)、[DINOv2](https://github.com/facebookresearch/dinov2)、[Wan](https://github.com/Wan-Video/Wan2.2)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) 和 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 团队的开源工作。

感谢 [lerobot-tools](https://github.com/Mark4551124015/lerobot-tools) 提供 LMDB 转换工具。仓库内的转换脚本为 `tools/preprocess_lmdb.py`。

感谢 Codex 协助整理本次开源发布的代码。

## 📄 许可证

本项目使用 [Apache 2.0](LICENSE) 许可证。外部模型、模拟器及资产保留各自的许可证。
