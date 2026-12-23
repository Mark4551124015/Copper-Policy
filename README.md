<div align="center">

<h1 align="center"><img src="assets/copper.png" width="32" height="32" align="absmiddle" alt="Copper-Policy logo"> Copper-Policy [ICLR 2027]</h1>

### Focus on the Representation for Robust Robot Manipulation

**Zexin Feng · Yixu Feng · Lingyu Xiao · Shang Su · Kexin Zheng**<br>
**Chang Xu · Mengkai Shi · Shuo Feng · Xintao Yan**

The University of Hong Kong · The University of Sydney · Tsinghua University · DenseAI

[English](README.md) | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2609.32779-b31b1b?logo=arxiv)](https://arxiv.org/abs/2609.32779)
[![Project Page](https://img.shields.io/badge/Project-Page-2563eb?logo=googlechrome&logoColor=white)](https://zexinfeng-cn.github.io/works/copper-policy/)
[![Hugging Face Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Mark455/Copper-Policy)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Cheap Training, Strong Control.**

[Release](#-release) · [Setup](#setup) · [Evaluation](#evaluate-a-checkpoint) · [Training](#train-on-eight-gpus) · [Q&A](Q&A.md)

</div>

![Copper-Policy overview: compact world representations for robust manipulation](assets/teaser.png)

## 📢 News

- **Dec 24, 2026** · We updated the [LIBERO and RoboTwin checkpoints](https://huggingface.co/Mark455/Copper-Policy) after fixing a BF16 training precision issue. Use `--public` to evaluate them.
- **Dec 18, 2026** · 🎉 Our paper [Copper-Policy](https://arxiv.org/abs/2609.32779) has been accepted at **ICLR 2027**!
- **Oct 5, 2026** · First Release of Copper-Policy with [LIBERO and RoboTwin checkpoints](https://huggingface.co/Mark455/Copper-Policy/tree/495d72442f4d210c5a01176df81dd81c54930dc8).

## ✨ Overview

Copper-Policy jointly learns a compact world representation and a robot policy. Task-conditioned future embedding prediction shapes the representation, while current-frame visual features preserve spatial detail for action execution.

- **Compact world modeling:** predict future embeddings without reconstructing pixels.
- **Efficient learning:** a 2B model trained in 9.67 hours on 8 × RTX 5090 GPUs.
- **Robust manipulation:** evaluated on LIBERO, LIBERO-Plus, RoboTwin, and three real-robot tasks.

<div align="center">

| LIBERO | LIBERO-Plus | RoboTwin clean | RoboTwin randomized | Real robot |
| :---: | :---: | :---: | :---: | :---: |
| **97.25%** | **80.85%** | **70.84%** | **12.98%** | **96.3%** |

</div>

*Results reported in the [paper](https://arxiv.org/abs/2609.32779) and [project page](https://zexinfeng-cn.github.io/works/copper-policy/#main-result). See the [Q&A](Q&A.md#evaluation) for results after retraining.*

![Copper-Policy architecture](assets/method.png)

## 📦 Release

- [x] Policy inference and benchmark evaluation
- [x] Encoder downloads and simulator setup
- [x] [Real-robot policy server](https://github.com/Mark4551124015/Copper-Policy/blob/23d1a9461c55b917546b5c0a92eaae5e857109e5/README.md#-real-robot) (previous release)
- [x] **Training code**
- [x] [Model checkpoints](https://huggingface.co/Mark455/Copper-Policy)
- [x] Training data · [LIBERO (FastWAM)](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91) · [RoboTwin Clean](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1)

## Setup

- Use Linux x86_64, an NVIDIA GPU with native BF16 support, and a CUDA 13.0-compatible driver.
- Install [uv](https://docs.astral.sh/uv/), Git, FFmpeg, a C++ compiler, and unzip.

Run the command for your benchmark from the repository root. The launchers select the matching environment automatically.

```bash
bash scripts/setup.sh  # LIBERO / LIBERO-Plus
```

```bash
BENCHMARK=robotwin bash scripts/setup.sh  # RoboTwin
```

SwanLab training logs are enabled by default. After setup, sign in with `.venv-swanlab/bin/swanlab login`. For local logs only, set `export ENABLE_SWANLAB=0` before setup and training.

## Evaluate a checkpoint

Use `--public` to download the published checkpoint or pass `--ckpt /path/to/checkpoint.pt` to evaluate a local model. Evaluation does not require training data.

Choose **one episode** to check the setup on GPU 0 or **full evaluation** to run all tasks on eight GPUs. See the [Q&A](Q&A.md#evaluation) for single-GPU runs, resuming, and scores.

### LIBERO

The first run prepares the simulator automatically.

**One episode · task 0 in `libero_10`**

```bash
CUDA_VISIBLE_DEVICES=0 bash eval.sh --public --suite libero_10 --task-range 0 1 --num-trials 1
```

**Full evaluation · 40 tasks × 50 episodes = 2,000 episodes**

```bash
bash eval.sh --public \
  --suites "libero_spatial libero_object libero_goal libero_10" --num-trials 50
```

### LIBERO-Plus

Install ImageMagick’s MagickWand library before the first run. LIBERO-Plus uses the LIBERO checkpoint.

**One episode · task 0 in `libero_10`**

```bash
CUDA_VISIBLE_DEVICES=0 bash eval.sh --plus --public --suite libero_10 --task-range 0 1 --num-trials 1
```

**Full evaluation · 10,030 perturbed tasks × 1 episode = 10,030 episodes**

```bash
bash eval.sh --plus --public \
  --suites "libero_spatial libero_object libero_goal libero_10" --num-trials 1
```

### RoboTwin

Install Vulkan and obtain the [RoboTwin 2.0 source](https://github.com/RoboTwin-Platform/RoboTwin/tree/c3ddfa8b97d5519efa828b075999bd0006778e5e) and a CUDA 13.0 toolkit with `nvcc`. The cuRobo build defaults to compute capability 8.0. Set `TORCH_CUDA_ARCH_LIST` before setup for other architectures.

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin CUDA_HOME=/usr/local/cuda-13.0
bash scripts/setup_robotwin_sim.sh
```

**One episode · `adjust_bottle`**

```bash
bash eval_robotwin.sh --public --tasks adjust_bottle --gpu-id 0 --num-episodes 1
```

**Full evaluation · 50 tasks × 50 episodes = 2,500 episodes (clean)**

```bash
bash eval_robotwin.sh --public --tasks all --num-episodes 50 \
  --gpu-ids 0,1,2,3,4,5,6,7
```

For randomized scenes, add `--task-config demo_randomized` to either command.

## Train on eight GPUs

### Gradient checkpointing

Choose the interval based on memory **per GPU**. Set `_COMMON.gradient_checkpointing_interval` in [copper_config.py](copper_config.py) before training. Both benchmarks use this setting.

| GPU | Recommended interval | Effect |
| --- | --- | --- |
| RTX 5090 (32 GB) | `1` | Checkpoint every MoT layer to save GPU memory at the cost of more recomputation. |
| 40 GB or more per GPU | `4` (default) | Checkpoint every fourth MoT layer. This uses more memory but usually trains faster. |

### Optional LMDB and V-JEPA caches

The commands below enable both caches by default (`MODE=cached`). LMDB stores individual frames to avoid repeated video decoding. The V-JEPA cache stores precomputed features to save GPU work during training. Both take extra disk space and preprocessing time.

To skip both caches, run `export MODE=online` before preprocessing and keep it set for training. Training then decodes videos and computes V-JEPA features on the fly. Still run preprocessing to prepare text embeddings and action statistics.

Check `train_out/<run-name>/latest_checkpoint.json` for the latest checkpoint path. See [training data](Q&A.md#training-data) for dataset formats and cache sizes.

### LIBERO training

Preprocessing downloads all four LeRobot v2.1 suites from [yuanty/LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam), released by the FastWAM team under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bash
bash preprocess.sh
bash train.sh --run-name copper-libero
```

### RoboTwin training

We exported the clean ALOHA AgileX demonstrations from [hxma/RoboTwin-LeRobot-v3.0](https://huggingface.co/datasets/hxma/RoboTwin-LeRobot-v3.0) as [RoboTwin Clean v2.1](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1). Extract the archive into an empty directory. If you already have this data, set `ROBOTWIN_DATASET_DIR` and start at preprocessing.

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

## 📚 Citation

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
<summary>Dataset references</summary>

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

## 🙏 Acknowledgements

Our implementation builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [LingBot-VA](https://github.com/robbyant/lingbot-va). We thank their authors and the teams behind [V-JEPA](https://github.com/facebookresearch/vjepa2), [DINOv2](https://github.com/facebookresearch/dinov2), [Wan](https://github.com/Wan-Video/Wan2.2), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) for sharing their work.

We thank [lerobot-tools](https://github.com/Mark4551124015/lerobot-tools) for the LMDB conversion tools. This release includes `tools/preprocess_lmdb.py`.

We also thank Codex for helping organize the code for this open-source release.

## 📄 License

This code is released under [Apache 2.0](LICENSE). External models, simulators, and assets retain their respective licenses.
