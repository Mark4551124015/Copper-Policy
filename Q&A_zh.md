# Copper-Policy 常见问题

[返回中文 README](README_zh.md) · [English](Q&A.md)

[评测](#评测) · [评测设置](#评测设置) · [训练数据](#训练数据) · [训练与日志](#训练与日志) · [环境排查](#环境排查)

## 评测

### 为什么重新训练后的分数可能高于论文结果？

我们修复了训练环境中的 BF16 数值精度问题，并将环境固定为 PyTorch 2.9.1+cu130、CUDA 13.0 和 cuDNN 9.15.1。重新训练后，**LIBERO-Plus** 和 **RoboTwin Clean → Randomized** 的成功率均高于论文报告值。每次复现的分数可能有所波动。

用 `--public` 评测更新后的权重。RoboTwin 使用 clean 示范数据训练，评测随机场景时加上 `--task-config demo_randomized`。

### 怎么跑单局或全量评测？

按基准查看命令：[LIBERO](README_zh.md#libero) · [LIBERO-Plus](README_zh.md#libero-plus) · [RoboTwin](README_zh.md#robotwin)。

只有一张卡时，保留全量命令里的任务和局数设置，只改 GPU 参数。

- **LIBERO / LIBERO-Plus** 在命令开头加 `CUDA_VISIBLE_DEVICES=0`。
- **RoboTwin** 将 `--gpu-ids 0,1,2,3,4,5,6,7` 换成 `--gpu-ids 0 --workers-per-gpu 1`。

### 评测需要下载训练集吗？

不需要。脚本会准备 UMT5、DINOv2 和 V-JEPA。评测无需训练缓存或 Wan 视频主干。

用 `--public` 下载[公开权重](https://huggingface.co/Mark455/Copper-Policy/tree/7986eb454933f41d16c52263414caa593a694aa2)。评测自己的模型时，查看 `train_out/<run-name>/latest_checkpoint.json`，用 `--ckpt PATH` 指定其中的 `.pt` 路径。

| 基准 | 公开权重的本地路径 |
| --- | --- |
| LIBERO / LIBERO-Plus | `pretrained_weights/copper_policy/libero/policy.pt` |
| RoboTwin | `pretrained_weights/copper_policy/robotwin/policy.pt` |

如果报错提示缺少归一化参数，请检查权重是否包含动作、本体状态和视觉特征的统计量。评测直接从权重读取这些参数。

### 评测中断后怎么继续？

重新运行原命令，按下表追加参数。将 `/path/to/run` 换成原评测输出目录。

| 基准 | 追加参数 |
| --- | --- |
| LIBERO / LIBERO-Plus | `--out-dir /path/to/run --resume` |
| RoboTwin | `--out-dir /path/to/run --skip-completed` |

脚本会核对 `evaluation_run.json` 中记录的权重和设置。变更权重、任务范围或场景时，请新建输出目录。已有结果但缺少该文件的目录也无法续跑。

### 在哪里看成功率？

默认输出目录是 `outputs/<benchmark>/<config>_YYYYMMDD_HHMMSS/`。打开其中的 `summary.json`，总成功率按总成功局数除以总局数计算。

| 基准 | 字段 | 读数示例 |
| --- | --- | --- |
| LIBERO / LIBERO-Plus | `overall.success_rate` | `80.85` 表示 80.85% |
| RoboTwin | `overall_success_rate` | `0.7084` 表示 70.84% |

LIBERO-Plus 的 `perturbation_stats` 和 `summary.csv` 跨套件汇总实际评测的扰动类别。全量评测覆盖相机视角、机器人初态、语言指令、光照、背景纹理、传感器噪声和物体布局。用 `suite_stats` 核对各套件的任务数和局数。

## 评测设置

### 默认推理参数是多少？

| 基准 | 随机种子 | 去噪步数 | 每次重规划前执行的动作数 |
| --- | ---: | ---: | ---: |
| LIBERO / LIBERO-Plus | 7 | 10 | 10 |
| RoboTwin | 0 | 10 | 24 |

对应参数为 `--seed`、`--num-inference-steps` 和 `--replan-steps`。调试 LIBERO 或 LIBERO-Plus 时，可以在命令末尾加 `-- --no-compile` 关闭编译。

LIBERO 和 LIBERO-Plus 每次重规划都会用指定种子重置动作噪声生成器。预热结束后，Spatial、Object 和 Goal 每局最多执行 400 步，LIBERO-10 最多执行 700 步。

### LIBERO 会改写评测指令吗？

默认按完整指令匹配[映射表](assets/libero_prompt_mapping.json)。匹配成功时使用训练措辞，未匹配的指令和 LIBERO-Plus 的 `_language_` 扰动保留原文。要始终使用基准原文，加 `--description-source benchmark`。

策略套用模板后用 UMT5 编码指令，同一任务重规划时可复用编码结果。

### RoboTwin 为什么先运行专家策略？

专家先验证场景可解。验证通过后，模型用相同的随机种子运行，指令包含专家提供的场景信息。`--skip-expert-check` 会改变场景筛选和指令，仅供调试。

默认使用 `demo_clean` 场景、`seen` 指令和每卡两个进程。随机场景用 `--task-config demo_randomized`，并单独保存结果。

## 训练数据

### 数据从哪里来？缓存需要多少空间？

使用独立、可写的数据目录。下表仅估算默认缓存，原始数据、权重和训练输出另占空间。

| 数据 | 准备方式 | 目录变量和默认值 | 缓存 |
| --- | --- | --- | ---: |
| [LIBERO v2.1 (FastWAM)](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91) | `bash preprocess.sh` 从仓库根目录下载缺少的 v2.1 归档 | `DATASET_DIR`（`data/libero`） | 约 240 GiB |
| [RoboTwin Clean v2.1](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1/tree/a27f42a8d9f0d3359b96602ebc1348b8dc956c72) | 从 [hxma/RoboTwin-LeRobot-v3.0](https://huggingface.co/datasets/hxma/RoboTwin-LeRobot-v3.0) 导出的 clean 子集 转换 | `ROBOTWIN_DATASET_DIR`（`data/robotwin`） | 约 559 GiB |

### RoboTwin 数据应该怎么放？

下载包约 8 GB，解压后另占约 8 GB。归档只含 `data/`、`meta/` 和 `videos/`，包括原始指令和逐局统计。预处理会生成 T5 向量，默认还会生成 LMDB 和 V-JEPA 缓存。

数据根目录下应有 50 个 `<task>/aloha-agilex_clean_50/` 子目录，每个任务 50 局，帧率为 30 Hz。已有 LeRobot v2.1 数据可直接按 [README](README_zh.md#robotwin-训练) 预处理。

使用兼容的 v3.0 数据时，指定独立的空目录作为目标。以下命令会完成转换和预处理，视频重编码可能改变像素值。

```bash
export ROBOTWIN_DATASET_DIR=/path/to/new-robotwin-v21
ROBOTWIN_V30_ROOT=/path/to/robotwin-v30 bash preprocess_robotwin.sh
```

### 磁盘放不下视觉缓存怎么办？

在预处理和训练前执行 `export MODE=online`，让训练直接读取视频并在 GPU 上计算 V-JEPA 特征。预处理仍会生成文本向量和动作统计量。结果可能与默认缓存模式略有差异。

### 文本缓存校验失败怎么办？

重新预处理时，即使指令相同，BF16 编码结果也可能有细微差异。请换一个独立的数据目录重新预处理，避免混用新旧向量。

## 训练与日志

### 默认用了多少张卡？能改吗？

默认八卡，每卡 16 个样本。LIBERO 训练 15 轮，RoboTwin 训练 10 轮。运行 `train.sh` 时可用 `NPROC_PER_NODE` 调整进程数，这会改变全局批量和每轮步数。

### 如何从安装开始复现 LIBERO？

先准备好 MagickWand，再运行 `bash scripts/reproduce_libero.sh all`。脚本使用八卡完成安装、数据预处理和训练，随后对 LIBERO 和 LIBERO-Plus 分别跑单局和全量评测。

- 指定 `DATASET_DIR` 时请用绝对路径。已有四套原始数据时，可设置 `RAW_LIBERO`，脚本会用 rsync 从独立源目录复制数据。
- 记录启动时打印的 `RUN_NAME`。只续跑评测时使用 `RUN_NAME=your_run_name bash scripts/reproduce_libero.sh eval`，将 `your_run_name` 替换为该名称。
- 汇总报告位于 `outputs/<run-name>/performance.json`。启用 SwanLab 时，脚本会尝试同步评测结果。

### 如何只保留本地日志？

在安装和训练前执行 `export ENABLE_SWANLAB=0`。训练指标保存在 `train_out/<run-name>/metrics.jsonl`。

SwanLab 默认项目为 `copper_opensource`。安装后运行 `.venv-swanlab/bin/swanlab login` 登录，可用 `SWANLAB_PROJ_NAME` 和 `SWANLAB_WORKSPACE` 更改项目和工作区。

## 环境排查

### 安装后仍缺依赖怎么办？

重新运行对应的[安装命令](README_zh.md#安装)。脚本使用 Python 3.10.16、PyTorch 2.9.1+cu130 和 cuDNN 9.15.1。单独执行 `uv sync` 可能移除额外安装的依赖。

- **LIBERO / LIBERO-Plus** 使用 `.venv291`。Plus 还需要系统提供 MagickWand。
- **RoboTwin** 使用 `.venv291-robotwin`。缓存预处理和录像需要能从 `PATH` 调用 `ffmpeg`。请按[模拟器安装说明](README_zh.md#robotwin)准备 Vulkan 和 CUDA 工具链。安装脚本会下载仿真资产、按需编译 cuRobo v0.7.8，并调整该环境中的 SAPIEN 和 MPLib。
