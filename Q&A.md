# Copper-Policy Q&A

[Back to README](README.md) · [中文](Q&A_zh.md)

[Evaluation](#evaluation) · [Evaluation settings](#evaluation-settings) · [Training data](#training-data) · [Training and logging](#training-and-logging) · [Troubleshooting](#troubleshooting)

## Evaluation

### Why can retraining produce higher scores than the paper reports?

We fixed a numerical precision issue affecting BF16 training and pinned the environment to PyTorch 2.9.1+cu130, CUDA 13.0, and cuDNN 9.15.1. After retraining, we observed higher success rates on **LIBERO-Plus** and **RoboTwin Clean → Randomized** than we reported in the paper. Results can vary across runs.

Use `--public` to evaluate the updated checkpoints. The RoboTwin policy was trained on clean demonstrations. Add `--task-config demo_randomized` to evaluate it on randomized scenes.

### How do I run one episode or the full benchmark?

Choose a command for [LIBERO](README.md#libero), [LIBERO-Plus](README.md#libero-plus), or [RoboTwin](README.md#robotwin).

To run a full benchmark on one GPU, keep the task and episode settings and change only the GPU selection.

- **LIBERO / LIBERO-Plus** — Prefix the command with `CUDA_VISIBLE_DEVICES=0`.
- **RoboTwin** — Replace `--gpu-ids 0,1,2,3,4,5,6,7` with `--gpu-ids 0 --workers-per-gpu 1`.

### Do I need training data for evaluation?

No. The launchers prepare UMT5, DINOv2, and V-JEPA. Evaluation also skips the training caches and the Wan video transformer.

Use `--public` to download the [published checkpoint](https://huggingface.co/Mark455/Copper-Policy/tree/7986eb454933f41d16c52263414caa593a694aa2). To evaluate your own model, pass `--ckpt PATH` with the `.pt` path from `train_out/<run-name>/latest_checkpoint.json`.

| Benchmark | Local path to the published checkpoint |
| --- | --- |
| LIBERO / LIBERO-Plus | `pretrained_weights/copper_policy/libero/policy.pt` |
| RoboTwin | `pretrained_weights/copper_policy/robotwin/policy.pt` |

If you see a normalization error, check that the checkpoint includes statistics for actions, proprioception, and visual features. Evaluation reads these directly from the checkpoint.

### How do I resume an interrupted evaluation?

Rerun the original command with the arguments below. Replace `/path/to/run` with the original evaluation output directory.

| Benchmark | Arguments to append |
| --- | --- |
| LIBERO / LIBERO-Plus | `--out-dir /path/to/run --resume` |
| RoboTwin | `--out-dir /path/to/run --skip-completed` |

The launcher checks the checkpoint and settings against `evaluation_run.json`. Use a fresh directory if you change the checkpoint, task range, or scene configuration, or if an existing run lacks this file.

### Where do I find the success rate?

Open `summary.json` in the output directory, which defaults to `outputs/<benchmark>/<config>_YYYYMMDD_HHMMSS/`. The overall rate is total successes divided by total episodes.

| Benchmark | Field | Example |
| --- | --- | --- |
| LIBERO / LIBERO-Plus | `overall.success_rate` | `80.85` means 80.85% |
| RoboTwin | `overall_success_rate` | `0.7084` means 70.84% |

For LIBERO-Plus, `perturbation_stats` and `summary.csv` group the evaluated episodes across suites. A full run covers camera pose, initial robot state, language, lighting, background texture, sensor noise, and object layout. Check `suite_stats` for task and episode counts per suite.

## Evaluation settings

### What are the inference defaults?

| Benchmark | Seed | Denoising steps | Actions per plan |
| --- | ---: | ---: | ---: |
| LIBERO / LIBERO-Plus | 7 | 10 | 10 |
| RoboTwin | 0 | 10 | 24 |

Override these with `--seed`, `--num-inference-steps`, and `--replan-steps`. To debug LIBERO or LIBERO-Plus without compilation, append `-- --no-compile` at the end of the command.

LIBERO and LIBERO-Plus reset the action-noise generator to the selected seed at each replan. After warm-up, the policy has up to 400 steps for Spatial, Object, and Goal, and 700 for LIBERO-10.

### Does LIBERO change the wording of instructions?

By default, exact matches in the [instruction map](assets/libero_prompt_mapping.json) use the training wording. Unmatched instructions and LIBERO-Plus `_language_` perturbations keep the original text. Add `--description-source benchmark` to use the original wording throughout.

The policy applies its template and encodes the instruction with UMT5. It can reuse the encoding when replanning the same task.

### Why does RoboTwin run the expert first?

The expert checks that the scene is solvable. After a successful check, the policy runs on the same seed with scene information from the expert. Use `--skip-expert-check` only for debugging because it changes scene selection and instructions.

RoboTwin defaults to `demo_clean`, `seen` instructions, and two workers per GPU. For randomized scenes, add `--task-config demo_randomized` and use a separate output directory.

## Training data

### Where do I get the data and how much space do I need?

Use a dedicated, writable directory. The estimates cover default caches only. Allow extra space for raw data, weights, and training outputs.

| Dataset | Preparation | Root variable and default | Cache |
| --- | --- | --- | ---: |
| [LIBERO v2.1 (FastWAM)](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91) | `bash preprocess.sh` downloads missing v2.1 archives from the repository root | `DATASET_DIR` (`data/libero`) | ~240 GiB |
| [RoboTwin Clean v2.1](https://huggingface.co/datasets/Mark455/RoboTwin-Clean-LeRobot-v2.1/tree/a27f42a8d9f0d3359b96602ebc1348b8dc956c72) | Clean split exported from [hxma/RoboTwin-LeRobot-v3.0](https://huggingface.co/datasets/hxma/RoboTwin-LeRobot-v3.0) | `ROBOTWIN_DATASET_DIR` (`data/robotwin`) | ~559 GiB |

### How should I organize RoboTwin data?

Allow about 8 GB for the archive and another 8 GB for extraction. The archive contains only `data/`, `meta/` and `videos/`, including the original instructions and episode statistics. Preprocessing generates T5 embeddings and, by default, LMDB and V-JEPA caches.

The dataset root should contain 50 `<task>/aloha-agilex_clean_50/` directories, each with 50 episodes at 30 Hz. For LeRobot v2.1 data, follow the [README](README.md#robotwin-training).

For compatible v3.0 data, use a separate empty destination. This command converts and preprocesses the data. Re-encoding videos may change pixel values.

```bash
export ROBOTWIN_DATASET_DIR=/path/to/new-robotwin-v21
ROBOTWIN_V30_ROOT=/path/to/robotwin-v30 bash preprocess_robotwin.sh
```

### What if the visual cache is too large?

Set `export MODE=online` before both preprocessing and training. Training reads videos directly and computes V-JEPA features on the GPU. Preprocessing still produces text embeddings and action statistics. Results may differ slightly from cached training.

### What if text cache validation fails?

Encoding the same instructions again can produce slightly different BF16 embeddings. Preprocess in a fresh dataset directory to avoid mixing old and new embeddings.

## Training and logging

### Can I change the GPU count?

Training defaults to eight GPUs with 16 samples per GPU, for 15 epochs on LIBERO or 10 on RoboTwin. Set `NPROC_PER_NODE` when running `train.sh` to change the process count. This also changes the global batch size and steps per epoch.

### How do I reproduce the full LIBERO run?

Install MagickWand, then run `bash scripts/reproduce_libero.sh all`. This eight-GPU pipeline handles setup, preprocessing, and training, then runs one episode and a full evaluation on both LIBERO and LIBERO-Plus.

- Use an absolute path for a custom `DATASET_DIR`. Set `RAW_LIBERO` to copy the four raw suites from a separate source directory with rsync.
- Save the printed `RUN_NAME`. To resume evaluation, replace `your_run_name` in `RUN_NAME=your_run_name bash scripts/reproduce_libero.sh eval` with that name.
- The report is in `outputs/<run-name>/performance.json`. The script also attempts to sync evaluation results to SwanLab when enabled.

### How do I keep logs local?

Set `export ENABLE_SWANLAB=0` before setup and training. Training metrics are saved in `train_out/<run-name>/metrics.jsonl`.

SwanLab defaults to the `copper_opensource` project. Sign in after setup with `.venv-swanlab/bin/swanlab login`. Use `SWANLAB_PROJ_NAME` and `SWANLAB_WORKSPACE` to change the destination.

## Troubleshooting

### Why are dependencies missing after setup?

Rerun the [setup command](README.md#setup) for your benchmark. The scripts use Python 3.10.16, PyTorch 2.9.1+cu130, and cuDNN 9.15.1. Running `uv sync` alone can remove extra dependencies.

- **LIBERO / LIBERO-Plus** use `.venv291`. Plus also requires the system MagickWand library.
- **RoboTwin** uses `.venv291-robotwin`. Cached preprocessing and video recording require `ffmpeg` on `PATH`. Follow the [simulator instructions](README.md#robotwin) for Vulkan and the CUDA toolkit. The setup script downloads assets, builds cuRobo v0.7.8 as needed, and adjusts SAPIEN and MPLib in this environment.
