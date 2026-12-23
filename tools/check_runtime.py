import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description="Check the COPPER 291 runtime")
    parser.add_argument("--cpu", action="store_true", help="Check installs without requiring a GPU")
    args = parser.parse_args()
    runtime = (torch.__version__, torch.version.cuda, torch.backends.cudnn.version())
    if runtime != ("2.9.1+cu130", "13.0", 91501):
        raise SystemExit(f"Expected PyTorch 2.9.1+cu130 / CUDA 13.0 / cuDNN 91501, got {runtime}")
    import av
    import cv2
    import lmdb
    import thop
    import timm
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)):
        raise SystemExit("A visible CUDA GPU with native BF16 support is required")
    print(f"PyTorch {runtime[0]}, CUDA {runtime[1]}, cuDNN {runtime[2]}")


if __name__ == "__main__":
    main()
