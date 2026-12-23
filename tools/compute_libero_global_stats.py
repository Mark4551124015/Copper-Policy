"""Compute the action and proprio normalization using the trainer's v2.1 reader."""
import argparse
from pathlib import Path

from wan_va.dataset.lerobot_norm_stats import ensure_lerobot_v21_norm_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    print(ensure_lerobot_v21_norm_stats(args.dataset_root))


if __name__ == "__main__":
    main()
