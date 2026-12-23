"""
Extract T5 text embeddings for unique task texts in LeRobot datasets.

Stores ONE .pt file per unique task text (keyed by stable prompt hash), not per episode.
This reduces storage ~50x compared to per-episode files.

Usage:
    python tools/preprocess_text_emb.py \
        --dataset_dir lerobot/datasets_libero/ \
        --model_id /path/to/Wan2.2-TI2V-5B-Diffusers \
        --text_emb_subdir text_emb/T5

Output layout (per dataset):
    {dataset_root}/text_emb/T5/
        6d5f....pt
        a18c....pt
        index.json
    {dataset_dir}/empty_emb.pt   (shared CFG null embedding)
"""

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, UMT5EncoderModel
from tqdm import tqdm

try:
    import ftfy as _ftfy
except ImportError:
    _ftfy = None


# ── text helpers (must match lerobot_ours_dataset._text_to_slug exactly) ────

FASTWAM_INSTRUCTION_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
TEXT_EMB_INDEX_FILENAME = "index.json"
DATASET_VARIANT_ALIASES = {
    "mix": "mix",
    "mixed": "mix",
    "all": "mix",
    "both": "mix",
    "clean": "clean",
    "rand": "randomized",
    "random": "randomized",
    "randomized": "randomized",
}

def _prompt_clean(text: str) -> str:
    if _ftfy is not None:
        text = _ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def _text_to_slug(text: str) -> str:
    text = _prompt_clean(text)
    if not text:
        return "empty"
    text = text.replace(" ", "_")
    text = re.sub(r"[^\w\-]", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "empty"


def _text_to_hash(text: str) -> str:
    text = _prompt_clean(text)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _apply_instruction_template(task_text: str, instruction_template: str | None) -> str:
    text = _prompt_clean(task_text or "")
    if not instruction_template:
        return text
    return instruction_template.format(task=text)


# ── dataset discovery ────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def discover_datasets(root: str) -> list[str]:
    root_path = Path(root).expanduser().resolve()
    if (root_path / "meta" / "info.json").is_file():
        return [str(root_path)]
    dirs = []
    for p in root_path.rglob("info.json"):
        if p.parent.name == "meta":
            dirs.append(str(p.parent.parent.resolve()))
    return sorted(set(dirs))


def _normalize_dataset_variant(value: str) -> str:
    return DATASET_VARIANT_ALIASES[str(value or "mix").strip().lower()]


def _dataset_dir_matches_variant(dataset_dir: str, variant: str) -> bool:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return True
    lowered = Path(dataset_dir).name.lower()
    if normalized == "clean":
        return "clean" in lowered
    return "randomized" in lowered or "random" in lowered


def filter_dataset_dirs_by_variant(dataset_dirs: list[str], variant: str) -> list[str]:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return dataset_dirs
    selected = [dataset_dir for dataset_dir in dataset_dirs if _dataset_dir_matches_variant(dataset_dir, normalized)]
    if not selected:
        raise ValueError(f"dataset_variant={normalized!r} matched no datasets under the provided root.")
    return selected


def _load_tasks_from_tasks_parquet(tasks_path: Path) -> set[str]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Reading LeRobot v3 tasks.parquet requires pandas. "
            "Install pandas or provide legacy meta/episodes.jsonl."
        ) from exc

    df = pd.read_parquet(tasks_path)
    tasks: set[str] = set()
    for value in df.index.tolist():
        if isinstance(value, str) and value.strip():
            tasks.add(value.strip())
    for value in df.to_numpy().reshape(-1).tolist():
        if isinstance(value, str) and value.strip():
            tasks.add(value.strip())
    return tasks


def collect_tasks_per_dataset(dataset_dirs: list[str]) -> dict[str, set[str]]:
    """Returns {dataset_dir: set of raw task text strings}."""
    result: dict[str, set[str]] = {}
    for d in dataset_dirs:
        eps_path = Path(d) / "meta" / "episodes.jsonl"
        tasks_path = Path(d) / "meta" / "tasks.parquet"
        tasks: set[str] = set()
        if eps_path.exists():
            episodes = load_jsonl(eps_path)
            for ep in episodes:
                for t in (ep.get("tasks") or []):
                    if t and str(t).strip():
                        tasks.add(str(t).strip())
        elif tasks_path.exists():
            tasks = _load_tasks_from_tasks_parquet(tasks_path)
        result[d] = tasks
    return result


# ── T5 encoding ──────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_text(
    text: str,
    tokenizer,
    encoder,
    device: str,
    max_length: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Returns [max_length, D] tensor, zero-padded past real tokens. Matches eval."""
    text = _prompt_clean(text)
    inputs = tokenizer(
        [text],
        padding="max_length",
        max_length=max_length,
        truncation=False,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids = inputs.input_ids.to(device)
    mask = inputs.attention_mask.to(device)
    seq_len = int(mask[0].gt(0).sum().item())
    embeds = encoder(ids, attention_mask=mask).last_hidden_state[0]  # [L, D]
    embeds = embeds[:seq_len]
    if seq_len < max_length:
        pad = torch.zeros(max_length - seq_len, embeds.shape[1], dtype=embeds.dtype, device=device)
        embeds = torch.cat([embeds, pad], dim=0)
    return embeds.to(dtype=dtype).cpu()  # [max_length, D]


def count_text_tokens(text: str, tokenizer) -> int:
    text = _prompt_clean(text)
    inputs = tokenizer(
        [text],
        padding=False,
        truncation=False,
        add_special_tokens=True,
        return_attention_mask=False,
        return_tensors="pt",
    )
    return int(inputs.input_ids.shape[1])


def validate_prompt_lengths(text_to_prompt: dict[str, str], tokenizer, max_length: int) -> None:
    token_lengths = [
        (raw_text, count_text_tokens(prompt, tokenizer), prompt)
        for raw_text, prompt in text_to_prompt.items()
    ]
    longest = max(token_lengths, key=lambda item: item[1], default=("", 0, ""))
    print(
        f"Prompt token stats: unique={len(token_lengths)}, "
        f"max={longest[1]} raw={longest[0]!r}"
    )
    too_long: list[tuple[str, int, str]] = []
    for raw_text, token_len, prompt in sorted(token_lengths, key=lambda item: item[0]):
        if token_len > max_length:
            too_long.append((raw_text, token_len, prompt))
    if too_long:
        lines = [
            f"{len(too_long)} prompt(s) exceed --max_length={max_length}. "
            "Refusing to truncate implicitly:"
        ]
        for raw_text, token_len, prompt in too_long[:10]:
            lines.append(
                f"  tokens={token_len} raw={raw_text!r} prompt={prompt!r}"
            )
        if len(too_long) > 10:
            lines.append(f"  ... and {len(too_long) - 10} more")
        raise ValueError("\n".join(lines))


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Extract T5 text embeddings per unique task.")
    p.add_argument("--dataset_dir", required=True,
                   help="Root of one or more LeRobot datasets.")
    p.add_argument("--model_id",
                   default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                   help="Wan2.2 model dir (local path or HF id) — must contain tokenizer/ and text_encoder/.")
    p.add_argument("--text_emb_subdir", default="text_emb/T5",
                   help="Subdirectory inside each dataset root where embeddings are written.")
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--empty-length", type=int, help="Separate length for the shared empty_emb.pt.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument(
        "--dataset_variant",
        default="mix",
        choices=["mix", "clean", "randomized"],
        help="Filter multi-level dataset roots by variant directory keyword.",
    )
    p.add_argument("--overwrite", action="store_true",
                   help="Re-encode and overwrite existing .pt files.")
    p.add_argument(
        "--instruction-template",
        default=FASTWAM_INSTRUCTION_TEMPLATE,
        help=(
            "Template applied to each task text before encoding/sluggifying. "
            "Use empty string to disable."
        ),
    )
    return p.parse_args()


def check_existing(path: Path, expected: torch.Tensor) -> None:
    if not path.exists():
        return
    current = torch.load(path, map_location="cpu", weights_only=True)
    if (not torch.is_tensor(current) or current.dtype != expected.dtype
            or not torch.equal(current.view(torch.uint8), expected.view(torch.uint8))):
        raise ValueError(
            f"Existing embedding differs from the new encoding: {path}. "
            "Use a fresh dataset directory or explicitly re-encode with --overwrite."
        )


def main():
    args = parse_args()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    # 1. Discover all datasets
    dataset_dirs = discover_datasets(args.dataset_dir)
    dataset_dirs = filter_dataset_dirs_by_variant(dataset_dirs, args.dataset_variant)
    print(f"Found {len(dataset_dirs)} dataset(s):")
    for d in dataset_dirs:
        print(f"  {d}")

    instruction_template = str(args.instruction_template)
    if instruction_template == "":
        instruction_template = None
    print(f"Instruction template: {instruction_template!r}")

    # 2. Collect unique tasks across all datasets
    dataset_tasks = collect_tasks_per_dataset(dataset_dirs)
    all_unique_texts: set[str] = {""}  # always include empty
    for tasks in dataset_tasks.values():
        all_unique_texts |= tasks

    text_to_prompt: dict[str, str] = {
        t: ("" if t == "" else _apply_instruction_template(t, instruction_template))
        for t in all_unique_texts
    }
    all_prompt_hashes: dict[str, str] = {t: _text_to_hash(text_to_prompt[t]) for t in all_unique_texts}
    hash_to_prompts: dict[str, list[str]] = {}
    for text, prompt in text_to_prompt.items():
        hash_to_prompts.setdefault(all_prompt_hashes[text], []).append(prompt)
    collisions = {digest: prompts for digest, prompts in hash_to_prompts.items() if len(set(prompts)) > 1}
    if collisions:
        raise ValueError(f"Hash collision detected in text embedding filenames: {collisions}")

    print(f"\nUnique task texts: {len(all_unique_texts)}")
    for text in sorted(all_unique_texts):
        prompt = text_to_prompt[text]
        print(f"  [{all_prompt_hashes[text]}]  ← raw='{text}' | prompt='{prompt}'")

    # 3. Load T5 encoder
    print(f"\nLoading T5 from {args.model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    validate_prompt_lengths(text_to_prompt, tokenizer, args.max_length)
    encoder = UMT5EncoderModel.from_pretrained(
        args.model_id, subfolder="text_encoder", torch_dtype=dtype
    ).to(args.device).eval()

    # 4. Encode all unique texts (deduplicated)
    hash_to_emb: dict[str, torch.Tensor] = {}
    for text in tqdm(sorted(all_unique_texts), desc="encoding"):
        digest = all_prompt_hashes[text]
        if digest not in hash_to_emb:
            hash_to_emb[digest] = encode_text(text_to_prompt[text], tokenizer, encoder, args.device, args.max_length, dtype)

    shared_empty = hash_to_emb[all_prompt_hashes[""]]
    if args.empty_length is not None and args.empty_length != args.max_length:
        shared_empty = encode_text("", tokenizer, encoder, args.device, args.empty_length, dtype)
    empty_emb_path = Path(args.dataset_dir).expanduser().resolve() / "empty_emb.pt"
    # Check the entire run before writing any indexes or mixing different caches.
    if not args.overwrite:
        check_existing(empty_emb_path, shared_empty)
        for dataset_dir, tasks in dataset_tasks.items():
            for text in tasks | {""}:
                digest = all_prompt_hashes[text]
                check_existing(Path(dataset_dir) / args.text_emb_subdir / f"{digest}.pt", hash_to_emb[digest])

    # 5. Write per-dataset
    for dataset_dir in dataset_dirs:
        out_dir = Path(dataset_dir) / args.text_emb_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "instruction_template.txt").write_text(
            "" if instruction_template is None else instruction_template,
            encoding="utf-8",
        )

        dataset_raw_texts = set(dataset_tasks[dataset_dir])
        dataset_raw_texts.add("")  # always write empty per dataset
        index_entries = []
        for raw_text in sorted(dataset_raw_texts):
            prompt_text = text_to_prompt[raw_text]
            digest = all_prompt_hashes[raw_text]
            index_entries.append(
                {
                    "raw_text": raw_text,
                    "prompt_text": prompt_text,
                    "file": f"{digest}.pt",
                    "sha1": digest,
                }
            )

        saved = skipped = 0
        for entry in index_entries:
            out_file = out_dir / entry["file"]
            if out_file.exists() and not args.overwrite:
                skipped += 1
                continue
            torch.save(hash_to_emb[entry["sha1"]], out_file)
            saved += 1

        index_path = out_dir / TEXT_EMB_INDEX_FILENAME
        index_payload = {
            "version": 2,
            "key_type": "sha1_prompt_text",
            "instruction_template": "" if instruction_template is None else instruction_template,
            "entries": index_entries,
        }
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(index_payload, f, ensure_ascii=False, indent=2)

        print(
            f"  {Path(dataset_dir).name}: saved={saved}, skipped={skipped}, "
            f"indexed={len(index_entries)} → {out_dir}"
        )

    # 6. Write shared empty_emb.pt at the top-level dataset_path (for config.empty_emb_path)
    if not empty_emb_path.exists() or args.overwrite:
        torch.save(shared_empty, empty_emb_path)
        print(f"\nSaved shared empty_emb.pt → {empty_emb_path}")
    else:
        print(f"\nSkipped existing empty_emb.pt → {empty_emb_path}")


if __name__ == "__main__":
    main()
