"""Fetch only the pretrained components needed by a pipeline stage."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
DINO_REPO = "facebook/dinov2-with-registers-large"
DINO_REVISION = "cb41b68"
WEIGHTS = Path("pretrained_weights")


POLICY_REVISION = "7986eb454933f41d16c52263414caa593a694aa2"
POLICY_SHA256 = {
    "libero": "aabb88829dbbe6d89b65033951de4c017c4b0fa43de4cab0341a91ce45cd8da7",
    "robotwin": "325898b9501fe057fd5c440e64b471bdb025b061d8472ddce4ece8075ba61115",
}
PREVIOUS_POLICY_SHA256 = {
    "libero": "0664cb8ea306ad9d0f282199055dc19b64d0af5c4e1dddc590ec7c3a72bc71e1",
    "robotwin": "9ec2a48e21a19e674bc7ac940038f8c6dbcb6eb4e67b4c91450cadb09dc2b8e2",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_policy(benchmark):
    root = WEIGHTS / "copper_policy"
    filename = f"{benchmark}/policy.pt"
    path = root / filename
    expected = POLICY_SHA256[benchmark]
    current = file_sha256(path) if path.is_file() else None
    if current not in (None, expected, PREVIOUS_POLICY_SHA256[benchmark]):
        raise ValueError(f"Unrecognized checkpoint at {path}. Move it before using --public "
                         "or pass its path via --ckpt to evaluate it directly.")
    if current != expected:
        # Keep an existing policy usable until the new download passes verification.
        staging = root / ".downloads" / POLICY_REVISION
        snapshot_download(
            "Mark455/Copper-Policy", revision=POLICY_REVISION, local_dir=staging,
            allow_patterns=["config.json", filename], token=False,
        )
        config = json.loads((staging / "config.json").read_text())
        spec = config["checkpoints"][benchmark]
        if spec["file"] != filename or spec["sha256"] != expected:
            raise ValueError(f"Unexpected {benchmark} policy in config.json")
        candidate = staging / filename
        if candidate.stat().st_size != spec["bytes"]:
            raise ValueError(f"Unexpected size for {candidate}")
        if file_sha256(candidate) != expected:
            raise ValueError(f"SHA-256 mismatch for {candidate}")
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate.replace(path)
    print(f"Verified {path}")


def has_safetensors(folder, stem):
    if (folder / f"{stem}.safetensors").is_file():
        return True
    index = folder / f"{stem}.safetensors.index.json"
    if not index.is_file():
        return False
    shards = set(json.loads(index.read_text())["weight_map"].values())
    return bool(shards) and all((folder / name).is_file() for name in shards)


def prepare_text():
    folder = WEIGHTS / "WAN22"
    tokenizer = folder / "tokenizer"
    encoder = folder / "text_encoder"
    if ((tokenizer / "tokenizer_config.json").is_file()
        and any((tokenizer / name).is_file() for name in ("tokenizer.json", "spiece.model"))
        and (encoder / "config.json").is_file()
        and has_safetensors(encoder, "model")
    ):
        return
    snapshot_download(
        WAN_REPO,
        revision=WAN_REVISION,
        local_dir=folder,
        allow_patterns=["tokenizer/*", "text_encoder/config.json", "text_encoder/*.safetensors*"],
    )


def prepare_transformer():
    folder = WEIGHTS / "WAN22"
    if has_safetensors(folder / "transformer", "diffusion_pytorch_model"):
        return
    snapshot_download(
        WAN_REPO,
        revision=WAN_REVISION,
        local_dir=folder,
        allow_patterns=["transformer/config.json", "transformer/*.safetensors*"],
    )


def prepare_dino():
    folder = WEIGHTS / "dinov2-with-registers-large"
    if (folder / "config.json").is_file() and has_safetensors(folder, "model"):
        return
    snapshot_download(
        DINO_REPO,
        revision=DINO_REVISION,
        local_dir=folder,
        allow_patterns=["config.json", "model.safetensors"],
    )


def prepare_vjepa():
    import torch
    from wan_va.modules.vjepa_hub import load_vjepa_model, resolve_local_vjepa_repo

    # Populate the Hub cache before spawning workers so only one process can
    # download the code and checkpoint. Honor an explicit local Hub checkout.
    weight = Path(torch.hub.get_dir()) / "checkpoints/vjepa2_1_vitl_dist_vitG_384.pt"
    # The pinned Hub entry uses a local server. Seed its cache from the
    # public checkpoint URL in the same revision's README.
    if weight.is_file() and resolve_local_vjepa_repo():
        return
    if not weight.is_file():
        weight.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://dl.fbaipublicfiles.com/vjepa2/{weight.name}", str(weight)
        )
    load_vjepa_model("vjepa2_1_vit_large_384")


def main():
    actions = {"text": prepare_text, "wan": prepare_transformer, "dino": prepare_dino, "vjepa": prepare_vjepa}
    actions.update({"libero-policy": lambda: prepare_policy("libero"),
                    "robotwin-policy": lambda: prepare_policy("robotwin")})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", choices=actions.keys(), nargs="+")
    args = parser.parse_args()
    for component in args.components:
        actions[component]()


if __name__ == "__main__":
    main()
