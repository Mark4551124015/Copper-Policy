from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch


_VJEPA_REVISION = "204698b45b3712590f06245fbfba32d3be539812"
_DEFAULT_VJEPA_REPO = f"facebookresearch/vjepa2:{_VJEPA_REVISION}"
_DEFAULT_VJEPA_CACHE_DIRNAME = f"facebookresearch_vjepa2_{_VJEPA_REVISION}"


def _candidate_local_repo_paths() -> tuple[Path, ...]:
    paths: list[Path] = []

    env_override = os.environ.get("VJEPA2_HUB_DIR")
    if env_override:
        paths.append(Path(env_override).expanduser())

    try:
        torch_hub_dir = Path(torch.hub.get_dir()).expanduser()
        paths.append(torch_hub_dir / _DEFAULT_VJEPA_CACHE_DIRNAME)
    except Exception:
        pass

    paths.append(Path.home() / ".cache" / "torch" / "hub" / _DEFAULT_VJEPA_CACHE_DIRNAME)

    deduped: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return tuple(deduped)


def resolve_local_vjepa_repo() -> Optional[Path]:
    for repo_path in _candidate_local_repo_paths():
        if repo_path.is_dir() and (repo_path / "hubconf.py").is_file():
            return repo_path
    return None


def load_vjepa_model(model_name: str):
    local_repo = resolve_local_vjepa_repo()
    if local_repo is not None:
        return torch.hub.load(str(local_repo), model_name, source="local")
    return torch.hub.load(_DEFAULT_VJEPA_REPO, model_name, trust_repo=True, skip_validation=True)


__all__ = ["load_vjepa_model", "resolve_local_vjepa_repo"]
