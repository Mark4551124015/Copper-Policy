#!/usr/bin/env bash
# Source after runtime.sh to configure the upstream simulator without touching ~/.libero.
LIBERO_SOURCE="${LIBERO_SOURCE:-$ROOT/third_party/LIBERO}"
if [[ ! -d "$LIBERO_SOURCE/libero/libero/assets" ]]; then
    mkdir -p "$(dirname "$LIBERO_SOURCE")"
    stage="$(mktemp -d "$(dirname "$LIBERO_SOURCE")/.libero-XXXXXX")"
    git -C "$stage" init --quiet
    git -C "$stage" fetch --quiet --depth 1 \
        https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
    git -C "$stage" checkout --quiet --detach FETCH_HEAD
    mv -T "$stage" "$LIBERO_SOURCE"
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$PYTHONPATH:$(cd "$LIBERO_SOURCE" && pwd)"
"$PYTHON" - "$LIBERO_SOURCE" <<'PY'
import os
from pathlib import Path
import sys
import yaml

source = Path(sys.argv[1]).resolve() / "libero/libero"
config = Path(os.environ["LIBERO_CONFIG_PATH"])
config.mkdir(parents=True, exist_ok=True)
paths = {
    "benchmark_root": source,
    "bddl_files": source / "bddl_files",
    "init_states": source / "init_files",
    "assets": source / "assets",
    "datasets": Path(os.environ["DATASET_DIR"]).resolve(),
}
(config / "config.yaml").write_text(yaml.safe_dump({name: str(path) for name, path in paths.items()}))
PY
