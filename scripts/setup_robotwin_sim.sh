#!/usr/bin/env bash
set -Eeuo pipefail
BENCHMARK=robotwin
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
sim="${ROBOTWIN_ROOT:-$ROOT/third_party/RoboTwin}"
[[ -f "$sim/script/eval_policy.py" && -f "$sim/script/update_embodiment_config_path.py" ]] || {
    echo "Set ROBOTWIN_ROOT to the RoboTwin 2.0 checkout with the script/ evaluation API." >&2
    exit 2
}
sim="$(cd "$sim" && pwd)"
export ROBOTWIN_ROOT="$sim"
if ! "$PYTHON" -c 'import curobo' 2>/dev/null; then
    : "${CUDA_HOME:?Set CUDA_HOME to a CUDA 13.0 toolkit with nvcc to compile cuRobo}"
    export PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
    export MAX_JOBS="${MAX_JOBS:-4}" SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8
    mkdir -p "$ROOT/third_party"
    curobo="$ROOT/third_party/curobo"
    if [[ ! -d "$curobo/.git" ]]; then
        git clone --depth 1 --branch v0.7.8 https://github.com/NVlabs/curobo.git "$curobo"
    fi
    [[ "$(git -C "$curobo" rev-parse HEAD)" == d64c4b005459db10c5dd867d8b30a87d5bda9bdb ]]
    uv pip install --python "$PYTHON" --no-build-isolation --no-deps "$curobo"
fi
# Match the SAPIEN/MPLib adjustments used by the reference simulator.
"$PYTHON" - <<'PYTHON_CODE'
from importlib.metadata import distribution
from pathlib import Path
import re

sapien = Path(distribution("sapien").locate_file("sapien/wrapper/urdf_loader.py"))
original = sapien.read_text()
updated = re.sub(r'("r")(\))( as)', r'\1, encoding="utf-8") as', original)
if updated != original:
    sapien.write_text(updated)

mplib = Path(distribution("mplib").locate_file("mplib/planner.py"))
original = mplib.read_text()
old = "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:"
new = "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"
if old in original:
    mplib.write_text(original.replace(old, new))
elif new not in original:
    raise RuntimeError("Cannot patch mplib/planner.py for RoboTwin. Check that mplib==0.2.1 is installed.")
PYTHON_CODE

(
    cd "$sim/assets"
    "$PYTHON" _download.py
    for archive in background_texture.zip embodiments.zip objects.zip; do
        unzip -nq "$archive"
    done
    cd "$sim"
    "$PYTHON" script/update_embodiment_config_path.py
)
