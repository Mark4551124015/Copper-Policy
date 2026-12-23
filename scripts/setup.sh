#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# Keep the optional tracker separate from the locked training environment.
if [[ "${ENABLE_SWANLAB:-1}" == 1 && -z "${SWANLAB_PYTHON:-}" ]]; then
    uv venv --python 3.10.16 --allow-existing "$ROOT/.venv-swanlab"
    uv pip install --python "$ROOT/.venv-swanlab/bin/python" "swanlab==0.10.4"
fi
if [[ "${BENCHMARK:-}" == robotwin || ( -z "${BENCHMARK:-}" && "${CONFIG_NAME:-}" == iclr_robotwin_base ) ]]; then
    export UV_PROJECT_ENVIRONMENT="$ROOT/.venv291-robotwin"
    uv venv --python 3.10.16 --allow-existing "$UV_PROJECT_ENVIRONMENT"
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -r robotwin-requirements.txt
    "$UV_PROJECT_ENVIRONMENT/bin/python" -m tools.check_runtime --cpu
    exit 0
fi
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv291"
uv sync --frozen --python 3.10.16
# The validated LeRobot v2.1 reader was installed over the CUDA lock without
# resolving its older Torch requirements against this environment.
# The extra pins (e.g. xxhash) override constraints from pyproject.toml.
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-config --no-deps -r training-extra-requirements.txt
"$UV_PROJECT_ENVIRONMENT/bin/python" -m tools.check_runtime --cpu
