#!/usr/bin/env bash
set -Eeuo pipefail
BENCHMARK=libero
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
plus="${LIBERO_SOURCE:-$ROOT/third_party/LIBERO-plus}"
if [[ -d "$plus/libero/libero/assets/new_objects" && -d "$plus/libero/libero/assets/scenes" ]]; then
    exit 0
fi
revision=4976dc30028e805ff8094b55501d532c48fec182
if [[ ! -d "$plus/.git" ]]; then
    git init -q "$plus"
fi
if [[ "$(git -C "$plus" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
    if git -C "$plus" rev-parse --verify HEAD >/dev/null 2>&1; then
        echo "Unexpected LIBERO-Plus revision in $plus" >&2; exit 1
    fi
    git -C "$plus" fetch --depth 1 https://github.com/sylvestf/LIBERO-plus.git "$revision"
    git -C "$plus" checkout --detach FETCH_HEAD
fi
assets="$plus/libero/libero/assets"
if [[ ! -d "$assets" ]]; then
    hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir "$plus"
    unpack="$(mktemp -d "$plus/.extract-XXXXXX")"
    unzip -q "$plus/assets.zip" -d "$unpack"
    mapfile -t found < <(find "$unpack" -type d -name assets)
    [[ ${#found[@]} == 1 && -d "${found[0]}/new_objects" ]]
    mv -T "${found[0]}" "$assets"
fi
[[ -d "$assets/scenes" && -d "$assets/new_objects" ]]
