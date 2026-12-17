#!/usr/bin/env bash
# Run in the working qwen-grpo environment on the Linux target.
set -euo pipefail
umask 077
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
dest="$root/wheelhouse"
torch_file="torch-2.7.1+cu118-cp311-cp311-manylinux_2_28_x86_64.whl"
torch_hash="a596d91c747d1fa601724e85b9c8797c8d7c62140aa1acf245773e911254bc45"
pypi="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"

python -B - <<'PY'
from importlib.metadata import version
import platform
import sys

if (sys.platform, platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
    "linux", "x86_64", "cpython", (3, 11)
) or version("torch") != "2.7.1+cu118":
    sys.exit("Activate the verified Linux x86_64 CPython 3.11 / torch 2.7.1+cu118 environment.")
PY

mkdir -p -- "$dest" "$root/artifacts"
run=$(mktemp -d "$root/artifacts/wheel-prep.XXXXXX")
echo "Preparation log directory: $run"
df -h "$dest"
export PIP_CONFIG_FILE=/dev/null
pip=(python -B -m pip --isolated --disable-pip-version-check --no-cache-dir)
"${pip[@]}" list --format=freeze > "$run/installed-versions.txt"
shopt -s nullglob
# Seed the destination from the preceding tools-only download so pip can reuse those archives.
for wheel in "$root"/artifacts/tools-wheels.*/*.whl; do
    target="$dest/${wheel##*/}"
    if [[ ! -e $target ]]; then
        ln -- "$wheel" "$target" || cp -n -- "$wheel" "$target"
    fi
done

if [[ ! -f $dest/$torch_file ]]; then
    mirrors=(https://mirror.nju.edu.cn/pytorch/whl/cu118
             https://mirror.sjtu.edu.cn/pytorch-wheels/cu118)
    for mirror in "${mirrors[@]}"; do
        url="$mirror/${torch_file/+/%2B}#sha256=$torch_hash"
        printf '%s\n' "$url" >> "$run/torch-sources.txt"
        if "${pip[@]}" download --retries 1 --timeout 30 --no-index --no-deps \
                --only-binary=:all: --dest "$dest" "$url" 2>&1 | tee -a "$run/torch.log"; then
            break
        fi
    done
fi
if [[ ! -f $dest/$torch_file ]]; then
    printf 'Transfer the verified Linux wheel to %s/%s and rerun.\n' "$dest" "$torch_file" >&2
    exit 1
fi
# Also check files supplied by offline transfer or left from an earlier run.
(cd -- "$dest" && printf '%s  %s\n' "$torch_hash" "$torch_file" | sha256sum -c -)

# Pin torch to the verified local file. The remaining requirements, including torch's
# CUDA runtime dependencies, are resolved together against the installed versions.
"${pip[@]}" download --only-binary=:all: --index-url "$pypi" --find-links "$dest" \
    --dest "$dest" -c "$run/installed-versions.txt" -r "$root/requirements.in" \
    "$dest/$torch_file" 2>&1 | tee "$run/dependencies.log"

bash "$root/scripts/check_offline_wheels.sh"
