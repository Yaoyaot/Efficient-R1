#!/usr/bin/env bash
# Collect one local inventory, even when the training environment does not exist yet.
set -euo pipefail

usage() {
    echo "Usage: bash scripts/probe_env.sh [--output PATH]"
    echo "Default: artifacts/env_probe.txt in this project. Use a new path on each run."
}

root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
report="$root/artifacts/env_probe.txt"
case $# in
    0) ;;
    1)
        if [[ $1 == --help || $1 == -h ]]; then usage; exit 0; fi
        usage >&2; exit 2 ;;
    2)
        if [[ $1 != --output || -z $2 ]]; then usage >&2; exit 2; fi
        report=$2 ;;
    *) usage >&2; exit 2 ;;
esac

umask 077
mkdir -p -- "$(dirname -- "$report")" || exit 2
if [[ -e $report || -L $report ]]; then
    echo "Report path already exists. Choose a new --output path: $report" >&2
    exit 2
fi
# Hold a single exclusive output handle, including when two probes start together.
set -o noclobber
exec 3>"$report" || exit 2
set +o noclobber

required_issues=0
optional_issues=0
timeout_bin=$(type -P timeout || true)

run_command() {
    if [[ -n $timeout_bin ]]; then
        "$timeout_bin" -k 5s 30s "$@"
    else
        "$@"
    fi
}

check() {
    local importance=$1 label=$2 program=$3 code=0 status=OK executable
    shift 3
    printf '\n[%s] %s\n' "$label" "$importance"
    if executable=$(type -P -- "$program"); then
        printf 'executable=%s\n' "$executable"
        run_command "$executable" "$@" 2>&1 || code=$?
    else
        printf 'Command missing: %s\n' "$program"
        code=127
    fi
    if (( code != 0 )); then
        status=FAILED
        if (( code == 127 )); then status=MISSING; fi
        if [[ $importance == required ]]; then
            required_issues=$((required_issues + 1))
        else
            optional_issues=$((optional_issues + 1))
        fi
    fi
    printf 'check.%s=%s exit=%d\n' "$label" "$status" "$code"
}

collect() {
    local kernel name python_cmd=python3 conda_cmd=conda
    kernel=$(uname -s 2>/dev/null || echo unknown)
    printf 'Efficient-R1 environment inventory v1\nutc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf 'kernel=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$kernel" "${CUDA_VISIBLE_DEVICES-<unset>}"
    printf 'report_dir_writable=yes\nmirror_connectivity=UNTESTED\n'
    if [[ $kernel != Linux ]]; then
        echo 'Expected a Linux compute node.'
        required_issues=$((required_issues + 1))
    fi
    for name in HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy; do
        if [[ -n ${!name:-} ]]; then printf '%s=set (value omitted)\n' "$name"; fi
    done

    check required os uname -srm
    check optional distribution cat /etc/os-release
    check optional libc getconf GNU_LIBC_VERSION
    check required cpu lscpu
    check required ram free -h
    check required project_disk df -h "$root"
    check required gpu nvidia-smi
    check required topology nvidia-smi topo -m
    check required gpu_table nvidia-smi \
        --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,driver_version \
        --format=csv

    # Prefer the active Python 3, including one supplied by an activated environment.
    if type -P python >/dev/null; then
        if run_command python -B -c 'import sys; sys.exit(sys.version_info[0] != 3)' >/dev/null 2>&1; then
            python_cmd=python
        else
            check optional default_python python --version
        fi
    fi
    if [[ -x ${CONDA_EXE:-} ]]; then conda_cmd=$CONDA_EXE; fi
    check optional python "$python_cmd" --version
    check optional python_abi "$python_cmd" -B -c \
        'import sys, sysconfig; print(sys.executable, sysconfig.get_platform(), sysconfig.get_config_var("SOABI"))'
    check optional pip "$python_cmd" -B -m pip --version
    check optional conda "$conda_cmd" --version
    check optional toolkit nvcc --version
    check optional torch "$python_cmd" -B - <<'PY'
import inspect
import os
import sys
from importlib.util import find_spec

if find_spec("torch") is None:
    print("PyTorch is absent from this interpreter.")
    sys.exit(127)

import torch

print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", torch.version.cuda)
available = torch.cuda.is_available()
count = torch.cuda.device_count()
print("torch.cuda.is_available =", available)
print("torch.cuda.device_count =", count)
nccl_available = torch.distributed.is_available() and torch.distributed.is_nccl_available()
print("torch.distributed.nccl_available =", nccl_available)

mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
bf16 = getattr(torch.cuda, "is_bf16_supported", None)
if not available or count != 1 or not mask or "," in mask:
    print("torch.cuda.is_bf16_supported = SKIP (requires one explicitly visible CUDA device)")
elif bf16 is None or "including_emulation" not in inspect.signature(bf16).parameters:
    print("torch.cuda.is_bf16_supported = SKIP (native-only query unavailable in this torch)")
else:
    print("torch.cuda.is_bf16_supported (native, logical device 0) =", bf16(including_emulation=False))
PY
}

collect >&3
status=COLLECTED
if (( required_issues > 0 )); then status=PARTIAL; fi
printf '\nrequired_issues=%d\noptional_issues=%d\nprobe_status=%s\n' \
    "$required_issues" "$optional_issues" "$status" >&3
exec 3>&-
printf 'report=%s\nprobe_status=%s\n' "$report" "$status"
[[ $status == COLLECTED ]]
