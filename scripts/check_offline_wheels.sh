#!/usr/bin/env bash
# Run with the target interpreter active. Extra arguments are local wheel directories.
set -euo pipefail
umask 077
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
shopt -s nullglob
sources=("$root"/artifacts/tools-wheels.*/)
if [[ -d $root/wheelhouse ]]; then sources+=("$root/wheelhouse"); fi
sources+=("$@")
links=()
for dir in "${sources[@]}"; do
    if [[ ! -d $dir ]]; then
        printf 'Wheel directory not found: %s\n' "$dir" >&2
        exit 2
    fi
    links+=(--find-links "$(CDPATH= cd -- "$dir" && pwd -P)")
done

mkdir -p -- "$root/artifacts"
audit=$(mktemp -d "$root/artifacts/offline-check.XXXXXX")
printf 'Audit directory: %s\n' "$audit"
# Version constraints keep the resolver on versions from the working server environment.
export PIP_CONFIG_FILE=/dev/null
pip=(python -B -m pip --isolated --disable-pip-version-check --no-cache-dir)
"${pip[@]}" list --format=freeze > "$audit/installed-versions.txt"
if (( ${#links[@]} == 0 )); then
    echo 'No local wheel directories found. Pass a directory containing .whl files.' >&2
    exit 2
fi

# Ignore installed packages to test the wheel collection without changing this environment.
"${pip[@]}" install --dry-run --ignore-installed --no-index --only-binary=:all: \
        "${links[@]}" -c "$audit/installed-versions.txt" -r "$root/requirements.in" \
        --report "$audit/resolution.json" > "$audit/pip.log" 2>&1 || {
    code=$?
    tail -n 8 "$audit/pip.log" >&2
    echo 'offline_resolution=FAILED' >&2
    exit "$code"
}

# Hash exactly the wheels selected by the resolver, including transitive dependencies.
python -B - "$audit" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

audit = Path(sys.argv[1])
report = json.loads((audit / "resolution.json").read_text(encoding="utf-8"))
hashes = {}
for item in report["install"]:
    source = urlsplit(item["download_info"]["url"])
    if source.scheme != "file" or source.netloc not in ("", "localhost"):
        raise SystemExit("Expected a local wheel for " + item["metadata"]["name"])
    wheel = Path(url2pathname(source.path))
    digest = hashlib.sha256()
    with wheel.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    hashes[str(wheel)] = digest.hexdigest()
(audit / "wheel-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
print("Selected wheels:", len(hashes))
PY
echo 'offline_resolution=PASS'
