#!/usr/bin/env bash
# Linux bootstrap for the managed RGB MoCap Live runtimes.
# Mirrors tools/git_bootstrap.ps1: pinned uv, private CPython, then the
# managed installer. Windows keeps its audited wheel locks; Linux builds
# the same runtime layout from the readable pins in requirements/.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
setup="$root/.setup"
resources="$setup/bootstrap-git"
mkdir -p "$resources"

uv_version="$(python3 -c "import json;print(json.load(open('$root/installer/runtime-lock.json'))['uv_version'])")"
uv="$resources/uv"
# SHA-256 of the official uv x86_64-unknown-linux-gnu tarball, computed
# from the same pinned release the Windows bootstrap uses.
uv_sha256="eadd9d27c134ab5ad1ffd4473b97a741407f3ea238288f03121fc4deddf90220"

sha256() { sha256sum "$1" | cut -d' ' -f1; }

if [[ ! -f "$uv" || "$(sha256 "$uv")" != "$uv_sha256" ]]; then
  stage="$(mktemp -d "$resources/uv-stage-XXXXXX")"
  trap 'rm -rf "$stage"' EXIT
  echo "Downloading the verified uv bootstrap $uv_version..."
  curl -fsSL -o "$stage/uv.tar.gz" \
    "https://releases.astral.sh/github/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
  if [[ "$(sha256 "$stage/uv.tar.gz")" != "$uv_sha256" ]]; then
    echo "The downloaded uv archive does not match the pinned SHA-256. Retry installation." >&2
    exit 1
  fi
  tar -xzf "$stage/uv.tar.gz" -C "$stage"
  install -m 0755 "$stage"/uv-x86_64-unknown-linux-gnu/uv "$uv"
fi

python_dir="$setup/python"
export UV_PYTHON_INSTALL_DIR="$python_dir"
export UV_CACHE_DIR="$setup/uv-cache"
export UV_PYTHON_NO_REGISTRY=1
export UV_NO_CONFIG=1
export PYTHONUTF8=1

"$uv" python install 3.10.22 --install-dir "$python_dir" --no-bin --no-registry --no-config --cache-dir "$UV_CACHE_DIR"
python="$python_dir/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"
exec "$python" -I -X utf8 -B "$root/tools/git_managed_install.py" --linux "$@"
