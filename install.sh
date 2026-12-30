#!/usr/bin/env bash
# Install RGB MoCap Live on Linux x86-64 (NVIDIA GPU + driver required).
# Windows users: run install.cmd instead.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
bash tools/git_bootstrap.sh "$@"
status=$?
if [[ $status -ne 0 ]]; then
  echo "Installation failed. See the message above; rerun install.sh to retry." >&2
fi
exit $status
