#!/usr/bin/env bash
# Start RGB MoCap Live from its private Linux installation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python=""
for candidate in runtime/bin/python3 runtime/bin/python3.10 runtime/python.exe; do
  if [[ -f "$candidate" ]]; then python="$candidate"; break; fi
done
if [[ -z "$python" ]]; then
  echo "RGB MoCap Live is not installed. Run ./install.sh first." >&2
  exit 1
fi
exec "$python" -I -X utf8 -u -B launch_live.py "$@"
