#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/file-lines
got="$(build/file-lines sample.txt)"
[ "$got" = "3 lines, 7 words, 35 characters" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: file-lines"
