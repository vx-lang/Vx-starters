#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
mkdir -p build
"$VX_HOME/bin/vxc" --action emit-exe src/main.vx -o build/place-and-transfer
got="$(build/place-and-transfer)"
[ "$got" = "2" ] || { echo "FAIL: $got" >&2; exit 1; }
if "$VX_HOME/bin/vxc" -a print-ast src/missing.vx >build/missing.txt 2>&1; then
  echo "FAIL: missing transfer was accepted" >&2
  exit 1
fi
grep -q E6003 build/missing.txt
echo "ok: place-and-transfer"
