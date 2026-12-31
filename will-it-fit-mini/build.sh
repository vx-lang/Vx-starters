#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
FLEET="$VX_HOME/fleet"
mkdir -p build
if ! "$VX_HOME/bin/vxc" --machine "$FLEET/a100-40.vx" --host default -a print-ast src/main.vx >build/a100.txt 2>&1; then
  echo "FAIL: A100 refused the program" >&2
  exit 1
fi
if "$VX_HOME/bin/vxc" --machine "$FLEET/h100-sxm.vx" --host default -a print-ast src/main.vx >build/h100.txt 2>&1; then
  echo "FAIL: H100 accepted the program" >&2
  exit 1
fi
grep -q E6026 build/h100.txt
echo "ok: will-it-fit-mini"
