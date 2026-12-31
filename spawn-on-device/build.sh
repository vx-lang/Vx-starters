#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
mkdir -p build
"$VX_HOME/bin/vxc" --action emit-exe src/main.vx -o build/spawn-on-device
got="$(build/spawn-on-device)"
[ "$got" = "7" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: spawn-on-device"
