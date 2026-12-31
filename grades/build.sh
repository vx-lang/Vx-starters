#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/grades
got="$(build/grades 95)"
[ "$got" = "95 -> A" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: grades"
