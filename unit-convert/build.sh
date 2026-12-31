#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
export VX_STD_PATH="$VX_HOME/stdlib/std:$VX_HOME/stdlib:src"
mkdir -p build
"$VX_HOME/bin/vxc" --action emit-exe src/main.vx -o build/unit-convert
got="$(build/unit-convert km 10)"
[ "$got" = "10 km = 6.21371 miles" ] || { echo "FAIL: $got" >&2; exit 1; }
got="$(build/unit-convert kg 2)"
[ "$got" = "2 kg = 4.40924 pounds" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: unit-convert"
