#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/temperature
build/temperature > build/out.txt
cat > build/want.txt <<'WANT'
0 C = 32 F
20 C = 68 F
37 C = 98.6 F
100 C = 212 F
WANT
if ! diff -u build/want.txt build/out.txt; then
  echo "FAIL: temperature output differed" >&2
  exit 1
fi
echo "ok: temperature"
