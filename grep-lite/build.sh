#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
mkdir -p build
"$VX_HOME/bin/vxc" --action emit-exe src/main.vx -o build/grep-lite
got="$(build/grep-lite hello sample.txt)"
want=$'hello vx\nhello again'
[ "$got" = "$want" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: grep-lite"
