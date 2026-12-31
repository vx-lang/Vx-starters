#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/fizzbuzz
build/fizzbuzz > build/out.txt
lines="$(wc -l < build/out.txt)"
if [ "$lines" -ne 100 ]; then
  echo "FAIL: fizzbuzz printed $lines lines" >&2
  exit 1
fi
if ! grep -qx FizzBuzz build/out.txt; then
  echo "FAIL: missing FizzBuzz" >&2
  exit 1
fi
echo "ok: $lines lines"
