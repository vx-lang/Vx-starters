#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/hello
got="$(build/hello)"
if [ "$got" != "Hello, Vx!" ]; then
  echo "FAIL: hello printed '$got'" >&2
  exit 1
fi
echo "ok: $got"
