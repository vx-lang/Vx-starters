#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/errors
got="$(build/errors 42)"
[ "$got" = "got 42" ] || { echo "FAIL: $got" >&2; exit 1; }
if build/errors nope >/tmp/errors-bad.txt 2>&1; then
  echo "FAIL: bad input succeeded" >&2
  exit 1
fi
grep -q "not a number" /tmp/errors-bad.txt
echo "ok: errors"
