#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/cli-args
got="$(build/cli-args hello vx)"
want=$'hello\nvx'
if [ "$got" != "$want" ]; then
  echo "FAIL: cli-args printed '$got'" >&2
  exit 1
fi
if build/cli-args >/tmp/cli-args-usage.txt 2>&1; then
  echo "FAIL: cli-args succeeded with no arguments" >&2
  exit 1
fi
if ! grep -q usage /tmp/cli-args-usage.txt; then
  echo "FAIL: missing usage" >&2
  exit 1
fi
echo "ok: cli-args"
