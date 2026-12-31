#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/todo-list
build/todo-list > build/out.txt
grep -q "\[x\] write hello" build/out.txt
echo "ok: todo-list"
