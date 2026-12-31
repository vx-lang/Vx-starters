#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VX_HOME="${VX_HOME:-$HOME/.vx/current}"
VXC="$VX_HOME/bin/vxc"
mkdir -p build
"$VXC" --action emit-exe src/main.vx -o build/csv-sum
got="$(build/csv-sum sample.csv)"
[ "$got" = "sum 42 from 3 rows" ] || { echo "FAIL: $got" >&2; exit 1; }
echo "ok: csv-sum"
