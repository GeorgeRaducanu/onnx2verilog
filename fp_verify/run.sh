#!/usr/bin/env bash
# Verifică un nucleu FP bit-exact față de numpy float32.
# Utilizare: run.sh add|mul [N]
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
PY="$ROOT/.venv/bin/python"
OP="${1:?dă op: add sau mul}"
N="${2:-300000}"

cd "$DIR"
"$PY" gen_vectors.py "$OP" --n "$N" --out "vectors_${OP}.txt"
iverilog -g2001 -Wall -o "sim_${OP}" "tb_fp_${OP}.v" "$ROOT/templates/lib/o2v_fp_${OP}.v"
vvp "sim_${OP}"
rm -f "sim_${OP}"
