#!/usr/bin/env bash
# Lanț complet pentru un model: make_golden -> compile -> iverilog -> vvp -> check.
#
# Utilizare: scripts/run_case.sh <model_name> [out_dir]
#   model_name: nume fără cale/extensie (ex. m0_add_relu); modelul trebuie să
#   existe în models/<name>.onnx (produs de make_models.py).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

NAME="${1:?dă numele modelului, ex. m0_add_relu}"
OUT="${2:-out/$NAME}"
DUMP="${3:-}"   # al treilea argument "dump" activează --dump-all / --per-node
MODEL="models/$NAME.onnx"
VEC="models/$NAME.vectors.json"

if [ ! -f "$MODEL" ]; then
  echo "lipsește $MODEL; rulează: $PY scripts/make_models.py $NAME"
  exit 1
fi

DUMP_ARG=""
GOLDEN_ARG=""
if [ "$DUMP" = "dump" ]; then
  DUMP_ARG="--dump-all"
  GOLDEN_ARG="--dump-all"
fi

# 1. Oracol -> vectori (dacă lipsesc).
# Un model poate furniza argumente suplimentare pentru make_golden printr-un
# fișier sidecar models/<name>.golden_args (ex. "--kinds random --frange 1e6").
EXTRA_GOLDEN=""
if [ -f "models/$NAME.golden_args" ]; then
  EXTRA_GOLDEN="$(cat "models/$NAME.golden_args")"
fi
if [ ! -f "$VEC" ]; then
  "$PY" scripts/make_golden.py "$MODEL" --out "$VEC" $GOLDEN_ARG $EXTRA_GOLDEN
fi

# 2. Compilează în Verilog + vectori + testbench.
cargo run -q -- compile "$MODEL" --out-dir "$OUT" --vectors "$VEC" $DUMP_ARG

# 3. Compilează Verilog cu iverilog (toate fișierele .v din OUT).
cd "$OUT"
VFILES=$(ls ./*.v)
iverilog -g2001 -o sim.vvp $VFILES

# 4. Simulează.
vvp sim.vvp | tee sim.log

# 5. Verifică (RTL vs ref, ref vs oracol).
cd "$ROOT"
cargo run -q -- check --out-dir "$OUT"
if [ "$DUMP" = "dump" ]; then
  cargo run -q -- check --out-dir "$OUT" --per-node
fi
