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
# Backend de simulare: iverilog (implicit) sau verilator. Poate fi dat și prin
# variabila de mediu O2V_SIM (folosită de gate.sh din milestones.toml).
SIM="${4:-${O2V_SIM:-iverilog}}"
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
# Cap pe numărul de cazuri random (max_cases din milestones.toml, via gate.sh).
if [ -n "${O2V_MAX_CASES:-}" ]; then
  EXTRA_GOLDEN="$EXTRA_GOLDEN --random $O2V_MAX_CASES"
fi
if [ ! -f "$VEC" ]; then
  "$PY" scripts/make_golden.py "$MODEL" --out "$VEC" $GOLDEN_ARG $EXTRA_GOLDEN
fi

# 2. Compilează în Verilog + vectori + testbench.
cargo run -q -- compile "$MODEL" --out-dir "$OUT" --vectors "$VEC" $DUMP_ARG

# 3. Compilează + simulează Verilog cu backend-ul ales.
cd "$OUT"
VFILES=$(ls ./*.v)
case "$SIM" in
  iverilog)
    iverilog -g2001 -o sim.vvp $VFILES
    # 4. Simulează.
    vvp sim.vvp | tee sim.log
    ;;
  verilator)
    # Verilator ≥5 (--binary). Testbench-ul folosește #delay, deci --timing.
    # Warning-urile sunt stilistice (lățimi calculate în Rust, multidriven prin
    # mux-uri always@(*), timescale doar pe tb); le tăcem, nu afectează semantica.
    if ! command -v verilator >/dev/null 2>&1; then
      echo "verilator lipsă; comută pe iverilog sau instalează-l (doctor.sh)." >&2
      exit 2
    fi
    rm -rf obj_dir
    # Build C++ în paralel (0 = toate nucleele). O2V_VERILATOR_JOBS=1 pentru CI
    # cu resurse limitate.
    verilator --binary --timing --top-module tb_top -o vsim \
      -j "${O2V_VERILATOR_JOBS:-0}" \
      -Wno-TIMESCALEMOD -Wno-WIDTH -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC \
      -Wno-CASEINCOMPLETE -Wno-UNOPTFLAT -Wno-MULTIDRIVEN -Wno-BLKANDNBLK \
      -Wno-LATCH \
      $VFILES
    # 4. Simulează (binarul scrie sim_out.hex în cwd).
    ./obj_dir/vsim | tee sim.log
    ;;
  *)
    echo "backend de simulare necunoscut: $SIM (iverilog|verilator)" >&2
    exit 2
    ;;
esac

# 5. Verifică (RTL vs ref, ref vs oracol).
cd "$ROOT"
cargo run -q -- check --out-dir "$OUT"
if [ "$DUMP" = "dump" ]; then
  cargo run -q -- check --out-dir "$OUT" --per-node
fi
