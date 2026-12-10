#!/usr/bin/env bash
# Verifică nucleele FP bit-exact față de numpy/ml_dtypes.
# Utilizare:
#   run.sh add|mul   [dtype] [N]        # f32|f64|f16|bf16
#   run.sh cast      <f2i|i2f> <fdtype> <bits> [signed] [N]
#   run.sh widen|narrow <f16|bf16> [N]
#   run.sh accmm     <f16|bf16> [cases] [M N K]
#   run.sh accgemm   <f16|bf16> [cases] [M N K]
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
PY="$ROOT/.venv/bin/python"
LIB="$ROOT/templates/lib"
cd "$DIR"

emp() { case "$1" in
    f32) echo "8 23";; f64) echo "11 52";; f16) echo "5 10";; bf16) echo "8 7";;
    *) echo "dtype necunoscut: $1" >&2; exit 2;; esac; }

CMD="${1:?dă: add|mul|cast|widen|narrow|accmm|accgemm}"
case "$CMD" in
  add|mul)
    DT="${2:-f32}"; N="${3:-300000}"
    read E M < <(emp "$DT")
    "$PY" gen_vectors.py "$CMD" --dtype "$DT" --n "$N" --out "v_${CMD}_${DT}.txt"
    iverilog -g2001 -Wall -o "sim_${CMD}" -DEXP=$E -DMAN=$M \
      -DVECFILE=\"v_${CMD}_${DT}.txt\" "tb_fp_${CMD}.v" "$LIB/o2v_fp_${CMD}.v"
    vvp "sim_${CMD}"; rm -f "sim_${CMD}"
    ;;
  cast)
    DR="${2:?f2i|i2f}"; DT="${3:?fdtype}"; BITS="${4:?bits}"
    SGN="${5:-1}"; N="${6:-60000}"
    read E M < <(emp "$DT")
    FW=$((E + M + 1))
    # f2i: intrarea e float (FW biti), iesirea e int (BITS). i2f invers.
    if [ "$DR" = "f2i" ]; then WIN=$FW; WOUT=$BITS; D=0; else WIN=$BITS; WOUT=$FW; D=1; fi
    "$PY" gen_cast.py "$DR" --fdtype "$DT" --bits "$BITS" --signed "$SGN" \
      --n "$N" --out "cast_${DR}_${DT}_${BITS}.txt"
    iverilog -g2001 -o sim_cast -DEXP=$E -DMAN=$M -DDIR=$D -DINTW=$BITS -DSGN=$SGN \
      -DWIN=$WIN -DWOUT=$WOUT -DVECFILE=\"cast_${DR}_${DT}_${BITS}.txt\" \
      tb_cast.v "$LIB/o2v_cast_fp_int.v"
    vvp sim_cast; rm -f sim_cast
    ;;
  widen|narrow)
    DT="${2:?f16|bf16}"; N="${3:-200000}"
    read E M < <(emp "$DT")
    "$PY" gen_widen.py "$CMD" --fdtype "$DT" --n "$N" --out "${CMD}_${DT}.txt"
    iverilog -g2001 -o "sim_${CMD}" -DEXP=$E -DMAN=$M \
      -DVECFILE=\"${CMD}_${DT}.txt\" "tb_${CMD}.v" "$LIB/o2v_fp_${CMD}.v"
    vvp "sim_${CMD}"; rm -f "sim_${CMD}"
    ;;
  accmm)
    DT="${2:?f16|bf16}"; CASES="${3:-300}"
    MM="${4:-3}"; NN="${5:-3}"; KK="${6:-8}"
    read E M < <(emp "$DT")
    "$PY" gen_accmm.py --dtype "$DT" --cases "$CASES" --M "$MM" --N "$NN" --K "$KK" \
      --out "accmm_${DT}.txt"
    iverilog -g2001 -o sim_accmm -DEXP=$E -DMAN=$M -DMDIM=$MM -DNDIM=$NN -DKDIM=$KK \
      -DVECFILE=\"accmm_${DT}.txt\" tb_accmm.v \
      "$LIB/o2v_fp_matmul_acc.v" "$LIB/o2v_fp_widen.v" "$LIB/o2v_fp_narrow.v" \
      "$LIB/o2v_fp_mul.v" "$LIB/o2v_fp_add.v"
    vvp sim_accmm; rm -f sim_accmm
    ;;
  accgemm)
    DT="${2:?f16|bf16}"; CASES="${3:-200}"
    MM="${4:-3}"; NN="${5:-3}"; KK="${6:-8}"
    ALPHA="3fc00000"; BETA="40000000"
    read E M < <(emp "$DT")
    "$PY" gen_accgemm.py --dtype "$DT" --cases "$CASES" --M "$MM" --N "$NN" --K "$KK" \
      --alpha "$ALPHA" --beta "$BETA" --out "accgemm_${DT}.txt"
    iverilog -g2001 -o sim_accgemm -DEXP=$E -DMAN=$M -DMDIM=$MM -DNDIM=$NN -DKDIM=$KK \
      -DALPHA="32'h${ALPHA}" -DBETA="32'h${BETA}" \
      -DVECFILE=\"accgemm_${DT}.txt\" tb_accgemm.v \
      "$LIB/o2v_fp_gemm_acc.v" "$LIB/o2v_fp_widen.v" "$LIB/o2v_fp_narrow.v" \
      "$LIB/o2v_fp_mul.v" "$LIB/o2v_fp_add.v"
    vvp sim_accgemm; rm -f sim_accgemm
    ;;
  *) echo "comandă necunoscută: $CMD" >&2; exit 2;;
esac
