#!/usr/bin/env bash
# Verifică nucleele FP bit-exact față de numpy/ml_dtypes.
# Utilizare:
#   run.sh add|mul   [dtype] [N]        # f32|f64|f16|bf16
#   run.sh cast      <f2i|i2f> <fdtype> <bits> [signed] [N]
#   run.sh widen|narrow <f16|bf16> [N]
#   run.sh accmm     <f16|bf16> [cases] [M N K]
#   run.sh accgemm   <f16|bf16> [cases] [M N K]
#   # --- M4 (întregi cuantizați) ---
#   run.sh div       [N]                # împărțire f32 bit-exact (nucleul cheie)
#   run.sh mmint     [cases] [M N K]    # MatMulInteger (uint8, ambele zp)
#   run.sh quant     [N]                # QuantizeLinear (uint8, cu zp)
#   run.sh dequant   [N]                # DequantizeLinear (uint8, cu zp)
#   run.sh qlmm      [cases] [M N K]    # QLinearMatMul (toate uint8)
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
PY="$ROOT/.venv/bin/python"
LIB="$ROOT/templates/lib"
cd "$DIR"

emp() { case "$1" in
    f32) echo "8 23";; f64) echo "11 52";; f16) echo "5 10";; bf16) echo "8 7";;
    *) echo "dtype necunoscut: $1" >&2; exit 2;; esac; }

CMD="${1:?dă: add|mul|cast|widen|narrow|accmm|accgemm|div|mmint|quant|dequant|qlmm}"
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
  # -------------------- M4: operatori întregi cuantizați --------------------
  div)
    N="${2:-300000}"
    "$PY" gen_div.py --n "$N" --out v_div.txt
    iverilog -g2001 -o sim_div -DEXP=8 -DMAN=23 -DVECFILE=\"v_div.txt\" \
      tb_fp_div.v "$LIB/o2v_fp_div.v"
    vvp sim_div; rm -f sim_div
    ;;
  mmint)
    CASES="${2:-300}"; MM="${3:-3}"; NN="${4:-3}"; KK="${5:-8}"
    "$PY" gen_mmint.py --cases "$CASES" --M "$MM" --N "$NN" --K "$KK" \
      --a-sgn 0 --b-sgn 0 --has-azp 1 --has-bzp 1 --out mmint.txt
    iverilog -g2001 -o sim_mmint -DMDIM=$MM -DNDIM=$NN -DKDIM=$KK \
      -DASGN=0 -DBSGN=0 -DHASAZP=1 -DHASBZP=1 -DVECFILE=\"mmint.txt\" \
      tb_mmint.v "$LIB/o2v_matmulinteger.v"
    vvp sim_mmint; rm -f sim_mmint
    ;;
  quant)
    N="${2:-100000}"
    "$PY" gen_quant.py --n "$N" --out-w 8 --signed 0 --has-zp 1 --out quant.txt
    iverilog -g2001 -o sim_quant -DOUTW=8 -DOUTSGN=0 -DHASZP=1 -DNUMEL=$N \
      -DVECFILE=\"quant.txt\" tb_quant.v \
      "$LIB/o2v_quantize_linear.v" "$LIB/o2v_fp_div.v" "$LIB/o2v_fp_to_int_rne.v"
    vvp sim_quant; rm -f sim_quant
    ;;
  dequant)
    N="${2:-100000}"
    "$PY" gen_dequant.py --n "$N" --in-w 8 --signed 0 --has-zp 1 --out dequant.txt
    iverilog -g2001 -o sim_dequant -DINW=8 -DINSGN=0 -DHASZP=1 -DNUMEL=$N \
      -DVECFILE=\"dequant.txt\" tb_dequant.v \
      "$LIB/o2v_dequantize_linear.v" "$LIB/o2v_int_to_fp.v" \
      "$LIB/o2v_fp_add.v" "$LIB/o2v_fp_mul.v"
    vvp sim_dequant; rm -f sim_dequant
    ;;
  qlmm)
    CASES="${2:-300}"; MM="${3:-3}"; NN="${4:-3}"; KK="${5:-8}"
    "$PY" gen_qlmm.py --cases "$CASES" --M "$MM" --N "$NN" --K "$KK" \
      --a-sgn 0 --b-sgn 0 --y-sgn 0 --y-w 8 --out qlmm.txt
    iverilog -g2001 -o sim_qlmm -DMDIM=$MM -DNDIM=$NN -DKDIM=$KK \
      -DASGN=0 -DBSGN=0 -DYSGN=0 -DYW=8 -DVECFILE=\"qlmm.txt\" tb_qlmm.v \
      "$LIB/o2v_qlinear_matmul.v" "$LIB/o2v_int_to_fp.v" "$LIB/o2v_fp_mul.v" \
      "$LIB/o2v_fp_div.v" "$LIB/o2v_fp_to_int_rne.v"
    vvp sim_qlmm; rm -f sim_qlmm
    ;;
  *) echo "comandă necunoscută: $CMD" >&2; exit 2;;
esac