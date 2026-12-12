#!/usr/bin/env bash
# Lanț complet pentru UN template (un nod): construiește un model cu un singur
# nod care exersează <Op>/<sig>, apoi rulează make_golden -> compile -> iverilog
# -> vvp -> check. Analogul pe un singur nod al scripts/run_case.sh.
#
# Utilizare: scripts/test_template.sh <Op> <sig>
#   Op : numele operatorului ONNX (ex. Add, Relu, MatMul)
#   sig: signatura cu "_" ca în numele de director (ex. f32_f32_f32), unde
#        ultimul token este dtype-ul de ieșire.
#
# Limitare: constructorul automat de model acoperă doar formele uzuale —
# unar (1 intrare), binar (2 intrări, elementwise) și matmul (2 intrări 2D).
# Pentru operatori cu structură specială (bias, zero-points, scale, atribute),
# adaugă un model dedicat în scripts/make_models.py și rulează scripts/run_case.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

OP="${1:?dă numele operatorului, ex. Add}"
SIG="${2:?dă signatura cu _ , ex. f32_f32_f32}"

TPL_DIR="templates/ops/$OP/$SIG"
if [ ! -d "$TPL_DIR" ]; then
  echo "FAIL: lipsește template-ul $TPL_DIR"
  echo "      verifică: ls templates/ops/$OP/"
  exit 1
fi
if [ ! -f "$TPL_DIR/manifest.toml" ]; then
  echo "FAIL: lipsește $TPL_DIR/manifest.toml"
  exit 1
fi

NAME="_tt_${OP}_${SIG}"
MODEL="models/$NAME.onnx"
VEC="models/$NAME.vectors.json"
OUT="out/$NAME"

# 1. Construiește un model cu un singur nod. Dtype-urile se deduc din sig:
#    tokenii despărțiți de "_", ultimul = dtype de ieșire, restul = intrări.
#    Întoarce cod 3 dacă forma operatorului nu e suportată de constructor.
rc=0
"$PY" - "$OP" "$SIG" "$MODEL" <<'PY' || rc=$?
import sys
import os

import onnx
from onnx import helper, shape_inference

# Rulăm din ROOT (scripts/test_template.sh face cd în ROOT); scripts/ e aici.
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from o2v_common import NAME_TO_ENUM  # noqa: E402

op, sig, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
toks = sig.split("_")
if len(toks) < 2:
    sys.exit(f"sig invalid: {sig!r} (aștept dtype-uri despărțite de _)")

out_dt = toks[-1]
in_dts = toks[:-1]
for d in toks:
    if d not in NAME_TO_ENUM:
        sys.exit(f"dtype necunoscut în sig: {d!r}")

out_enum = NAME_TO_ENUM[out_dt]
in_enums = [NAME_TO_ENUM[d] for d in in_dts]

# Clase de operatori pe care constructorul le înțelege.
UNARY = {"Relu", "Neg", "Abs", "Cast", "Identity", "Sqrt", "Exp", "Log"}
BINARY = {"Add", "Sub", "Mul", "Max", "Min", "Div"}
MATMUL = {"MatMul"}

SHAPE_EW = [1, 4]       # elementwise / unary
SHAPE_M, SHAPE_K, SHAPE_N = 2, 3, 4  # matmul: [M,K] x [K,N]


def finish(graph):
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 20)]
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model, out_path)
    print(f"test_template: model {out_path}")


if op in UNARY:
    if len(in_enums) != 1:
        sys.exit(f"{op}: constructorul unar aștept 1 intrare, sig dă {len(in_enums)}")
    x = helper.make_tensor_value_info("X", in_enums[0], SHAPE_EW)
    y = helper.make_tensor_value_info("Y", out_enum, SHAPE_EW)
    kwargs = {}
    if op == "Cast":
        kwargs["to"] = out_enum
    node = helper.make_node(op, ["X"], ["Y"], name="n0", **kwargs)
    finish(helper.make_graph([node], f"tt_{op}", [x], [y]))

elif op in BINARY:
    if len(in_enums) != 2:
        sys.exit(f"{op}: constructorul binar aștept 2 intrări, sig dă {len(in_enums)}")
    a = helper.make_tensor_value_info("A", in_enums[0], SHAPE_EW)
    b = helper.make_tensor_value_info("B", in_enums[1], SHAPE_EW)
    y = helper.make_tensor_value_info("Y", out_enum, SHAPE_EW)
    node = helper.make_node(op, ["A", "B"], ["Y"], name="n0")
    finish(helper.make_graph([node], f"tt_{op}", [a, b], [y]))

elif op in MATMUL:
    if len(in_enums) != 2:
        sys.exit(f"{op}: constructorul matmul aștept 2 intrări, sig dă {len(in_enums)}")
    a = helper.make_tensor_value_info("A", in_enums[0], [SHAPE_M, SHAPE_K])
    b = helper.make_tensor_value_info("B", in_enums[1], [SHAPE_K, SHAPE_N])
    y = helper.make_tensor_value_info("Y", out_enum, [SHAPE_M, SHAPE_N])
    node = helper.make_node(op, ["A", "B"], ["Y"], name="n0")
    finish(helper.make_graph([node], f"tt_{op}", [a, b], [y]))

else:
    # Operator cu structură specială (Gemm/bias, Quantize/scale+zp, etc.).
    sys.stderr.write(
        f"test_template: operatorul {op!r} nu e suportat de constructorul automat "
        "(are structură specială: bias/scale/zero-point/atribute).\n"
        "Adaugă un model dedicat în scripts/make_models.py și rulează scripts/run_case.sh.\n"
    )
    sys.exit(3)
PY
if [ "$rc" -eq 3 ]; then
  echo "FAIL: $OP necesită un model construit manual (vezi mesajul de mai sus)"
  exit 3
elif [ "$rc" -ne 0 ]; then
  echo "FAIL: construirea modelului a eșuat (cod $rc)"
  exit "$rc"
fi

# 2. Oracol -> vectori (domeniu mărginit pentru reduceri float, ca la run_case).
"$PY" scripts/make_golden.py "$MODEL" --out "$VEC" --kinds random --frange 10

# 3. Compilează în Verilog + vectori + testbench.
cargo run -q -- compile "$MODEL" --out-dir "$OUT" --vectors "$VEC"

# 4. Compilează Verilog cu iverilog (toate fișierele .v din OUT).
(
  cd "$OUT"
  VFILES=$(ls ./*.v)
  iverilog -g2001 -o sim.vvp $VFILES
  # 5. Simulează.
  vvp sim.vvp | tee sim.log
)

# 6. Verifică (RTL vs ref, ref vs oracol).
if cargo run -q -- check --out-dir "$OUT"; then
  echo "PASS: $OP/$SIG"
else
  echo "FAIL: $OP/$SIG (check a raportat divergență)"
  exit 1
fi
