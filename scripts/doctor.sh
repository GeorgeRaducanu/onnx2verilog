#!/usr/bin/env bash
# Verifică uneltele. Obligatorii: cargo, python3, iverilog. Opționale: verilator, yosys.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
fail=0

need() {
  if command -v "$1" >/dev/null 2>&1; then
    printf '  ok   %-12s %s\n' "$1" "$(command -v "$1")"
  else
    printf '  MISS %-12s (obligatoriu)\n' "$1"
    fail=1
  fi
}

opt() {
  if command -v "$1" >/dev/null 2>&1; then
    printf '  ok   %-12s %s\n' "$1" "$(command -v "$1")"
  else
    printf '  --   %-12s (opțional, lipsă)\n' "$1"
  fi
}

echo "Unelte obligatorii:"
need cargo
need python3
need iverilog
need vvp

echo "Unelte opționale:"
opt verilator
opt yosys

echo "Python (.venv):"
if [ -x "$PY" ]; then
  if "$PY" - <<'EOF' 2>/dev/null
import numpy, onnx, onnxruntime
print("  ok   venv        numpy %s, onnx %s, onnxruntime %s" % (
    numpy.__version__, onnx.__version__, onnxruntime.__version__))
try:
    import ml_dtypes
    print("  ok   ml_dtypes   %s" % ml_dtypes.__version__)
except Exception:
    print("  --   ml_dtypes   (opțional, lipsă)")
EOF
  then :; else
    echo "  MISS venv        pachete Python lipsă; rulează: $PY -m pip install -r scripts/requirements.txt"
    fail=1
  fi
else
  echo "  MISS .venv        creează cu: python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "DOCTOR: FAIL"
  exit 1
fi
echo "DOCTOR: OK"
