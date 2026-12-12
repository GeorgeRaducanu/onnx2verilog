#!/usr/bin/env bash
# Poarta unui milestone: rulează mN și toate milestone-urile anterioare.
# Citește modelele din milestones.toml (câmpul `models`).
#
# Utilizare: scripts/gate.sh mN
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

TARGET="${1:?dă milestone-ul, ex. m0}"

# Ordinea milestone-urilor (cumulat).
ALL=(m0 m1 m2 m3 m4 m5 m6 m7)

# Milestone-urile de rulat: toate până la TARGET inclusiv.
TO_RUN=()
for m in "${ALL[@]}"; do
  TO_RUN+=("$m")
  [ "$m" = "$TARGET" ] && break
done

# Extrage modelele unui milestone din milestones.toml.
models_of() {
  "$PY" - "$1" <<'EOF'
import sys, tomllib
with open("milestones.toml","rb") as f:
    data = tomllib.load(f)
ms = data.get(sys.argv[1], {})
for m in ms.get("models", []):
    print(m)
EOF
}

# Backend de simulare al unui milestone (field `sim`; implicit iverilog).
sim_of() {
  "$PY" - "$1" <<'EOF'
import sys, tomllib
with open("milestones.toml","rb") as f:
    data = tomllib.load(f)
print(data.get(sys.argv[1], {}).get("sim", "iverilog"))
EOF
}

# Numărul maxim de cazuri (field `max_cases`; gol = nelimitat).
max_cases_of() {
  "$PY" - "$1" <<'EOF'
import sys, tomllib
with open("milestones.toml","rb") as f:
    data = tomllib.load(f)
v = data.get(sys.argv[1], {}).get("max_cases")
print(v if v is not None else "")
EOF
}

echo "== gate: $TARGET (cumulat: ${TO_RUN[*]}) =="

# 0. Verificări Rust (o singură dată).
cargo fmt --check
cargo clippy -q -- -D warnings
cargo test -q >/dev/null

FAIL=0
for m in "${TO_RUN[@]}"; do
  echo "-- milestone $m --"
  SIM="$(sim_of "$m")"
  MAXC="$(max_cases_of "$m")"
  export O2V_SIM="$SIM"
  if [ -n "$MAXC" ]; then
    export O2V_MAX_CASES="$MAXC"
  else
    unset O2V_MAX_CASES || true
  fi
  echo "   (sim=$SIM${MAXC:+, max_cases=$MAXC})"
  for model in $(models_of "$m"); do
    if [ ! -f "models/$model.onnx" ]; then
      "$PY" scripts/make_models.py "$model" || { echo "SKIP $model (make_models)"; continue; }
    fi
    echo "  model: $model"
    if scripts/run_case.sh "$model" "out/$model" > "out_${model}.gatelog" 2>&1; then
      grep -E "PASS|FAIL|cicluri|BLOCKED|blocked" "out_${model}.gatelog" | sed 's/^/    /'
    else
      echo "    FAIL $model (vezi out_${model}.gatelog)"
      tail -5 "out_${model}.gatelog" | sed 's/^/    /'
      FAIL=1
    fi
    rm -f "out_${model}.gatelog"
  done
done

if [ "$FAIL" -ne 0 ]; then
  echo "GATE $TARGET: FAIL"
  exit 1
fi
echo "GATE $TARGET: PASS"
