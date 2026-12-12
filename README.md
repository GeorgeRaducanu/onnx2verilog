# onnx2verilog

A compiler that transcribes an ONNX graph into synthesizable Verilog-2001,
one operator at a time, with bit-exact verification against a Rust reference
model and a Python oracle (ONNX Runtime).

The goal is faithfulness, not performance: each node in the graph becomes a
dedicated hardware block, and the generated RTL must reproduce the reference
model bit for bit.

## How it works

```
model.onnx  ──►  onnx2verilog compile  ──►  Verilog-2001 + testbench + vectors
                        │
                        ├─ ref model (Rust)        golden values
                        └─ oracle (ONNX Runtime)   ground truth
```

Three results are compared:

- **RTL vs ref** — always bit-exact. The hardware must match the Rust reference.
- **ref vs oracle** — exact for class E ops, within tolerance for classes R and T.

The numerics follow IEEE-754 (round-to-nearest-even, no FMA, subnormals, ±inf,
canonical quiet NaN). Float values are carried as raw bit vectors throughout,
so `real` appears only inside testbenches for display.

## Verification classes

| Class | Examples | RTL vs ref | ref vs oracle |
|-------|----------|-----------|---------------|
| E | Add, Sub, Mul, Relu, Neg, Abs, Max, Min, Cast, integers | bit-exact | bit-exact (NaN==NaN, +0==-0) |
| R | MatMul, Gemm, ReduceSum/Mean | bit-exact | tolerance (`tolerances.toml`) |
| T | Exp, Log, Tanh, Sigmoid, Softmax | bit-exact | tolerance (`tolerances.toml`) |

## Requirements

- Rust (stable, edition 2021)
- [Icarus Verilog](https://steveicarus.github.io/iverilog/) (`iverilog`, `vvp`) for simulation
- Python 3.11+ for golden-vector generation and the oracle

Set up the Python environment once:

```sh
python -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
```

Run `scripts/doctor.sh` to check that the toolchain is present.

## Usage

```sh
# Inspect a model: nodes, dtypes, shapes, matched template (or MISSING).
cargo run -- inspect models/m2_mlp_f32.onnx

# Compile to Verilog, with test vectors and a testbench.
cargo run -- compile models/m2_mlp_f32.onnx --out-dir out/m2_mlp_f32 \
    --vectors models/m2_mlp_f32.vectors.json

# Check results: RTL vs ref (exact) and ref vs oracle (per class).
cargo run -- check --out-dir out/m2_mlp_f32

# List the template registry with status, class and signatures.
cargo run -- templates list
```

## Testing

```sh
cargo test -q              # Rust unit tests
cargo clippy -q -- -D warnings
cargo fmt --check
scripts/gate.sh m7         # full milestone gate (cumulative: m0 .. m7)
```

The `fp_verify/` directory holds a standalone fuzzing harness that checks the
IEEE-754 cores (`o2v_fp_add`, `o2v_fp_mul`, cast) bit-for-bit against NumPy over
millions of random vectors. It is independent of the compile pipeline:

```sh
bash fp_verify/run.sh add    # or: mul
```

## Layout

| Path | Contents |
|------|----------|
| `src/` | Rust library and CLI (parser, IR, shapes, reference model, emitter, checker) |
| `templates/lib/` | Reusable Verilog modules (`o2v_*`) |
| `templates/ops/` | Per-operator manifests binding ops to modules |
| `models/` | Test models (`.onnx`) with their vectors and golden args |
| `scripts/` | Model generation, golden/oracle generation, the gate |
| `fp_verify/` | Standalone FP-core fuzzing harness |
| `docs/SPEC.md` | The frozen design decisions |

## Status

Milestones are built one at a time, each from the previous git tag:

- **m0** — integer element-wise and sequential MatMul
- **m1** — broadcasting, shape ops, casts, constants, more integer widths
- **m2** — float32 IEEE-754 cores (add, mul, matmul, gemm, cast)
- **m3** — f64, bf16, f16 (`_acc` kernels: f32 accumulation, single final rounding)
- **m4** — quantization (MatMulInteger, QuantizeLinear, DequantizeLinear, QLinearMatMul)
- **m5** — coverage infrastructure (operator catalog, opset conversion, constant
  folding, multi-output/variadic contract, Verilator simulation, CI)
- **m6** — data movement (Transpose, Slice, Pad, Tile, Expand, Concat, Split,
  Where, Gather, ArgMax/ArgMin) via a shared index-map template
- **m7** — element-wise completion: class E (Div, comparisons, logic, bitwise)
  and f32 transcendentals (Exp, Sigmoid, Tanh, Gelu, Reciprocal) via a shared
  polynomial `exp` kernel, bit-exact RTL==ref. Remaining transcendentals
  (Log, Sin, Erf, Sqrt, Pow, …) are staged for m7b.

Operator coverage is tracked in `docs/coverage.md` (regenerate with
`.venv/bin/python scripts/catalog.py`); run `templates list --coverage` for the
percentage. See `docs/STATUS.md` for the per-operator state and the documented
backlog.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
