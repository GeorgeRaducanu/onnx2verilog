# fp_verify — verificare bit-exactă a nucleelor FP

Harness independent care fuzz-testează nucleele IEEE-754 din `templates/lib/`
față de aritmetica nativă numpy / ml_dtypes (= aceeași semantică ca `ref`-ul
Rust). Nu face parte din pipeline-ul principal; e o plasă de siguranță pentru
dezvoltarea nucleelor. Acoperă f32, f64, f16 și bf16.

Toate comenzile compară bit-exact; NaN se canonizează la șablonul per-dtype
(f32 0x7FC00000, f64 0x7FF8…, f16 0x7E00, bf16 0x7FC0).

## Utilizare (`run.sh`)

```
run.sh add|mul   [dtype] [N]              # dtype: f32|f64|f16|bf16
run.sh cast      <f2i|i2f> <fdtype> <bits> [signed] [N]
run.sh widen|narrow <f16|bf16> [N]
run.sh accmm     <f16|bf16> [cases] [M N K]
run.sh accgemm   <f16|bf16> [cases] [M N K]
```

## Nuclee verificate

- `o2v_fp_add` / `o2v_fp_mul` (generice `#(EXP,MAN)`): perechi random +
  speciale (±0, subnormale, ±inf, NaN) pe toate lățimile, ex.
  `bash fp_verify/run.sh add f16 400000`.
- `o2v_fp_widen` / `o2v_fp_narrow`: lărgire exactă f16/bf16→f32 (testată
  exhaustiv pe toate cele 65536 de șabloane) și rotunjire RNE f32→f16/bf16 cu o
  singură rotunjire (overflow→inf, subnormale, NaN canonic), ex.
  `bash fp_verify/run.sh widen f16` / `narrow bf16`.
- `o2v_fp_matmul_acc` / `o2v_fp_gemm_acc` (f16/bf16): produs scalar acumulat în
  f32 (mul apoi add rotunjite separat, fără FMA), o singură rotunjire finală la
  tipul de ieșire; gemm aplică alpha/beta în f32, ex.
  `bash fp_verify/run.sh accmm f16 400 3 3 8`,
  `bash fp_verify/run.sh accgemm bf16 300 3 3 8`.
- `o2v_cast_fp_int` (generic `#(EXP,MAN)`): f2i / i2f pentru f32/f64/f16/bf16 cu
  semantica Rust `as` (trunchiere spre zero, saturare la domeniu, NaN→0), ex.
  `bash fp_verify/run.sh cast f2i f16 32 1`.

Fișierele `*.txt` și `sim_*` sunt generate și nu se versionează (vezi
`.gitignore`).
