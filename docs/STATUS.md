# STATUS

Starea template-urilor și a milestone-urilor. `ready` / `stub` / cunoscut-defect.

## Milestone-uri

| Milestone | Stare |
|---|---|
| M0 (schelet cap-coadă) | ready — GATE m0 PASS |
| M1 (grafuri generale + întregi) | ready — GATE m1 PASS |
| M2 (float32) | ready — GATE m2 PASS |

## Template-uri

| Op | sig | status | clasă | notă |
|---|---|---|---|---|
| Add/Sub/Mul/Max/Min | <int>,<int>-><int> | ready | E | schelet o2v_ew_binary (W/SGN/OP) |
| Relu/Neg/Abs | <int>-><int> | ready | E | schelet o2v_ew_unary |
| Cast | <int>-><int> | ready | E | schelet o2v_cast_int (biți de jos) |
| MatMul | i32/i64 | ready | R | schelet o2v_matmul_seq (acumulare secvențială) |
| Add/Sub/Mul/Max/Min | f32,f32->f32 | ready | E | o2v_fp_binary + nuclee o2v_fp_add/mul |
| Relu/Neg/Abs | f32->f32 | ready | E | o2v_fp_unary |
| MatMul | f32 | ready | R | o2v_fp_matmul (mul+add rotunjite separat) |
| Gemm | f32 | ready | R | o2v_fp_gemm (alpha/beta/transA/transB/bias opțional) |
| Cast | f32<->i32/i64 | ready | E | o2v_cast_fp_int (trunchiere/RNE, saturare) |
| Identity/Reshape/Flatten/Squeeze/Unsqueeze/Dropout | orice | ready | — | alias, fără hardware |

Toate cele 13 dtype-uri din §4 au transport (stocare + I/O) validat prin
lanțuri `Identity`.

## Cunoscut-defect / dezactivat

(nimic încă)

## Note oracol

- `m0_add_relu` (i32 Add+Relu): ORT wrap-ează în complement față de 2 la
  i32 min/max, conform §5. Confirmat în M0a.
- **Float, clasa R (MatMul/Gemm):** acumularea secvențială din `ref` diferă de
  ordinea optimizată (SIMD/pairwise) a ORT. Eroare relativă maximă măsurată
  ~5e-5 pe produse scalare scurte f32 => `rtol_R = 1e-4` în tolerances.toml.
  RTL == ref rămâne bit-exact. Modelele de reducere folosesc vectori cu domeniu
  mărginit (`models/<name>.golden_args`: `--kinds random --frange 10`) ca să
  evite overflow-ul la inf/NaN unde ORT și `ref` diverg nedefinit.
- **Cast float->int:** `ref` și RTL folosesc saturare + trunchiere spre zero
  (semantica Rust `as`). ORT folosește `static_cast` C++ (UB în afara
  domeniului). Pentru a păstra ref==oracol, `m2_cast_f32` restrânge intrările la
  `--frange 1e6` (reprezentabile ca i32/i64). NaN->0 în ambele. Căile de
  saturare / NaN->0 ale cast-ului (care NU pot coincide cu ORT) sunt verificate
  ref==RTL prin harness-ul `fp_verify/` (f2i/i2f, 32/64b, incl. inf/NaN/extreme),
  nu prin oracol — intenționat, fiindcă oracolul e UB acolo.
- **Vectori `special` la reduceri:** m2_mlp_f32 și m2_gemm_variants folosesc
  `--kinds random,special` (±inf, NaN) — ORT și `ref` secvențial coincid pe
  NaN/inf prin reduceri (NaN==NaN la verificare). `edge` rămâne exclus la
  reduceri: intrările max-finite produc overflow la inf unde ordinea de
  acumulare ORT vs `ref` diverge nedefinit.
- **NaN canonic:** `ref` și RTL emit 0x7FC00000 pentru orice NaN; comparația
  ref vs oracol tratează NaN==NaN și ±0==±0 (clasa E).
