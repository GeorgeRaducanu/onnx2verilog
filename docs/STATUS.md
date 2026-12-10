# STATUS

Starea template-urilor și a milestone-urilor. `ready` / `stub` / cunoscut-defect.

## Milestone-uri

| Milestone | Stare |
|---|---|
| M0 (schelet cap-coadă) | ready — GATE m0 PASS |
| M1 (grafuri generale + întregi) | ready — GATE m1 PASS |
| M2 (float32) | ready — GATE m2 PASS |
| M3 (f64/bf16/f16) | ready — GATE m3 PASS |
| M4 (cuantizare: MatMulInteger/QuantizeLinear/DequantizeLinear/QLinearMatMul) | ready — GATE m4 PASS |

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
| Add/Sub/Mul/Max/Min/Relu/Neg/Abs | f64/bf16/f16 | ready | E | nuclee generice EXP/MAN; f16/bf16 = round-once(f32 op) |
| MatMul/Gemm | f64 | ready | R | nuclee native (acc = f64) |
| MatMul/Gemm | bf16/f16 | ready | R | o2v_fp_matmul_acc/gemm_acc (acc f32, o rotunjire finală) |
| Cast | f64/f16/bf16 <-> int, float<->float | ready | E | o2v_cast_fp_int generalizat; rotunjire directă f64->f16/bf16 |
| MatMulInteger | u8/i8 | ready | R | o2v_matmulinteger ((A-az)@(B-bz), int32) |
| QuantizeLinear | f32->u8/i8 | ready | R | o2v_quantize_linear (sat(rne(x/scale)+zp)); o2v_fp_div |
| DequantizeLinear | u8/i8/i32->f32 | ready | E | o2v_dequantize_linear ((x-zp)*scale) |
| QLinearMatMul | u8/i8 | ready | R | o2v_qlinear_matmul (scale f32 stânga-dreapta, rne final) |
| Identity/Reshape/Flatten/Squeeze/Unsqueeze/Dropout | orice | ready | — | alias, fără hardware |

Toate cele 13 dtype-uri din §4 au transport (stocare + I/O) validat prin
lanțuri `Identity`.

## Cunoscut-defect / dezactivat

- **Intrări opționale interioare goale (limitare, nu defect activ):** pipeline-ul
  (params.rs, refs, emitter) tratează intrările opționale drept prezente doar la
  coadă — compactează lista cu `filter(!is_empty)`. ONNX permite legal o intrare
  opțională interioară goală, ex. `MatMulInteger("A","B","","b_zp")` (a_zp absent,
  b_zp prezent). Acolo, `b_zp` ar fi mapat greșit ca `a_zp`. ref/params/RTL sunt
  consistente între ele (regula de aur RTL==ref ține, GATE trece), dar rezultatul
  ar diferi de ORT. Niciun model M4 livrat nu folosește forma asta (toate dau
  ambele zero-points / toate cele 8 intrări). De reparat prin maparea intrărilor
  opționale după poziția originală în `node.inputs` (nu după lungimea compactată)
  în params.rs + refs + emitter, înainte de a accepta modele cu opționale
  interioare sărite. Semnalat la review-ul M4 (Rust).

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
