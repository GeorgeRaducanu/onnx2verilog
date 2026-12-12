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
| M5 (infrastructură de acoperire) | ready — GATE m5 PASS (M5c blocat pe M7, vezi mai jos) |
| M6 (mișcare de date) | ready — GATE m6 PASS (nucleu; backlog TopK + ops exotice, vezi mai jos) |
| M7 (elementwise complet) | ready — GATE m7 PASS (clasa E + transcendente f32 Exp/Sigmoid/Tanh/Gelu/Reciprocal bit-exacte; restul → M7b) |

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
| Split | i32 (2 ieșiri, blocuri contigue) | ready | E | o2v_split2 (M5e multi-output); v0.1 doar outer==1 |

Toate cele 13 dtype-uri din §4 au transport (stocare + I/O) validat prin
lanțuri `Identity`.

## M5 — infrastructură de acoperire (plan v5)

| Sub-pas | Stare | Ce livrează |
|---|---|---|
| M5a catalog | ready | `scripts/catalog.py` → `docs/coverage.md`; CLI `templates list --coverage`. Opset ai.onnx 28, ai.onnx.ml 5. |
| M5b prep_model | ready | `prep_model.py --opset N|keep`, `--strip-zipmap` (via `version_converter`). |
| M5c expandare funcții | **blocat pe M7** | vezi mai jos. |
| M5d constant folding | ready | `src/fold.rs`: pliază `Shape`/`Gather`/`Unsqueeze`/`Squeeze`/`Concat` + `Cast`/`Add`/`Sub`/`Mul` pe constante → inițializeri. Rulat la `compile`/`inspect`. |
| M5e contract | ready (parțial) | ieșiri multiple (`outputs=N`, porturi `out1_*`), intrări variadice (`inputs="variadic"`), `Split`. **attr_rom** amânat la M14 (vezi mai jos). |
| M5f Verilator | ready | `--sim`/`O2V_SIM=verilator` în `run_case.sh`; `gate.sh` citește `sim`/`max_cases` din `milestones.toml`. |
| M5g CI + docs | ready | `.github/workflows/ci.yml` (fmt/clippy/test + gate m5); `ADD_AN_OP.md`, `ORACLE_MATRIX.md`, `test_template.sh`. |

Fixturi M5 în poartă: `m5_multi_out` (Split), `m5_shape_subgraph` (fold), `m5_opset_convert` (M5b). Toate PASS.

### M5c — expandarea operatorilor-funcție: decizie (blocat pe M7)

Fixtura `m5_gelu_ln` (Gelu + LayerNormalization) rămâne **blocked** (regula 3 din
plan): expandarea lor produce operatori primitivi (`Erf`, `Sqrt`, `Pow`,
`ReduceMean`, `Div`...) care **nu există încă** — sunt livrați de M7/M8. În plus,
`Gelu`/`LayerNormalization` folosesc în ONNX funcții *context-dependent*
(`OpSchema.has_context_dependent_function = True`), al căror corp nu e un
`function_body` static, ci se obține per-nod cu `get_context_dependent_function`.

Decizie: **NU** s-a implementat mecanismul de expandare în M5, fiindcă singurul
consumator (fixtura de mai sus) e blocat pe operatori M7 — ar fi cod mort și
netestabil până atunci. Când M7 aduce `Erf`/`Sqrt`/etc., M5c se implementează ca
pas de IR (sau `prep_model.py --expand-functions`) și fixtura `m5_gelu_ln` se
dezblochează. Operatori lipsă pentru dezblocare: **Erf, Sqrt, Pow, ReduceMean,
Div** (M7/M8).

### M5e — attr_rom amânat la M14

`attr_rom` (liste din atribute scrise în `.hex`) e cerut de `ai.onnx.ml` (M14),
nu de vreo fixtură M5. Amânat la M14, unde există consumatorul real (coeficienți
de arbori/SVM în atribute). Restul contractului M5e (multi-output, variadic,
`Constant` cu variante) e implementat sau neutilizat de fixturile M5.

## M6 — mișcare de date (plan v5)

Ideea M6: operatorii fără aritmetică = „copiază elementul de la adresa `f(i)`".
Infrastructură: template partajat `o2v_indexmap_copy` (ROM privat de indici +
port `idx_*`), registru dtype-polimorf (`sig = "*"`), furnizori de hartă în
`src/indexmap.rs`. Toți operatorii M6 sunt clasa E (exact față de oracol).

| Operator | Modul | Stare | Notă |
|---|---|---|---|
| Transpose | o2v_indexmap_copy | ready | perm, rank ≤ 4 |
| Slice | o2v_indexmap_copy | ready | starts/ends/axes/steps inițializeri; step>0 |
| Pad (constant) | o2v_indexmap_copy | ready | doar mod `constant` (reflect/edge/wrap = backlog) |
| Tile | o2v_indexmap_copy | ready | |
| Expand | o2v_indexmap_copy | ready | broadcast |
| Concat | o2v_concat2 | ready | 2 intrări, `outer == 1` (binar) |
| Split | o2v_split2 | ready | 2 ieșiri, `outer == 1` (M5e) |
| Where | o2v_where | ready | select elementwise, broadcast rank-4 |
| Gather (axis 0) | o2v_gather | ready | indici runtime (embedding), i32/i64 |
| ArgMax / ArgMin | o2v_argminmax | ready | ultima axă, date întregi, tie `select_last_index` |

Fixturi în poartă: `m6_transpose`, `m6_pad_slice`, `m6_tile_expand`,
`m6_where_mask`, `m6_shuffle`, `m6_embedding`, `m6_argmax`. Toate PASS (iverilog
și Verilator).

### M6 — backlog (rule 3: documentat, nu blochează milestone-ul)

Operatori din planul M6 NEacoperiți în această iterație (se adaugă într-un val
M6b, cu fixturi, când sunt verzi):
- **TopK** — 2 ieșiri (valori + indici), sortare parțială + tie-break aliniat la
  oracol; cel mai complex, lăsat pentru M6b.
- **ArgMax/ArgMin pe float** — necesită comparație FP în RTL (acum doar întregi).
- **Slice/Concat/Split strided** (`outer > 1`) — acum doar `outer == 1`;
  generalizarea cere un generator de adrese rank-4 în `o2v_indexmap_copy`
  multi-sursă.
- **Pad** moduri `reflect`/`edge`/`wrap`; **Gather** axis ≠ 0;
  **GatherElements/GatherND/ScatterElements/ScatterND**, **OneHot**, **Trilu**,
  **EyeLike**, **CumSum**, **ReverseSequence**, **DepthToSpace/SpaceToDepth**.
- **Variadic Concat N>2** — `o2v_concat2` acoperă binar; N>2 se descompune sau
  cere un template variadic (contractul `inputs="variadic"` există din M5e).

## M7 — elementwise complet (plan v5)

| Familie | Operatori | Modul | Stare |
|---|---|---|---|
| Div float | Div (f32/f64/f16/bf16) | o2v_fp_binary (OP=5, nucleu o2v_fp_div) | ready — clasa E |
| Comparații → bool | Equal, Greater, Less, GreaterOrEqual, LessOrEqual | o2v_cmp | ready — clasa E |
| Logic bool | And, Or, Xor, Not | o2v_bitwise / o2v_bitwise_unary | ready — clasa E |
| Bitwise int | BitwiseAnd, BitwiseOr, BitwiseXor, BitwiseNot | o2v_bitwise / o2v_bitwise_unary | ready — clasa E |

Fixturi în poartă: `m7_logic_cmp` (Greater/And/Not/Equal/BitwiseXor/BitwiseNot),
`m7_pow_div` (Div f32). Ambele PASS, exact față de oracol.

**Toate modelele au acum `golden_args` în constructor** (`make_models._finish`),
nu în fișiere sidecar gitignorate — reproductibil în poartă/CI. Fix colateral:
`m2_cast_f32` (`--frange 1e6`), `m2_gemm_variants` (`--kinds random,special
--frange 10`), `m4_qdq_chain` (`--frange 6`) nu mai depind de sidecaruri
pierdute la un checkout curat.

### M7 — transcendente f32 (bit-exacte) + M7b (restul)

`Exp`, `Sigmoid`, `Tanh`, `Gelu` (aproximarea `tanh`), `Reciprocal`, `Log`,
`Sqrt`, `Erf`, `Sin`, `Cos`, `Pow` sunt **ready**, bit-exact RTL==ref și în
toleranță față de ORT:
- `src/refs/transcendental.rs` — un algoritm documentat per funcție în f32, cu
  constante date ca biți f32 EXACȚI (`from_bits`), IDENTICE cu localparam-urile
  din RTL. `exp`: reducere de interval `x=k·ln2+r` + Horner grad 6 pe `r`, scalat
  cu `2^k`. `sigmoid`/`tanh`/`gelu` compun `exp`. `reciprocal`=`1/x` (exact).
- RTL: `templates/lib/o2v_exp.v`, `o2v_log.v`, `o2v_sqrt.v` (Newton-4 pe rsqrt),
  `o2v_erf.v` (Abramowitz-Stegun, reutilizează exp), `o2v_sincos.v` (reducere la
  π/2), `o2v_fp_pow.v` (= exp(b·log a)), toate compunând nucleele IEEE
  o2v_fp_add/mul/div + conversiile. Activările unare trec prin `o2v_fp_activation`
  (OP 0..9).
- **Lecții (fix bit-exact), erori de același tip, prinse la review:** (1) constantă
  greșită în RTL (C6 exp = 0.001 în loc de 1/720); (2) **asociere diferită** a
  operațiilor f32 între ref și RTL (sqrt Newton: `(half·y)·y` vs `half·(y·y)`;
  sin/cos poly folosit „folded" în ref vs pas-cu-pas în RTL → rescris pas-cu-pas);
  (3) **reducere de interval diferită** (sin/cos: ref făcea `(x/HALF_PI).round()`
  = round-away, RTL `RNE(x·(2/π))` → quadrant diferit la jumătăți exacte; ref
  aliniat la RTL); (4) **cazuri speciale** (tanh/gelu saturau NaN la ±1 — gardă
  NaN adăugată; erf(-0.0) flip de semn — corectat). Regula de aur: ref-ul face
  EXACT aceleași operații, ordine, asociere, rotunjire și cazuri speciale ca RTL;
  constante identice (biți f32 ≡ hex). Verifică fiecare cu un script + fuzz.
- Fixturi în poartă (Verilator, fiindcă lanțul `exp` e un netlist combinațional
  mare, lent în iverilog): `m7_activations_f32` (Exp/Sigmoid/Tanh), `m7_gelu`
  (Gelu + Reciprocal), `m7_transcendental` (Log/Sqrt/Erf/Sin/Cos), `m7_pow`.
  Toate PASS, bit-exact RTL==ref.

**M7b — transcendente rămase (neîncepute):** `Tan` (= sin/cos), `Mish`
(= x·tanh(softplus)), `Softplus` (= log(1+exp)), `Asin`/`Acos`/`Atan` și
hiperbolicele inverse, și activările piecewise (Elu/Selu/Celu/LeakyRelu/PRelu/
HardSigmoid/HardSwish/Clip/Sign/Floor/Ceil/Round/IsNaN/IsInf), binarele
`Mod`/`BitShift`, variadicii `Sum`/`Mean`/`Max`/`Min`. Rețeta e dovedită (vezi
mai sus): nucleu polinomial/Newton + ref cu aceleași operații + constante
identice + fuzz la bit-exact. **Gelu mod `none`** (erf) se poate activa acum că
`erf` există.

**Notă Verilog-2001 (steering):** funcțiile de sistem `$exp`/`$ln`/`$pow`/`$sqrt`
există în Verilog-2001 dar operează pe `real` (double, nesintetizabil) și sunt
interzise în RTL de regula §11 („`real` doar în testbench"). De aceea
transcendentele folosesc nuclee polinomiale pe vectori de biți, nu funcții
built-in.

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
