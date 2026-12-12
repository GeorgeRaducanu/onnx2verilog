# ORACLE_MATRIX — oracolul per operator (plan §8, referit de §5 și M7)

Acest fișier spune, pentru fiecare operator din `templates/ops/`, cu ce oracol se
confruntă `ref`-ul și dacă vectorii speciali (±inf, NaN, argument mare) sunt
porniți. Este locul canonic unde se dezactivează clase de vectori `special` per
operator (planul M7 citește de aici).

## Lanțul de oracole

`scripts/make_golden.py --oracle auto` încearcă, în ordine, până rulează întregul
graf (vezi SPEC §8):

1. **ORT** — `onnxruntime`, `CPUExecutionProvider`. Oracolul preferat.
2. **ref** — `onnx.reference.ReferenceEvaluator` (implementarea de referință ONNX
   în Python). Folosit când ORT nu acoperă opul/opset-ul.
3. **emu** — rezervat: un nod pe care niciun oracol de mai sus nu-l rulează
   capătă `emu` (încă neimplementat); până atunci, un op fără oracol trebuie
   marcat explicit pe rândul lui.

Coloana „Oracol" de mai jos este oracolul care rulează azi modelele de gate
pentru opul respectiv, nu neapărat singurul posibil. „ref" al coloanei este
întotdeauna refer-ul Rust din `src/refs/` (regula de aur: RTL == `ref` bit-exact
pentru toate clasele); oracolul confirmă doar că `ref` face ce face ONNX, în
toleranța clasei (SPEC §5).

## Vectori `special`

`special` în `manifest.toml` pornește clasa de vectori ±inf/NaN la generarea
golden (SPEC §8, `--kinds ...,special`). Se pune pe `true` **doar după** ce
NaN/inf trec testele pentru opul respectiv. Azi niciun operator nu are
`special = true` în manifest; vectorii speciali sunt porniți punctual, la nivel
de model, prin `models/<name>.golden_args` (ex. `m2_mlp_f32` folosește
`--kinds random,special`). Când un op capătă `special = true`, treceți coloana
pe „da" și ștergeți nota de dezactivare.

Coloana „special activ?" reflectă câmpul `special` din manifest. Nota explică de
ce e dezactivat și pe ce cale se verifică totuși NaN/inf (dacă există una).

## Tabel

| Operator | Signatură(i) | Clasă | Oracol | special activ? | Notă |
|---|---|---|---|---|---|
| Abs | `<t>-><t>` (f32/f64/f16/bf16, i8/i16/i32/i64, u8/u16/u32/u64) | E | ort | nu | NaN/inf elementwise verificate ref==RTL; porniți `special` după ce trec pe f32. |
| Add | `<t>,<t>-><t>` (toate float + toate int) | E | ort | nu | ±inf/NaN pe calea f32 acoperite la nivel de model (`m2_add_mul_f32` `--kinds ...,special`). |
| Cast | `<ti>-><to>` (float↔int, int↔int; 72 perechi) | E | ort | nu | float→int e UB în ORT în afara domeniului; saturare/NaN→0 verificate prin `fp_verify/`, nu prin oracol (vezi STATUS §Note oracol). `--frange` mărginește argumentul. |
| DequantizeLinear | `u8,f32,u8->f32` | E | ort | nu | `(x-zp)*scale`; fără cazuri NaN la intrare (u8). |
| Gemm | `f32/f64/f16/bf16` cu/fără bias (`a,b->y` și `a,b,c->y`) | R | ort | nu | reducere: ordinea de acumulare `ref` vs ORT diferă; toleranță `rtol_R`. `special` pornit la nivel de model (`m2_gemm_variants`) cu `--frange 10`; `edge` exclus (overflow→inf divergent). |
| MatMul | `f32/f64/f16/bf16`, `i32`, `i64` | R | ort | nu | ca Gemm; float cu domeniu mărginit prin `--frange`. |
| MatMulInteger | `u8,u8,u8,u8->i32` | R | ort | nu | acumulare i32 exactă; fără float, deci fără NaN/inf. |
| Max | `<t>,<t>-><t>` (toate float + toate int) | E | ort | nu | propagarea NaN după semantica ONNX; porniți `special` după verificare pe f32. |
| Min | `<t>,<t>-><t>` (toate float + toate int) | E | ort | nu | ca Max. |
| Mul | `<t>,<t>-><t>` (toate float + toate int) | E | ort | nu | ±inf/NaN pe calea f32 la nivel de model. |
| Neg | `<t>-><t>` (toate float + toate int) | E | ort | nu | elementwise; NaN păstrat canonic. |
| QLinearMatMul | `u8,f32,u8,u8,f32,u8,f32,u8->u8` | R | ort | nu | scale f32 stânga-dreapta, RNE final; domeniu u8, fără NaN la intrare. |
| QuantizeLinear | `f32,f32,u8->u8` | R | ort | nu | `sat(rne(x/scale)+zp)`; `--frange` mărginește x (vezi `m4_qdq_chain`). |
| Relu | `<t>-><t>` (toate float + toate int) | E | ort | nu | `max(x,0)`; NaN propagat după ONNX pe calea float. |
| Sub | `<t>,<t>-><t>` (toate float + toate int) | E | ort | nu | ±inf/NaN pe calea f32 la nivel de model. |
| Split | `<t>-><t>` (orice dtype, 2 ieșiri) | E | ort | nu | M5e; copiere contiguă (outer==1). |
| Transpose | `<t>-><t>` (orice dtype) | E | ort | nu | M6 index-map (o2v_indexmap_copy). |
| Slice | `<t>-><t>` (orice dtype) | E | ort | nu | M6; starts/ends/axes/steps inițializeri. |
| Pad | `<t>-><t>` (orice dtype) | E | ort | nu | M6; doar mod `constant`. |
| Tile / Expand | `<t>-><t>` (orice dtype) | E | ort | nu | M6 index-map. |
| Concat | `<t>-><t>` (orice dtype, 2 intrări) | E | ort | nu | M6; contiguu (outer==1). |
| Where | `bool,<t>,<t>-><t>` | E | ort | nu | M6; select cu broadcast. |
| Gather | `<t>,idx-><t>` (axis 0) | E | ort | nu | M6; indici runtime i32/i64, mărginiți cu `--imax`. |
| ArgMax / ArgMin | `<int>->i64` (ultima axă) | E | ort | nu | M6; tie `select_last_index`; float = backlog. |
| Div | `<f>,<f>-><f>` (float) | E | ort | nu | M7; nucleu o2v_fp_div; `--frange` mărginește. |
| Equal/Greater/Less/GreaterOrEqual/LessOrEqual | `<t>,<t>->bool` | E | ort | nu | M7; NaN → false (IEEE/ONNX); `-0==+0`. |
| And/Or/Xor/Not | `bool...->bool` | E | ort | nu | M7 logic. |
| BitwiseAnd/Or/Xor/Not | `<int>...-><int>` | E | ort | nu | M7 bitwise. |
| Exp/Sigmoid/Tanh/Gelu | `f32->f32` | T | ort | nu | M7; nucleu polinomial o2v_exp; bit-exact RTL==ref, toleranță vs ORT. `--frange` mărginește. |
| Log/Sqrt/Erf/Sin/Cos | `f32->f32` | T | ort | nu | M7; nuclee o2v_log/sqrt/erf/sincos; bit-exact RTL==ref pe domeniul normal. `special` (±inf/NaN) DEZACTIVAT: ORT dă NaN cu semn ne-canonic (ex. Sin(±inf)=0xFFC00000) iar căile inf din nuclee nu sunt garantate; gate folosește `--kinds random`. |
| Pow | `f32,f32->f32` | T | ort | nu | M7; = exp(b·log a) (o2v_fp_pow); a>0, b==0→1, a==0→0. |
| Reciprocal | `f32->f32` | E | ort | nu | M7; 1/x via o2v_fp_div (exact). |

Legenda semnăturilor: `<t>` = un tip repetat pe toate pozițiile; signatura reală
din manifest folosește virgule și `->` (ex. `f32,f32->f32`), iar numele de
director folosesc `_` (ex. `f32_f32_f32`). Perechile exacte de dtype-uri sunt
cele din `templates/ops/<Op>/`.

## Cum se extinde

La fiecare operator nou, adăugați un rând înainte de a porni gate-ul (pasul 4 din
`docs/ADD_AN_OP.md`): completați clasa din manifest, oracolul care rulează nodul
(`ort`/`ref`/`emu`) și starea `special`. Dacă dezactivați `special` pentru un op,
scrieți în notă de ce și pe ce cale alternativă se verifică NaN/inf.
