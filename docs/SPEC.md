# SPEC — decizii blocate (plan v4 §3–§9)

Acest document copiază deciziile din plan. Nu conține decizii noi. Nu modifica
fără aprobare.

## §3 Decizii blocate

- **Model de execuție:** un nod pe rând, ordine topologică; fiecare tensor are
  memoria lui (fără reutilizare).
- **Stocare:** tensorii = RAM citire sincronă; inițializeri și `Constant` = ROM
  cu `$readmemh`. Cuvântul = biții bruți ai dtype-ului.
- **Layout:** row-major (C), identic cu `raw_data` din ONNX.
- **Reset:** sincron, activ pe 0 (`rst_n`), un singur `clk`.
- **Parsare protobuf:** structuri `prost` scrise de mână, doar câmpurile
  necesare. Fără `.proto`, fără `protoc`, fără `build.rs`. Numerele de câmp
  verificate printr-un test pe modele reale produse de Python.
- **Shape-uri:** citite din `value_info` după `prep_model.py`
  (`onnx.shape_inference`), validate încrucișat cu regula de shape din Rust.
  Shape necunoscut ⇒ eroare cu indiciu spre `prep_model.py`.
- **Template-uri:** citite de pe disc din `templates/` (`--templates`).
- **Autoritatea oracolului:** ORT → `onnx.reference.ReferenceEvaluator` → emu.
  Primul care rulează nodul decide.
- **Latență:** nu se fixează. Contractul = handshake `start`/`done`. Ciclurile
  se raportează, nu se afirmă.
- **Limbaj:** Rust stable, edition 2021, `thiserror` în lib, `anyhow` în `main`.
- **Licență:** MIT OR Apache-2.0.

## §4 Tipuri de date

| ONNX enum | Nume | Biți | Cifre hex | Notă |
|---|---|---|---|---|
| 1 | f32 | 32 | 8 | IEEE-754 binary32 |
| 11 | f64 | 64 | 16 | IEEE-754 binary64 |
| 16 | bf16 | 16 | 4 | 1 semn, 8 exp, 7 mantisă |
| 10 | f16 | 16 | 4 | IEEE-754 binary16 |
| 3/2 | i8/u8 | 8 | 2 | |
| 5/4 | i16/u16 | 16 | 4 | |
| 6/12 | i32/u32 | 32 | 8 | |
| 7/13 | i64/u64 | 64 | 16 | |
| 9 | bool | 8 | 2 | 00 / 01 |

**Citirea inițializerilor:** `raw_data` (little-endian) prioritar. Altfel câmpuri
tipate: `float_data` (f32), `double_data` (f64), `int64_data` (i64),
`uint64_data` (u32,u64), `int32_data` (i32,i16,u16,i8,u8,bool și biți bruți f16/bf16).
Un câmp folosit pentru alt dtype ⇒ eroare clară, fără ghicit.

**Fișiere `.hex`:** un cuvânt per linie, biți bruți (complement față de 2 pentru
signed), numărul de cifre din tabel, fără prefix.

## §5 Semantica numerică și clase de verificare

- **Float:** IEEE-754, RNE, fără FMA (mul și add rotunjite separat), subnormale
  suportate, ±inf. NaN silențios canonic (f32 7FC00000, f64 7FF8000000000000,
  bf16 7FC0, f16 7E00).
- **Întregi:** Add/Sub/Mul wrap complement față de 2 la lățimea dtype-ului.
  Saturare doar unde o cere operatorul (ex. QuantizeLinear).
- **Reduceri:** acumulare secvențială, ordinea crescătoare a indicelui, mul/add
  rotunjite separat. `acc`: f64→f64, f32→f32, f16/bf16→f32 cu o singură
  rotunjire finală, întregii → tipul de ieșire.
- **Cast:** float→float RNE; float→int trunchiere spre zero (doar în domeniu);
  int→int păstrează biții de jos.
- **Opset:** citit din model; manifest declară intervalul acoperit.

### Clase (manifest: `class`)

| Clasă | Exemple | RTL vs ref | ref vs oracol |
|---|---|---|---|
| E | Add, Sub, Mul, Div, Sqrt, Relu, Neg, Abs, Max, Min, Cast, comparații, întregi | bit-exact | bit-exact (NaN==NaN, +0==-0) |
| R | MatMul, Gemm, ReduceSum/Mean, QLinearMatMul, QuantizeLinear scale float | bit-exact | toleranță tolerances.toml (întregi ±1 LSB) |
| T | Exp, Log, Tanh, Sigmoid, Erf, Softmax | bit-exact | toleranță tolerances.toml |

**Regula de aur:** RTL == ref bit-exact pentru toate clasele. Oracolul confirmă
că ref face ce face ONNX.

## §6 Arhitectura hardware (rezumat)

- Fiecare tensor = memorie DEPTH=numel, lățime = biți dtype. Init/Constant = ROM.
- `NRD` porturi citire (sincron 1 ciclu), 1 port scriere. NRD = max intrări ale
  aceluiași nod care citesc tensorul (cazul x*x).
- Operatori de formă (Reshape, Flatten, Identity, Dropout-infer, Squeeze,
  Unsqueeze): fără hardware; ieșirea = alias al memoriei de intrare.
- FSM: START_k → WAIT_k → START_{k+1}, un singur nod activ. Porturile
  multiplexate după nodul activ, cu default-uri (fără latch-uri).

### Top `onnx_top`

Per intrare k: `in{k}_valid`, `in{k}_data[W-1:0]`, `in{k}_ready`.
Per ieșire k: `out{k}_valid`, `out{k}_data[W-1:0]`, `out{k}_last`.
Plus `clk`, `rst_n`, `busy`. Row-major, unul pe ciclu. Fără backpressure la
ieșire în v0.1.

### Interfața operatorului

```
module o2v_<op>_<sig> #( /* params întregi */ ) (
  input clk, rst_n, input start, output done,
  output [AW0-1:0] in0_addr, input [W0-1:0] in0_rdata, // valid ciclul următor
  output [AWo-1:0] out_addr, output [Wo-1:0] out_wdata, output out_we
);
```

Fără array-uri în porturi. Intrări opționale absente: `HAS_INk=0`, legate la 0.

## §8 Oracol, vectori, formate

- Lanț: `make_golden.py --oracle auto` încearcă ORT → ReferenceEvaluator → emu.
- `vectors.json`: `{"cases":[{"inputs":{"X":{"dtype","shape","bits":[...]}},
  "expected":{...}}]}`. Valorile sunt biți hex.
- Cazuri: random (seed fix), edge (întregi 0,±1,min,max,min+1,max-1; float ±0,
  subnormale, min normal, max finit), special (±inf, NaN; doar special=true).
- Hex derivate de compile: vec_in.hex, vec_ref.hex (din ref), vec_exp.hex (oracol).
  Testbench scrie sim_out.hex cu același layout.

## §9 CLI

- `inspect <model.onnx>`: noduri, dtype, shape, template găsit sau MISSING.
- `compile <model.onnx> --out-dir out/ [--templates] [--dim] [--vectors] [--dump-all]`
- `check --out-dir out/ [--per-node]`: RTL vs vec_ref (exact), ref vs vec_exp
  (per clasă). Raportează eroarea max și primul caz/nod divergent.
- `templates list`: registrul cu status, clasă, dtype-uri.
