# TEMPLATE_CONTRACT — interfața operatorului + contractul template-urilor (plan §6, §7)

## Interfața unui operator (identică pentru toate template-urile)

```verilog
module o2v_<op>_<sig> #( /* parametri din manifest, doar întregi */ ) (
    input  clk, rst_n,
    input  start,                       // puls de 1 ciclu
    output done,                        // puls de 1 ciclu, după ultima scriere
    output [AW0-1:0] in0_addr,          // câte un port per intrare
    input  [W0-1:0]  in0_rdata,         // valid la ciclul de după adresă
    // ... in1, in2 ...
    output [AWo-1:0] out_addr,
    output [Wo-1:0]  out_wdata,
    output           out_we
);
```

- Fără array-uri în porturi. Intrările opționale absente primesc `HAS_INk = 0`
  și porturi legate la 0 de emitter.
- Parametrii vin din „furnizori de parametri" scriși în Rust: `NUMEL`, `M/N/K`,
  shape-uri și strides pe rank 4 (stride 0 pe axele de broadcast), atribute ca
  biți bruți. Lista furnizorilor se extinde doar prin rețeta de mai jos.

### Ieșiri multiple și intrări variadice (M5e)

- **Multi-output.** Un template declară `outputs = N` în manifest (implicit 1).
  Portul de ieșire 0 păstrează numele clasice `out_addr`/`out_wdata`/`out_we`
  (compat cu toate template-urile M0–M4); porturile 1+ sunt `out1_*`, `out2_*`.
  `ref`-ul întoarce `N` ieșiri (`eval_node_multi` în `src/refs/mod.rs`), în
  ordinea ieșirilor non-vide ale nodului. Emitterul leagă fiecare port la
  memoria canonică a ieșirii corespunzătoare. Exemplu: `Split` (`o2v_split2`).
- **Intrări variadice.** `inputs = "variadic"` în manifest (în loc de un întreg):
  emitterul leagă toate intrările non-vide ale nodului (`Sum`/`Concat`/`Max`/
  `Min` cu N argumente). `inputs = K` (întreg) rămâne pentru un număr fix, cu
  intrările opționale de la coadă legate la 0.

## Structura unui template

```
templates/ops/<Op>/<sig>/
├── op.v             # un modul, Verilog-2001, nume o2v_<op>_<sig>
└── manifest.toml
src/refs/<op>.rs     # ref: funcția bit-exactă, specificația lui op.v
```

`<sig>` codifică tipurile: `f32_f32_f32`, `bf16_bf16_bf16`, `i8_i8_i32`.

## manifest.toml

```toml
op        = "MatMul"
sig       = "f32,f32->f32"
module    = "o2v_matmul_f32"
deps      = ["lib/o2v_fp_add.v", "lib/o2v_fp_mul.v"]
inputs    = 2
params    = ["M", "N", "K"]
class     = "R"                 # E | R | T
acc       = "f32"
opset     = [9, 20]
special   = false               # true doar după ce NaN/inf trec testele
status    = "ready"             # ready | stub
```

## Nuclee și schelete reutilizabile

- Nuclee `o2v_fp_*` parametrizate `EXP`/`MAN`: f32=(8,23), f64=(11,52),
  f16=(5,10), bf16=(8,7). Un set acoperă toate formatele.
- Schelete în `templates/lib/`: `ew_unary`, `ew_binary`, `matmul_seq`,
  `reduce_seq` (acumulare în ordinea canonică).

## Rețeta „adaugă un operator" (vezi ADD_AN_OP.md)

1. Catalog + regulă de shape + furnizor de parametri dacă e nevoie.
2. `op.v` + `manifest.toml` (`status = "stub"` la început).
3. `ref` în Rust cu teste unitare pe cazuri notabile.
4. Rând în `ORACLE_MATRIX.md`. Dacă niciun oracol nu rulează nodul: `emu`.
5. `scripts/test_template.sh <Op> <sig>`: model cu un nod, tot lanțul.
6. Dacă trece: `status = "ready"` + rând în `docs/STATUS.md`.
