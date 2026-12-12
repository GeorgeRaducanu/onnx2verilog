# ADD_AN_OP — rețeta „adaugă un operator"

Pașii pentru a adăuga un operator nou, cu fișierele și funcțiile reale. Extinde
lista în 6 pași din `TEMPLATE_CONTRACT.md` §„Rețeta «adaugă un operator»". Vezi
interfața modulului și forma `manifest.toml` tot acolo; semantica numerică și
clasele (E/R/T) în `SPEC.md` §5.

Înainte de orice: confirmă semantica ONNX cu un script mic care rulează nodul
prin `onnxruntime` și compară cu ce crezi că face operatorul. Nu implementa pe
baza intuiției — subnormale, propagarea NaN, saturarea și ordinea de reducere
diferă între operatori.

## 1. Regulă de shape + furnizor de parametri

- Adaugă un braț pentru opul tău în `src/shapes.rs::check_node` (match pe
  `node.op_type`): validează numărul de intrări și calculează/verifică shape-ul
  de ieșire (folosește `broadcast` pentru elementwise). Fără o regulă aici,
  nodul nu trece de verificarea de graf.
- Dacă operatorul cere parametri noi către RTL (altceva decât `NUMEL`, `M/N/K`,
  shape/stride pe rank 4), adaugă un furnizor în `src/params.rs::provide`
  (dispecerizează pe `op_type`, separat float/int). Refolosește furnizorii
  existenți (`ew_binary`, `ew_unary`, `fp_binary`, `fp_unary`, `matmul`) când
  forma se potrivește; scrie unul nou doar dacă niciunul nu acoperă parametrii.
  Parametrii sunt mereu întregi (SPEC §6); atributele float se trec ca biți bruți.

## 2. `op.v` + `manifest.toml`

- Creează `templates/ops/<Op>/<sig>/` cu `op.v` și `manifest.toml`. `<sig>`
  folosește `_` (ex. `f32_f32_f32`), iar câmpul `sig` din manifest folosește
  virgule și `->` (ex. `f32,f32->f32`).
- Modulul se numește `o2v_<op>_<sig>` (prefix `o2v_` obligatoriu, un modul pe
  fișier) și respectă interfața din `TEMPLATE_CONTRACT.md`: porturi
  `clk/rst_n/start/done`, `in{k}_addr`/`in{k}_rdata` per intrare, `out_addr`/
  `out_wdata`/`out_we`, fără array-uri în porturi, parametri doar întregi.
- Verilog-2001: fără `$clog2` (lățimile se emit ca literali calculați în Rust),
  fără `initial` în RTL, reset sincron activ pe 0 (`rst_n`).
- Refolosește scheletele din `templates/lib/` în loc să reinventezi: `ew_binary`,
  `ew_unary`, `matmul_seq`, `reduce_seq` (acumulare în ordine canonică), și
  **nucleele FP parametrizate `EXP`/`MAN`** `o2v_fp_add`/`o2v_fp_mul`/
  `o2v_fp_div` (f32=(8,23), f64=(11,52), f16=(5,10), bf16=(8,7)). Nu scrie
  aritmetică float proprie — un set de nuclee acoperă toate formatele.
- Pornește cu `status = "stub"`. `special = false` până trec testele NaN/inf.

## 3. `ref` în Rust + regula de aur

- Scrie funcția bit-exactă în `src/refs/` (`float.rs`, `int.rs` sau `quant.rs`
  după caz). `ref` este specificația lui `op.v`: ce calculează ref trebuie să
  calculeze și RTL, bit cu bit.
- Respectă SPEC §5: RNE fără FMA (mul și add rotunjite separat), NaN canonic,
  reduceri secvențiale în ordinea crescătoare a indicelui, acumulare după `acc`
  (f16/bf16 → f32 cu o singură rotunjire finală). **Rotunjește direct în
  dtype-ul țintă** — nu trece prin f32 când ținta e f16/bf16 (dubla rotunjire
  f64→f32→f16 dă alt bit decât f64→f16).
- Adaugă teste unitare pe cazuri notabile (±0, subnormale, min normal, max finit,
  overflow, NaN/inf). **Regula de aur:** RTL == `ref` bit-exact pentru toate
  clasele; oracolul confirmă doar că `ref` face ce face ONNX, în toleranța clasei.

## 4. Rând în `ORACLE_MATRIX.md`

Adaugă un rând pentru op: signatura, clasa (din manifest), oracolul care rulează
nodul (`ort`/`ref`/`emu`) și starea `special`. Dacă niciun oracol nu rulează
nodul, marchează `emu` și notează-l. Dacă dezactivezi `special`, scrie în notă
de ce și pe ce cale alternativă verifici NaN/inf.

## 5. `scripts/test_template.sh <Op> <sig>`

Rulează `scripts/test_template.sh <Op> <sig>` (sig cu `_`, ex.
`test_template.sh Add f32_f32_f32`). Construiește un model cu un singur nod și
rulează tot lanțul: `make_golden` → `compile` → `iverilog` → `vvp` → `check`.
Tiparește PASS/FAIL. Constructorul automat de model acoperă formele uzuale
(unar/binar/matmul); pentru operatori cu structură specială, construiește manual
un model în `scripts/make_models.py` și rulează `scripts/run_case.sh`.

## 6. Flip `status = "ready"` + rând în `STATUS.md`

Dacă trece lanțul: pune `status = "ready"` în manifest și adaugă un rând în
`docs/STATUS.md` (tabelul „Template-uri"). Un commit per pas major.

## Greșeli de evitat

- **`deps` incomplet.** Listează în `deps` **toate** submodulele instanțiate de
  `op.v` (inclusiv tranzitiv, ex. `o2v_fp_matmul` cere `o2v_fp_add` + `o2v_fp_mul`).
  Lipsa dă la `iverilog` eroare „modules missing".
- **Latch-uri / feedback combinațional.** Fără latch-uri și fără bucle
  combinaționale; dă default-uri tuturor ieșirilor pe fiecare cale. Verifică cu
  `verilator --lint-only -Wall op.v` pe lângă `iverilog -g2001`.
- **Dubla rotunjire.** Rotunjește o singură dată, direct în dtype-ul țintă (vezi
  pasul 3).
- **Semantica presupusă.** Confirmă comportamentul ONNX cu un script `onnxruntime`
  mic înainte de a implementa.
- **Aritmetică reinventată.** Folosește nucleele FP `EXP`/`MAN` partajate, nu
  cod float propriu.
