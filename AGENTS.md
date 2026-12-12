# AGENTS.md — onnx2verilog

Transcriere fidelă op-cu-op ONNX → Verilog-2001. Vezi `docs/SPEC.md`.

## Stare și plan
- Implementat: M0–M7 (tag-uri `m0`..`m7` pe `master`). Vezi `docs/STATUS.md`.
  M7 = clasa E (Div/comparații/logic/bitwise) + transcendente f32 bit-exacte
  (Exp/Sigmoid/Tanh/Gelu/Reciprocal/Log/Sqrt/Erf/Sin/Cos/Pow); vezi STATUS §M7b
  pentru restul (Tan/Mish/Softplus/activări piecewise).
- Planul pentru M8+ (reduceri/normalizări/Softmax, CNN, transformere, ...):
  `docs/PLAN_V5.md`. Backlog-uri documentate per milestone în STATUS.md.
- Contractul template-urilor: `docs/TEMPLATE_CONTRACT.md`.

## Comenzi
- Build:        `cargo build`
- Test:         `cargo test -q 2>&1 | tail -40`
- Lint:         `cargo clippy -q -- -D warnings`
- Format:       `cargo fmt --check`
- Poartă:       `scripts/gate.sh mN | tail -30`
- Unelte:       `scripts/doctor.sh`
- Python:       folosește `.venv/bin/python` (vezi `scripts/requirements.txt`)

## Nu citi (generat / mare / binar)
- `target/`  `out/`  `.venv/`  `models/*.onnx`  `*.hex`  `*.json` de vectori

## Reguli (din planul §1, §11)
- Un milestone pe rând; pornește de la tag-ul git precedent (`m0`, `m1`, ...).
- La final: oprește-te, raportează ≤15 rânduri, dă comenzile de verificare.
- Nu modifica deciziile din `docs/SPEC.md` fără aprobare; raportează și propune.
- Regula celor 3 încercări: același eșec de 3 ori ⇒ scrie în `docs/STATUS.md`,
  marchează template-ul `status = "stub"`, treci mai departe.
- Un commit per pas major, un tag per milestone.
- Cod de bibliotecă: fără `unsafe`, fără `unwrap()`. `thiserror` în lib,
  `anyhow` doar în `main`.

## Verilog (rezumat §11)
- Verilog-2001. Fără `$clog2`; lățimile se emit ca literali calculați în Rust.
- Float = vectori de biți (`reg [31:0]`); `real` doar în testbench pentru afișare.
- Un modul pe fișier, prefix `o2v_`; reset sincron activ pe 0 (`rst_n`).
- Fără latch-uri, fără `initial` (doar `$readmemh` la ROM), fără `#delay` în RTL.

## Numerică (rezumat §5)
- Float IEEE-754 RNE, fără FMA, subnormale + inf. NaN silențios canonic.
- Reduceri: acumulare secvențială în ordinea crescătoare a indicelui.
- Regula de aur: RTL == `ref` bit-exact pentru toate clasele; oracol în toleranță.
