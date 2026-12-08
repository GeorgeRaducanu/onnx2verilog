# STATUS

Starea template-urilor și a milestone-urilor. `ready` / `stub` / cunoscut-defect.

## Milestone-uri

| Milestone | Stare |
|---|---|
| M0 (schelet cap-coadă) | ready — GATE m0 PASS |
| M1 (grafuri generale + întregi) | ready — GATE m1 PASS |

## Template-uri

| Op | sig | status | clasă | notă |
|---|---|---|---|---|
| Add/Sub/Mul/Max/Min | <int>,<int>-><int> | ready | E | schelet o2v_ew_binary (W/SGN/OP) |
| Relu/Neg/Abs | <int>-><int> | ready | E | schelet o2v_ew_unary |
| Cast | <int>-><int> | ready | E | schelet o2v_cast_int (biți de jos) |
| MatMul | i32/i64 | ready | R | schelet o2v_matmul_seq (acumulare secvențială) |
| Identity/Reshape/Flatten/Squeeze/Unsqueeze/Dropout | orice | ready | — | alias, fără hardware |

Toate cele 13 dtype-uri din §4 au transport (stocare + I/O) validat prin
lanțuri `Identity`.

## Cunoscut-defect / dezactivat

(nimic încă)

## Note oracol

- `m0_add_relu` (i32 Add+Relu): ORT wrap-ează în complement față de 2 la
  i32 min/max, conform §5. Confirmat în M0a.
