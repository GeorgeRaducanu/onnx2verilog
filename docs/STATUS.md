# STATUS

Starea template-urilor și a milestone-urilor. `ready` / `stub` / cunoscut-defect.

## Milestone-uri

| Milestone | Stare |
|---|---|
| M0 (schelet cap-coadă) | ready — GATE m0 PASS |

## Template-uri

| Op | sig | status | clasă | notă |
|---|---|---|---|---|
| Add | i32,i32->i32 | ready | E | wrap complement 2, broadcast prin strides |
| Relu | i32->i32 | ready | E | max(x,0) pe i32 |

## Cunoscut-defect / dezactivat

(nimic încă)

## Note oracol

- `m0_add_relu` (i32 Add+Relu): ORT wrap-ează în complement față de 2 la
  i32 min/max, conform §5. Confirmat în M0a.
