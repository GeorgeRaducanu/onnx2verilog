#!/usr/bin/env python3
"""Vectori pentru o2v_quantize_linear:
   y = saturate( rint_even(x / scale) + zp )  în domeniul int de ieșire.
Toate etapele în f32 (x/scale cu np.float32), RNE = np.rint (ties-to-even).

Format fișier:
  linia 1: NUMEL OUT_W OUT_SGN HAS_ZP SCALE_HEX ZP_HEX
  apoi NUMEL linii: x_hex y_hex
(scale și zp sunt scalari — un singur hex în antet; y_hex pe OUT_W biți, mascat.)
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--out-w", type=int, default=8)
    ap.add_argument("--signed", type=int, default=0)
    ap.add_argument("--has-zp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.n
    ow = args.out_w
    signed = bool(args.signed)
    has_zp = bool(args.has_zp)

    if signed:
        lo, hi = -(1 << (ow - 1)), (1 << (ow - 1)) - 1
    else:
        lo, hi = 0, (1 << ow) - 1

    # scale f32 pozitiv, variat.
    scale = np.float32(abs(rng.standard_normal()) * 0.05 + 0.01)
    if scale == 0:
        scale = np.float32(0.02)
    zp = 0
    if has_zp:
        zp = int(rng.integers(lo, hi + 1))

    # x: valori care produc câturi acoperind întreg domeniul + saturare la capete.
    span = (hi - lo)
    center = (scale * np.float32(-zp)).astype(np.float32)
    n_ties = n // 20
    n_main = n - n_ties
    x_main = (rng.standard_normal(n_main).astype(np.float32)
              * (scale * np.float32(span)) + center).astype(np.float32)
    # valori exact la jumătăți (ties) ca să exercităm ties-to-even.
    ties = ((rng.integers(lo - zp, hi - zp + 1, size=n_ties).astype(np.float32)
             + np.float32(0.5)) * scale).astype(np.float32)
    x = np.concatenate([x_main, ties]).astype(np.float32)   # exact n elemente

    q = np.rint((x / scale).astype(np.float32))   # ties-to-even
    y = q + np.float32(zp)
    y = np.clip(y, lo, hi).astype(np.int64)

    mask = (1 << ow) - 1
    xu = x.view(np.uint32)
    su = np.float32(scale).view(np.uint32)
    zpu = zp & mask

    lines = [f"{len(x)} {ow} {int(signed)} {int(has_zp)} {int(su):08x} {zpu:0{(ow+3)//4}x}"]
    for xb, yb in zip(xu, y):
        lines.append(f"{int(xb):08x} {int(yb) & mask:0{(ow+3)//4}x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_quant: n={len(x)} ow={ow} signed={int(signed)} zp={zp} "
          f"scale={float(scale):.6g} -> {args.out}")


if __name__ == "__main__":
    main()
