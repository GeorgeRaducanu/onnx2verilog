#!/usr/bin/env python3
"""Vectori pentru o2v_dequantize_linear:
   y(f32) = (f32(x) - f32(x_zp)) * x_scale
x int (IN_W biți, semn IN_SGN), x_scale f32 scalar, x_zp int scalar.

Format fișier:
  linia 1: NUMEL IN_W IN_SGN HAS_ZP SCALE_HEX ZP_HEX
  apoi NUMEL linii: x_hex y_hex   (x pe IN_W biți mascat, y f32 8 cifre)
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--in-w", type=int, default=8)
    ap.add_argument("--signed", type=int, default=0)
    ap.add_argument("--has-zp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.n
    iw = args.in_w
    signed = bool(args.signed)
    has_zp = bool(args.has_zp)

    if signed:
        lo, hi = -(1 << (iw - 1)), (1 << (iw - 1)) - 1
    else:
        lo, hi = 0, (1 << iw) - 1

    scale = np.float32(abs(rng.standard_normal()) * 0.03 + 0.005)
    zp = int(rng.integers(lo, hi + 1)) if has_zp else 0

    x = rng.integers(lo, hi + 1, size=n, dtype=np.int64)
    # include extremele
    ext = np.array([lo, hi, 0, 1, -1 if signed else 0], dtype=np.int64)
    x = np.concatenate([x[: n - len(ext)], ext])

    xf = x.astype(np.float32)
    zpf = np.float32(zp)
    y = ((xf - zpf).astype(np.float32) * scale).astype(np.float32)

    mask = (1 << iw) - 1
    su = np.float32(scale).view(np.uint32)
    yu = y.view(np.uint32)

    lines = [f"{len(x)} {iw} {int(signed)} {int(has_zp)} {int(su):08x} "
             f"{zp & mask:0{(iw+3)//4}x}"]
    for xb, yb in zip(x, yu):
        lines.append(f"{int(xb) & mask:0{(iw+3)//4}x} {int(yb):08x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_dequant: n={len(x)} iw={iw} signed={int(signed)} zp={zp} "
          f"scale={float(scale):.6g} -> {args.out}")


if __name__ == "__main__":
    main()
