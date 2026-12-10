#!/usr/bin/env python3
"""Cazuri pentru o2v_qlinear_matmul:
   i32  = (int32(a)-a_zp) @ (int32(b)-b_zp)        (exact)
   real = ((f32(i32)*a_scale)*b_scale)/y_scale     (f32 left-assoc, fiecare rotunjit)
   y    = saturate( rint_even(real) + y_zp )       în domeniul lui y.
Dimensiuni M/N/K fixe pe fișier; a,b int8/uint8; scalele scalari f32.

Format fișier:
  linia 1: NCASES M N K A_SGN B_SGN Y_SGN Y_W A_SC B_SC Y_SC A_ZP B_ZP Y_ZP
           (scalele în hex f32; zp a/b pe 8 biți, y_zp pe Y_W biți — toate scalari
            fixați pe fișier)
  pentru fiecare caz: M*K octeți a, K*N octeți b, M*N cuvinte y (Y_W mascat).
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--a-sgn", type=int, default=0)
    ap.add_argument("--b-sgn", type=int, default=0)
    ap.add_argument("--y-sgn", type=int, default=0)
    ap.add_argument("--y-w", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    M, N, K = args.M, args.N, args.K
    a_sgn, b_sgn, y_sgn = bool(args.a_sgn), bool(args.b_sgn), bool(args.y_sgn)
    yw = args.y_w

    def dom(sgn, w=8):
        return (-(1 << (w - 1)), (1 << (w - 1)) - 1) if sgn else (0, (1 << w) - 1)

    alo, ahi = dom(a_sgn)
    blo, bhi = dom(b_sgn)
    ylo, yhi = dom(y_sgn, yw)

    # scale alese astfel încât rezultatul să acopere domeniul y (cu saturare la capete).
    a_scale = np.float32(abs(rng.standard_normal()) * 0.02 + 0.005)
    b_scale = np.float32(abs(rng.standard_normal()) * 0.02 + 0.005)
    # y_scale calibrat ca produsul tipic să cadă în domeniul y.
    typ = np.float32(K * 64.0 * 64.0) * a_scale * b_scale
    y_scale = np.float32(typ / np.float32(max(1, (yhi - ylo)) * 0.5))
    if y_scale == 0:
        y_scale = np.float32(0.01)
    a_zp = int(rng.integers(alo, ahi + 1))
    b_zp = int(rng.integers(blo, bhi + 1))
    y_zp = int(rng.integers(ylo, yhi + 1))

    def ref(a, b):
        i32 = ((a.astype(np.int64) - a_zp) @ (b.astype(np.int64) - b_zp))
        i32 = i32.astype(np.int64)
        f = i32.astype(np.float32)
        p1 = (f * a_scale).astype(np.float32)
        p2 = (p1 * b_scale).astype(np.float32)
        real = (p2 / y_scale).astype(np.float32)
        q = np.rint(real)              # ties-to-even
        yv = q + np.float32(y_zp)
        yv = np.clip(yv, ylo, yhi).astype(np.int64)
        return yv

    mask = (1 << yw) - 1
    head = (f"{args.cases} {M} {N} {K} {int(a_sgn)} {int(b_sgn)} {int(y_sgn)} {yw} "
            f"{int(a_scale.view(np.uint32)):08x} "
            f"{int(b_scale.view(np.uint32)):08x} "
            f"{int(y_scale.view(np.uint32)):08x} "
            f"{a_zp & 0xFF:02x} {b_zp & 0xFF:02x} {y_zp & mask:0{(yw+3)//4}x}")
    lines = [head]
    for c in range(args.cases):
        a = rng.integers(alo, ahi + 1, size=(M, K), dtype=np.int64)
        b = rng.integers(blo, bhi + 1, size=(K, N), dtype=np.int64)
        if c % 7 == 0:      # saturare la capete
            a[:] = ahi; b[:] = bhi
        elif c % 7 == 1:
            a[:] = alo; b[:] = bhi
        y = ref(a, b)
        for v in a.reshape(-1):
            lines.append(f"{int(v) & 0xFF:02x}")
        for v in b.reshape(-1):
            lines.append(f"{int(v) & 0xFF:02x}")
        for v in y.reshape(-1):
            lines.append(f"{int(v) & mask:0{(yw+3)//4}x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_qlmm: {args.cases} cazuri M={M} N={N} K={K} a_sgn={int(a_sgn)} "
          f"b_sgn={int(b_sgn)} y_sgn={int(y_sgn)} a_zp={a_zp} b_zp={b_zp} "
          f"y_zp={y_zp} y_scale={float(y_scale):.5g} -> {args.out}")


if __name__ == "__main__":
    main()
