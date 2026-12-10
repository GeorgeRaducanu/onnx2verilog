#!/usr/bin/env python3
"""Cazuri pentru o2v_matmulinteger:
   Y[M,N] int32 = (int32(A) - a_zp) @ (int32(B) - b_zp)
A,B int8/uint8; a_zp/b_zp scalari de același tip (sau absenți => 0).
Dimensiuni M/N/K fixe pe fișier.

Format fișier:
  linia 1: NCASES M N K A_SGN B_SGN HAS_AZP HAS_BZP
  pentru fiecare caz: M*K octeți A, K*N octeți B, [a_zp], [b_zp], M*N cuvinte Y.
  A/B în hex pe 2 cifre (mascat la 8 biți), zp la fel, Y pe 8 cifre (int32 mascat).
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
    ap.add_argument("--has-azp", type=int, default=1)
    ap.add_argument("--has-bzp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    M, N, K = args.M, args.N, args.K
    a_sgn, b_sgn = bool(args.a_sgn), bool(args.b_sgn)
    has_azp, has_bzp = bool(args.has_azp), bool(args.has_bzp)

    def dom(sgn):
        return (-128, 127) if sgn else (0, 255)

    alo, ahi = dom(a_sgn)
    blo, bhi = dom(b_sgn)

    def pick_zp(lo, hi):
        # favorizăm extremele de domeniu + random
        cand = [lo, hi, 0, (lo + hi) // 2]
        return int(rng.choice(cand + [int(rng.integers(lo, hi + 1))]))

    lines = [f"{args.cases} {M} {N} {K} {int(a_sgn)} {int(b_sgn)} "
             f"{int(has_azp)} {int(has_bzp)}"]
    for c in range(args.cases):
        A = rng.integers(alo, ahi + 1, size=(M, K), dtype=np.int64)
        B = rng.integers(blo, bhi + 1, size=(K, N), dtype=np.int64)
        # forțează unele valori la extreme pentru saturare/zp la capete
        if c % 5 == 0:
            A[:] = ahi
            B[:] = blo
        azp = pick_zp(alo, ahi) if has_azp else 0
        bzp = pick_zp(blo, bhi) if has_bzp else 0
        Y = (A - azp) @ (B - bzp)      # int64 exact, apoi mascăm la int32
        for v in A.reshape(-1):
            lines.append(f"{int(v) & 0xFF:02x}")
        for v in B.reshape(-1):
            lines.append(f"{int(v) & 0xFF:02x}")
        if has_azp:
            lines.append(f"{azp & 0xFF:02x}")
        if has_bzp:
            lines.append(f"{bzp & 0xFF:02x}")
        for v in Y.reshape(-1):
            lines.append(f"{int(v) & 0xFFFFFFFF:08x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_mmint: {args.cases} cazuri M={M} N={N} K={K} "
          f"a_sgn={int(a_sgn)} b_sgn={int(b_sgn)} azp={int(has_azp)} "
          f"bzp={int(has_bzp)} -> {args.out}")


if __name__ == "__main__":
    main()
