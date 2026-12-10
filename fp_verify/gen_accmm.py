#!/usr/bin/env python3
"""Generează cazuri pentru o2v_fp_matmul_acc (acumulare f32, rotunjire finală
unică) pentru f16/bf16. Dimensiuni M/N/K FIXE pe fișier (nucleul le elaborează
static); fișierul conține mai multe cazuri random cu aceleași dimensiuni.

Referința replică EXACT nucleul:
  - fiecare element A/B (f16/bf16) lărgit EXACT la f32 (astype float32),
  - produs f32 (RNE), acumulare f32 secvențială în ordinea crescătoare a lui k,
    acc init = +0.0 (fără FMA),
  - acumulatorul f32 final îngustat O SINGURĂ DATĂ la tipul de ieșire (RNE).

Format fișier:
  linia 1: NCASES M N K
  apoi, pentru fiecare caz: M*K cuvinte A, K*N cuvinte B, M*N cuvinte Y (hex),
  câte unul pe linie, în această ordine.
"""
import argparse
import numpy as np
import ml_dtypes

DT = {
    "f16":  (np.float16, np.uint16, 4),
    "bf16": (ml_dtypes.bfloat16, np.uint16, 4),
}


def ref_matmul(A, B, npdt):
    M, K = A.shape
    _, N = B.shape
    Af = A.astype(np.float32)
    Bf = B.astype(np.float32)
    Y = np.empty((M, N), dtype=npdt)
    for i in range(M):
        for j in range(N):
            acc = np.float32(0.0)
            for k in range(K):
                prod = np.float32(Af[i, k] * Bf[k, j])
                acc = np.float32(acc + prod)
            Y[i, j] = npdt(acc)
    return Y


def rand_mat(shape, npdt, rng):
    vals = rng.standard_normal(size=shape).astype(np.float32) * np.float32(3.0)
    mask = rng.random(size=shape) < 0.1
    vals[mask] *= np.float32(20.0)
    return vals.astype(npdt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="f16", choices=list(DT))
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    npdt, uview, hexd = DT[args.dtype]
    rng = np.random.default_rng(args.seed)
    M, N, K = args.M, args.N, args.K

    def hx(u):
        return f"{int(u):0{hexd}x}"

    lines = [f"{args.cases} {M} {N} {K}"]
    for _ in range(args.cases):
        A = rand_mat((M, K), npdt, rng)
        B = rand_mat((K, N), npdt, rng)
        Y = ref_matmul(A, B, npdt)
        for v in A.reshape(-1).view(uview):
            lines.append(hx(v))
        for v in B.reshape(-1).view(uview):
            lines.append(hx(v))
        for v in Y.reshape(-1).view(uview):
            lines.append(hx(v))

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_accmm: {args.cases} cazuri {args.dtype} M={M} N={N} K={K} -> {args.out}")


if __name__ == "__main__":
    main()
