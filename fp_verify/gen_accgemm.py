#!/usr/bin/env python3
"""Cazuri pentru o2v_fp_gemm_acc (acumulare f32, alpha/beta/C în f32, O SINGURĂ
rotunjire finală) pentru f16/bf16. Dimensiuni M/N/K fixe pe fișier.

Referința (fără transpuneri; TRANSA=TRANSB=0, HAS_C=1, broadcast C[N]):
  acc f32 = sum_k widen(A[i,k])*widen(B[k,j]) (mul/add f32 RNE, acc init +0),
  y_f32   = alpha_f32 * acc + beta_f32 * widen(C[j]),
  Y[i,j]  = narrow(y_f32).  alpha/beta sunt tipare f32 (hex 8).

Format: "NCASES M N K ALPHA BETA", apoi per caz: M*K (A), K*N (B), N (C), M*N (Y).
"""
import argparse
import numpy as np
import ml_dtypes

DT = {"f16": (np.float16, np.uint16, 4), "bf16": (ml_dtypes.bfloat16, np.uint16, 4)}


def ref(A, B, C, alpha_u, beta_u, npdt):
    M, K = A.shape
    _, N = B.shape
    Af = A.astype(np.float32); Bf = B.astype(np.float32); Cf = C.astype(np.float32)
    alpha = np.uint32(alpha_u).view(np.float32)
    beta = np.uint32(beta_u).view(np.float32)
    Y = np.empty((M, N), dtype=npdt)
    for i in range(M):
        for j in range(N):
            acc = np.float32(0.0)
            for k in range(K):
                acc = np.float32(acc + np.float32(Af[i, k] * Bf[k, j]))
            ya = np.float32(alpha * acc)
            bc = np.float32(beta * Cf[j])
            Y[i, j] = npdt(np.float32(ya + bc))
    return Y


def rmat(shape, npdt, rng):
    v = rng.standard_normal(size=shape).astype(np.float32) * np.float32(2.0)
    return v.astype(npdt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="f16", choices=list(DT))
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--alpha", default="3fc00000")  # 1.5 f32
    ap.add_argument("--beta", default="40000000")   # 2.0 f32
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    npdt, uview, hexd = DT[args.dtype]
    rng = np.random.default_rng(args.seed)
    M, N, K = args.M, args.N, args.K
    au = int(args.alpha, 16); bu = int(args.beta, 16)

    def hx(u): return f"{int(u):0{hexd}x}"
    lines = [f"{args.cases} {M} {N} {K} {au:08x} {bu:08x}"]
    for _ in range(args.cases):
        A = rmat((M, K), npdt, rng); B = rmat((K, N), npdt, rng); C = rmat((N,), npdt, rng)
        Y = ref(A, B, C, au, bu, npdt)
        for v in A.reshape(-1).view(uview): lines.append(hx(v))
        for v in B.reshape(-1).view(uview): lines.append(hx(v))
        for v in C.reshape(-1).view(uview): lines.append(hx(v))
        for v in Y.reshape(-1).view(uview): lines.append(hx(v))
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_accgemm: {args.cases} {args.dtype} M={M} N={N} K={K} -> {args.out}")


if __name__ == "__main__":
    main()
