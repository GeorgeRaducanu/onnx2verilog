#!/usr/bin/env python3
"""Generează vectori de verificare pentru nucleele FP (add/mul).

Parametric în dtype: f32, f64, f16, bf16. Produce linii "a b y_expected" cu
biți hex de lățimea corectă (f32=8, f64=16, f16/bf16=4). y_expected = rezultatul
calculat la lățimea nativă = round-to-target(op), cu NaN canonizat la tiparul
canonic al dtype-ului. Acoperă random pe biți + valori speciale per dtype.

Utilizare:
    gen_vectors.py add|mul --dtype f32|f64|f16|bf16 --n N --out file
"""
import argparse
import numpy as np
import ml_dtypes

# dtype -> (numpy_dtype, uint_view, hex_digits, exp_bits, man_bits, canon_nan)
DTYPES = {
    "f32":  (np.float32,        np.uint32, 8,  8,  23, 0x7FC00000),
    "f64":  (np.float64,        np.uint64, 16, 11, 52, 0x7FF8000000000000),
    "f16":  (np.float16,        np.uint16, 4,  5,  10, 0x7E00),
    "bf16": (ml_dtypes.bfloat16, np.uint16, 4,  8,  7,  0x7FC0),
}


def canon(u, uview, man_bits, exp_bits, nanbits):
    """Canonizează orice NaN la tiparul canonic al dtype-ului (pe biți)."""
    u = np.asarray(u, dtype=np.dtype(uview))
    exp_mask = (1 << exp_bits) - 1
    man_mask = (1 << man_bits) - 1
    exp = (u >> man_bits) & np.dtype(uview).type(exp_mask)
    man = u & np.dtype(uview).type(man_mask)
    is_nan = (exp == exp_mask) & (man != 0)
    out = u.copy()
    out[is_nan] = np.dtype(uview).type(nanbits)
    return out


def special_bits(dt):
    """Tipare speciale pe biți, în funcție de dtype."""
    npdt, uview, _, exp_bits, man_bits, _ = DTYPES[dt]
    W = exp_bits + man_bits + 1
    sgn = 1 << (W - 1)
    exp_all = (1 << exp_bits) - 1
    man_top = 1 << (man_bits - 1)
    min_norm = 1 << man_bits
    max_norm = (exp_all - 1) << man_bits | ((1 << man_bits) - 1)
    inf = exp_all << man_bits
    qnan = (exp_all << man_bits) | man_top
    snan = (exp_all << man_bits) | 1
    one = (((1 << (exp_bits - 1)) - 1) << man_bits)  # 1.0
    vals = [
        0, sgn,                       # +0 -0
        1, sgn | 1,                   # cel mai mic subnormal ±
        (1 << man_bits) - 1,          # cel mai mare subnormal
        min_norm, sgn | min_norm,     # cel mai mic normal ±
        max_norm, sgn | max_norm,     # max finit ±
        one, sgn | one,               # ±1.0
        one + (1 << man_bits),        # 2.0
        one - (1 << man_bits),        # 0.5
        inf, sgn | inf,               # ±inf
        qnan, snan,                   # qnan, snan
    ]
    return np.array(vals, dtype=np.dtype(uview))


def gen(op, dt, n, seed):
    npdt, uview, _, exp_bits, man_bits, nanbits = DTYPES[dt]
    rng = np.random.default_rng(seed)
    W = exp_bits + man_bits + 1
    ut = np.dtype(uview).type
    sp = special_bits(dt)

    # produs cartezian de speciale
    A, B = [], []
    for x in sp:
        for y in sp:
            A.append(int(x)); B.append(int(y))
    A = np.array(A, dtype=np.dtype(uview))
    B = np.array(B, dtype=np.dtype(uview))

    # random pe biți bruți (toată lățimea cuvântului)
    ra = rng.integers(0, 1 << W, size=n, dtype=np.uint64).astype(np.dtype(uview))
    rb = rng.integers(0, 1 << W, size=n, dtype=np.uint64).astype(np.dtype(uview))

    # valori "obișnuite": exponent moderat în jurul biasului
    bias = (1 << (exp_bits - 1)) - 1
    lo = max(1, bias - 30)
    hi = min((1 << exp_bits) - 1, bias + 30)
    ea = (rng.integers(lo, hi, size=n, dtype=np.uint64) << man_bits).astype(np.dtype(uview))
    eb = (rng.integers(lo, hi, size=n, dtype=np.uint64) << man_bits).astype(np.dtype(uview))
    ma = rng.integers(0, 1 << man_bits, size=n, dtype=np.uint64).astype(np.dtype(uview))
    mb = rng.integers(0, 1 << man_bits, size=n, dtype=np.uint64).astype(np.dtype(uview))
    sa = (rng.integers(0, 2, size=n, dtype=np.uint64) << (W - 1)).astype(np.dtype(uview))
    sb = (rng.integers(0, 2, size=n, dtype=np.uint64) << (W - 1)).astype(np.dtype(uview))
    na = sa | ea | ma
    nb = sb | eb | mb

    # subnormale dense
    suba = rng.integers(0, 1 << man_bits, size=n // 4, dtype=np.uint64).astype(np.dtype(uview))
    subb = rng.integers(0, 1 << man_bits, size=n // 4, dtype=np.uint64).astype(np.dtype(uview))

    a = np.concatenate([A, ra, na, suba, suba])
    b = np.concatenate([B, rb, nb, subb, subb[::-1] if len(subb) else subb])
    m = min(len(a), len(b))
    a = a[:m]; b = b[:m]

    fa = a.view(npdt)
    fb = b.view(npdt)
    with np.errstate(all="ignore"):
        if op == "add":
            fy = fa + fb
        elif op == "mul":
            fy = fa * fb
        else:
            raise SystemExit("op necunoscut")
    y = canon(np.asarray(fy).view(uview), uview, man_bits, exp_bits, nanbits)
    return a, b, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["add", "mul"])
    ap.add_argument("--dtype", default="f32", choices=list(DTYPES))
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _, _, hexd, _, _, _ = DTYPES[args.dtype]
    a, b, y = gen(args.op, args.dtype, args.n, args.seed)
    with open(args.out, "w") as f:
        for ai, bi, yi in zip(a, b, y):
            f.write(f"{int(ai):0{hexd}x} {int(bi):0{hexd}x} {int(yi):0{hexd}x}\n")
    print(f"gen_vectors: {len(a)} perechi ({args.dtype}) -> {args.out}")


if __name__ == "__main__":
    main()
