#!/usr/bin/env python3
"""Generează vectori de verificare pentru nucleele FP (add/mul) f32.

Produce un fișier hex cu linii "a b y_expected" (biți f32, 8 cifre hex fiecare),
unde y_expected = numpy float32 (a OP b), cu NaN canonizat la 7fc00000.
Acoperă: random (uniform pe biți), subnormale, normale mici/mari, ±0, ±inf, NaN.

Utilizare:
    gen_vectors.py add|mul --n 200000 --seed 0 --out vectors_add.txt
"""
import argparse
import numpy as np

CANON_NAN = np.uint32(0x7FC00000)


def canon(u):
    """Canonizează orice NaN f32 (biți uint32) la 0x7fc00000."""
    u = u.astype(np.uint32)
    exp = (u >> 23) & 0xFF
    man = u & 0x7FFFFF
    is_nan = (exp == 0xFF) & (man != 0)
    out = u.copy()
    out[is_nan] = CANON_NAN
    return out


def special_bits():
    vals = [
        0x00000000,  # +0
        0x80000000,  # -0
        0x00000001,  # smallest subnormal +
        0x80000001,  # smallest subnormal -
        0x007FFFFF,  # largest subnormal +
        0x00800000,  # smallest normal +
        0x80800000,  # smallest normal -
        0x7F7FFFFF,  # max finite +
        0xFF7FFFFF,  # max finite -
        0x3F800000,  # 1.0
        0xBF800000,  # -1.0
        0x40000000,  # 2.0
        0x3F000000,  # 0.5
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x7FC00000,  # qnan
        0x7F800001,  # snan
        0x33800000,  # ~1e-7
        0x4B000000,  # 8388608.0 (2^23)
        0x7E800000,  # large ~1e38
    ]
    return np.array(vals, dtype=np.uint32)


def gen(op, n, seed):
    rng = np.random.default_rng(seed)
    sp = special_bits()
    # produse carteziene de speciale
    A = []
    B = []
    for x in sp:
        for y in sp:
            A.append(x)
            B.append(y)
    A = list(A)
    B = list(B)
    # random pe biți bruți
    ra = rng.integers(0, 1 << 32, size=n, dtype=np.uint64).astype(np.uint32)
    rb = rng.integers(0, 1 << 32, size=n, dtype=np.uint64).astype(np.uint32)
    # amestec: multe valori "obișnuite" (exponent moderat) pentru densitate
    ea = rng.integers(100, 160, size=n, dtype=np.uint32) << 23
    eb = rng.integers(100, 160, size=n, dtype=np.uint32) << 23
    ma = rng.integers(0, 1 << 23, size=n, dtype=np.uint32)
    mb = rng.integers(0, 1 << 23, size=n, dtype=np.uint32)
    sa = rng.integers(0, 2, size=n, dtype=np.uint32) << 31
    sb = rng.integers(0, 2, size=n, dtype=np.uint32) << 31
    na = sa | ea | ma
    nb = sb | eb | mb
    # subnormale dense
    suba = rng.integers(0, 1 << 23, size=n // 4, dtype=np.uint32)
    subb = rng.integers(0, 1 << 23, size=n // 4, dtype=np.uint32)

    a = np.concatenate([np.array(A, dtype=np.uint32), ra, na, suba, suba]).astype(np.uint32)
    b = np.concatenate([np.array(B, dtype=np.uint32), rb, nb, subb, subb[::-1] if len(subb) else subb]).astype(np.uint32)
    m = min(len(a), len(b))
    a = a[:m]
    b = b[:m]

    fa = a.view(np.float32)
    fb = b.view(np.float32)
    with np.errstate(all="ignore"):
        if op == "add":
            fy = fa + fb
        elif op == "mul":
            fy = fa * fb
        else:
            raise SystemExit("op necunoscut")
    y = canon(fy.view(np.uint32))
    return a, b, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["add", "mul"])
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a, b, y = gen(args.op, args.n, args.seed)
    with open(args.out, "w") as f:
        for ai, bi, yi in zip(a, b, y):
            f.write(f"{int(ai):08x} {int(bi):08x} {int(yi):08x}\n")
    print(f"gen_vectors: {len(a)} perechi -> {args.out}")


if __name__ == "__main__":
    main()
