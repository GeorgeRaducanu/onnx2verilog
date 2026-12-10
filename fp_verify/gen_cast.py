#!/usr/bin/env python3
"""Vectori pentru cast float<->int, cu semantica Rust `as` (saturare la domeniu,
NaN->0, trunchiere spre zero) pentru DIR=0, și RNE pentru DIR=1.

Parametric în tipul float prin --fdtype {f32,f64,f16,bf16}. Hex-ul emis are
mereu 16 cifre (zero-extins), testbench-ul compară doar biții relevanți.
"""
import argparse
import numpy as np
import ml_dtypes

# (numpy_dtype, uint_view_dtype, word_hex_digits)
FLOATS = {
    "f32": (np.float32, np.uint32, 8),
    "f64": (np.float64, np.uint64, 16),
    "f16": (np.float16, np.uint16, 4),
    "bf16": (ml_dtypes.bfloat16, np.uint16, 4),
}


def to_float_array(vals, npdt):
    return np.asarray(vals, dtype=npdt)


def rust_f2i(f, bits, signed):
    """Replica saturarea Rust `as iN/uN`."""
    out = []
    if signed:
        lo = -(1 << (bits - 1))
        hi = (1 << (bits - 1)) - 1
    else:
        lo = 0
        hi = (1 << bits) - 1
    for x in f:
        x = float(x)
        if x != x:  # NaN
            out.append(0)
        elif x == float("inf"):
            out.append(hi)
        elif x == float("-inf"):
            out.append(lo)
        else:
            t = np.trunc(x)
            if t <= lo:
                out.append(lo)
            elif t >= hi:
                out.append(hi)
            else:
                out.append(int(t))
    mask = (1 << bits) - 1
    return [v & mask for v in out]


def float_specials(npdt):
    """Valori speciale în tipul float dat."""
    vals = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.9, -1.9, 2.0, 123.0, -123.0,
            float("inf"), float("-inf"), float("nan")]
    arr = to_float_array(vals, npdt)
    # extreme finite ale tipului
    finfo = ml_dtypes.finfo(npdt) if npdt in (ml_dtypes.bfloat16,) else np.finfo(npdt)
    big = npdt(finfo.max)
    arr = np.concatenate([arr, np.array([big, -big, npdt(finfo.tiny)], dtype=npdt)])
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", choices=["f2i", "i2f"])
    ap.add_argument("--fdtype", default="f32", choices=list(FLOATS))
    ap.add_argument("--bits", type=int, default=32)
    ap.add_argument("--signed", type=int, default=1)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    bits = args.bits
    signed = bool(args.signed)
    npdt, uview, _ = FLOATS[args.fdtype]
    ubits = np.dtype(uview).itemsize * 8

    lines = []
    if args.dir == "f2i":
        small = rng.uniform(-10, 10, size=args.n // 3)
        mid = rng.uniform(-1e9, 1e9, size=args.n // 3)
        huge = rng.standard_normal(args.n // 3) * 1e30
        f = np.concatenate([
            to_float_array(small, npdt),
            to_float_array(mid, npdt),
            to_float_array(huge, npdt),
            float_specials(npdt),
            to_float_array([2147483647.0, -2147483648.0, 9.2e18, -9.2e18,
                            4.2e9, 65504.0, -65504.0], npdt),
        ])
        bitsin = f.view(uview).astype(np.uint64)
        exp = rust_f2i(f, bits, signed)
        for bi, e in zip(bitsin, exp):
            lines.append(f"{int(bi):016x} {int(e):016x}")
    else:  # i2f
        if bits >= 64:
            raw = rng.integers(0, 256, size=args.n * 8, dtype=np.uint8)
            u = raw.view(np.uint64)[: args.n]
        else:
            u = rng.integers(0, 1 << bits, size=args.n, dtype=np.uint64)
        extremes = np.array(
            [0, 1, (1 << (bits - 1)) - 1, 1 << (bits - 1), (1 << bits) - 1,
             (1 << (bits - 1)) + 1, 123456789, (1 << 24) + 1, (1 << 24) + 3,
             255, 256, 2048, 2049],
            dtype=np.uint64,
        )
        u = np.concatenate([u, extremes]).astype(np.uint64)
        mask = (1 << bits) - 1
        u = u & np.uint64(mask)
        if signed:
            half = 1 << (bits - 1)
            full = 1 << bits
            iv = [int(x) - full if int(x) >= half else int(x) for x in u]
            f = to_float_array([float(x) for x in iv], npdt)
            inbits = u
        else:
            f = to_float_array([float(int(x)) for x in u], npdt)
            inbits = u
        fb = f.view(uview).astype(np.uint64)
        for ib, yb in zip(inbits, fb):
            lines.append(f"{int(ib):016x} {int(yb):016x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_cast: {len(lines)} ({args.fdtype}) -> {args.out}")


if __name__ == "__main__":
    main()
