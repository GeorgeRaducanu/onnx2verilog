#!/usr/bin/env python3
"""Vectori pentru cast f32<->int, cu semantica Rust `as` (saturare la domeniu,
NaN->0, trunchiere spre zero), pentru a verifica o2v_cast_fp_int."""
import argparse
import numpy as np


def rust_f2i(f, bits, signed):
    """Replica saturarea Rust `as iN/uN` pentru f32."""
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
    # reprezentare pe `bits` (complement față de 2 pentru signed)
    mask = (1 << bits) - 1
    return [v & mask for v in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", choices=["f2i", "i2f"])
    ap.add_argument("--bits", type=int, default=32)
    ap.add_argument("--signed", type=int, default=1)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    bits = args.bits
    signed = bool(args.signed)

    lines = []
    if args.dir == "f2i":
        # mix: valori mici, mari, fracționare, speciale.
        small = rng.uniform(-10, 10, size=args.n // 3).astype(np.float32)
        mid = rng.uniform(-1e9, 1e9, size=args.n // 3).astype(np.float32)
        huge = (rng.standard_normal(args.n // 3).astype(np.float32)
                * np.float32(1e30))
        specials = np.array([0.0, -0.0, 0.5, -0.5, 1.9, -1.9,
                             float("inf"), float("-inf"), float("nan"),
                             2147483647.0, -2147483648.0, 9.2e18, -9.2e18,
                             1e-30, 3.4e38, -3.4e38], dtype=np.float32)
        f = np.concatenate([small, mid, huge, specials])
        bitsin = f.view(np.uint32)
        exp = rust_f2i(f, bits, signed)
        for bi, e in zip(bitsin, exp):
            lines.append(f"{int(bi):016x} {int(e):016x}")
    else:  # i2f
        # întregi pe `bits`, inclusiv extreme.
        if bits == 64:
            raw = rng.integers(0, 256, size=args.n * 8, dtype=np.uint8)
            u = raw.view(np.uint64)[: args.n]
        else:
            u = rng.integers(0, 1 << bits, size=args.n, dtype=np.uint64)
        extremes = np.array(
            [0, 1, (1 << (bits - 1)) - 1, 1 << (bits - 1), (1 << bits) - 1,
             (1 << (bits - 1)) + 1, 123456789, (1 << 24) + 1, (1 << 24) + 3],
            dtype=np.uint64,
        )
        u = np.concatenate([u, extremes]).astype(np.uint64)
        mask = (1 << bits) - 1
        u = (u & np.uint64(mask)).astype(np.uint64)
        if signed:
            # interpretează ca signed folosind int Python (evită overflow C long)
            half = 1 << (bits - 1)
            full = 1 << bits
            iv = np.array(
                [int(x) - full if int(x) >= half else int(x) for x in u],
                dtype=object,
            )
            f = np.array([np.float32(int(x)) for x in iv], dtype=np.float32)
            inbits = (u & np.uint64(mask))
        else:
            f = np.array([np.float32(int(x)) for x in u], dtype=np.float32)
            inbits = u
        fb = f.view(np.uint32)
        for ib, yb in zip(inbits, fb):
            lines.append(f"{int(ib):016x} {int(yb):016x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_cast: {len(lines)} -> {args.out}")


if __name__ == "__main__":
    main()
