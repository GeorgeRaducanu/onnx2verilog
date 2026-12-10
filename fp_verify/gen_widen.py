#!/usr/bin/env python3
"""Vectori pentru o2v_fp_widen (float->f32 exact) și o2v_fp_narrow (f32->float RNE).

widen: linii "x y" cu x = biți tip sursă (hex 4), y = biți f32 (hex 8).
narrow: linii "x y" cu x = biți f32 (hex 8), y = biți tip țintă (hex 4).
"""
import argparse
import numpy as np
import ml_dtypes

FLOATS = {
    "f16": (np.float16, np.uint16, 0x7E00),
    "bf16": (ml_dtypes.bfloat16, np.uint16, 0x7FC0),
    "f32": (np.float32, np.uint32, 0x7FC00000),
}


def canon_u32_nan(u):
    u = np.asarray(u, dtype=np.uint32)
    exp = (u >> 23) & 0xFF
    man = u & 0x7FFFFF
    is_nan = (exp == 0xFF) & (man != 0)
    out = u.copy()
    out[is_nan] = np.uint32(0x7FC00000)
    return out


def canon_narrow(u, npdt, uview, nanbits):
    """Canonizează NaN în tipul țintă (biți)."""
    u = np.asarray(u, dtype=np.dtype(uview))
    f = u.view(npdt)
    out = u.copy()
    isnan = np.isnan(f.astype(np.float32))
    out[isnan] = np.array(nanbits, dtype=np.dtype(uview))
    return out


def all_bit_patterns(uview):
    bits = np.dtype(uview).itemsize * 8
    if bits == 16:
        return np.arange(0, 1 << 16, dtype=np.uint16)
    raise SystemExit("exhaustiv doar pentru 16 biți")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["widen", "narrow"])
    ap.add_argument("--fdtype", default="f16", choices=["f16", "bf16"])
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    npdt, uview, nanbits = FLOATS[args.fdtype]

    lines = []
    if args.mode == "widen":
        # exhaustiv: toate cele 65536 de tipare pe 16 biți.
        u = all_bit_patterns(uview)
        f = u.view(npdt)
        yf = f.astype(np.float32)
        yb = canon_u32_nan(yf.view(np.uint32))
        for xb, ybi in zip(u, yb):
            lines.append(f"{int(xb):04x} {int(ybi):08x}")
    else:  # narrow: f32 -> tip
        # random f32 + speciale, apoi round-once la tip.
        ra = rng.integers(0, 1 << 32, size=args.n, dtype=np.uint64).astype(np.uint32)
        ea = (rng.integers(80, 180, size=args.n, dtype=np.uint32) << 23)
        ma = rng.integers(0, 1 << 23, size=args.n, dtype=np.uint32)
        sa = rng.integers(0, 2, size=args.n, dtype=np.uint32) << 31
        na = sa | ea | ma
        specials = np.array([
            0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000,
            0x7F800001, 0x3F800000, 0xBF800000, 0x00000001, 0x00800000,
            0x477FE000, 0x477FF000, 0x38800000, 0x33800000,
        ], dtype=np.uint32)
        u = np.concatenate([ra, na, specials]).astype(np.uint32)
        f32 = u.view(np.float32)
        yt = f32.astype(npdt)
        yb = canon_narrow(yt.view(uview), npdt, uview, nanbits)
        for xb, ybi in zip(u, yb):
            lines.append(f"{int(xb):08x} {int(ybi):04x}")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_widen: {args.mode} {args.fdtype} {len(lines)} -> {args.out}")


if __name__ == "__main__":
    main()
