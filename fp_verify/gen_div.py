#!/usr/bin/env python3
"""Vectori pentru o2v_fp_div: împărțire f32 bit-exact cu numpy np.float32 a/b.
Emite linii "a b y" (hex, 8 cifre). Include valori random pe game largi plus
cazuri speciale (zero, subnormale, inf, NaN, extreme).
"""
import argparse
import numpy as np


def hx(u):
    return f"{int(u) & 0xFFFFFFFF:08x}"


def specials():
    v = [
        0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 3.0, 7.0,
        float("inf"), float("-inf"), float("nan"),
        np.finfo(np.float32).max, np.finfo(np.float32).tiny,
        np.finfo(np.float32).smallest_subnormal,
        1e-40, -1e-40, 1e38, -1e38, 123456.789, 0.000123,
    ]
    return np.array(v, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.n

    def rand_block(count):
        # bits aleatorii => acoperă tot spațiul f32 (inclusiv subnormale/NaN/inf)
        u = rng.integers(0, 1 << 32, size=count, dtype=np.uint64).astype(np.uint32)
        return u.view(np.float32)

    # amestec: biți puri + valori pe game "obișnuite"
    a_rand = rand_block(n // 2)
    b_rand = rand_block(n // 2)
    scale = np.float32(2.0) ** rng.integers(-30, 30, size=n - n // 2).astype(np.int32)
    a_norm = (rng.standard_normal(n - n // 2).astype(np.float32) * scale)
    b_norm = (rng.standard_normal(n - n // 2).astype(np.float32)
              * (np.float32(2.0) ** rng.integers(-30, 30, size=n - n // 2).astype(np.int32)))

    sp = specials()
    ai = np.repeat(sp, len(sp))
    bi = np.tile(sp, len(sp))

    a = np.concatenate([a_rand, a_norm, ai]).astype(np.float32)
    b = np.concatenate([b_rand, b_norm, bi]).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        y = (a / b).astype(np.float32)

    au = a.view(np.uint32)
    bu = b.view(np.uint32)
    yu = y.view(np.uint32)

    # Canonicalizează NaN la 0x7FC00000 (nucleul emite NaN canonic).
    def canon(arr_u, arr_f):
        out = arr_u.copy()
        isnan = np.isnan(arr_f)
        out[isnan] = np.uint32(0x7FC00000)
        return out

    yu = canon(yu, y)

    lines = [f"{hx(x)} {hx(z)} {hx(w)}" for x, z, w in zip(au, bu, yu)]
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"gen_div: {len(lines)} -> {args.out}")


if __name__ == "__main__":
    main()
