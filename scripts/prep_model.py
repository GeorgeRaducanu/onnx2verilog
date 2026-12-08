#!/usr/bin/env python3
"""Pregătește un model ONNX: fixează dimensiuni (--dim), rulează shape inference
și onnx.checker. NU schimbă valori. Scrie value_info pentru toate tensorii.

Utilizare:
    prep_model.py in.onnx [--out out.onnx] [--dim nume=val]...

Dacă --out lipsește, scrie peste modelul de intrare (in-place).
"""
import argparse
import sys

import onnx
from onnx import shape_inference


def parse_dims(items):
    dims = {}
    for item in items or []:
        if "=" not in item:
            sys.exit(f"--dim invalid (aștept nume=val): {item!r}")
        name, val = item.split("=", 1)
        try:
            dims[name] = int(val)
        except ValueError:
            sys.exit(f"--dim valoare non-întreagă: {item!r}")
    return dims


def fix_dynamic_dims(model, dims):
    """Înlocuiește dim_param cunoscute cu valori fixe pe intrări/ieșiri."""
    def fix(vi):
        tt = vi.type.tensor_type
        for d in tt.shape.dim:
            if d.HasField("dim_param") and d.dim_param in dims:
                d.ClearField("dim_param")
                d.dim_value = dims[d.dim_param] if d.dim_param in dims else d.dim_value
    # dim_param dispare după ClearField; aplică explicit
    for vi in list(model.graph.input) + list(model.graph.output):
        tt = vi.type.tensor_type
        for d in tt.shape.dim:
            if d.HasField("dim_param") and d.dim_param in dims:
                name = d.dim_param
                d.Clear()
                d.dim_value = dims[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dim", action="append", default=[])
    args = ap.parse_args()

    dims = parse_dims(args.dim)
    model = onnx.load(args.model)

    if dims:
        fix_dynamic_dims(model, dims)

    onnx.checker.check_model(model)
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred)

    out = args.out or args.model
    onnx.save(inferred, out)
    print(f"prep_model: scris {out} (value_info: {len(inferred.graph.value_info)})")


if __name__ == "__main__":
    main()
