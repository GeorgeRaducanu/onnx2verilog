#!/usr/bin/env python3
"""Pregătește un model ONNX: convertește opset-ul (--opset), fixează dimensiuni
(--dim), scoate un ZipMap final (--strip-zipmap), rulează shape inference și
onnx.checker. NU schimbă valori. Scrie value_info pentru toți tensorii.

Utilizare:
    prep_model.py in.onnx [--out out.onnx] [--dim nume=val]...
                  [--opset N|keep] [--strip-zipmap]

    --opset N       convertește modelul la opset-ul N înainte de orice altceva.
    --opset keep    nu converti (implicit dacă --opset lipsește).
    --strip-zipmap  dacă ieșirea grafului vine dintr-un nod ZipMap (ai.onnx.ml),
                    scoate nodul și promovează intrarea lui ca ieșire.

Dacă --out lipsește, scrie peste modelul de intrare (in-place).
"""
import argparse
import sys

import onnx
from onnx import shape_inference, version_converter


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


def parse_opset(val):
    """Întoarce None pentru 'keep' (sau lipsă), altfel întregul opset țintă."""
    if val is None or val == "keep":
        return None
    try:
        n = int(val)
    except ValueError:
        sys.exit(f"--opset invalid (aștept întreg sau 'keep'): {val!r}")
    if n < 1:
        sys.exit(f"--opset trebuie să fie >= 1: {val!r}")
    return n


def convert_opset(model, target):
    """Convertește modelul la opset-ul țintă; iese cu mesaj clar la eșec."""
    # version_converter cere un model valid.
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        sys.exit(
            f"prep_model: modelul nu trece checker înainte de conversia opset: {e}\n"
            f"           folosește '--opset keep' pentru a păstra opset-ul original."
        )
    try:
        return version_converter.convert_version(model, target)
    except Exception as e:
        sys.exit(
            f"prep_model: conversia la opset {target} a eșuat: {e}\n"
            f"           folosește '--opset keep' pentru a păstra opset-ul original."
        )


def strip_zipmap(model):
    """Dacă ieșirea grafului vine dintr-un ZipMap (ai.onnx.ml), scoate nodul și
    promovează intrarea lui ca ieșire a grafului."""
    g = model.graph
    if len(g.output) != 1:
        print("prep_model: strip-zipmap: graf fără exact o ieșire; nimic de făcut.")
        return model
    out_name = g.output[0].name

    zip_node = None
    for node in g.node:
        if node.op_type == "ZipMap" and node.domain == "ai.onnx.ml":
            if out_name in node.output:
                zip_node = node
                break

    if zip_node is None:
        print("prep_model: strip-zipmap: nu există ZipMap final; nimic de făcut.")
        return model

    new_out_name = zip_node.input[0]
    g.node.remove(zip_node)

    # Promovează intrarea ZipMap ca ieșire. Dacă există deja un value_info
    # pentru ea, îl refolosim ca să păstrăm dtype/shape.
    new_vi = None
    for vi in g.value_info:
        if vi.name == new_out_name:
            new_vi = vi
            break

    del g.output[:]
    if new_vi is not None:
        g.output.add().CopyFrom(new_vi)
        g.value_info.remove(new_vi)
        tt = new_vi.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tt.elem_type)
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param
                for d in tt.shape.dim]
        print(f"prep_model: strip-zipmap: ieșire nouă {new_out_name!r} "
              f"(dtype={dtype}, shape={dims})")
    else:
        vi = g.output.add()
        vi.name = new_out_name
        print(f"prep_model: strip-zipmap: ieșire nouă {new_out_name!r} "
              f"(dtype/shape indisponibile)")
    return model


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
    ap.add_argument("--opset", default=None,
                    help="opset țintă (întreg) sau 'keep' pentru a nu converti")
    ap.add_argument("--strip-zipmap", action="store_true",
                    help="scoate un nod ZipMap (ai.onnx.ml) final")
    args = ap.parse_args()

    dims = parse_dims(args.dim)
    target_opset = parse_opset(args.opset)
    model = onnx.load(args.model)

    if target_opset is not None:
        model = convert_opset(model, target_opset)
        print(f"prep_model: convertit la opset {target_opset}")

    if args.strip_zipmap:
        model = strip_zipmap(model)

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
