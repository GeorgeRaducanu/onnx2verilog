#!/usr/bin/env python3
"""Oracol: generează vectori de test și ieșirile de referință pentru un model.

Lanț de oracole (--oracle auto): ORT -> onnx.reference.ReferenceEvaluator -> emu.
Primul care rulează întregul graf produce rezultatele (plan §3, §8).

Scrie vectors.json cu biți hex (fără pierderi la conversie).

Utilizare:
    make_golden.py model.onnx [--out vectors.json] [--oracle auto|ort|ref|emu]
                   [--seed N] [--random N] [--kinds random,edge,special]
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o2v_common import DTYPE_INFO, dtype_name, from_bits, np_dtype, to_bits  # noqa: E402


def graph_inputs(model):
    """Intrările grafului care NU sunt inițializeri, cu (nume, enum, shape)."""
    init_names = {i.name for i in model.graph.initializer}
    out = []
    for vi in model.graph.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        shape = [d.dim_value for d in tt.shape.dim]
        out.append((vi.name, tt.elem_type, shape))
    return out


def graph_outputs(model):
    out = []
    for vi in model.graph.output:
        tt = vi.type.tensor_type
        shape = [d.dim_value for d in tt.shape.dim]
        out.append((vi.name, tt.elem_type, shape))
    return out


def is_int(enum):
    name = dtype_name(enum)
    return name.startswith(("i", "u")) and name != "inf" or name == "bool"


def int_limits(enum):
    nd = np_dtype(enum)
    if enum == TensorProto.BOOL:
        return 0, 1
    info = np.iinfo(nd)
    return int(info.min), int(info.max)


def gen_random(rng, enum, shape, n, frange=None, imax=None):
    """n mostre de forma `shape` pentru dtype.

    `imax`: dacă e dat, intrările întregi sunt uniforme în [0, imax) — util pentru
    tensori de indici (Gather) care trebuie să rămână în domeniul valid."""
    numel = int(np.prod(shape)) if shape else 1
    name = dtype_name(enum)
    cases = []
    if name == "bool":
        for _ in range(n):
            cases.append(rng.integers(0, 2, size=numel).astype(bool).reshape(shape))
    elif name.startswith(("i", "u")):
        lo, hi = int_limits(enum)
        nd = np_dtype(enum)
        bits = DTYPE_INFO[enum][1]
        for _ in range(n):
            if imax is not None:
                vals = rng.integers(0, int(imax), size=numel)
                cases.append(vals.astype(nd).reshape(shape))
            elif bits >= 64:
                # rng.integers nu acoperă tot domeniul pe 64b; generăm biți bruți.
                raw = rng.integers(0, 256, size=numel * 8, dtype=np.uint8)
                u = raw.view(np.uint64)[:numel]
                cases.append(u.astype(nd).reshape(shape))
            else:
                vals = rng.integers(lo, hi, size=numel, endpoint=True)
                cases.append(vals.astype(nd).reshape(shape))
    elif frange is not None:
        # domeniu restrâns, uniform (pentru Cast float->int reproductibil).
        for _ in range(n):
            v = rng.uniform(-frange, frange, size=numel)
            cases.append(_to_float(v, enum).reshape(shape))
    else:
        for _ in range(n):
            u = rng.uniform(-4.0, 4.0, size=numel)
            mag = np.exp(rng.uniform(-10, 10, size=numel)) * rng.choice([-1, 1], size=numel)
            pick = rng.random(numel) < 0.5
            v = np.where(pick, u, mag)
            cases.append(_to_float(v, enum).reshape(shape))
    return cases


def _to_float(v, enum):
    name = dtype_name(enum)
    if name == "bf16":
        import ml_dtypes
        return np.asarray(v).astype(ml_dtypes.bfloat16)
    return np.asarray(v).astype(np_dtype(enum))


def gen_edge(enum, shape):
    """Un set de cazuri de margine, fiecare umplând tot tensorul cu o valoare."""
    numel = int(np.prod(shape)) if shape else 1
    name = dtype_name(enum)
    vals = []
    if name == "bool":
        vals = [0, 1]
    elif name.startswith(("i", "u")):
        lo, hi = int_limits(enum)
        vals = [0, 1, lo, hi, lo + 1, hi - 1]
        if name.startswith("i"):
            vals.append(-1)
        vals = sorted(set(vals))
    else:
        nd = ml_float(enum)
        info = float_info(enum)
        vals = [0.0, -0.0, info["smallest_sub"], info["smallest_normal"],
                info["max"], -info["max"], 1.0, -1.0, 2.0, 0.5]
        cases = []
        for val in vals:
            arr = np.full(numel, val, dtype=nd).reshape(shape)
            cases.append(arr)
        return cases
    cases = []
    for val in vals:
        arr = np.full(numel, val, dtype=np_dtype(enum)).reshape(shape)
        cases.append(arr)
    return cases


def gen_special(enum, shape):
    """Cazuri speciale float: ±inf, NaN (doar pentru dtype-uri float)."""
    name = dtype_name(enum)
    if not (name in ("f32", "f64", "f16", "bf16")):
        return []
    numel = int(np.prod(shape)) if shape else 1
    nd = ml_float(enum)
    inf = np.array(np.inf, dtype=nd)
    vals = [inf, -inf, np.array(np.nan, dtype=nd)]
    cases = []
    for val in vals:
        cases.append(np.full(numel, val, dtype=nd).reshape(shape))
    return cases


def ml_float(enum):
    name = dtype_name(enum)
    if name == "bf16":
        import ml_dtypes
        return ml_dtypes.bfloat16
    return np_dtype(enum)


def float_info(enum):
    nd = ml_float(enum)
    info = np.finfo(nd)
    return {
        "smallest_sub": float(info.smallest_subnormal),
        "smallest_normal": float(info.tiny),
        "max": float(info.max),
    }


# ---- Oracole ----

def run_ort(model, feeds_np):
    import onnxruntime as ort
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    out_names = [o.name for o in sess.get_outputs()]
    res = sess.run(out_names, feeds_np)
    return dict(zip(out_names, res))


def run_ref(model, feeds_np):
    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)
    out_names = [o.name for o in model.graph.output]
    res = sess.run(out_names, feeds_np)
    return dict(zip(out_names, res))


ORACLES = {"ort": run_ort, "ref": run_ref}


def pick_oracle(model, feeds_np, which):
    order = ["ort", "ref"] if which == "auto" else [which]
    errors = []
    for name in order:
        try:
            out = ORACLES[name](model, feeds_np)
            return name, out
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
    raise RuntimeError("niciun oracol nu a rulat modelul:\n  " + "\n  ".join(errors))


def _expose_all_node_outputs(model):
    """Adaugă fiecare ieșire de nod ca ieșire de graf, apoi re-rulează shape
    inference. Ieșirile originale rămân primele, în ordine."""
    from onnx import shape_inference

    g = model.graph
    existing = {o.name for o in g.output}
    # value_info-urile cunoscute pentru tip/shape
    vi_by_name = {vi.name: vi for vi in g.value_info}
    vi_by_name.update({vi.name: vi for vi in g.input})
    vi_by_name.update({vi.name: vi for vi in g.output})

    for node in g.node:
        for out in node.output:
            if not out or out in existing:
                continue
            existing.add(out)
            if out in vi_by_name:
                g.output.append(vi_by_name[out])
            else:
                # tip necunoscut: lăsăm shape inference să-l completeze
                vi = g.output.add()
                vi.name = out
    model = shape_inference.infer_shapes(model, strict_mode=False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--oracle", default="auto", choices=["auto", "ort", "ref"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random", type=int, default=50)
    ap.add_argument("--kinds", default="random,edge")
    ap.add_argument(
        "--imax",
        type=int,
        default=None,
        help="dacă e dat, intrările întregi random sunt uniforme în [0, imax) — "
        "pentru tensori de indici (Gather) care trebuie să rămână valizi",
    )
    ap.add_argument(
        "--frange",
        type=float,
        default=None,
        help="dacă e dat, mostrele float random sunt uniforme în [-frange, frange] "
        "(și se dezactivează amestecul exponențial) — util pentru Cast float->int "
        "unde domeniul trebuie să rămână reprezentabil ca întreg",
    )
    ap.add_argument(
        "--dump-all",
        action="store_true",
        help="adaugă fiecare ieșire de nod ca ieșire de graf (pentru check --per-node)",
    )
    args = ap.parse_args()

    model = onnx.load(args.model)

    if args.dump_all:
        model = _expose_all_node_outputs(model)

    ins = graph_inputs(model)
    outs = graph_outputs(model)
    rng = np.random.default_rng(args.seed)
    kinds = args.kinds.split(",")

    # Construiește intrările per caz. Toate intrările au același shape-set.
    per_input_cases = {}
    counts = []
    for name, enum, shape in ins:
        col = []
        if "random" in kinds:
            col += gen_random(rng, enum, shape, args.random, frange=args.frange, imax=args.imax)
        if "edge" in kinds:
            col += gen_edge(enum, shape)
        if "special" in kinds:
            col += gen_special(enum, shape)
        per_input_cases[name] = col
        counts.append(len(col))
    n_cases = min(counts) if counts else 0
    if n_cases == 0:
        sys.exit("niciun caz generat (fără intrări sau fără kinds)")

    oracle_used = None
    cases = []
    for i in range(n_cases):
        feeds_np = {}
        feeds_rec = {}
        for name, enum, shape in ins:
            arr = per_input_cases[name][i]
            feeds_np[name] = arr
            feeds_rec[name] = {
                "dtype": dtype_name(enum),
                "shape": list(shape),
                "bits": to_bits(arr, enum),
            }
        used, res = pick_oracle(model, feeds_np, args.oracle)
        oracle_used = used
        exp_rec = {}
        for name, enum, shape in outs:
            arr = res[name]
            exp_rec[name] = {
                "dtype": dtype_name(enum),
                "shape": list(shape),
                "bits": to_bits(arr, enum),
            }
        cases.append({"inputs": feeds_rec, "expected": exp_rec})

    doc = {
        "model": os.path.basename(args.model),
        "oracle": oracle_used,
        "inputs": [{"name": n, "dtype": dtype_name(e), "shape": list(s)} for n, e, s in ins],
        "outputs": [{"name": n, "dtype": dtype_name(e), "shape": list(s)} for n, e, s in outs],
        "cases": cases,
    }
    out = args.out or os.path.splitext(args.model)[0] + ".vectors.json"
    with open(out, "w") as f:
        json.dump(doc, f)
    print(f"make_golden: {len(cases)} cazuri, oracol={oracle_used} -> {out}")


if __name__ == "__main__":
    main()
