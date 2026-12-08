#!/usr/bin/env python3
"""Construiește modelele de test cu onnx.helper și le scrie în models/.
Rulează prep_model (shape inference + checker) pe fiecare model.

Utilizare:
    make_models.py [nume_model]...   # fără argumente: toate modelele cunoscute
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")

# Opset implicit pentru modelele v0.1 (ai.onnx).
OPSET = 20


def _finish(graph, name):
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", OPSET)]
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, name + ".onnx")
    onnx.save(model, path)
    print(f"make_models: {path}")
    return path


def m0_add_relu():
    """Y = Relu(X + C), X: i32[1,8], C: i32[1,8] inițializer."""
    rng = np.random.default_rng(0)
    c = rng.integers(-5, 6, size=(1, 8), dtype=np.int64).astype(np.int32)
    c_init = helper.make_tensor(
        "C", TensorProto.INT32, [1, 8], c.flatten().tolist()
    )
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [1, 8])
    add = helper.make_node("Add", ["X", "C"], ["T"], name="add0")
    relu = helper.make_node("Relu", ["T"], ["Y"], name="relu0")
    graph = helper.make_graph(
        [add, relu], "m0_add_relu", [x], [y], initializer=[c_init]
    )
    return _finish(graph, "m0_add_relu")


def _identity_chain(name, onnx_dtype, shape, length=3):
    """X -> Identity -> ... -> Y, pentru testarea transportului unui dtype."""
    x = helper.make_tensor_value_info("X", onnx_dtype, shape)
    y = helper.make_tensor_value_info("Y", onnx_dtype, shape)
    nodes = []
    prev = "X"
    for i in range(length):
        out = "Y" if i == length - 1 else f"t{i}"
        nodes.append(helper.make_node("Identity", [prev], [out], name=f"id{i}"))
        prev = out
    graph = helper.make_graph(nodes, name, [x], [y])
    return _finish(graph, name)


def _make_identity(dtype_name):
    import onnx as _onnx
    enum = {
        "f32": TensorProto.FLOAT,
        "f64": TensorProto.DOUBLE,
        "f16": TensorProto.FLOAT16,
        "bf16": TensorProto.BFLOAT16,
        "i8": TensorProto.INT8,
        "u8": TensorProto.UINT8,
        "i16": TensorProto.INT16,
        "u16": TensorProto.UINT16,
        "i32": TensorProto.INT32,
        "u32": TensorProto.UINT32,
        "i64": TensorProto.INT64,
        "u64": TensorProto.UINT64,
        "bool": TensorProto.BOOL,
    }[dtype_name]
    _ = _onnx
    return lambda: _identity_chain(f"m1_identity_{dtype_name}", enum, [1, 8])


MODELS = {
    "m0_add_relu": m0_add_relu,
}
for _dt in ["f32", "f64", "f16", "bf16", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "bool"]:
    MODELS[f"m1_identity_{_dt}"] = _make_identity(_dt)


def main():
    want = sys.argv[1:] or list(MODELS)
    for name in want:
        if name not in MODELS:
            sys.exit(f"model necunoscut: {name} (disponibile: {list(MODELS)})")
        MODELS[name]()


if __name__ == "__main__":
    main()
