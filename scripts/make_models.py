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


MODELS = {
    "m0_add_relu": m0_add_relu,
}


def main():
    want = sys.argv[1:] or list(MODELS)
    for name in want:
        if name not in MODELS:
            sys.exit(f"model necunoscut: {name} (disponibile: {list(MODELS)})")
        MODELS[name]()


if __name__ == "__main__":
    main()
