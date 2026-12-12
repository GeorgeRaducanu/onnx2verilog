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


def _finish(graph, name, golden_args=None):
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
    # Sidecar cu argumente pentru make_golden (ex. --imax pentru indici, --frange
    # pentru Cast). Scris aici ca modelul să fie reproductibil în poartă/CI
    # (models/ e gitignored, deci sidecarul trebuie regenerat odată cu modelul).
    ga_path = os.path.join(MODELS_DIR, name + ".golden_args")
    if golden_args:
        with open(ga_path, "w") as f:
            f.write(golden_args + "\n")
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


def m1_mlp_i32():
    """MLP 2 straturi pe i32: MatMul + Add(bias) + Relu, x2."""
    rng = np.random.default_rng(1)
    # dimensiuni mici
    din, dh, dout = 4, 6, 3
    w1 = rng.integers(-3, 4, size=(din, dh), dtype=np.int64).astype(np.int32)
    b1 = rng.integers(-2, 3, size=(1, dh), dtype=np.int64).astype(np.int32)
    w2 = rng.integers(-3, 4, size=(dh, dout), dtype=np.int64).astype(np.int32)
    b2 = rng.integers(-2, 3, size=(1, dout), dtype=np.int64).astype(np.int32)
    inits = [
        helper.make_tensor("W1", TensorProto.INT32, [din, dh], w1.flatten().tolist()),
        helper.make_tensor("B1", TensorProto.INT32, [1, dh], b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.INT32, [dh, dout], w2.flatten().tolist()),
        helper.make_tensor("B2", TensorProto.INT32, [1, dout], b2.flatten().tolist()),
    ]
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, din])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [1, dout])
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["m1"], name="mm1"),
        helper.make_node("Add", ["m1", "B1"], ["a1"], name="add1"),
        helper.make_node("Relu", ["a1"], ["h1"], name="relu1"),
        helper.make_node("MatMul", ["h1", "W2"], ["m2"], name="mm2"),
        helper.make_node("Add", ["m2", "B2"], ["a2"], name="add2"),
        helper.make_node("Relu", ["a2"], ["Y"], name="relu2"),
    ]
    graph = helper.make_graph(nodes, "m1_mlp_i32", [x], [y], initializer=inits)
    return _finish(graph, "m1_mlp_i32")


def m1_two_inputs():
    """Două intrări, două ieșiri: exersează I/O multiplu și mai mulți operatori."""
    a = helper.make_tensor_value_info("A", TensorProto.INT32, [1, 6])
    b = helper.make_tensor_value_info("B", TensorProto.INT32, [1, 6])
    s = helper.make_tensor_value_info("S", TensorProto.INT32, [1, 6])
    d = helper.make_tensor_value_info("D", TensorProto.INT32, [1, 6])
    nodes = [
        helper.make_node("Add", ["A", "B"], ["S"], name="add0"),
        helper.make_node("Sub", ["A", "B"], ["t0"], name="sub0"),
        helper.make_node("Abs", ["t0"], ["D"], name="abs0"),
    ]
    graph = helper.make_graph(nodes, "m1_two_inputs", [a, b], [s, d])
    return _finish(graph, "m1_two_inputs")


def m1_reshape_chain():
    """Reshape/Flatten ca alias + un operator de calcul."""
    shape1 = helper.make_tensor("shape1", TensorProto.INT64, [2], [2, 6])
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 12])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [2, 6])
    c = helper.make_tensor("C", TensorProto.INT32, [2, 6], list(range(12)))
    nodes = [
        helper.make_node("Reshape", ["X", "shape1"], ["r0"], name="reshape0"),
        helper.make_node("Add", ["r0", "C"], ["Y"], name="add0"),
    ]
    graph = helper.make_graph(
        nodes, "m1_reshape_chain", [x], [y], initializer=[shape1, c]
    )
    return _finish(graph, "m1_reshape_chain")


def m1_int_ops():
    """Exersează Sub, Mul, Max, Min, Neg, Abs, Cast pe întregi."""
    a = helper.make_tensor_value_info("A", TensorProto.INT32, [1, 5])
    b = helper.make_tensor_value_info("B", TensorProto.INT32, [1, 5])
    out_mul = helper.make_tensor_value_info("MUL", TensorProto.INT32, [1, 5])
    out_mx = helper.make_tensor_value_info("MX", TensorProto.INT32, [1, 5])
    out_cast = helper.make_tensor_value_info("CST", TensorProto.INT8, [1, 5])
    nodes = [
        helper.make_node("Mul", ["A", "B"], ["MUL"], name="mul0"),
        helper.make_node("Max", ["A", "B"], ["mx0"], name="max0"),
        helper.make_node("Min", ["A", "B"], ["mn0"], name="min0"),
        helper.make_node("Sub", ["mx0", "mn0"], ["MX"], name="sub0"),
        helper.make_node("Cast", ["A"], ["CST"], name="cast0", to=TensorProto.INT8),
    ]
    graph = helper.make_graph(
        nodes, "m1_int_ops", [a, b], [out_mul, out_mx, out_cast]
    )
    return _finish(graph, "m1_int_ops")


def m1_constant():
    """Constant -> Add: Constant devine ROM, nod de formă."""
    c = helper.make_tensor("cval", TensorProto.INT32, [1, 5], [10, -3, 7, 0, 100])
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 5])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [1, 5])
    nodes = [
        helper.make_node("Constant", [], ["K"], name="const0", value=c),
        helper.make_node("Add", ["X", "K"], ["Y"], name="add0"),
    ]
    graph = helper.make_graph(nodes, "m1_constant", [x], [y])
    return _finish(graph, "m1_constant")


def m1_matmul_i64():
    """MatMul pe i64 [1,4]x[4,3] (clasa R) — acoperă acumularea i64 în gate."""
    rng = np.random.default_rng(7)
    w = rng.integers(-100, 100, size=(4, 3), dtype=np.int64)
    winit = helper.make_tensor("W", TensorProto.INT64, [4, 3], w.flatten().tolist())
    x = helper.make_tensor_value_info("X", TensorProto.INT64, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.INT64, [1, 3])
    n = helper.make_node("MatMul", ["X", "W"], ["Y"], name="mm0")
    graph = helper.make_graph([n], "m1_matmul_i64", [x], [y], initializer=[winit])
    return _finish(graph, "m1_matmul_i64")


def m1_broadcast():
    """Add cu broadcast real [1,5] + [1,1] — acoperă broadcast-ul în gate."""
    bval = helper.make_tensor("B", TensorProto.INT32, [1, 1], [7])
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 5])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [1, 5])
    n = helper.make_node("Add", ["X", "B"], ["Y"], name="add_bc")
    graph = helper.make_graph([n], "m1_broadcast", [x], [y], initializer=[bval])
    return _finish(graph, "m1_broadcast")


def m1_cast_widths():
    """Cast cu lățimi diferite: i32->i8 (trunchiere) și i8->i32 (extindere semn)."""
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 6])
    small = helper.make_tensor_value_info("SMALL", TensorProto.INT8, [1, 6])
    wide = helper.make_tensor_value_info("WIDE", TensorProto.INT32, [1, 6])
    nodes = [
        helper.make_node("Cast", ["X"], ["SMALL"], name="cast_down", to=TensorProto.INT8),
        helper.make_node("Cast", ["SMALL"], ["WIDE"], name="cast_up", to=TensorProto.INT32),
    ]
    graph = helper.make_graph(nodes, "m1_cast_widths", [x], [small, wide])
    return _finish(graph, "m1_cast_widths")


def m2_add_mul_f32():
    """Operatori elementwise f32: Add, Sub, Mul, Max, Min, Relu, Neg, Abs."""
    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 6])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 6])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 6])
    z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 6])
    nodes = [
        helper.make_node("Add", ["A", "B"], ["s"], name="add0"),
        helper.make_node("Mul", ["s", "A"], ["p"], name="mul0"),
        helper.make_node("Sub", ["p", "B"], ["d"], name="sub0"),
        helper.make_node("Relu", ["d"], ["Y"], name="relu0"),
        helper.make_node("Max", ["A", "B"], ["mx"], name="max0"),
        helper.make_node("Min", ["mx", "A"], ["mn"], name="min0"),
        helper.make_node("Neg", ["mn"], ["ng"], name="neg0"),
        helper.make_node("Abs", ["ng"], ["Z"], name="abs0"),
    ]
    graph = helper.make_graph(nodes, "m2_add_mul_f32", [a, b], [y, z])
    return _finish(graph, "m2_add_mul_f32")


def m2_mlp_f32():
    """MLP 2 straturi f32: MatMul + Add(bias) + Relu, x2."""
    rng = np.random.default_rng(11)
    din, dh, dout = 4, 6, 3
    w1 = rng.standard_normal((din, dh)).astype(np.float32)
    b1 = rng.standard_normal((1, dh)).astype(np.float32)
    w2 = rng.standard_normal((dh, dout)).astype(np.float32)
    b2 = rng.standard_normal((1, dout)).astype(np.float32)
    inits = [
        helper.make_tensor("W1", TensorProto.FLOAT, [din, dh], w1.flatten().tolist()),
        helper.make_tensor("B1", TensorProto.FLOAT, [1, dh], b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, [dh, dout], w2.flatten().tolist()),
        helper.make_tensor("B2", TensorProto.FLOAT, [1, dout], b2.flatten().tolist()),
    ]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, din])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, dout])
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["m1"], name="mm1"),
        helper.make_node("Add", ["m1", "B1"], ["a1"], name="add1"),
        helper.make_node("Relu", ["a1"], ["h1"], name="relu1"),
        helper.make_node("MatMul", ["h1", "W2"], ["m2"], name="mm2"),
        helper.make_node("Add", ["m2", "B2"], ["a2"], name="add2"),
        helper.make_node("Relu", ["a2"], ["Y"], name="relu2"),
    ]
    graph = helper.make_graph(nodes, "m2_mlp_f32", [x], [y], initializer=inits)
    return _finish(graph, "m2_mlp_f32")


def m2_gemm_variants():
    """Gemm f32: variantă cu transB + bias + alpha/beta, și una fără bias."""
    rng = np.random.default_rng(13)
    m, k, n = 2, 3, 4
    # B stocat [N, K] pentru a folosi transB=1 (Y = A @ B^T).
    wb = rng.standard_normal((n, k)).astype(np.float32)
    bias = rng.standard_normal((n,)).astype(np.float32)
    w2 = rng.standard_normal((k, n)).astype(np.float32)
    inits = [
        helper.make_tensor("Wb", TensorProto.FLOAT, [n, k], wb.flatten().tolist()),
        helper.make_tensor("Bias", TensorProto.FLOAT, [n], bias.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, [k, n], w2.flatten().tolist()),
    ]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])
    z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [m, n])
    nodes = [
        # Y = alpha*(X @ Wb^T) + beta*Bias
        helper.make_node(
            "Gemm", ["X", "Wb", "Bias"], ["Y"],
            name="gemm0", alpha=0.5, beta=2.0, transB=1,
        ),
        # Z = X @ W2 (fără bias, alpha=1, beta implicit)
        helper.make_node("Gemm", ["X", "W2"], ["Z"], name="gemm1"),
    ]
    graph = helper.make_graph(nodes, "m2_gemm_variants", [x], [y, z], initializer=inits)
    return _finish(graph, "m2_gemm_variants", golden_args="--kinds random,special --frange 10")


def m2_cast_f32():
    """Cast f32<->int: f32->i32 (trunchiere), i32->f32, f32->i64, i64->f32."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 6])
    i32 = helper.make_tensor_value_info("I32", TensorProto.INT32, [1, 6])
    back = helper.make_tensor_value_info("BACK", TensorProto.FLOAT, [1, 6])
    i64 = helper.make_tensor_value_info("I64", TensorProto.INT64, [1, 6])
    nodes = [
        helper.make_node("Cast", ["X"], ["I32"], name="c0", to=TensorProto.INT32),
        helper.make_node("Cast", ["I32"], ["BACK"], name="c1", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["X"], ["I64"], name="c2", to=TensorProto.INT64),
    ]
    graph = helper.make_graph(nodes, "m2_cast_f32", [x], [i32, back, i64])
    return _finish(graph, "m2_cast_f32", golden_args="--kinds random --frange 1e6")


def _mlp(name, onnx_dtype, np_build):
    """MLP 2 straturi (MatMul + Add bias + Relu, x2) pentru un dtype float dat.

    `np_build(arr)` convertește un np.float array la dtype-ul de stocare (ex.
    ml_dtypes.bfloat16); folosit la inițializeri. Oglindă a m2_mlp_f32.
    """
    rng = np.random.default_rng(11)
    din, dh, dout = 4, 6, 3
    w1 = rng.standard_normal((din, dh))
    b1 = rng.standard_normal((1, dh))
    w2 = rng.standard_normal((dh, dout))
    b2 = rng.standard_normal((1, dout))

    def mk(tname, arr, shape):
        a = np_build(arr)
        return helper.make_tensor(tname, onnx_dtype, shape, vals=a.tobytes(), raw=True)

    inits = [
        mk("W1", w1, [din, dh]),
        mk("B1", b1, [1, dh]),
        mk("W2", w2, [dh, dout]),
        mk("B2", b2, [1, dout]),
    ]
    x = helper.make_tensor_value_info("X", onnx_dtype, [1, din])
    y = helper.make_tensor_value_info("Y", onnx_dtype, [1, dout])
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["m1"], name="mm1"),
        helper.make_node("Add", ["m1", "B1"], ["a1"], name="add1"),
        helper.make_node("Relu", ["a1"], ["h1"], name="relu1"),
        helper.make_node("MatMul", ["h1", "W2"], ["m2"], name="mm2"),
        helper.make_node("Add", ["m2", "B2"], ["a2"], name="add2"),
        helper.make_node("Relu", ["a2"], ["Y"], name="relu2"),
    ]
    graph = helper.make_graph(nodes, name, [x], [y], initializer=inits)
    return _finish(graph, name)


def _np_f64(arr):
    return np.asarray(arr).astype(np.float64)


def _np_f16(arr):
    return np.asarray(arr).astype(np.float16)


def _np_bf16(arr):
    import ml_dtypes
    return np.asarray(arr).astype(ml_dtypes.bfloat16)


def m3_mlp_f64():
    """MLP 2 straturi f64 (MatMul/Add/Relu) — acumulare nativă f64."""
    return _mlp("m3_mlp_f64", TensorProto.DOUBLE, _np_f64)


def m3_mlp_bf16():
    """MLP 2 straturi bf16 — reducerile acumulează în f32, o rotunjire finală."""
    return _mlp("m3_mlp_bf16", TensorProto.BFLOAT16, _np_bf16)


def m3_mixed():
    """Model f16: elementwise + Gemm + Cast f16<->i32, exersează calea f16 și
    cast-ul FP generalizat."""
    din, k, n = 3, 3, 2
    rng = np.random.default_rng(23)
    wb = rng.standard_normal((n, k)).astype(np.float16)
    bias = rng.standard_normal((n,)).astype(np.float16)
    inits = [
        helper.make_tensor("Wb", TensorProto.FLOAT16, [n, k],
                           vals=wb.tobytes(), raw=True),
        helper.make_tensor("Bias", TensorProto.FLOAT16, [n],
                           vals=bias.tobytes(), raw=True),
    ]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, din])
    # ieșiri: Y = Relu(Gemm) f16, Q = Cast(Y)->i32, R = Cast(Q)->f16
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2, n])
    q = helper.make_tensor_value_info("Q", TensorProto.INT32, [2, n])
    r = helper.make_tensor_value_info("R", TensorProto.FLOAT16, [2, n])
    nodes = [
        helper.make_node("Gemm", ["X", "Wb", "Bias"], ["g"],
                         name="gemm0", transB=1),
        helper.make_node("Relu", ["g"], ["Y"], name="relu0"),
        helper.make_node("Cast", ["Y"], ["Q"], name="c0", to=TensorProto.INT32),
        helper.make_node("Cast", ["Q"], ["R"], name="c1", to=TensorProto.FLOAT16),
    ]
    graph = helper.make_graph(nodes, "m3_mixed", [x], [y, q, r], initializer=inits)
    return _finish(graph, "m3_mixed")


def _u8(v):
    return np.asarray(v).astype(np.uint8)


def m4_matmulinteger():
    """MatMulInteger uint8: Y = (A - az) @ (B - bz), int32. B/zp inițializeri."""
    m, k, n = 2, 3, 4
    rng = np.random.default_rng(31)
    bw = rng.integers(0, 256, size=(k, n), dtype=np.int64).astype(np.uint8)
    inits = [
        helper.make_tensor("B", TensorProto.UINT8, [k, n],
                           vals=bw.tobytes(), raw=True),
        helper.make_tensor("az", TensorProto.UINT8, [], vals=_u8(5).tobytes(), raw=True),
        helper.make_tensor("bz", TensorProto.UINT8, [], vals=_u8(7).tobytes(), raw=True),
    ]
    a = helper.make_tensor_value_info("A", TensorProto.UINT8, [m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [m, n])
    nodes = [helper.make_node("MatMulInteger", ["A", "B", "az", "bz"], ["Y"],
                              name="mmi0")]
    graph = helper.make_graph(nodes, "m4_matmulinteger", [a], [y], initializer=inits)
    return _finish(graph, "m4_matmulinteger")


def m4_qdq_chain():
    """QuantizeLinear apoi DequantizeLinear: float -> uint8 -> float."""
    f = lambda v, dt: np.asarray(v, dt)
    inits = [
        helper.make_tensor("sc", TensorProto.FLOAT, [], vals=f(0.05, np.float32).tobytes(), raw=True),
        helper.make_tensor("zp", TensorProto.UINT8, [], vals=_u8(128).tobytes(), raw=True),
    ]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    q = helper.make_tensor_value_info("Q", TensorProto.UINT8, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "sc", "zp"], ["Q"], name="q0"),
        helper.make_node("DequantizeLinear", ["Q", "sc", "zp"], ["Y"], name="dq0"),
    ]
    graph = helper.make_graph(nodes, "m4_qdq_chain", [x], [q, y], initializer=inits)
    # scale=0.05, zp=128 => x reprezentabil u8 în ~[-6.4, 6.35]; mărginim intrarea.
    return _finish(graph, "m4_qdq_chain", golden_args="--kinds random --frange 6")


def m4_qlinear_mlp():
    """QLinearMatMul uint8: produs scalar cuantizat end-to-end."""
    f = lambda v, dt: np.asarray(v, dt)
    m, k, n = 2, 4, 3
    rng = np.random.default_rng(37)
    bw = rng.integers(0, 256, size=(k, n), dtype=np.int64).astype(np.uint8)
    inits = [
        helper.make_tensor("sA", TensorProto.FLOAT, [], vals=f(0.02, np.float32).tobytes(), raw=True),
        helper.make_tensor("zA", TensorProto.UINT8, [], vals=_u8(5).tobytes(), raw=True),
        helper.make_tensor("B", TensorProto.UINT8, [k, n], vals=bw.tobytes(), raw=True),
        helper.make_tensor("sB", TensorProto.FLOAT, [], vals=f(0.03, np.float32).tobytes(), raw=True),
        helper.make_tensor("zB", TensorProto.UINT8, [], vals=_u8(7).tobytes(), raw=True),
        helper.make_tensor("sY", TensorProto.FLOAT, [], vals=f(0.1, np.float32).tobytes(), raw=True),
        helper.make_tensor("zY", TensorProto.UINT8, [], vals=_u8(50).tobytes(), raw=True),
    ]
    a = helper.make_tensor_value_info("A", TensorProto.UINT8, [m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.UINT8, [m, n])
    nodes = [helper.make_node(
        "QLinearMatMul",
        ["A", "sA", "zA", "B", "sB", "zB", "sY", "zY"], ["Y"], name="qlmm0")]
    graph = helper.make_graph(nodes, "m4_qlinear_mlp", [a], [y], initializer=inits)
    return _finish(graph, "m4_qlinear_mlp")


def m5_multi_out():
    """Split([1,4] i32) pe axa 1 -> două ieșiri [1,2] (M5e multi-output).

    Exercitează plumbing-ul de ieșiri multiple: un nod cu 2 ieșiri, ambele
    ieșiri de graf. Clasa E (copiere exactă)."""
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 4])
    y0 = helper.make_tensor_value_info("Y0", TensorProto.INT32, [1, 2])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.INT32, [1, 2])
    # Fără intrarea `split`: împărțire egală în `num_outputs` părți (opset 18+).
    node = helper.make_node(
        "Split", ["X"], ["Y0", "Y1"], name="split0", axis=1, num_outputs=2
    )
    graph = helper.make_graph([node], "m5_multi_out", [x], [y0, y1])
    return _finish(graph, "m5_multi_out")


def m5_shape_subgraph():
    """Reshape cu forma calculată dintr-un subgraf Shape→Gather (M5d fold).

    X: f32[2,3]. Shape(X)=[2,3]; Gather(shape, [1,0])=[3,2]; Reshape(X,[3,2]).
    Subgraful Shape→Gather e fără dependență de date => constant folding îl
    înlocuiește cu inițializerul [3,2], iar Reshape devine alias. Clasa E."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])
    idx = helper.make_tensor("gidx", TensorProto.INT64, [2], [1, 0])
    nodes = [
        helper.make_node("Shape", ["X"], ["shp"], name="shape0"),
        helper.make_node("Gather", ["shp", "gidx"], ["newshape"], name="gather0", axis=0),
        helper.make_node("Reshape", ["X", "newshape"], ["Y"], name="reshape0"),
    ]
    graph = helper.make_graph(nodes, "m5_shape_subgraph", [x], [y], initializer=[idx])
    return _finish(graph, "m5_shape_subgraph")


def m5_opset_convert():
    """Model construit la opset 11, convertit la opset 20 de prep_model --opset.

    Demonstrează M5b: aici îl salvăm direct convertit (lanțul de gate rulează
    make_golden pe modelul convertit). Conținut: Relu(X) f32[1,4], operator a
    cărui semantică e stabilă între opset-uri."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Relu", ["X"], ["Y"], name="relu0")
    graph = helper.make_graph([node], "m5_opset_convert", [x], [y])
    # Construiește la opset 11, apoi convertește la OPSET (20) ca să exercităm
    # version_converter (M5b). Salvăm rezultatul convertit.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    from onnx import version_converter
    model = version_converter.convert_version(model, OPSET)
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "m5_opset_convert.onnx")
    onnx.save(model, path)
    print(f"make_models: {path}")
    return path


def m6_transpose():
    """Transpose([2,3] f32) perm [1,0] -> [3,2] (M6 index-map copy). Clasa E."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])
    node = helper.make_node("Transpose", ["X"], ["Y"], name="t0", perm=[1, 0])
    graph = helper.make_graph([node], "m6_transpose", [x], [y])
    return _finish(graph, "m6_transpose")


def m6_pad_slice():
    """Pad apoi Slice pe f32 (M6). X[2,3] -> Pad [0,1]/[0,1] -> [2,5] const 0 ->
    Slice [:, 1:4] -> [2,3]. Toate index-map, clasa E."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
    # Pad: pads = [begin_axa0, begin_axa1, end_axa0, end_axa1] = [0,1,0,1] -> [2,5]
    pads = helper.make_tensor("pads", TensorProto.INT64, [4], [0, 1, 0, 1])
    cval = helper.make_tensor("cval", TensorProto.FLOAT, [], [0.0])
    # Slice pe axa 1: start=1, end=4, axes=[1], steps=[1] -> coloanele 1..4 -> [2,3]
    starts = helper.make_tensor("starts", TensorProto.INT64, [1], [1])
    ends = helper.make_tensor("ends", TensorProto.INT64, [1], [4])
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    nodes = [
        helper.make_node("Pad", ["X", "pads", "cval"], ["P"], name="pad0", mode="constant"),
        helper.make_node("Slice", ["P", "starts", "ends", "axes"], ["Y"], name="slice0"),
    ]
    graph = helper.make_graph(
        nodes, "m6_pad_slice", [x], [y],
        initializer=[pads, cval, starts, ends, axes],
    )
    return _finish(graph, "m6_pad_slice")


def m6_tile_expand():
    """Tile apoi Expand pe i32 (M6). X[1,3] -> Tile [2,1] -> [2,3] -> Expand [2,3].
    (Expand la aceeași formă e identitate aici; verifică broadcast pe axă 1.)"""
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [1, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [2, 3])
    repeats = helper.make_tensor("repeats", TensorProto.INT64, [2], [2, 1])
    shp = helper.make_tensor("eshape", TensorProto.INT64, [2], [2, 3])
    nodes = [
        helper.make_node("Tile", ["X", "repeats"], ["T"], name="tile0"),
        helper.make_node("Expand", ["T", "eshape"], ["Y"], name="expand0"),
    ]
    graph = helper.make_graph(
        nodes, "m6_tile_expand", [x], [y], initializer=[repeats, shp]
    )
    return _finish(graph, "m6_tile_expand")


def m6_where_mask():
    """Where(cond[2,3] bool, X[2,3] f32, Y scalar f32) -> [2,3] (M6). Clasa E.
    Exercitează broadcast (Y scalar) și selecția bool."""
    cond = helper.make_tensor_value_info("C", TensorProto.BOOL, [2, 3])
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
    out = helper.make_tensor_value_info("O", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Where", ["C", "X", "Y"], ["O"], name="where0")
    graph = helper.make_graph([node], "m6_where_mask", [cond, x, y], [out])
    return _finish(graph, "m6_where_mask")


def m6_shuffle():
    """Lanț de mișcare de date (M6): X[1,4] -> Split axa1 -> [1,2]+[1,2] ->
    Concat axa1 (ordine inversată) -> [1,4] -> Transpose -> [4,1]. Clasa E."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 1])
    nodes = [
        helper.make_node("Split", ["X"], ["A", "B"], name="split0", axis=1, num_outputs=2),
        # Concat în ordine inversată (B apoi A) ca să nu fie identitate trivială.
        helper.make_node("Concat", ["B", "A"], ["C"], name="concat0", axis=1),
        helper.make_node("Transpose", ["C"], ["Y"], name="t0", perm=[1, 0]),
    ]
    graph = helper.make_graph(nodes, "m6_shuffle", [x], [y])
    return _finish(graph, "m6_shuffle")


def m6_embedding():
    """Gather(table[5,4] f32, ids[3] i64) axis=0 -> [3,4] (M6 embedding).
    Indicii sunt intrare runtime; tabela e inițializer. Clasa E."""
    import numpy as _np
    rng = _np.random.default_rng(6)
    table = rng.standard_normal((5, 4)).astype(_np.float32)
    tbl = helper.make_tensor("table", TensorProto.FLOAT, [5, 4], table.flatten().tolist())
    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, [3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])
    node = helper.make_node("Gather", ["table", "ids"], ["Y"], name="gather0", axis=0)
    graph = helper.make_graph([node], "m6_embedding", [ids], [y], initializer=[tbl])
    # Indicii trebuie să rămână în [0,5); edge/special ar ieși din domeniu.
    return _finish(graph, "m6_embedding", golden_args="--kinds random --imax 5")


def m6_argmax():
    """ArgMax(X[3,5] i32, axis=1, keepdims=0) -> [3] i64 (M6). Clasa E.
    Plus ArgMin pe aceeași intrare, concatenat? Simplu: doar ArgMax + ArgMin
    separate ca ieșiri."""
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [3, 5])
    amax = helper.make_tensor_value_info("Amax", TensorProto.INT64, [3])
    amin = helper.make_tensor_value_info("Amin", TensorProto.INT64, [3])
    nodes = [
        helper.make_node("ArgMax", ["X"], ["Amax"], name="amax0", axis=1, keepdims=0),
        helper.make_node("ArgMin", ["X"], ["Amin"], name="amin0", axis=1, keepdims=0),
    ]
    graph = helper.make_graph(nodes, "m6_argmax", [x], [amax, amin])
    return _finish(graph, "m6_argmax")


def m7_logic_cmp():
    """M7 — comparații + logic + bitwise într-un singur graf (clasa E).

    Exersează:
      - Greater(X, Y) f32 -> bool          (comparație pe valoare float)
      - And(G, M)   bool -> bool            (logic cu intrare bool)
      - Not(A)      bool -> bool            (logic unar)
      - Equal(Ai, Bi) i32 -> bool           (comparație întreagă)
      - BitwiseXor(Ai, Bi) i32 -> i32       (bitwise binar)
      - BitwiseNot(Ai)     i32 -> i32       (bitwise unar)
    Shape-uri mici [2,3]. --imax limitează întregii la [0,8) ca Equal să mai
    nimerească egalități; --frange ține float-urile mărginite.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
    m = helper.make_tensor_value_info("M", TensorProto.BOOL, [2, 3])
    ai = helper.make_tensor_value_info("Ai", TensorProto.INT32, [2, 3])
    bi = helper.make_tensor_value_info("Bi", TensorProto.INT32, [2, 3])
    a_out = helper.make_tensor_value_info("A", TensorProto.BOOL, [2, 3])
    n_out = helper.make_tensor_value_info("N", TensorProto.BOOL, [2, 3])
    e_out = helper.make_tensor_value_info("E", TensorProto.BOOL, [2, 3])
    xr_out = helper.make_tensor_value_info("Xr", TensorProto.INT32, [2, 3])
    bn_out = helper.make_tensor_value_info("Bn", TensorProto.INT32, [2, 3])
    nodes = [
        helper.make_node("Greater", ["X", "Y"], ["G"], name="gt0"),
        helper.make_node("And", ["G", "M"], ["A"], name="and0"),
        helper.make_node("Not", ["A"], ["N"], name="not0"),
        helper.make_node("Equal", ["Ai", "Bi"], ["E"], name="eq0"),
        helper.make_node("BitwiseXor", ["Ai", "Bi"], ["Xr"], name="bxor0"),
        helper.make_node("BitwiseNot", ["Ai"], ["Bn"], name="bnot0"),
    ]
    graph = helper.make_graph(
        nodes,
        "m7_logic_cmp",
        [x, y, m, ai, bi],
        [a_out, n_out, e_out, xr_out, bn_out],
    )
    return _finish(graph, "m7_logic_cmp", golden_args="--imax 8 --frange 4")


def m7_activations_f32():
    """Activări transcendente f32 (M7, clasa T): Exp, Sigmoid, Tanh pe aceeași
    intrare, ieșiri separate. ref==RTL bit-exact; ref vs ORT în toleranță."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    ye = helper.make_tensor_value_info("Ye", TensorProto.FLOAT, [2, 4])
    ys = helper.make_tensor_value_info("Ys", TensorProto.FLOAT, [2, 4])
    yt = helper.make_tensor_value_info("Yt", TensorProto.FLOAT, [2, 4])
    nodes = [
        helper.make_node("Exp", ["X"], ["Ye"], name="exp0"),
        helper.make_node("Sigmoid", ["X"], ["Ys"], name="sig0"),
        helper.make_node("Tanh", ["X"], ["Yt"], name="tanh0"),
    ]
    graph = helper.make_graph(nodes, "m7_activations_f32", [x], [ye, ys, yt])
    # Domeniu mărginit: exp overflow peste ~88; clasa T în toleranță.
    return _finish(graph, "m7_activations_f32", golden_args="--kinds random --frange 10")


def m7_pow_div():
    """Div f32 (M7 clasa E). (Pow rămâne în backlog M7b — transcendent.)"""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Yd", TensorProto.FLOAT, [2, 3])
    o = helper.make_tensor_value_info("O", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Div", ["X", "Yd"], ["O"], name="div0")
    graph = helper.make_graph([node], "m7_pow_div", [x, y], [o])
    return _finish(graph, "m7_pow_div", golden_args="--kinds random --frange 100")


def m7_gelu():
    """Gelu (tanh) + Reciprocal f32 (M7): activări cheie pentru transformere/CNN.
    Gelu clasa T (toleranță), Reciprocal clasa E (1/x exact)."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    yg = helper.make_tensor_value_info("Yg", TensorProto.FLOAT, [2, 4])
    yr = helper.make_tensor_value_info("Yr", TensorProto.FLOAT, [2, 4])
    nodes = [
        helper.make_node("Gelu", ["X"], ["Yg"], name="gelu0", approximate="tanh"),
        helper.make_node("Reciprocal", ["X"], ["Yr"], name="recip0"),
    ]
    graph = helper.make_graph(nodes, "m7_gelu", [x], [yg, yr])
    return _finish(graph, "m7_gelu", golden_args="--kinds random --frange 6")


def m7_transcendental():
    """Transcendente unare f32 (M7): Log, Sqrt, Erf, Sin, Cos (nuclee polinomiale
    partajate). Clasa T (toleranță vs ORT), bit-exact RTL==ref."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 6])
    outs, nodes = [], []
    for op in ["Log", "Sqrt", "Erf", "Sin", "Cos"]:
        o = "Y" + op
        outs.append(helper.make_tensor_value_info(o, TensorProto.FLOAT, [1, 6]))
        nodes.append(helper.make_node(op, ["X"], [o], name=op.lower()))
    graph = helper.make_graph(nodes, "m7_transcendental", [x], outs)
    # frange 4: Log/Sqrt primesc și negative (-> NaN, tratat la fel de ref și RTL).
    return _finish(graph, "m7_transcendental", golden_args="--kinds random --frange 4")


def m7_pow():
    """Pow(a,b)=exp(b·log a) f32 (M7, clasa T). Baze pozitive (a>0)."""
    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 6])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 6])
    o = helper.make_tensor_value_info("O", TensorProto.FLOAT, [1, 6])
    node = helper.make_node("Pow", ["A", "B"], ["O"], name="pow0")
    graph = helper.make_graph([node], "m7_pow", [a, b], [o])
    return _finish(graph, "m7_pow", golden_args="--kinds random --frange 4")


MODELS = {
    "m0_add_relu": m0_add_relu,
    "m1_mlp_i32": m1_mlp_i32,
    "m1_two_inputs": m1_two_inputs,
    "m1_reshape_chain": m1_reshape_chain,
    "m1_int_ops": m1_int_ops,
    "m1_constant": m1_constant,
    "m1_matmul_i64": m1_matmul_i64,
    "m1_broadcast": m1_broadcast,
    "m1_cast_widths": m1_cast_widths,
    "m2_add_mul_f32": m2_add_mul_f32,
    "m2_mlp_f32": m2_mlp_f32,
    "m2_gemm_variants": m2_gemm_variants,
    "m2_cast_f32": m2_cast_f32,
    "m3_mlp_f64": m3_mlp_f64,
    "m3_mlp_bf16": m3_mlp_bf16,
    "m3_mixed": m3_mixed,
    "m4_matmulinteger": m4_matmulinteger,
    "m4_qdq_chain": m4_qdq_chain,
    "m4_qlinear_mlp": m4_qlinear_mlp,
    "m5_multi_out": m5_multi_out,
    "m5_shape_subgraph": m5_shape_subgraph,
    "m5_opset_convert": m5_opset_convert,
    "m6_transpose": m6_transpose,
    "m6_pad_slice": m6_pad_slice,
    "m6_tile_expand": m6_tile_expand,
    "m6_where_mask": m6_where_mask,
    "m6_shuffle": m6_shuffle,
    "m6_embedding": m6_embedding,
    "m6_argmax": m6_argmax,
    "m7_logic_cmp": m7_logic_cmp,
    "m7_activations_f32": m7_activations_f32,
    "m7_pow_div": m7_pow_div,
    "m7_gelu": m7_gelu,
    "m7_transcendental": m7_transcendental,
    "m7_pow": m7_pow,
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
