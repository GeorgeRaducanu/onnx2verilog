"""Utilitare partajate: mapare dtype ONNX <-> numpy, codare biți hex (§4)."""
import numpy as np
import onnx
from onnx import TensorProto

# ONNX enum -> (nume, biți, cifre hex, numpy dtype sau None pentru bf16/f16 special)
DTYPE_INFO = {
    TensorProto.FLOAT: ("f32", 32, 8, np.float32),
    TensorProto.DOUBLE: ("f64", 64, 16, np.float64),
    TensorProto.FLOAT16: ("f16", 16, 4, np.float16),
    TensorProto.BFLOAT16: ("bf16", 16, 4, None),
    TensorProto.INT8: ("i8", 8, 2, np.int8),
    TensorProto.UINT8: ("u8", 8, 2, np.uint8),
    TensorProto.INT16: ("i16", 16, 4, np.int16),
    TensorProto.UINT16: ("u16", 16, 4, np.uint16),
    TensorProto.INT32: ("i32", 32, 8, np.int32),
    TensorProto.UINT32: ("u32", 32, 8, np.uint32),
    TensorProto.INT64: ("i64", 64, 16, np.int64),
    TensorProto.UINT64: ("u64", 64, 16, np.uint64),
    TensorProto.BOOL: ("bool", 8, 2, np.bool_),
}

NAME_TO_ENUM = {info[0]: enum for enum, info in DTYPE_INFO.items()}


def dtype_name(enum):
    return DTYPE_INFO[enum][0]


def hex_digits(enum):
    return DTYPE_INFO[enum][2]


def np_dtype(enum):
    nd = DTYPE_INFO[enum][3]
    if nd is None:
        raise ValueError(f"dtype {dtype_name(enum)} nu are numpy nativ")
    return nd


def _raw_uint(enum):
    """Întregul fără semn de aceeași lățime, pentru vizualizarea biților bruți."""
    bits = DTYPE_INFO[enum][1]
    return {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[bits]


def to_bits(arr, enum):
    """numpy array -> listă de șiruri hex (biți bruți, little-endian pe element).
    Fiecare element devine un cuvânt de `hex_digits` cifre.
    """
    name = dtype_name(enum)
    digits = hex_digits(enum)
    flat = np.asarray(arr).reshape(-1)
    if name == "bf16":
        import ml_dtypes
        u = flat.astype(ml_dtypes.bfloat16).view(np.uint16)
    elif name == "bool":
        u = flat.astype(np.uint8)
    else:
        nd = np_dtype(enum)
        u = flat.astype(nd).view(_raw_uint(enum))
    return [format(int(v), "0{}x".format(digits)) for v in u]


def from_bits(bits, enum, shape):
    """Listă de șiruri hex -> numpy array cu shape dat."""
    name = dtype_name(enum)
    ru = _raw_uint(enum)
    vals = np.array([int(b, 16) for b in bits], dtype=ru)
    if name == "bf16":
        import ml_dtypes
        return vals.view(ml_dtypes.bfloat16).reshape(shape)
    if name == "bool":
        return (vals != 0).reshape(shape)
    return vals.view(np_dtype(enum)).reshape(shape)
