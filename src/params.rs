//! Furnizorii de parametri pentru operatori (plan §6, §7).
//!
//! Fiecare furnizor întoarce lista de parametri întregi pentru un template,
//! calculați din graf. Modul separat ca emitterul să rămână subțire.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ir::{Graph, Node};

/// Lățimea adreselor pentru o memorie de adâncime `depth` (≥1).
pub fn addr_width(depth: usize) -> u32 {
    let d = depth.max(1);
    if d <= 1 {
        1
    } else {
        (usize::BITS - (d - 1).leading_zeros()).max(1)
    }
}

/// Aliniază un shape la rank 4 (D0 cel mai lent), umplând cu 1 în față.
pub fn pad4(shape: &[usize]) -> [usize; 4] {
    let mut out = [1usize; 4];
    let off = 4 - shape.len();
    for (i, &d) in shape.iter().enumerate() {
        out[off + i] = d.max(1);
    }
    out
}

/// Strides row-major ale unei intrări raportate la shape-ul de ieșire, cu 0 pe
/// axele de broadcast (dim intrare 1 dar dim ieșire >1).
pub fn broadcast_strides4(out_shape: &[usize], in_shape: &[usize]) -> [usize; 4] {
    let out4 = pad4(out_shape);
    let in4 = pad4(in_shape);
    let mut in_strides = [0usize; 4];
    let mut acc = 1usize;
    for ax in (0..4).rev() {
        in_strides[ax] = acc;
        acc *= in4[ax];
    }
    let mut out = [0usize; 4];
    for ax in 0..4 {
        out[ax] = if in4[ax] == 1 && out4[ax] != 1 {
            0
        } else {
            in_strides[ax]
        };
    }
    out
}

/// Codul `OP` pentru scheletul `o2v_ew_binary`.
fn binary_op_code(op: &str) -> Option<i64> {
    Some(match op {
        "Add" => 0,
        "Sub" => 1,
        "Mul" => 2,
        "Max" => 3,
        "Min" => 4,
        _ => return None,
    })
}

/// Codul `OP` pentru scheletul `o2v_ew_unary`.
fn unary_op_code(op: &str) -> Option<i64> {
    Some(match op {
        "Relu" => 0,
        "Neg" => 1,
        "Abs" => 2,
        _ => return None,
    })
}

/// Parametrii unui operator binar elementwise pe întregi (schelet `o2v_ew_binary`).
pub fn ew_binary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();
    let out_t = &graph.tensors[&node.outputs[0]];
    let a = &graph.tensors[ins[0].as_str()];
    let b = &graph.tensors[ins[1].as_str()];
    let d = pad4(&out_t.shape);
    let sa = broadcast_strides4(&out_t.shape, &a.shape);
    let sb = broadcast_strides4(&out_t.shape, &b.shape);
    let op_code = binary_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("ew_binary op {}", node.op_type)))?;
    let sgn = if out_t.dtype.is_signed_int() { 1 } else { 0 };

    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("SGN".into(), sgn),
        ("OP".into(), op_code),
        ("NUMEL".into(), out_t.numel() as i64),
        ("D0".into(), d[0] as i64),
        ("D1".into(), d[1] as i64),
        ("D2".into(), d[2] as i64),
        ("D3".into(), d[3] as i64),
        ("A0".into(), sa[0] as i64),
        ("A1".into(), sa[1] as i64),
        ("A2".into(), sa[2] as i64),
        ("A3".into(), sa[3] as i64),
        ("B0".into(), sb[0] as i64),
        ("B1".into(), sb[1] as i64),
        ("B2".into(), sb[2] as i64),
        ("B3".into(), sb[3] as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii unui operator unar elementwise pe întregi (schelet `o2v_ew_unary`).
pub fn ew_unary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();
    let out_t = &graph.tensors[&node.outputs[0]];
    let a = &graph.tensors[ins[0].as_str()];
    let op_code = unary_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("ew_unary op {}", node.op_type)))?;
    let sgn = if out_t.dtype.is_signed_int() { 1 } else { 0 };
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("SGN".into(), sgn),
        ("OP".into(), op_code),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Cast` între întregi (schelet `o2v_cast_int`): lățimi + semn sursă.
pub fn cast_int(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();
    let out_t = &graph.tensors[&node.outputs[0]];
    let a = &graph.tensors[ins[0].as_str()];
    Ok(vec![
        ("W_IN".into(), a.dtype.bits() as i64),
        ("W_OUT".into(), out_t.dtype.bits() as i64),
        ("SGN_IN".into(), if a.dtype.is_signed_int() { 1 } else { 0 }),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `MatMul` 2D (schelet `matmul_seq`): M, N, K + lățimi adrese.
/// Suportă forma clasică [M,K] x [K,N] -> [M,N] (rank 2 în v0.1).
pub fn matmul(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();
    let a = &graph.tensors[ins[0].as_str()];
    let b = &graph.tensors[ins[1].as_str()];
    let out_t = &graph.tensors[&node.outputs[0]];
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: node.name.clone(),
            msg: format!("rank 2 cerut în v0.1, am {:?} x {:?}", a.shape, b.shape),
        });
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: node.name.clone(),
            msg: format!("dimensiuni incompatibile: {:?} x {:?}", a.shape, b.shape),
        });
    }
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        (
            "SGN".into(),
            if out_t.dtype.is_signed_int() { 1 } else { 0 },
        ),
        ("M".into(), m as i64),
        ("N".into(), n as i64),
        ("K".into(), ka as i64),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Dispecerul: alege furnizorul de parametri după op.
pub fn provide(graph: &Graph, node: &Node, _out_dtype: DType) -> Result<Vec<(String, i64)>> {
    match node.op_type.as_str() {
        "Add" | "Sub" | "Mul" | "Max" | "Min" => ew_binary(graph, node),
        "Relu" | "Neg" | "Abs" => ew_unary(graph, node),
        "Cast" => cast_int(graph, node),
        "MatMul" => matmul(graph, node),
        other => Err(Error::Unsupported(format!(
            "furnizor de parametri pentru {other} (nod {:?})",
            node.name
        ))),
    }
}
