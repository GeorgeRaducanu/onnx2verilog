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
        "Div" => 5,
        _ => return None,
    })
}

/// Codul `OP` pentru scheletul `o2v_fp_activation` (transcendente M7).
fn activation_op_code(op: &str) -> Option<i64> {
    Some(match op {
        "Exp" => 0,
        "Sigmoid" => 1,
        "Tanh" => 2,
        "Reciprocal" => 3,
        "Gelu" => 4,
        "Log" => 5,
        "Sqrt" => 6,
        "Erf" => 7,
        "Sin" => 8,
        "Cos" => 9,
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

/// Codul `OP` pentru scheletul `o2v_cmp` (comparații -> bool).
fn cmp_op_code(op: &str) -> Option<i64> {
    Some(match op {
        "Equal" => 0,
        "Greater" => 1,
        "Less" => 2,
        "GreaterOrEqual" => 3,
        "LessOrEqual" => 4,
        _ => return None,
    })
}

/// Codul `OP` pentru scheletul `o2v_bitwise` (And/Or/Xor și Bitwise*).
fn bitwise_op_code(op: &str) -> Option<i64> {
    Some(match op {
        "And" | "BitwiseAnd" => 0,
        "Or" | "BitwiseOr" => 1,
        "Xor" | "BitwiseXor" => 2,
        _ => return None,
    })
}

/// (EXP, MAN) pentru dtype-urile float. În M2 doar f32.
fn float_exp_man(dtype: DType) -> Option<(i64, i64)> {
    Some(match dtype {
        DType::F32 => (8, 23),
        DType::F64 => (11, 52),
        DType::F16 => (5, 10),
        DType::Bf16 => (8, 7),
        _ => return None,
    })
}

/// Citește un atribut întreg al unui nod (implicit `def`).
fn attr_i64(node: &Node, key: &str, def: i64) -> i64 {
    match node.attributes.get(key) {
        Some(crate::ir::Attribute::Int(v)) => *v,
        _ => def,
    }
}

/// Citește un atribut float al unui nod ca biți f32 (implicit `def`).
fn attr_f32_bits(node: &Node, key: &str, def: f32) -> i64 {
    let v = match node.attributes.get(key) {
        Some(crate::ir::Attribute::Float(v)) => *v,
        Some(crate::ir::Attribute::Int(v)) => *v as f32,
        _ => def,
    };
    v.to_bits() as i64
}

/// Accesează un tensor sau întoarce o eroare clară (fără panică în lib).
fn tensor<'a>(graph: &'a Graph, name: &str, node: &Node) -> Result<&'a crate::ir::Tensor> {
    graph.tensors.get(name).ok_or_else(|| Error::Shape {
        op: node.op_type.clone(),
        node: node.name.clone(),
        msg: format!("tensor necunoscut {name:?} (shape lipsă? rulează prep_model.py)"),
    })
}

/// Intrările non-vide ale unui nod, verificând numărul minim așteptat.
fn inputs(node: &Node, want: usize) -> Result<Vec<&String>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();
    if ins.len() < want {
        return Err(Error::Shape {
            op: node.op_type.clone(),
            node: node.name.clone(),
            msg: format!("aștept {want} intrări, am {}", ins.len()),
        });
    }
    Ok(ins)
}

/// Tensorul de ieșire al unui nod (prima ieșire non-vidă).
fn output<'a>(graph: &'a Graph, node: &'a Node) -> Result<&'a crate::ir::Tensor> {
    let out = node
        .outputs
        .first()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Shape {
            op: node.op_type.clone(),
            node: node.name.clone(),
            msg: "nodul nu are ieșire".into(),
        })?;
    tensor(graph, out, node)
}

/// Parametrii unui operator binar elementwise pe întregi (schelet `o2v_ew_binary`).
pub fn ew_binary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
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
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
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

/// Parametrii unei comparații elementwise -> bool (schelet `o2v_cmp`).
/// Intrările au aceeași lățime WI (int sau float); ieșirea e bool (8 biți).
pub fn cmp(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    if a.dtype != b.dtype {
        return Err(Error::Unsupported(format!(
            "o2v_cmp {}: intrări de tipuri diferite {} vs {}",
            node.name,
            a.dtype.name(),
            b.dtype.name()
        )));
    }
    let d = pad4(&out_t.shape);
    let sa = broadcast_strides4(&out_t.shape, &a.shape);
    let sb = broadcast_strides4(&out_t.shape, &b.shape);
    let op_code = cmp_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("o2v_cmp op {}", node.op_type)))?;
    let is_float = a.dtype.is_float();
    let (exp, man) = if is_float {
        float_exp_man(a.dtype)
            .ok_or_else(|| Error::Unsupported(format!("o2v_cmp dtype {}", a.dtype.name())))?
    } else {
        (8, 23) // neutilizat când IS_FLOAT=0, dar trimis ca literal valid
    };
    Ok(vec![
        ("WI".into(), a.dtype.bits() as i64),
        ("SGN".into(), if a.dtype.is_signed_int() { 1 } else { 0 }),
        ("OP".into(), op_code),
        ("IS_FLOAT".into(), if is_float { 1 } else { 0 }),
        ("EXP".into(), exp),
        ("MAN".into(), man),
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

/// Parametrii unui op logic/bitwise binar (schelet `o2v_bitwise`): And/Or/Xor
/// pe bool și BitwiseAnd/Or/Xor pe întregi, cu broadcast rank-4.
pub fn bitwise(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let d = pad4(&out_t.shape);
    let sa = broadcast_strides4(&out_t.shape, &a.shape);
    let sb = broadcast_strides4(&out_t.shape, &b.shape);
    let op_code = bitwise_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("o2v_bitwise op {}", node.op_type)))?;
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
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

/// Parametrii unui op logic/bitwise unar (schelet `o2v_bitwise_unary`):
/// Not (logic, bool) sau BitwiseNot (întreg).
pub fn bitwise_unary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let op_code: i64 = match node.op_type.as_str() {
        "Not" => 0,
        "BitwiseNot" => 1,
        other => return Err(Error::Unsupported(format!("o2v_bitwise_unary op {other}"))),
    };
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("OP".into(), op_code),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Split` cu 2 ieșiri (schelet `o2v_split2`), M5e multi-output.
///
/// v0.1: suportă doar cazul în care dimensiunile DINAINTEA axei sunt toate 1
/// (deci „outer == 1"), ca ieșirile să fie blocuri contigue în memoria plată
/// (ex. `[1,4]` split pe axa 1 în `[1,2]`+`[1,2]`). Altfel, eroare clară —
/// cazul strided (outer>1) cere un generator de adrese și intră într-un
/// milestone ulterior (M6 `o2v_indexmap_copy`).
pub fn split(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let a = tensor(graph, ins[0], node)?;
    let outs: Vec<&String> = node.outputs.iter().filter(|s| !s.is_empty()).collect();
    if outs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "o2v_split2 suportă exact 2 ieșiri în v0.1, nodul {:?} are {}",
            node.name,
            outs.len()
        )));
    }
    let rank = a.shape.len();
    let axis = match node.attributes.get("axis") {
        Some(crate::ir::Attribute::Int(v)) if *v < 0 => (rank as i64 + *v) as usize,
        Some(crate::ir::Attribute::Int(v)) => *v as usize,
        _ => 0,
    };
    // outer = produsul dimensiunilor dinaintea axei.
    let outer: usize = a.shape.get(..axis).map(|s| s.iter().product()).unwrap_or(1);
    if outer != 1 {
        return Err(Error::Unsupported(format!(
            "o2v_split2: axa {axis} cu outer={outer}>1 (strided) nu e suportată în v0.1 (nod {:?})",
            node.name
        )));
    }
    let o0 = tensor(graph, outs[0], node)?;
    let o1 = tensor(graph, outs[1], node)?;
    let n0 = o0.numel();
    let n1 = o1.numel();
    Ok(vec![
        ("W".into(), a.dtype.bits() as i64),
        ("N0".into(), n0 as i64),
        ("N1".into(), n1 as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT0".into(), addr_width(n0) as i64),
        ("AW_OUT1".into(), addr_width(n1) as i64),
    ])
}

/// Parametrii `ArgMax`/`ArgMin` pe ultima axă (schelet `o2v_argminmax`), M6.
pub fn argminmax(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let data = tensor(graph, ins[0], node)?;
    let rank = data.shape.len();
    let axis_raw = attr_i64(node, "axis", 0);
    let axis = if axis_raw < 0 {
        axis_raw + rank as i64
    } else {
        axis_raw
    } as usize;
    if axis != rank - 1 {
        return Err(Error::Unsupported(format!(
            "o2v_argminmax: axis {axis} (doar ultima axă în v0.1, nod {:?})",
            node.name
        )));
    }
    if data.dtype.is_float() {
        return Err(Error::Unsupported(format!(
            "o2v_argminmax: date float (doar întregi în v0.1, nod {:?})",
            node.name
        )));
    }
    let l = data.shape[axis].max(1);
    let outer: usize = data.shape[..axis].iter().product::<usize>().max(1);
    Ok(vec![
        ("W".into(), data.dtype.bits() as i64),
        ("SGN".into(), if data.dtype.is_signed_int() { 1 } else { 0 }),
        (
            "IS_MAX".into(),
            if node.op_type == "ArgMax" { 1 } else { 0 },
        ),
        ("SEL_LAST".into(), attr_i64(node, "select_last_index", 0)),
        ("L".into(), l as i64),
        ("OUTER".into(), outer as i64),
        ("AW_IN0".into(), addr_width(data.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Citește un inițializer de indici (i32/i64) ca vector i64 (pentru validare).
fn read_index_init(raw: &[u8], dtype: DType) -> std::result::Result<Vec<i64>, String> {
    let mut out = Vec::new();
    match dtype {
        DType::I64 => {
            for c in raw.chunks(8) {
                if c.len() == 8 {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(c);
                    out.push(i64::from_le_bytes(b));
                }
            }
        }
        DType::I32 => {
            for c in raw.chunks(4) {
                if c.len() == 4 {
                    let mut b = [0u8; 4];
                    b.copy_from_slice(c);
                    out.push(i32::from_le_bytes(b) as i64);
                }
            }
        }
        other => return Err(format!("indici de tip {} (aștept i32/i64)", other.name())),
    }
    Ok(out)
}

/// Parametrii `Gather` axis 0 cu indici runtime (schelet `o2v_gather`), M6.
pub fn gather(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    let data = tensor(graph, ins[0], node)?;
    let idx = tensor(graph, ins[1], node)?;
    let axis = match node.attributes.get("axis") {
        Some(crate::ir::Attribute::Int(v)) => *v,
        _ => 0,
    };
    if axis != 0 && axis != -(data.shape.len() as i64) {
        return Err(Error::Unsupported(format!(
            "o2v_gather: axis {axis} (doar 0 în v0.1 M6, nod {:?})",
            node.name
        )));
    }
    let inner: usize = data.shape.get(1..).map(|s| s.iter().product()).unwrap_or(1);
    // Garanție RTL==ref: RTL-ul (o2v_gather) NU normalizează indici negativi și
    // nu saturează OOB (vezi recenzie M6). Dacă indicii sunt un inițializer
    // (constant), îi validăm în [0, dim0) ca să nu divergem de ref. Indicii
    // runtime rămân contractul v0.1 „apelantul dă indici valizi".
    if let Some(idx_name) = node.inputs.get(1).filter(|s| !s.is_empty()) {
        if let Some(init) = graph.initializers.get(idx_name) {
            let dim0 = data.shape.first().copied().unwrap_or(1) as i64;
            let vals = read_index_init(&init.raw, init.dtype)
                .map_err(|e| Error::Unsupported(format!("o2v_gather {}: {e}", node.name)))?;
            for v in vals {
                if v < 0 || v >= dim0 {
                    return Err(Error::Unsupported(format!(
                        "o2v_gather {}: index constant {v} în afara [0,{dim0}) — RTL-ul v0.1 \
                         nu normalizează negativi/OOB (nod {:?})",
                        node.name, node.name
                    )));
                }
            }
        }
    }
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("IW".into(), idx.dtype.bits() as i64),
        ("INNER".into(), inner.max(1) as i64),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(data.numel()) as i64),
        ("AW_IN1".into(), addr_width(idx.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Concat` cu 2 intrări (schelet `o2v_concat2`), M6.
///
/// v0.1: suportă doar `outer == 1` pe axa de concatenare (blocuri contigue),
/// ca `o2v_split2`. Altfel, eroare clară (cazul strided → `o2v_indexmap_copy`
/// multi-sursă, iterație ulterioară).
pub fn concat2(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
    if ins.len() != 2 {
        return Err(Error::Unsupported(format!(
            "o2v_concat2 suportă exact 2 intrări în v0.1, nodul {:?} are {}",
            node.name,
            ins.len()
        )));
    }
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let rank = out_t.shape.len();
    let axis = match node.attributes.get("axis") {
        Some(crate::ir::Attribute::Int(v)) if *v < 0 => (rank as i64 + *v) as usize,
        Some(crate::ir::Attribute::Int(v)) => *v as usize,
        _ => 0,
    };
    let outer: usize = out_t
        .shape
        .get(..axis)
        .map(|s| s.iter().product())
        .unwrap_or(1);
    if outer != 1 {
        return Err(Error::Unsupported(format!(
            "o2v_concat2: axa {axis} cu outer={outer}>1 (strided) nesuportată în v0.1 (nod {:?})",
            node.name
        )));
    }
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("N0".into(), a.numel() as i64),
        ("N1".into(), b.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Where` (schelet `o2v_where`): broadcast rank-4 pentru cond/X/Y.
pub fn where_params(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 3)?;
    let out_t = output(graph, node)?;
    let cond = tensor(graph, ins[0], node)?;
    let x = tensor(graph, ins[1], node)?;
    let y = tensor(graph, ins[2], node)?;
    let d = pad4(&out_t.shape);
    let sc = broadcast_strides4(&out_t.shape, &cond.shape);
    let sa = broadcast_strides4(&out_t.shape, &x.shape);
    let sb = broadcast_strides4(&out_t.shape, &y.shape);
    Ok(vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("CW".into(), cond.dtype.bits() as i64),
        ("NUMEL".into(), out_t.numel() as i64),
        ("D0".into(), d[0] as i64),
        ("D1".into(), d[1] as i64),
        ("D2".into(), d[2] as i64),
        ("D3".into(), d[3] as i64),
        ("C0".into(), sc[0] as i64),
        ("C1".into(), sc[1] as i64),
        ("C2".into(), sc[2] as i64),
        ("C3".into(), sc[3] as i64),
        ("A0".into(), sa[0] as i64),
        ("A1".into(), sa[1] as i64),
        ("A2".into(), sa[2] as i64),
        ("A3".into(), sa[3] as i64),
        ("B0".into(), sb[0] as i64),
        ("B1".into(), sb[1] as i64),
        ("B2".into(), sb[2] as i64),
        ("B3".into(), sb[3] as i64),
        ("AW_IN0".into(), addr_width(cond.numel()) as i64),
        ("AW_IN1".into(), addr_width(x.numel()) as i64),
        ("AW_IN2".into(), addr_width(y.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Cast` între întregi (schelet `o2v_cast_int`): lățimi + semn sursă.
pub fn cast_int(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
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
    let ins = inputs(node, 2)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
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
    // Operatorii cuantizați au layout propriu; îi tratăm înaintea împărțirii
    // float/int (nu se încadrează în ea).
    match node.op_type.as_str() {
        "MatMulInteger" => return matmul_integer(graph, node),
        "QuantizeLinear" => return quantize_linear(graph, node),
        "DequantizeLinear" => return dequantize_linear(graph, node),
        "QLinearMatMul" => return qlinear_matmul(graph, node),
        "Split" => return split(graph, node),
        "Where" => return where_params(graph, node),
        "Concat" => return concat2(graph, node),
        "Gather" => return gather(graph, node),
        "ArgMax" | "ArgMin" => return argminmax(graph, node),
        "Equal" | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual" => return cmp(graph, node),
        "And" | "Or" | "Xor" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => {
            return bitwise(graph, node)
        }
        "Not" | "BitwiseNot" => return bitwise_unary(graph, node),
        _ => {}
    }

    let out_t = output(graph, node)?;
    let is_float = out_t.dtype.is_float()
        || (node.op_type == "Cast"
            && inputs(node, 1)
                .ok()
                .and_then(|ins| tensor(graph, ins[0], node).ok())
                .map(|t| t.dtype.is_float())
                .unwrap_or(false));

    if is_float {
        return match node.op_type.as_str() {
            "Add" | "Sub" | "Mul" | "Max" | "Min" | "Div" => fp_binary(graph, node),
            "Relu" | "Neg" | "Abs" => fp_unary(graph, node),
            "Exp" | "Sigmoid" | "Tanh" | "Reciprocal" | "Gelu" | "Log" | "Sqrt" | "Erf" | "Sin"
            | "Cos" => fp_activation(graph, node),
            "Pow" => pow_params(graph, node),
            "MatMul" => fp_matmul(graph, node),
            "Gemm" => fp_gemm(graph, node),
            "Cast" => cast_fp_int(graph, node),
            other => Err(Error::Unsupported(format!(
                "furnizor de parametri float pentru {other} (nod {:?})",
                node.name
            ))),
        };
    }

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

/// Parametrii unui operator binar elementwise f32 (schelet `o2v_fp_binary`).
pub fn fp_binary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let (exp, man) = float_exp_man(out_t.dtype)
        .ok_or_else(|| Error::Unsupported(format!("fp_binary dtype {}", out_t.dtype.name())))?;
    let d = pad4(&out_t.shape);
    let sa = broadcast_strides4(&out_t.shape, &a.shape);
    let sb = broadcast_strides4(&out_t.shape, &b.shape);
    let op_code = binary_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("fp_binary op {}", node.op_type)))?;
    Ok(vec![
        ("EXP".into(), exp),
        ("MAN".into(), man),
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

/// Parametrii unui operator unar elementwise f32 (schelet `o2v_fp_unary`).
pub fn fp_unary(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    let (exp, man) = float_exp_man(out_t.dtype)
        .ok_or_else(|| Error::Unsupported(format!("fp_unary dtype {}", out_t.dtype.name())))?;
    let op_code = unary_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("fp_unary op {}", node.op_type)))?;
    Ok(vec![
        ("EXP".into(), exp),
        ("MAN".into(), man),
        ("OP".into(), op_code),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Pow` f32 (schelet `o2v_fp_pow`): broadcast rank-4 pentru a și b.
pub fn pow_params(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let out_t = output(graph, node)?;
    if out_t.dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "o2v_fp_pow: Pow f32 only în M7 (dtype {}, nod {:?})",
            out_t.dtype.name(),
            node.name
        )));
    }
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let d = pad4(&out_t.shape);
    let sa = broadcast_strides4(&out_t.shape, &a.shape);
    let sb = broadcast_strides4(&out_t.shape, &b.shape);
    Ok(vec![
        ("EXP".into(), 8),
        ("MAN".into(), 23),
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

/// Parametrii activărilor transcendente f32 (schelet `o2v_fp_activation`), M7.
/// f32 only (nucleul o2v_exp e f32). f16/bf16/f64 → eroare (ref există, RTL nu).
pub fn fp_activation(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    if out_t.dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "o2v_fp_activation: {} f32 only în M7 (dtype {}, nod {:?})",
            node.op_type,
            out_t.dtype.name(),
            node.name
        )));
    }
    let op_code = activation_op_code(&node.op_type)
        .ok_or_else(|| Error::Unsupported(format!("fp_activation op {}", node.op_type)))?;
    // Gelu: doar aproximarea `tanh` (atribut approximate="tanh"); modul `none`
    // (erf) va fi suportat când erf e gata (M7b).
    if node.op_type == "Gelu" {
        let approx = match node.attributes.get("approximate") {
            Some(crate::ir::Attribute::String(s)) => s.clone(),
            _ => "none".to_string(),
        };
        if approx != "tanh" {
            return Err(Error::Unsupported(format!(
                "Gelu approximate={approx:?} (doar \"tanh\" în M7; \"none\"/erf → M7b, nod {:?})",
                node.name
            )));
        }
    }
    Ok(vec![
        ("EXP".into(), 8),
        ("MAN".into(), 23),
        ("OP".into(), op_code),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `MatMul` f32 2D (schelet `o2v_fp_matmul`).
pub fn fp_matmul(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: node.name.clone(),
            msg: format!("rank 2 cerut, am {:?} x {:?}", a.shape, b.shape),
        });
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: node.name.clone(),
            msg: format!("K incompatibil: {:?} x {:?}", a.shape, b.shape),
        });
    }
    let (exp, man) = float_exp_man(out_t.dtype)
        .ok_or_else(|| Error::Unsupported(format!("fp_matmul dtype {}", out_t.dtype.name())))?;
    Ok(vec![
        ("EXP".into(), exp),
        ("MAN".into(), man),
        ("M".into(), m as i64),
        ("N".into(), n as i64),
        ("K".into(), ka as i64),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Gemm` f32 (schelet `o2v_fp_gemm`): M/N/K după transpunere,
/// alpha/beta ca biți f32, flag-uri transA/transB și prezența bias-ului C.
pub fn fp_gemm(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Shape {
            op: "Gemm".into(),
            node: node.name.clone(),
            msg: format!("rank 2 cerut, am {:?} x {:?}", a.shape, b.shape),
        });
    }
    let trans_a = attr_i64(node, "transA", 0);
    let trans_b = attr_i64(node, "transB", 0);
    let (m, ka) = if trans_a != 0 {
        (a.shape[1], a.shape[0])
    } else {
        (a.shape[0], a.shape[1])
    };
    let (_kb, n) = if trans_b != 0 {
        (b.shape[1], b.shape[0])
    } else {
        (b.shape[0], b.shape[1])
    };
    let (exp, man) = float_exp_man(out_t.dtype)
        .ok_or_else(|| Error::Unsupported(format!("fp_gemm dtype {}", out_t.dtype.name())))?;
    let has_c = if ins.len() >= 3 { 1 } else { 0 };
    // Bias-ul C: strides broadcast la [M, N] (0 pe axa de broadcast).
    let (cs0, cs1) = if has_c == 1 {
        let c = tensor(graph, ins[2], node)?;
        let s = broadcast_strides4(&[m, n], &c.shape);
        // [M,N] ocupă ultimele 2 axe din pad4: indicii 2 (M) și 3 (N).
        (s[2] as i64, s[3] as i64)
    } else {
        (0, 0)
    };
    Ok(vec![
        ("EXP".into(), exp),
        ("MAN".into(), man),
        ("M".into(), m as i64),
        ("N".into(), n as i64),
        ("K".into(), ka as i64),
        ("TRANSA".into(), if trans_a != 0 { 1 } else { 0 }),
        ("TRANSB".into(), if trans_b != 0 { 1 } else { 0 }),
        ("ALPHA".into(), attr_f32_bits(node, "alpha", 1.0)),
        ("BETA".into(), attr_f32_bits(node, "beta", 1.0)),
        ("HAS_C".into(), has_c),
        ("CS_M".into(), cs0),
        ("CS_N".into(), cs1),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        (
            "AW_IN2".into(),
            addr_width(if has_c == 1 {
                tensor(graph, ins[2], node)?.numel()
            } else {
                1
            }) as i64,
        ),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `Cast` f32 <-> întreg (schelet `o2v_cast_fp_int`).
/// DIR: 0 = f32->int (trunchiere spre zero, saturare), 1 = int->f32 (RNE).
pub fn cast_fp_int(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 1)?;
    let out_t = output(graph, node)?;
    let a = tensor(graph, ins[0], node)?;
    // Latura float a cast-ului dă (EXP, MAN); cealaltă e întreagă.
    let (dir, int_bits, int_sgn, float_dtype) = if a.dtype.is_float() {
        // float -> int
        (
            0i64,
            out_t.dtype.bits() as i64,
            i64::from(out_t.dtype.is_signed_int()),
            a.dtype,
        )
    } else {
        // int -> float
        (
            1i64,
            a.dtype.bits() as i64,
            i64::from(a.dtype.is_signed_int()),
            out_t.dtype,
        )
    };
    let (exp, man) = float_exp_man(float_dtype)
        .ok_or_else(|| Error::Unsupported(format!("cast_fp_int dtype {}", float_dtype.name())))?;
    Ok(vec![
        ("EXP".into(), exp),
        ("MAN".into(), man),
        ("DIR".into(), dir),
        ("INT_W".into(), int_bits),
        ("INT_SGN".into(), int_sgn),
        ("W_IN".into(), a.dtype.bits() as i64),
        ("W_OUT".into(), out_t.dtype.bits() as i64),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `MatMulInteger` (modul `o2v_matmulinteger`).
/// Intrări: in0=A, in1=B, in2=a_zp?, in3=b_zp?.
pub fn matmul_integer(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let a = tensor(graph, ins[0], node)?;
    let b = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Shape {
            op: "MatMulInteger".into(),
            node: node.name.clone(),
            msg: format!("rank 2 cerut, am {:?} x {:?}", a.shape, b.shape),
        });
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: "MatMulInteger".into(),
            node: node.name.clone(),
            msg: format!("K incompatibil: {:?} x {:?}", a.shape, b.shape),
        });
    }
    let has_azp = ins.len() >= 3;
    let has_bzp = ins.len() >= 4;
    let azp_numel = if has_azp {
        tensor(graph, ins[2], node)?.numel()
    } else {
        1
    };
    let bzp_numel = if has_bzp {
        tensor(graph, ins[3], node)?.numel()
    } else {
        1
    };
    Ok(vec![
        ("M".into(), m as i64),
        ("N".into(), n as i64),
        ("K".into(), ka as i64),
        ("A_SGN".into(), i64::from(a.dtype.is_signed_int())),
        ("B_SGN".into(), i64::from(b.dtype.is_signed_int())),
        ("HAS_AZP".into(), i64::from(has_azp)),
        ("HAS_BZP".into(), i64::from(has_bzp)),
        ("W_A".into(), a.dtype.bits() as i64),
        ("W_B".into(), b.dtype.bits() as i64),
        ("W_OUT".into(), out_t.dtype.bits() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(b.numel()) as i64),
        ("AW_IN2".into(), addr_width(azp_numel) as i64),
        ("AW_IN3".into(), addr_width(bzp_numel) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
        ("NUMEL".into(), out_t.numel() as i64),
    ])
}

/// Parametrii `QuantizeLinear` (modul `o2v_quantize_linear`).
/// Intrări: in0=x(f32), in1=y_scale(f32), in2=y_zp?(int).
pub fn quantize_linear(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let x = tensor(graph, ins[0], node)?;
    let scale = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
    let has_zp = ins.len() >= 3;
    let zp_numel = if has_zp {
        tensor(graph, ins[2], node)?.numel()
    } else {
        1
    };
    Ok(vec![
        ("EXP".into(), 8),
        ("MAN".into(), 23),
        ("OUT_W".into(), out_t.dtype.bits() as i64),
        ("OUT_SGN".into(), i64::from(out_t.dtype.is_signed_int())),
        ("HAS_ZP".into(), i64::from(has_zp)),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(x.numel()) as i64),
        ("AW_IN1".into(), addr_width(scale.numel()) as i64),
        ("AW_IN2".into(), addr_width(zp_numel) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `DequantizeLinear` (modul `o2v_dequantize_linear`).
/// Intrări: in0=x(int), in1=x_scale(f32), in2=x_zp?(int).
pub fn dequantize_linear(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 2)?;
    let x = tensor(graph, ins[0], node)?;
    let scale = tensor(graph, ins[1], node)?;
    let out_t = output(graph, node)?;
    let has_zp = ins.len() >= 3;
    let zp_numel = if has_zp {
        tensor(graph, ins[2], node)?.numel()
    } else {
        1
    };
    Ok(vec![
        ("EXP".into(), 8),
        ("MAN".into(), 23),
        ("IN_W".into(), x.dtype.bits() as i64),
        ("IN_SGN".into(), i64::from(x.dtype.is_signed_int())),
        ("HAS_ZP".into(), i64::from(has_zp)),
        ("NUMEL".into(), out_t.numel() as i64),
        ("AW_IN0".into(), addr_width(x.numel()) as i64),
        ("AW_IN1".into(), addr_width(scale.numel()) as i64),
        ("AW_IN2".into(), addr_width(zp_numel) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ])
}

/// Parametrii `QLinearMatMul` (modul `o2v_qlinear_matmul`).
/// Intrări: in0=a, in1=a_scale, in2=a_zp, in3=b, in4=b_scale, in5=b_zp,
/// in6=y_scale, in7=y_zp (toate prezente).
pub fn qlinear_matmul(graph: &Graph, node: &Node) -> Result<Vec<(String, i64)>> {
    let ins = inputs(node, 8)?;
    let a = tensor(graph, ins[0], node)?;
    let a_scale = tensor(graph, ins[1], node)?;
    let a_zp = tensor(graph, ins[2], node)?;
    let b = tensor(graph, ins[3], node)?;
    let b_scale = tensor(graph, ins[4], node)?;
    let b_zp = tensor(graph, ins[5], node)?;
    let y_scale = tensor(graph, ins[6], node)?;
    let y_zp = tensor(graph, ins[7], node)?;
    let out_t = output(graph, node)?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Shape {
            op: "QLinearMatMul".into(),
            node: node.name.clone(),
            msg: format!("rank 2 cerut, am {:?} x {:?}", a.shape, b.shape),
        });
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: "QLinearMatMul".into(),
            node: node.name.clone(),
            msg: format!("K incompatibil: {:?} x {:?}", a.shape, b.shape),
        });
    }
    Ok(vec![
        ("M".into(), m as i64),
        ("N".into(), n as i64),
        ("K".into(), ka as i64),
        ("A_SGN".into(), i64::from(a.dtype.is_signed_int())),
        ("B_SGN".into(), i64::from(b.dtype.is_signed_int())),
        ("Y_SGN".into(), i64::from(out_t.dtype.is_signed_int())),
        ("Y_W".into(), out_t.dtype.bits() as i64),
        ("AW_IN0".into(), addr_width(a.numel()) as i64),
        ("AW_IN1".into(), addr_width(a_scale.numel()) as i64),
        ("AW_IN2".into(), addr_width(a_zp.numel()) as i64),
        ("AW_IN3".into(), addr_width(b.numel()) as i64),
        ("AW_IN4".into(), addr_width(b_scale.numel()) as i64),
        ("AW_IN5".into(), addr_width(b_zp.numel()) as i64),
        ("AW_IN6".into(), addr_width(y_scale.numel()) as i64),
        ("AW_IN7".into(), addr_width(y_zp.numel()) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
        ("NUMEL".into(), out_t.numel() as i64),
    ])
}
