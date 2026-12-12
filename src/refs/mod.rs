//! Modele de referință (`ref`) bit-exacte: specificația executabilă a fiecărui
//! template (plan §5, §7). RTL-ul trebuie să fie bit-exact cu `ref`.
//!
//! Fiecare `ref` operează pe biții bruți (little-endian) ai tensorilor și produce
//! biții bruți ai ieșirii, cu semantica exactă din §5.

pub mod float;
pub mod int;
pub mod quant;
pub mod transcendental;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ir::{Attribute, Graph};
use crate::shapes;

/// Intrările unui `ref`: pentru fiecare tensor de intrare, (dtype, shape, octeți).
pub struct RefInput<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub raw: &'a [u8],
}

/// Rezultatul unui `ref`: octeții bruți ai ieșirii.
pub struct RefOutput {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub raw: Vec<u8>,
}

/// Evaluează un nod cu `ref`-ul potrivit (op + dtype). Întoarce octeții ieșirii.
///
/// Majoritatea operatorilor au o singură ieșire; cei multi-output (ex. Split)
/// întorc mai multe `RefOutput`, în ordinea ieșirilor non-vide ale nodului.
///
/// `attrs` sunt atributele nodului (necesare pentru Gemm: alpha/beta/transA/transB).
pub fn eval_node(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    // Compat: operatorii cu o singură ieșire pasează prin `eval_node_multi`.
    let mut outs = eval_node_multi(op, &[out_dtype], &[out_shape.to_vec()], inputs, attrs)?;
    if outs.len() != 1 {
        return Err(Error::Graph(format!(
            "eval_node: op {op:?} a produs {} ieșiri, aștept 1",
            outs.len()
        )));
    }
    Ok(outs.remove(0))
}

/// Ca `eval_node`, dar pentru operatori cu una sau mai multe ieșiri. Primește
/// dtype-ul și shape-ul fiecărei ieșiri non-vide, în ordine.
pub fn eval_node_multi(
    op: &str,
    out_dtypes: &[DType],
    out_shapes: &[Vec<usize>],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<Vec<RefOutput>> {
    // Operatori multi-output.
    if op == "Split" {
        return split(out_dtypes, out_shapes, inputs, attrs);
    }

    let out_dtype = out_dtypes[0];
    let out_shape = out_shapes[0].as_slice();

    // Concat / Where: mișcare de date pe mai multe intrări (M6).
    if op == "Concat" {
        return Ok(vec![concat(out_dtype, out_shape, inputs, attrs)?]);
    }
    if op == "Where" {
        return Ok(vec![where_op(out_dtype, out_shape, inputs)?]);
    }
    if op == "Gather" {
        return Ok(vec![gather(out_dtype, out_shape, inputs, attrs)?]);
    }
    if op == "ArgMax" || op == "ArgMin" {
        return Ok(vec![argminmax(op, out_dtype, out_shape, inputs, attrs)?]);
    }

    // Operatorii cuantizați au layout-uri proprii de intrare (scale/zero-point)
    // și nu se încadrează în împărțirea float/int după dtype-ul de ieșire; îi
    // tratăm explicit, înaintea dispecerului generic.
    let single = match op {
        "MatMulInteger" => quant::matmul_integer(out_dtype, out_shape, inputs)?,
        "QuantizeLinear" => quant::quantize_linear(out_dtype, out_shape, inputs)?,
        "DequantizeLinear" => quant::dequantize_linear(out_dtype, out_shape, inputs)?,
        "QLinearMatMul" => quant::qlinear_matmul(out_dtype, out_shape, inputs)?,
        _ => eval_single(op, out_dtype, out_shape, inputs, attrs)?,
    };
    Ok(vec![single])
}

/// Operatori transcendenți unari (M7, clasa T): Exp/Sigmoid/Tanh în f32 nativ,
/// f16/bf16 prin round-once(f32). f64 nesuportat încă (necesită nucleu f64).
fn transcendental_unary(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() != 1 {
        return Err(Error::Unsupported(format!(
            "{op}: aștept 1 intrare, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    let f = |x: f32| -> f32 {
        match op {
            "Exp" => transcendental::exp_f32(x),
            "Sigmoid" => transcendental::sigmoid_f32(x),
            "Tanh" => transcendental::tanh_f32(x),
            "Reciprocal" => transcendental::reciprocal_f32(x),
            "Gelu" => transcendental::gelu_f32(x),
            "Log" => transcendental::log_f32(x),
            "Sqrt" => transcendental::sqrt_f32(x),
            "Erf" => transcendental::erf_f32(x),
            "Sin" => transcendental::sin_f32(x),
            "Cos" => transcendental::cos_f32(x),
            _ => f32::NAN,
        }
    };
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for k in 0..numel {
        match out_dtype {
            DType::F32 => {
                let x = float::read_f32(a.raw, k);
                float::write_f32(&mut out, f(x));
            }
            DType::F16 | DType::Bf16 => {
                let x = float::read_fp(a.raw, k, a.dtype) as f32;
                float::write_fp_f32(&mut out, f(x), out_dtype);
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "{op}: dtype {} nesuportat (f32/f16/bf16 în M7)",
                    out_dtype.name()
                )))
            }
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Pow(a, b) = exp(b·log a)`, f32, cu broadcast. Clasa T. f32 only în M7.
fn pow_binary(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "Pow: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "Pow: f32 only în M7 (dtype {})",
            out_dtype.name()
        )));
    }
    let (a, b) = (&inputs[0], &inputs[1]);
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * 4);
    for k in 0..numel {
        let ia = broadcast_src_index(out_shape, a.shape, k);
        let ib = broadcast_src_index(out_shape, b.shape, k);
        let va = float::read_f32(a.raw, ia);
        let vb = float::read_f32(b.raw, ib);
        float::write_f32(&mut out, transcendental::pow_f32(va, vb));
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Operatori index-map statici (M6): scrie `out[k] = in[map[k]]` (sau constanta
/// de umplere la sentinelă) direct în `values`. `ref` == RTL fiindcă amândouă
/// folosesc `indexmap::static_map`.
fn eval_indexmap(
    graph: &Graph,
    node: &crate::ir::Node,
    im: &crate::indexmap::IndexMap,
    values: &mut std::collections::HashMap<String, Vec<u8>>,
) -> Result<()> {
    let in_name = node
        .inputs
        .iter()
        .find(|s| !s.is_empty())
        .ok_or_else(|| Error::Graph(format!("{}: fără intrare de date", node.op_type)))?;
    let out_name = node
        .outputs
        .iter()
        .find(|s| !s.is_empty())
        .ok_or_else(|| Error::Graph(format!("{}: fără ieșire", node.op_type)))?;
    let in_t = graph
        .tensors
        .get(in_name)
        .ok_or_else(|| Error::Graph(format!("{}: tensor intrare necunoscut", node.op_type)))?;
    let out_t = graph
        .tensors
        .get(out_name)
        .ok_or_else(|| Error::Graph(format!("{}: tensor ieșire necunoscut", node.op_type)))?;
    let bytes = out_t.dtype.bytes();
    if in_t.dtype.bytes() != bytes {
        return Err(Error::Graph(format!(
            "{}: dtype intrare {} ≠ ieșire {} (index-map nu convertește)",
            node.op_type,
            in_t.dtype.name(),
            out_t.dtype.name()
        )));
    }
    let src = values
        .get(in_name)
        .ok_or_else(|| Error::Graph(format!("valoare lipsă pentru {in_name:?}")))?;
    let numel_in = im.numel_in;
    let mut out = vec![0u8; im.map.len() * bytes];
    for (k, &srci) in im.map.iter().enumerate() {
        let dst = k * bytes;
        if im.has_pad && srci as usize == numel_in {
            for (b, slot) in out[dst..dst + bytes].iter_mut().enumerate() {
                *slot = ((im.pad_value_bits >> (8 * b)) & 0xff) as u8;
            }
        } else {
            let s = srci as usize * bytes;
            if s + bytes > src.len() {
                return Err(Error::Graph(format!(
                    "{}: index sursă {srci} în afara intrării (len {})",
                    node.op_type,
                    src.len()
                )));
            }
            out[dst..dst + bytes].copy_from_slice(&src[s..s + bytes]);
        }
    }
    values.insert(out_name.clone(), out);
    Ok(())
}

/// `Concat(inputs..., axis)`: concatenează pe `axis`. Clasa E. Suportă rank ≤ 4.
fn concat(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    if inputs.is_empty() {
        return Err(Error::Graph("Concat fără intrări".into()));
    }
    let rank = out_shape.len();
    let axis_raw = attr_i64(attrs, "axis", 0);
    let axis = if axis_raw < 0 {
        (rank as i64 + axis_raw) as usize
    } else {
        axis_raw as usize
    };
    if axis >= rank.max(1) {
        return Err(Error::Graph(format!(
            "Concat: axis {axis} invalid (rank {rank})"
        )));
    }
    let bytes = out_dtype.bytes();
    // „outer" = produsul dimensiunilor înaintea axei (comun tuturor intrărilor).
    let outer: usize = out_shape[..axis].iter().product::<usize>().max(1);
    // „inner" = produsul dimensiunilor după axă.
    let inner: usize = out_shape
        .get(axis + 1..)
        .map(|s| s.iter().product())
        .unwrap_or(1);
    let out_axis = out_shape[axis];
    let mut out = vec![0u8; out_shape.iter().product::<usize>().max(1) * bytes];
    // Pentru fiecare bloc „outer", lipește feliile fiecărei intrări pe axă.
    let mut axis_off = 0usize;
    for inp in inputs {
        let in_axis = if axis < inp.shape.len() {
            inp.shape[axis]
        } else {
            1
        };
        let seg = in_axis * inner; // elemente per bloc outer din această intrare
        for o in 0..outer {
            let src = o * seg;
            let dst = (o * out_axis + axis_off) * inner;
            if (src + seg) * bytes > inp.raw.len() || (dst + seg) * bytes > out.len() {
                return Err(Error::Graph(format!(
                    "Concat: felie în afara intrării/ieșirii (src {src}, dst {dst}, seg {seg})"
                )));
            }
            out[dst * bytes..(dst + seg) * bytes]
                .copy_from_slice(&inp.raw[src * bytes..(src + seg) * bytes]);
        }
        axis_off += in_axis;
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Where(condition, X, Y)`: select elementwise cu broadcast. out = cond ? X : Y.
/// cond e bool (1 octet). Clasa E.
fn where_op(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 3 {
        return Err(Error::Graph(format!(
            "Where: aștept 3 intrări, am {}",
            inputs.len()
        )));
    }
    let (cond, x, y) = (&inputs[0], &inputs[1], &inputs[2]);
    let bytes = out_dtype.bytes();
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = vec![0u8; out_numel * bytes];
    for k in 0..out_numel {
        let ci = broadcast_src_index(out_shape, cond.shape, k);
        let pick_x = cond.raw.get(ci).copied().unwrap_or(0) != 0;
        let src = if pick_x { x } else { y };
        let src_shape = if pick_x { x.shape } else { y.shape };
        let si = broadcast_src_index(out_shape, src_shape, k);
        let s = si * bytes;
        if s + bytes > src.raw.len() {
            return Err(Error::Graph(format!("Where: index {si} în afara intrării")));
        }
        out[k * bytes..(k + 1) * bytes].copy_from_slice(&src.raw[s..s + bytes]);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Gather(data, indices, axis=0)`: out[idx..., inner...] = data[indices[...], inner...].
/// v0.1: axis 0 (embedding). indici i32/i64. Clasa E.
fn gather(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    if inputs.len() < 2 {
        return Err(Error::Graph(format!(
            "Gather: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    let (data, idx) = (&inputs[0], &inputs[1]);
    let axis = attr_i64(attrs, "axis", 0);
    if axis != 0 && axis != -(data.shape.len() as i64) {
        return Err(Error::Unsupported(format!(
            "Gather: axis {axis} (doar 0 în v0.1 M6)"
        )));
    }
    let bytes = out_dtype.bytes();
    let dim0 = data.shape.first().copied().unwrap_or(1) as i64;
    let inner: usize = data.shape.get(1..).map(|s| s.iter().product()).unwrap_or(1);
    let n_idx: usize = idx.shape.iter().product::<usize>().max(1);
    let indices = read_idx(idx)?;
    let mut out = vec![0u8; n_idx * inner * bytes];
    for (g, &i_raw) in indices.iter().enumerate().take(n_idx) {
        let i = if i_raw < 0 { i_raw + dim0 } else { i_raw };
        if i < 0 || i >= dim0 {
            return Err(Error::Graph(format!(
                "Gather: index {i_raw} în afara [0,{dim0})"
            )));
        }
        let src = i as usize * inner * bytes;
        let dst = g * inner * bytes;
        out[dst..dst + inner * bytes].copy_from_slice(&data.raw[src..src + inner * bytes]);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Citește indicii (i32/i64) ai unui RefInput ca i64.
fn read_idx(t: &RefInput) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    match t.dtype {
        DType::I64 => {
            for c in t.raw.chunks(8) {
                if c.len() == 8 {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(c);
                    out.push(i64::from_le_bytes(b));
                }
            }
        }
        DType::I32 => {
            for c in t.raw.chunks(4) {
                if c.len() == 4 {
                    let mut b = [0u8; 4];
                    b.copy_from_slice(c);
                    out.push(i32::from_le_bytes(b) as i64);
                }
            }
        }
        other => {
            return Err(Error::Graph(format!(
                "Gather: indici {} nesuportați (i32/i64)",
                other.name()
            )))
        }
    }
    Ok(out)
}

/// `ArgMax`/`ArgMin`(data, axis, keepdims, select_last_index): index i64 al
/// extremului pe `axis`. v0.1: reducere pe ULTIMA axă. Clasa E.
fn argminmax(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    let data = inputs
        .first()
        .ok_or_else(|| Error::Graph(format!("{op}: fără intrare")))?;
    let rank = data.shape.len();
    let axis_raw = attr_i64(attrs, "axis", 0);
    let axis = if axis_raw < 0 {
        axis_raw + rank as i64
    } else {
        axis_raw
    } as usize;
    if axis != rank - 1 {
        return Err(Error::Unsupported(format!(
            "{op}: axis {axis} (doar ultima axă în v0.1 M6)"
        )));
    }
    if out_dtype != DType::I64 {
        return Err(Error::Unsupported(format!("{op}: ieșire i64 cerută")));
    }
    let select_last = attr_i64(attrs, "select_last_index", 0) != 0;
    let is_max = op == "ArgMax";
    let l = data.shape[axis].max(1);
    let outer: usize = data.shape[..axis].iter().product::<usize>().max(1);
    let dt = data.dtype;
    let mut out = Vec::with_capacity(outer * 8);
    for o in 0..outer {
        let mut best_i = 0usize;
        let mut best = read_scalar_f64(data.raw, dt, o * l)?;
        for j in 1..l {
            let v = read_scalar_f64(data.raw, dt, o * l + j)?;
            let better = if is_max {
                if select_last {
                    v >= best
                } else {
                    v > best
                }
            } else if select_last {
                v <= best
            } else {
                v < best
            };
            if better {
                best = v;
                best_i = j;
            }
        }
        out.extend_from_slice(&(best_i as i64).to_le_bytes());
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Citește elementul `i` al unui buffer ca f64 (pentru comparații ArgMax/ArgMin),
/// păstrând ordinea corectă pentru întregi cu/ fără semn și float.
fn read_scalar_f64(raw: &[u8], dt: DType, i: usize) -> Result<f64> {
    let b = dt.bytes();
    let off = i * b;
    if off + b > raw.len() {
        return Err(Error::Graph(format!(
            "ArgMax/ArgMin: index {i} în afara datelor"
        )));
    }
    let mut u = 0u64;
    for (k, &byte) in raw[off..off + b].iter().enumerate() {
        u |= u64::from(byte) << (8 * k);
    }
    let v = match dt {
        DType::F32 => f32::from_bits(u as u32) as f64,
        DType::F64 => f64::from_bits(u),
        DType::F16 => crate::refs::float::f16_to_f32(u as u16) as f64,
        DType::Bf16 => crate::refs::float::bf16_to_f32(u as u16) as f64,
        DType::I8 => (u as u8 as i8) as f64,
        DType::I16 => (u as u16 as i16) as f64,
        DType::I32 => (u as u32 as i32) as f64,
        DType::I64 => (u as i64) as f64,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => u as f64,
        DType::Bool => (u & 1) as f64,
    };
    Ok(v)
}

/// Dispecerul float/int pentru operatorii cu o singură ieșire (fără cuantizare).
fn eval_single(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    // Alege familia (întreg vs float) după dtype-ul de ieșire, respectiv al
    // sursei pentru Cast (care poate schimba familia).
    let float_family = out_dtype.is_float()
        || (op == "Cast" && inputs.first().map(|i| i.dtype.is_float()).unwrap_or(false));

    // Comparații (ieșire bool, intrări int SAU float) și logic/bitwise: le
    // tratăm înaintea împărțirii float/int, fiindcă familia intrărilor nu se
    // deduce din dtype-ul de ieșire (bool/întreg).
    match op {
        "Equal" | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual" => {
            return int::compare(op, out_dtype, out_shape, inputs);
        }
        "And" | "Or" | "Xor" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => {
            return int::logic_bitwise(op, out_dtype, out_shape, inputs);
        }
        "Not" | "BitwiseNot" => {
            return int::logic_bitwise_unary(op, out_dtype, out_shape, inputs);
        }
        _ => {}
    }

    if float_family {
        return match op {
            "Add" | "Sub" | "Mul" | "Max" | "Min" | "Div" => {
                float::binary(op, out_dtype, out_shape, inputs)
            }
            "Relu" | "Neg" | "Abs" => float::unary(op, out_dtype, out_shape, inputs),
            "Exp" | "Sigmoid" | "Tanh" | "Reciprocal" | "Gelu" | "Log" | "Sqrt" | "Erf" | "Sin"
            | "Cos" => transcendental_unary(op, out_dtype, out_shape, inputs),
            "Pow" => pow_binary(out_dtype, out_shape, inputs),
            "MatMul" => float::matmul(out_dtype, out_shape, inputs),
            "Gemm" => {
                let alpha = attr_f32(attrs, "alpha", 1.0);
                let beta = attr_f32(attrs, "beta", 1.0);
                let trans_a = attr_i64(attrs, "transA", 0) != 0;
                let trans_b = attr_i64(attrs, "transB", 0) != 0;
                float::gemm(out_dtype, out_shape, inputs, alpha, beta, trans_a, trans_b)
            }
            "Cast" => float::cast(out_dtype, out_shape, inputs),
            other => Err(Error::Unsupported(format!("ref float pentru op {other:?}"))),
        };
    }

    match op {
        "Add" | "Sub" | "Mul" | "Max" | "Min" => int::binary(op, out_dtype, out_shape, inputs),
        "Relu" | "Neg" | "Abs" => int::unary(op, out_dtype, out_shape, inputs),
        "Cast" => int::cast(out_dtype, out_shape, inputs),
        "MatMul" => int::matmul(out_dtype, out_shape, inputs),
        other => Err(Error::Unsupported(format!("ref pentru op {other:?}"))),
    }
}

/// `Split` (M5e, multi-output): împarte intrarea 0 pe `axis` în bucăți date de
/// shape-urile de ieșire. Clasa E (copiere exactă). Suportă `axis` (atribut) și
/// intrarea opțională `split` (lungimile), dar shape-urile de ieșire o codifică
/// deja, deci folosim direct shape-urile (din shape inference).
fn split(
    out_dtypes: &[DType],
    out_shapes: &[Vec<usize>],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<Vec<RefOutput>> {
    let a = inputs
        .first()
        .ok_or_else(|| Error::Graph("Split fără intrare de date".into()))?;
    let rank = a.shape.len();
    let axis_raw = attr_i64(attrs, "axis", 0);
    let axis = if axis_raw < 0 {
        (rank as i64 + axis_raw) as usize
    } else {
        axis_raw as usize
    };
    if axis >= rank.max(1) {
        return Err(Error::Graph(format!(
            "Split: axis {axis} în afara rank-ului {rank}"
        )));
    }
    let bytes = a.dtype.bytes();
    // Strides row-major pe shape-ul de intrare.
    let in_shape = a.shape;
    let mut strides = vec![1usize; rank.max(1)];
    for ax in (0..rank.saturating_sub(1)).rev() {
        strides[ax] = strides[ax + 1] * in_shape[ax + 1];
    }
    // „Outer" = produsul dimensiunilor înaintea axei; „inner" = element pe axă.
    let outer: usize = in_shape[..axis].iter().product::<usize>().max(1);
    let axis_stride_elems = if axis + 1 < rank { strides[axis] } else { 1 };

    let mut result = Vec::with_capacity(out_shapes.len());
    let mut axis_offset = 0usize; // offset pe axă, în elemente de-a lungul axei
    for (oi, oshape) in out_shapes.iter().enumerate() {
        let part_len = if axis < oshape.len() { oshape[axis] } else { 1 };
        let out_numel: usize = oshape.iter().product::<usize>().max(1);
        let mut raw = vec![0u8; out_numel * bytes];
        let mut w = 0usize;
        for o in 0..outer {
            // Pentru fiecare „bucată outer", copiază part_len * axis_stride_elems
            // elemente începând de la (o, axis_offset).
            let base_elem = o * (in_shape.get(axis).copied().unwrap_or(1) * axis_stride_elems)
                + axis_offset * axis_stride_elems;
            let count = part_len * axis_stride_elems;
            let src = base_elem * bytes;
            raw[w..w + count * bytes].copy_from_slice(&a.raw[src..src + count * bytes]);
            w += count * bytes;
        }
        axis_offset += part_len;
        result.push(RefOutput {
            dtype: out_dtypes[oi],
            shape: oshape.clone(),
            raw,
        });
    }
    Ok(result)
}

/// Citește un atribut float cu valoare implicită.
fn attr_f32(attrs: &std::collections::HashMap<String, Attribute>, key: &str, def: f32) -> f32 {
    match attrs.get(key) {
        Some(Attribute::Float(v)) => *v,
        Some(Attribute::Int(v)) => *v as f32,
        _ => def,
    }
}

/// Citește un atribut întreg cu valoare implicită.
fn attr_i64(attrs: &std::collections::HashMap<String, Attribute>, key: &str, def: i64) -> i64 {
    match attrs.get(key) {
        Some(Attribute::Int(v)) => *v,
        _ => def,
    }
}

/// Validează că fiecare feed are lungimea așteptată (numel × bytes), ca să evite
/// panici prin indexare în `read_elem` pe un `vectors.json` prost format.
fn validate_feeds(graph: &Graph, feeds: &std::collections::HashMap<String, Vec<u8>>) -> Result<()> {
    for (name, raw) in feeds {
        if let Some(t) = graph.tensors.get(name) {
            let expected = t.numel() * t.dtype.bytes();
            if raw.len() != expected {
                return Err(Error::Graph(format!(
                    "intrarea {name:?}: {} octeți, aștept {} (numel {} × {} octeți)",
                    raw.len(),
                    expected,
                    t.numel(),
                    t.dtype.bytes()
                )));
            }
        }
    }
    Ok(())
}

/// Rulează întregul graf cu `ref`-uri, pornind de la intrările date (biți bruți
/// per nume de tensor). Întoarce octeții fiecărei ieșiri de graf.
///
/// Folosit de `compile` pentru a produce `vec_ref.hex`.
pub fn run_graph(
    graph: &Graph,
    feeds: &std::collections::HashMap<String, Vec<u8>>,
) -> Result<std::collections::HashMap<String, Vec<u8>>> {
    use std::collections::HashMap;
    let mut values: HashMap<String, Vec<u8>> = HashMap::new();

    validate_feeds(graph, feeds)?;

    // Intrări de graf.
    for (name, raw) in feeds {
        values.insert(name.clone(), raw.clone());
    }
    // Inițializeri.
    for (name, init) in &graph.initializers {
        values.insert(name.clone(), init.raw.clone());
    }

    let order = graph.topo_order()?;
    for &i in &order {
        let node = &graph.nodes[i];

        // Operatori de formă: alias = copiază octeții intrării de date la ieșire.
        if crate::shape_ops::is_shape_op(&node.op_type) {
            let out_name = node
                .outputs
                .first()
                .ok_or_else(|| Error::Graph(format!("nodul {:?} nu are ieșire", node.name)))?;
            let di = crate::shape_ops::data_input_index(&node.op_type);
            let data_in = node
                .inputs
                .get(di)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    Error::Graph(format!(
                        "operatorul de formă {:?} fără intrare de date",
                        node.name
                    ))
                })?;
            let raw = values
                .get(data_in)
                .cloned()
                .ok_or_else(|| Error::Graph(format!("valoare lipsă pentru {data_in:?}")))?;
            values.insert(out_name.clone(), raw);
            continue;
        }

        eval_and_store(graph, node, &mut values)?;
    }

    let mut result = HashMap::new();
    for name in &graph.outputs {
        let raw = values
            .get(name)
            .ok_or_else(|| Error::Graph(format!("ieșirea {name:?} nu a fost calculată")))?;
        result.insert(name.clone(), raw.clone());
    }
    Ok(result)
}

/// Evaluează un nod de calcul (una sau mai multe ieșiri) și scrie fiecare ieșire
/// non-vidă în `values`. Folosit de `run_graph` și `run_graph_all`.
fn eval_and_store(
    graph: &Graph,
    node: &crate::ir::Node,
    values: &mut std::collections::HashMap<String, Vec<u8>>,
) -> Result<()> {
    // Operatorii index-map statici (M6): out[k] = in[map[k]] (sau pad). Harta se
    // calculează din graf (aceeași ca RTL), deci ref == RTL bit-exact.
    if crate::indexmap::is_static_indexmap(&node.op_type) {
        if let Some(im) = crate::indexmap::static_map(graph, node)? {
            return eval_indexmap(graph, node, &im, values);
        }
    }

    // Ieșirile non-vide, cu dtype + shape.
    let out_names: Vec<&String> = node.outputs.iter().filter(|s| !s.is_empty()).collect();
    if out_names.is_empty() {
        return Err(Error::Graph(format!("nodul {:?} nu are ieșire", node.name)));
    }
    let mut out_dtypes = Vec::with_capacity(out_names.len());
    let mut out_shapes = Vec::with_capacity(out_names.len());
    for o in &out_names {
        let t = graph
            .tensors
            .get(o.as_str())
            .ok_or_else(|| Error::Graph(format!("tensor de ieșire necunoscut {o:?}")))?;
        out_dtypes.push(t.dtype);
        out_shapes.push(t.shape.clone());
    }

    let mut ins = Vec::new();
    for in_name in node.inputs.iter().filter(|s| !s.is_empty()) {
        let t = graph
            .tensors
            .get(in_name)
            .ok_or_else(|| Error::Graph(format!("tensor de intrare necunoscut {in_name:?}")))?;
        let raw = values.get(in_name).ok_or_else(|| {
            Error::Graph(format!(
                "valoare lipsă pentru {in_name:?} (ordine topologică?)"
            ))
        })?;
        ins.push(RefInput {
            dtype: t.dtype,
            shape: &t.shape,
            raw,
        });
    }

    let outs = eval_node_multi(
        &node.op_type,
        &out_dtypes,
        &out_shapes,
        &ins,
        &node.attributes,
    )?;
    if outs.len() != out_names.len() {
        return Err(Error::Graph(format!(
            "op {:?}: ref a produs {} ieșiri, nodul are {}",
            node.op_type,
            outs.len(),
            out_names.len()
        )));
    }
    for (o, out) in out_names.iter().zip(outs) {
        values.insert((*o).clone(), out.raw);
    }
    Ok(())
}

/// Ca `run_graph`, dar întoarce toate valorile calculate (toți tensorii),
/// pentru modul `--dump-all` și `check --per-node`.
pub fn run_graph_all(
    graph: &Graph,
    feeds: &std::collections::HashMap<String, Vec<u8>>,
) -> Result<std::collections::HashMap<String, Vec<u8>>> {
    use std::collections::HashMap;
    let mut values: HashMap<String, Vec<u8>> = HashMap::new();
    validate_feeds(graph, feeds)?;
    for (name, raw) in feeds {
        values.insert(name.clone(), raw.clone());
    }
    for (name, init) in &graph.initializers {
        values.insert(name.clone(), init.raw.clone());
    }
    let order = graph.topo_order()?;
    for &i in &order {
        let node = &graph.nodes[i];
        if crate::shape_ops::is_shape_op(&node.op_type) {
            let out_name = node
                .outputs
                .first()
                .ok_or_else(|| Error::Graph(format!("nodul {:?} nu are ieșire", node.name)))?;
            let di = crate::shape_ops::data_input_index(&node.op_type);
            let data_in = node
                .inputs
                .get(di)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    Error::Graph(format!("operatorul de formă {:?} fără intrare", node.name))
                })?;
            let raw = values
                .get(data_in)
                .cloned()
                .ok_or_else(|| Error::Graph(format!("valoare lipsă pentru {data_in:?}")))?;
            values.insert(out_name.clone(), raw);
            continue;
        }
        eval_and_store(graph, node, &mut values)?;
    }
    Ok(values)
}

/// Helper: broadcast index pentru elementul plat `k` în shape-ul de ieșire,
/// întorcând indexul plat în shape-ul de intrare `in_shape`.
pub(crate) fn broadcast_src_index(out_shape: &[usize], in_shape: &[usize], k: usize) -> usize {
    // Dacă shape-urile coincid, index identic (cazul comun, rapid).
    if out_shape == in_shape {
        return k;
    }
    // Descompune k în coordonate pe out_shape (row-major).
    let rank = out_shape.len();
    let mut coords = vec![0usize; rank];
    let mut rem = k;
    for ax in (0..rank).rev() {
        let dim = out_shape[ax].max(1);
        coords[ax] = rem % dim;
        rem /= dim;
    }
    // Aliniere la dreapta a in_shape; dimensiunile de 1 se fixează la 0.
    let offset = rank - in_shape.len();
    let mut idx = 0usize;
    for (j, &d) in in_shape.iter().enumerate() {
        let c = if d == 1 { 0 } else { coords[offset + j] };
        idx = idx * d + c;
    }
    idx
}

/// Verifică faptul că `ref` și regula de shape sunt consistente (apelat în teste).
#[allow(dead_code)]
pub(crate) fn assert_shape_rule(graph: &Graph) -> Result<()> {
    for n in &graph.nodes {
        shapes::check_node(graph, n)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn split_axis1_contiguous() {
        // [1,4] i32 = [10,20,30,40] split pe axa 1 -> [10,20] și [30,40].
        let raw: Vec<u8> = [10i32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let ins = [RefInput {
            dtype: DType::I32,
            shape: &[1, 4],
            raw: &raw,
        }];
        let mut attrs = HashMap::new();
        attrs.insert("axis".to_string(), Attribute::Int(1));
        let outs = eval_node_multi(
            "Split",
            &[DType::I32, DType::I32],
            &[vec![1, 2], vec![1, 2]],
            &ins,
            &attrs,
        )
        .unwrap();
        assert_eq!(outs.len(), 2);
        let as_i32 = |b: &[u8]| -> Vec<i32> {
            b.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        assert_eq!(as_i32(&outs[0].raw), vec![10, 20]);
        assert_eq!(as_i32(&outs[1].raw), vec![30, 40]);
    }

    #[test]
    fn split_axis0_outer() {
        // [2,2] split pe axa 0 -> două [1,2]: [[1,2],[3,4]] -> [1,2] și [3,4].
        let raw: Vec<u8> = [1i32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let ins = [RefInput {
            dtype: DType::I32,
            shape: &[2, 2],
            raw: &raw,
        }];
        let mut attrs = HashMap::new();
        attrs.insert("axis".to_string(), Attribute::Int(0));
        let outs = eval_node_multi(
            "Split",
            &[DType::I32, DType::I32],
            &[vec![1, 2], vec![1, 2]],
            &ins,
            &attrs,
        )
        .unwrap();
        let as_i32 = |b: &[u8]| -> Vec<i32> {
            b.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        assert_eq!(as_i32(&outs[0].raw), vec![1, 2]);
        assert_eq!(as_i32(&outs[1].raw), vec![3, 4]);
    }
}
