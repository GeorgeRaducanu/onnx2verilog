//! Modele de referință (`ref`) bit-exacte: specificația executabilă a fiecărui
//! template (plan §5, §7). RTL-ul trebuie să fie bit-exact cu `ref`.
//!
//! Fiecare `ref` operează pe biții bruți (little-endian) ai tensorilor și produce
//! biții bruți ai ieșirii, cu semantica exactă din §5.

pub mod float;
pub mod int;
pub mod quant;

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
/// `attrs` sunt atributele nodului (necesare pentru Gemm: alpha/beta/transA/transB).
pub fn eval_node(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    attrs: &std::collections::HashMap<String, Attribute>,
) -> Result<RefOutput> {
    // Operatorii cuantizați au layout-uri proprii de intrare (scale/zero-point)
    // și nu se încadrează în împărțirea float/int după dtype-ul de ieșire; îi
    // tratăm explicit, înaintea dispecerului generic.
    match op {
        "MatMulInteger" => return quant::matmul_integer(out_dtype, out_shape, inputs),
        "QuantizeLinear" => return quant::quantize_linear(out_dtype, out_shape, inputs),
        "DequantizeLinear" => return quant::dequantize_linear(out_dtype, out_shape, inputs),
        "QLinearMatMul" => return quant::qlinear_matmul(out_dtype, out_shape, inputs),
        _ => {}
    }

    // Alege familia (întreg vs float) după dtype-ul de ieșire, respectiv al
    // sursei pentru Cast (care poate schimba familia).
    let float_family = out_dtype.is_float()
        || (op == "Cast" && inputs.first().map(|i| i.dtype.is_float()).unwrap_or(false));

    if float_family {
        return match op {
            "Add" | "Sub" | "Mul" | "Max" | "Min" => {
                float::binary(op, out_dtype, out_shape, inputs)
            }
            "Relu" | "Neg" | "Abs" => float::unary(op, out_dtype, out_shape, inputs),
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
        let out_name = node
            .outputs
            .first()
            .ok_or_else(|| Error::Graph(format!("nodul {:?} nu are ieșire", node.name)))?;

        // Operatori de formă: alias = copiază octeții intrării de date la ieșire.
        if crate::shape_ops::is_shape_op(&node.op_type) {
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

        let out_t = graph
            .tensors
            .get(out_name)
            .ok_or_else(|| Error::Graph(format!("tensor de ieșire necunoscut {out_name:?}")))?;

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

        let out = eval_node(
            &node.op_type,
            out_t.dtype,
            &out_t.shape,
            &ins,
            &node.attributes,
        )?;
        values.insert(out_name.clone(), out.raw);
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
        let out_name = node
            .outputs
            .first()
            .ok_or_else(|| Error::Graph(format!("nodul {:?} nu are ieșire", node.name)))?;
        if crate::shape_ops::is_shape_op(&node.op_type) {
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
        let out_t = graph
            .tensors
            .get(out_name)
            .ok_or_else(|| Error::Graph(format!("tensor de ieșire necunoscut {out_name:?}")))?;
        let mut ins = Vec::new();
        for in_name in node.inputs.iter().filter(|s| !s.is_empty()) {
            let t = graph
                .tensors
                .get(in_name)
                .ok_or_else(|| Error::Graph(format!("tensor de intrare necunoscut {in_name:?}")))?;
            let raw = values
                .get(in_name)
                .ok_or_else(|| Error::Graph(format!("valoare lipsă pentru {in_name:?}")))?;
            ins.push(RefInput {
                dtype: t.dtype,
                shape: &t.shape,
                raw,
            });
        }
        let out = eval_node(
            &node.op_type,
            out_t.dtype,
            &out_t.shape,
            &ins,
            &node.attributes,
        )?;
        values.insert(out_name.clone(), out.raw);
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
