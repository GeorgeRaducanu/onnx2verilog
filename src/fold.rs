//! Constant folding la compilare (plan v5 M5d).
//!
//! Evaluează subgrafurile fără dependență de date și le înlocuiește cu
//! inițializeri. Rezultatul e bit-identic cu hardware-ul (folosește aceleași
//! `ref`-uri acolo unde se suprapun), fiindcă elimină noduri care altfel ar
//! cere template-uri de „mișcare de date" (Shape/Gather/Concat...) înainte de M6.
//!
//! Un tensor e *constant la compilare* dacă:
//!   - e inițializer / `Constant` (deja materializat ca inițializer la load), sau
//!   - e ieșirea unui nod foldabil ale cărui intrări (relevante) sunt constante.
//!
//! `Shape` e un caz special: ieșirea lui depinde DOAR de shape-ul intrării (știut
//! după shape inference), nu de valori — deci se pliază chiar dacă intrarea e o
//! intrare de graf.

use std::collections::{HashMap, HashSet};

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ir::{Attribute, Graph, InitializerData, Node, Tensor, TensorKind};

/// Operatorii pe care îi evaluăm la compilare (când intrările sunt constante).
/// `Shape` nu are nevoie de valori constante (vezi mai sus).
fn is_foldable(op: &str) -> bool {
    matches!(
        op,
        "Shape"
            | "Gather"
            | "Unsqueeze"
            | "Squeeze"
            | "Concat"
            | "ConstantOfShape"
            | "Range"
            | "Cast"
            | "Add"
            | "Sub"
            | "Mul"
    )
}

/// Pliază constantele dintr-un graf, in-place: elimină nodurile foldate și adaugă
/// inițializeri pentru ieșirile lor. Idempotent și sigur dacă nu e nimic de pliat.
pub fn constant_fold(graph: &mut Graph) -> Result<()> {
    // Valorile constante cunoscute (biți bruți), per nume de tensor.
    let mut consts: HashMap<String, Vec<u8>> = HashMap::new();
    for (name, init) in &graph.initializers {
        consts.insert(name.clone(), init.raw.clone());
    }

    let order = graph.topo_order()?;
    // Nodurile de păstrat (indici) și inițializerii noi de adăugat.
    let mut folded: HashSet<usize> = HashSet::new();
    let mut new_inits: Vec<(String, InitializerData)> = Vec::new();

    for &ni in &order {
        let node = &graph.nodes[ni];
        if !is_foldable(&node.op_type) {
            continue;
        }

        // `Shape` se pliază mereu (depinde doar de shape). Restul: toate intrările
        // non-vide trebuie să fie constante cunoscute.
        let inputs_const = node
            .inputs
            .iter()
            .filter(|s| !s.is_empty())
            .all(|n| consts.contains_key(n));
        if node.op_type != "Shape" && !inputs_const {
            continue;
        }

        // Evaluează nodul (o singură ieșire la operatorii foldabili din M5d).
        let out_name = match node.outputs.first().filter(|s| !s.is_empty()) {
            Some(o) => o.clone(),
            None => continue,
        };
        let out_t = match graph.tensors.get(&out_name) {
            Some(t) => t.clone(),
            None => continue, // shape necunoscut: nu pliem
        };

        let value = match eval_fold(graph, node, &consts) {
            Ok(Some(v)) => v,
            Ok(None) => continue, // nefoldabil în practică (ex. tipar neacoperit)
            Err(e) => return Err(e),
        };

        // Validare: lungimea rezultatului = numel × bytes.
        let expected = out_t.numel() * out_t.dtype.bytes();
        if value.len() != expected {
            return Err(Error::Graph(format!(
                "constant fold {}: {} octeți, aștept {} (tensor {out_name:?} {:?})",
                node.op_type,
                value.len(),
                expected,
                out_t.shape
            )));
        }

        consts.insert(out_name.clone(), value.clone());
        new_inits.push((
            out_name.clone(),
            InitializerData {
                dtype: out_t.dtype,
                shape: out_t.shape.clone(),
                raw: value,
            },
        ));
        folded.insert(ni);
    }

    if folded.is_empty() {
        return Ok(());
    }

    // Aplică: scoate nodurile foldate, adaugă inițializerii.
    let mut kept = Vec::with_capacity(graph.nodes.len() - folded.len());
    for (i, n) in graph.nodes.iter().enumerate() {
        if !folded.contains(&i) {
            kept.push(n.clone());
        }
    }
    graph.nodes = kept;

    for (name, init) in new_inits {
        // Tensorul devine un inițializer (ROM). Actualizează și `tensors`.
        if let Some(t) = graph.tensors.get_mut(&name) {
            t.kind = TensorKind::Initializer;
        } else {
            graph.tensors.insert(
                name.clone(),
                Tensor {
                    name: name.clone(),
                    dtype: init.dtype,
                    shape: init.shape.clone(),
                    kind: TensorKind::Initializer,
                },
            );
        }
        graph.initializers.insert(name, init);
    }

    Ok(())
}

/// Evaluează un nod foldabil. Întoarce `Ok(None)` dacă tiparul nu e acoperit
/// (atunci nodul rămâne pe loc, negfoldat).
fn eval_fold(
    graph: &Graph,
    node: &Node,
    consts: &HashMap<String, Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    match node.op_type.as_str() {
        "Shape" => fold_shape(graph, node),
        "Gather" => fold_gather(graph, node, consts),
        "Unsqueeze" | "Squeeze" => {
            // Doar schimbă shape-ul: valorile rămân identice (copiere).
            let data = first_input(node)?;
            Ok(consts.get(data).cloned())
        }
        "Concat" => fold_concat(graph, node, consts),
        // Aritmetică / Cast pe constante: reutilizează `ref`-urile.
        "Cast" | "Add" | "Sub" | "Mul" => fold_via_ref(graph, node, consts),
        // ConstantOfShape / Range: tipare rare, lăsate negfoldate în M5d.
        _ => Ok(None),
    }
}

fn first_input(node: &Node) -> Result<&str> {
    node.inputs
        .iter()
        .find(|s| !s.is_empty())
        .map(|s| s.as_str())
        .ok_or_else(|| Error::Graph(format!("fold: nodul {:?} fără intrare", node.name)))
}

/// `Shape(X)` = shape-ul lui X ca vector i64 (sau sub-domeniul [start,end) din
/// opset 15+). Depinde doar de shape, nu de valori.
fn fold_shape(graph: &Graph, node: &Node) -> Result<Option<Vec<u8>>> {
    let data = first_input(node)?;
    let t = graph
        .tensors
        .get(data)
        .ok_or_else(|| Error::Graph(format!("Shape: tensor necunoscut {data:?}")))?;
    let rank = t.shape.len() as i64;
    let start = attr_i64(node, "start", 0);
    let end = attr_i64(node, "end", rank);
    let norm = |v: i64| -> i64 {
        let v = if v < 0 { v + rank } else { v };
        v.clamp(0, rank)
    };
    let (s, e) = (norm(start), norm(end));
    let mut raw = Vec::new();
    for ax in s..e {
        let d = t.shape[ax as usize] as i64;
        raw.extend_from_slice(&d.to_le_bytes());
    }
    Ok(Some(raw))
}

/// `Gather(data, indices, axis)` pentru `data`/`indices` constante. Suportă axis 0
/// pe `data` rank 1 (cazul uzual din subgrafurile de shape) și general rank ≤ 4.
fn fold_gather(
    graph: &Graph,
    node: &Node,
    consts: &HashMap<String, Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    let ins: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
    if ins.len() < 2 {
        return Ok(None);
    }
    let data_t = graph
        .tensors
        .get(ins[0])
        .ok_or_else(|| Error::Graph(format!("Gather: tensor necunoscut {:?}", ins[0])))?;
    let idx_t = graph
        .tensors
        .get(ins[1])
        .ok_or_else(|| Error::Graph(format!("Gather: tensor necunoscut {:?}", ins[1])))?;
    let axis = attr_i64(node, "axis", 0);
    // v0.1 fold: axis 0.
    if axis != 0 && axis != -(data_t.shape.len() as i64) {
        return Ok(None);
    }
    let data = &consts[ins[0]];
    let idx_raw = &consts[ins[1]];

    let dbytes = data_t.dtype.bytes();
    // „rând" = produsul dimensiunilor după axa 0.
    let row_elems: usize = data_t
        .shape
        .get(1..)
        .map(|s| s.iter().product())
        .unwrap_or(1);
    let row_bytes = row_elems.max(1) * dbytes;
    let dim0 = data_t.shape.first().copied().unwrap_or(1) as i64;

    let indices = read_ints(idx_raw, idx_t.dtype)?;
    let mut raw = Vec::with_capacity(indices.len() * row_bytes);
    for &i in &indices {
        let ii = if i < 0 { i + dim0 } else { i };
        if ii < 0 || ii >= dim0 {
            return Err(Error::Graph(format!(
                "Gather fold: index {i} în afara [0,{dim0}) (nod {:?})",
                node.name
            )));
        }
        let off = ii as usize * row_bytes;
        raw.extend_from_slice(&data[off..off + row_bytes]);
    }
    Ok(Some(raw))
}

/// `Concat(axis)` pe tensori constanți. v0.1: axa 0 (concatenare de vectori,
/// tiparul din subgrafurile de shape). Rank general pe axa 0 = lipire de blocuri.
fn fold_concat(
    graph: &Graph,
    node: &Node,
    consts: &HashMap<String, Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    let axis = attr_i64(node, "axis", 0);
    let ins: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
    if ins.is_empty() {
        return Ok(None);
    }
    // Verifică axa 0 (sau echivalent negativ).
    let rank0 = graph
        .tensors
        .get(ins[0])
        .map(|t| t.shape.len())
        .unwrap_or(0) as i64;
    if axis != 0 && axis != -rank0 {
        return Ok(None);
    }
    let mut raw = Vec::new();
    for name in &ins {
        raw.extend_from_slice(&consts[*name]);
    }
    Ok(Some(raw))
}

/// Pliere prin `ref`-urile existente (Cast/Add/Sub/Mul pe constante).
fn fold_via_ref(
    graph: &Graph,
    node: &Node,
    consts: &HashMap<String, Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    let out_t = match node.outputs.first().and_then(|o| graph.tensors.get(o)) {
        Some(t) => t,
        None => return Ok(None),
    };
    let mut ins = Vec::new();
    for name in node.inputs.iter().filter(|s| !s.is_empty()) {
        let t = match graph.tensors.get(name) {
            Some(t) => t,
            None => return Ok(None),
        };
        let raw = match consts.get(name) {
            Some(r) => r.as_slice(),
            None => return Ok(None),
        };
        ins.push(crate::refs::RefInput {
            dtype: t.dtype,
            shape: &t.shape,
            raw,
        });
    }
    let out = crate::refs::eval_node(
        &node.op_type,
        out_t.dtype,
        &out_t.shape,
        &ins,
        &node.attributes,
    )?;
    Ok(Some(out.raw))
}

/// Citește un vector de întregi (i64/i32) din biți bruți, ca i64.
fn read_ints(raw: &[u8], dtype: DType) -> Result<Vec<i64>> {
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
        other => {
            return Err(Error::Graph(format!(
                "fold: indici de tip {} nesuportat (aștept i32/i64)",
                other.name()
            )))
        }
    }
    Ok(out)
}

fn attr_i64(node: &Node, key: &str, def: i64) -> i64 {
    match node.attributes.get(key) {
        Some(Attribute::Int(v)) => *v,
        _ => def,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn i64_tensor(name: &str, vals: &[i64]) -> (Tensor, InitializerData) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        (
            Tensor {
                name: name.into(),
                dtype: DType::I64,
                shape: vec![vals.len()],
                kind: TensorKind::Initializer,
            },
            InitializerData {
                dtype: DType::I64,
                shape: vec![vals.len()],
                raw,
            },
        )
    }

    #[test]
    fn folds_shape_gather() {
        // X f32[2,3]; Shape -> [2,3]; Gather([1,0]) -> [3,2].
        let mut tensors = HashMap::new();
        tensors.insert(
            "X".to_string(),
            Tensor {
                name: "X".into(),
                dtype: DType::F32,
                shape: vec![2, 3],
                kind: TensorKind::Input,
            },
        );
        tensors.insert(
            "shp".to_string(),
            Tensor {
                name: "shp".into(),
                dtype: DType::I64,
                shape: vec![2],
                kind: TensorKind::Intermediate,
            },
        );
        tensors.insert(
            "newshape".to_string(),
            Tensor {
                name: "newshape".into(),
                dtype: DType::I64,
                shape: vec![2],
                kind: TensorKind::Intermediate,
            },
        );
        let (idx_t, idx_init) = i64_tensor("gidx", &[1, 0]);
        tensors.insert("gidx".to_string(), idx_t);
        let mut initializers = HashMap::new();
        initializers.insert("gidx".to_string(), idx_init);

        let mut graph = Graph {
            name: "t".into(),
            opset: 20,
            tensors,
            initializers,
            nodes: vec![
                Node {
                    name: "shape0".into(),
                    op_type: "Shape".into(),
                    inputs: vec!["X".into()],
                    outputs: vec!["shp".into()],
                    attributes: HashMap::new(),
                },
                Node {
                    name: "gather0".into(),
                    op_type: "Gather".into(),
                    inputs: vec!["shp".into(), "gidx".into()],
                    outputs: vec!["newshape".into()],
                    attributes: HashMap::new(),
                },
            ],
            inputs: vec!["X".into()],
            outputs: vec!["newshape".into()],
        };
        constant_fold(&mut graph).unwrap();
        // Ambele noduri trebuie pliate.
        assert!(
            graph.nodes.is_empty(),
            "nodurile Shape/Gather nu s-au pliat"
        );
        let init = graph
            .initializers
            .get("newshape")
            .expect("newshape nepliat");
        let vals = read_ints(&init.raw, DType::I64).unwrap();
        assert_eq!(vals, vec![3, 2]);
    }
}
