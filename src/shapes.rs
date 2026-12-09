//! Reguli de shape per operator + furnizori de parametri (plan §6).
//!
//! Validare încrucișată: shape-ul din `value_info` (via prep_model.py) trebuie
//! să fie consistent cu regula de shape a operatorului. În M0 avem Add și Relu.

use crate::error::{Error, Result};
use crate::ir::{Graph, Node};

/// Rezultatul broadcast-ului numpy/ONNX pentru două shape-uri.
///
/// Aliniază la dreapta, extinde dimensiunile de 1, cere compatibilitate.
pub fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da == db || da == 1 || db == 1 {
            out[i] = da.max(db);
        } else {
            return None;
        }
    }
    Some(out)
}

/// Verifică regula de shape a unui nod față de shape-urile din graf.
///
/// În M0: Add (broadcast binar), Relu (elementwise unar). Operatorii fără regulă
/// cunoscută nu sunt o eroare aici (sunt tratați la selecția de template).
pub fn check_node(graph: &Graph, node: &Node) -> Result<()> {
    let shape_of =
        |name: &str| -> Option<&[usize]> { graph.tensors.get(name).map(|t| t.shape.as_slice()) };

    match node.op_type.as_str() {
        "Add" | "Sub" | "Mul" | "Max" | "Min" => {
            if node.inputs.len() != 2 {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!("aștept 2 intrări, am {}", node.inputs.len()),
                });
            }
            let (a, b) = (shape_of(&node.inputs[0]), shape_of(&node.inputs[1]));
            if let (Some(a), Some(b)) = (a, b) {
                let got = broadcast(a, b).ok_or_else(|| Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!("broadcast imposibil între {a:?} și {b:?}"),
                })?;
                if let Some(out) = shape_of(&node.outputs[0]) {
                    if out != got.as_slice() {
                        return Err(Error::Shape {
                            op: node.op_type.clone(),
                            node: node.name.clone(),
                            msg: format!("ieșire {out:?} dar broadcast dă {got:?}"),
                        });
                    }
                }
            }
            Ok(())
        }
        "Relu" | "Neg" | "Abs" => {
            if node.inputs.len() != 1 {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!("aștept 1 intrare, am {}", node.inputs.len()),
                });
            }
            if let (Some(a), Some(out)) = (shape_of(&node.inputs[0]), shape_of(&node.outputs[0])) {
                if a != out {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("unar: ieșire {out:?} ≠ intrare {a:?}"),
                    });
                }
            }
            Ok(())
        }
        "Cast" => {
            // Cast păstrează shape-ul (doar dtype-ul diferă).
            if let (Some(a), Some(out)) = (shape_of(&node.inputs[0]), shape_of(&node.outputs[0])) {
                if a != out {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("Cast: ieșire {out:?} ≠ intrare {a:?}"),
                    });
                }
            }
            Ok(())
        }
        "MatMul" => {
            if node.inputs.len() != 2 {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!("aștept 2 intrări, am {}", node.inputs.len()),
                });
            }
            if let (Some(a), Some(b)) = (shape_of(&node.inputs[0]), shape_of(&node.inputs[1])) {
                if a.len() != 2 || b.len() != 2 {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("rank 2 cerut în v0.1, am {a:?} x {b:?}"),
                    });
                }
                if a[1] != b[0] {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("K incompatibil: {a:?} x {b:?}"),
                    });
                }
                if let Some(out) = shape_of(&node.outputs[0]) {
                    let want = [a[0], b[1]];
                    if out != want {
                        return Err(Error::Shape {
                            op: node.op_type.clone(),
                            node: node.name.clone(),
                            msg: format!("ieșire {out:?} ≠ {want:?}"),
                        });
                    }
                }
            }
            Ok(())
        }
        "Gemm" => {
            let non_empty: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
            if non_empty.len() < 2 {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!("Gemm: aștept ≥2 intrări, am {}", non_empty.len()),
                });
            }
            let trans_a = gemm_trans(node, "transA");
            let trans_b = gemm_trans(node, "transB");
            if let (Some(a), Some(b)) = (shape_of(non_empty[0]), shape_of(non_empty[1])) {
                if a.len() != 2 || b.len() != 2 {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("Gemm rank 2 cerut, am {a:?} x {b:?}"),
                    });
                }
                let (m, ka) = if trans_a { (a[1], a[0]) } else { (a[0], a[1]) };
                let (kb, n) = if trans_b { (b[1], b[0]) } else { (b[0], b[1]) };
                if ka != kb {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("Gemm K incompatibil după transpunere: {a:?} x {b:?}"),
                    });
                }
                if let Some(out) = shape_of(&node.outputs[0]) {
                    let want = [m, n];
                    if out != want {
                        return Err(Error::Shape {
                            op: node.op_type.clone(),
                            node: node.name.clone(),
                            msg: format!("Gemm ieșire {out:?} ≠ {want:?}"),
                        });
                    }
                }
                // C (bias) opțional: trebuie să fie broadcastabil la [m, n].
                if let Some(c) = non_empty.get(2).and_then(|n| shape_of(n)) {
                    if broadcast(c, &[m, n]).is_none() {
                        return Err(Error::Shape {
                            op: node.op_type.clone(),
                            node: node.name.clone(),
                            msg: format!("Gemm bias {c:?} nu se broadcast la [{m},{n}]"),
                        });
                    }
                }
            }
            Ok(())
        }
        // Operatori fără regulă încă: nu validăm shape-ul aici.
        _ => Ok(()),
    }
}

/// Citește atributul de transpunere (transA/transB) al unui Gemm (0 implicit).
fn gemm_trans(node: &Node, key: &str) -> bool {
    matches!(node.attributes.get(key), Some(crate::ir::Attribute::Int(v)) if *v != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_basic() {
        assert_eq!(broadcast(&[1, 8], &[1, 8]), Some(vec![1, 8]));
        assert_eq!(broadcast(&[1, 8], &[8]), Some(vec![1, 8]));
        assert_eq!(broadcast(&[2, 1], &[1, 8]), Some(vec![2, 8]));
        assert_eq!(broadcast(&[3, 4], &[2, 4]), None);
    }
}
