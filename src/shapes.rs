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
        "Add" | "Sub" | "Mul" | "Max" | "Min" | "Equal" | "Greater" | "Less" | "GreaterOrEqual"
        | "LessOrEqual" | "And" | "Or" | "Xor" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => {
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
        "Relu" | "Neg" | "Abs" | "Not" | "BitwiseNot" => {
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
        "MatMulInteger" | "QLinearMatMul" => {
            let non_empty: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
            let is_q = node.op_type == "QLinearMatMul";
            // Ordinea intrărilor: MatMulInteger A,B[,a_zp][,b_zp];
            // QLinearMatMul a,a_scale,a_zp,b,b_scale,b_zp,y_scale,y_zp.
            let (a_name, b_name) = if is_q {
                if non_empty.len() < 8 {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("QLinearMatMul: aștept 8 intrări, am {}", non_empty.len()),
                    });
                }
                (non_empty[0], non_empty[3])
            } else {
                if non_empty.len() < 2 {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("MatMulInteger: aștept ≥2 intrări, am {}", non_empty.len()),
                    });
                }
                (non_empty[0], non_empty[1])
            };
            if let (Some(a), Some(b)) = (shape_of(a_name), shape_of(b_name)) {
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
            // Scalarii scale/zero-point (1 element) în v0.1 (fără per-axis).
            if is_q {
                check_scalar(node, shape_of(non_empty[1]), "a_scale")?;
                check_scalar(node, shape_of(non_empty[2]), "a_zp")?;
                check_scalar(node, shape_of(non_empty[4]), "b_scale")?;
                check_scalar(node, shape_of(non_empty[5]), "b_zp")?;
                check_scalar(node, shape_of(non_empty[6]), "y_scale")?;
                check_scalar(node, shape_of(non_empty[7]), "y_zp")?;
            } else {
                if let Some(az) = non_empty.get(2) {
                    check_scalar(node, shape_of(az), "a_zp")?;
                }
                if let Some(bz) = non_empty.get(3) {
                    check_scalar(node, shape_of(bz), "b_zp")?;
                }
            }
            Ok(())
        }
        "QuantizeLinear" | "DequantizeLinear" => {
            let non_empty: Vec<&String> = node.inputs.iter().filter(|s| !s.is_empty()).collect();
            if non_empty.len() < 2 {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: format!(
                        "{}: aștept ≥2 intrări, am {}",
                        node.op_type,
                        non_empty.len()
                    ),
                });
            }
            // x și ieșirea au același shape.
            if let (Some(x), Some(out)) = (shape_of(non_empty[0]), shape_of(&node.outputs[0])) {
                if x != out {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("ieșire {out:?} ≠ intrare {x:?}"),
                    });
                }
            }
            // scale scalar (per-tensor, nu per-axis în v0.1) și zero-point scalar.
            check_scalar(node, shape_of(non_empty[1]), "scale")?;
            if let Some(zp) = non_empty.get(2) {
                check_scalar(node, shape_of(zp), "zero_point")?;
            }
            Ok(())
        }
        "Split" => {
            let data = node
                .inputs
                .first()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: "Split fără intrare de date".into(),
                })?;
            let outs: Vec<&String> = node.outputs.iter().filter(|s| !s.is_empty()).collect();
            if outs.is_empty() {
                return Err(Error::Shape {
                    op: node.op_type.clone(),
                    node: node.name.clone(),
                    msg: "Split fără ieșiri".into(),
                });
            }
            if let Some(a) = shape_of(data) {
                let rank = a.len();
                let axis_raw = match node.attributes.get("axis") {
                    Some(crate::ir::Attribute::Int(v)) => *v,
                    _ => 0,
                };
                let axis = if axis_raw < 0 {
                    (rank as i64 + axis_raw) as usize
                } else {
                    axis_raw as usize
                };
                if axis >= rank.max(1) {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!("Split axis {axis} în afara rank {rank}"),
                    });
                }
                let mut sum_axis = 0usize;
                for o in &outs {
                    if let Some(os) = shape_of(o) {
                        if os.len() != rank {
                            return Err(Error::Shape {
                                op: node.op_type.clone(),
                                node: node.name.clone(),
                                msg: format!("Split: ieșire {os:?} rank ≠ intrare {a:?}"),
                            });
                        }
                        for (ax, (&d_in, &d_out)) in a.iter().zip(os.iter()).enumerate() {
                            if ax != axis && d_in != d_out {
                                return Err(Error::Shape {
                                    op: node.op_type.clone(),
                                    node: node.name.clone(),
                                    msg: format!(
                                        "Split: dim {ax} diferă (in {d_in}, out {d_out}) pe axa non-split"
                                    ),
                                });
                            }
                        }
                        sum_axis += os[axis];
                    }
                }
                if sum_axis != a[axis] {
                    return Err(Error::Shape {
                        op: node.op_type.clone(),
                        node: node.name.clone(),
                        msg: format!(
                            "Split: suma pe axa {axis} = {sum_axis} ≠ intrare {}",
                            a[axis]
                        ),
                    });
                }
            }
            Ok(())
        }
        // Operatori fără regulă încă: nu validăm shape-ul aici.
        _ => Ok(()),
    }
}

/// Verifică un scale/zero-point scalar (0-d sau 1 element). Eroare clară altfel.
fn check_scalar(node: &Node, shape: Option<&[usize]>, role: &str) -> Result<()> {
    if let Some(s) = shape {
        if !is_scalar_shape(s) {
            return Err(Error::Shape {
                op: node.op_type.clone(),
                node: node.name.clone(),
                msg: format!("{role} trebuie scalar (0-d sau 1 element) în v0.1, am {s:?}"),
            });
        }
    }
    Ok(())
}

/// Shape-ul reprezintă un scalar per-tensor (0-d sau cu exact 1 element).
fn is_scalar_shape(shape: &[usize]) -> bool {
    shape.is_empty() || shape.iter().product::<usize>() == 1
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
