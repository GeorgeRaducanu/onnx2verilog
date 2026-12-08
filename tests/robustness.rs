//! Teste de robustețe: input prost format dă eroare, nu panică (review Rust).

use std::collections::HashMap;

use onnx2verilog::dtype::DType;
use onnx2verilog::ir::{Graph, Node, Tensor, TensorKind};
use onnx2verilog::refs;

fn graph_relu() -> Graph {
    let mut tensors = HashMap::new();
    for n in ["X", "Y"] {
        tensors.insert(
            n.to_string(),
            Tensor {
                name: n.into(),
                dtype: DType::I32,
                shape: vec![1, 4],
                kind: if n == "X" {
                    TensorKind::Input
                } else {
                    TensorKind::Intermediate
                },
            },
        );
    }
    Graph {
        name: "r".into(),
        opset: 20,
        tensors,
        initializers: HashMap::new(),
        nodes: vec![Node {
            name: "relu0".into(),
            op_type: "Relu".into(),
            inputs: vec!["X".into()],
            outputs: vec!["Y".into()],
            attributes: HashMap::new(),
        }],
        inputs: vec!["X".into()],
        outputs: vec!["Y".into()],
    }
}

#[test]
fn short_feed_errors_not_panics() {
    let g = graph_relu();
    let mut feeds = HashMap::new();
    // X are nevoie de 4 × 4 = 16 octeți; dăm doar 8.
    feeds.insert("X".to_string(), vec![0u8; 8]);
    let res = refs::run_graph(&g, &feeds);
    assert!(res.is_err(), "feed prea scurt trebuie să dea eroare");
    let msg = format!("{}", res.unwrap_err());
    assert!(
        msg.contains("octeți"),
        "mesajul trebuie să explice lungimea: {msg}"
    );
}

#[test]
fn correct_feed_ok() {
    let g = graph_relu();
    let mut feeds = HashMap::new();
    feeds.insert("X".to_string(), vec![0u8; 16]);
    assert!(refs::run_graph(&g, &feeds).is_ok());
}
