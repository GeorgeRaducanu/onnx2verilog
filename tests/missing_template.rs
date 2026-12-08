//! Test negativ: un nod fără template dă eroarea MissingTemplate cu numele nodului.

use std::collections::HashMap;

use onnx2verilog::dtype::DType;
use onnx2verilog::emit_verilog;
use onnx2verilog::error::Error;
use onnx2verilog::ir::{Graph, Node, Tensor, TensorKind};
use onnx2verilog::registry::Registry;

fn tensor(name: &str, kind: TensorKind) -> Tensor {
    Tensor {
        name: name.into(),
        dtype: DType::I32,
        shape: vec![1, 4],
        kind,
    }
}

#[test]
fn missing_template_names_node() {
    // Graf: Y = Foo(X), unde Foo nu are template.
    let mut tensors = HashMap::new();
    tensors.insert("X".to_string(), tensor("X", TensorKind::Input));
    tensors.insert("Y".to_string(), tensor("Y", TensorKind::Intermediate));

    let graph = Graph {
        name: "neg".into(),
        opset: 20,
        tensors,
        initializers: HashMap::new(),
        nodes: vec![Node {
            name: "foo_node".into(),
            op_type: "Foo".into(),
            inputs: vec!["X".into()],
            outputs: vec!["Y".into()],
            attributes: HashMap::new(),
        }],
        inputs: vec!["X".into()],
        outputs: vec!["Y".into()],
    };

    // Registru din templates/ real (nu conține Foo).
    let reg = Registry::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/templates"
    )))
    .expect("încărcare registru");

    let tmp = std::env::temp_dir().join(format!("o2v_neg_{}", std::process::id()));
    let err = emit_verilog::compile(
        &graph,
        &reg,
        &tmp,
        None,
        emit_verilog::CompileOptions::default(),
    )
    .unwrap_err();
    match err {
        Error::MissingTemplate { node, op, .. } => {
            assert_eq!(node, "foo_node", "eroarea trebuie să numească nodul");
            assert_eq!(op, "Foo");
        }
        other => panic!("aștept MissingTemplate, am primit: {other:?}"),
    }
}
