//! Test de decodare pe modelul real produs de Python (prinde numere de câmp greșite).
//!
//! Necesită `models/m0_add_relu.onnx` (produs de `scripts/make_models.py`).

use std::path::Path;

use onnx2verilog::dtype::DType;
use onnx2verilog::ir::TensorKind;
use onnx2verilog::onnx_loader;

fn model_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("models/m0_add_relu.onnx")
}

#[test]
fn decode_m0_add_relu() {
    let path = model_path();
    if !path.exists() {
        eprintln!("sar testul: lipsește {path:?}; rulează scripts/make_models.py");
        return;
    }
    let graph = onnx_loader::load_path(&path).expect("decodare model");

    // Opset-ul domeniului standard.
    assert_eq!(graph.opset, 20, "opset greșit (câmp opset_import?)");

    // Intrarea X: i32 [1,8].
    assert_eq!(graph.inputs, vec!["X".to_string()]);
    let x = &graph.tensors["X"];
    assert_eq!(x.dtype, DType::I32, "dtype X (elem_type?)");
    assert_eq!(x.shape, vec![1, 8], "shape X (dim_value?)");
    assert_eq!(x.kind, TensorKind::Input);

    // Ieșirea Y.
    assert_eq!(graph.outputs, vec!["Y".to_string()]);
    assert_eq!(graph.tensors["Y"].shape, vec![1, 8]);

    // Două noduri: add0 (Add), relu0 (Relu).
    assert_eq!(graph.nodes.len(), 2, "număr de noduri (câmp node?)");
    let add = graph.nodes.iter().find(|n| n.op_type == "Add").unwrap();
    assert_eq!(add.name, "add0", "nume nod (câmp name?)");
    assert_eq!(add.inputs, vec!["X".to_string(), "C".to_string()]);
    assert_eq!(add.outputs, vec!["T".to_string()]);
    let relu = graph.nodes.iter().find(|n| n.op_type == "Relu").unwrap();
    assert_eq!(relu.inputs, vec!["T".to_string()]);
    assert_eq!(relu.outputs, vec!["Y".to_string()]);

    // Inițializerul C: i32 [1,8], 8 elemente, 32 octeți.
    let c = graph
        .initializers
        .get("C")
        .expect("inițializer C (câmp initializer?)");
    assert_eq!(c.dtype, DType::I32);
    assert_eq!(c.shape, vec![1, 8]);
    assert_eq!(c.raw.len(), 32, "octeți C (raw_data / int32_data?)");
    assert_eq!(graph.tensors["C"].kind, TensorKind::Initializer);

    // Ordinea topologică: Add înaintea Relu.
    let order = graph.topo_order().unwrap();
    let add_idx = graph.nodes.iter().position(|n| n.op_type == "Add").unwrap();
    let relu_idx = graph
        .nodes
        .iter()
        .position(|n| n.op_type == "Relu")
        .unwrap();
    let pos_add = order.iter().position(|&i| i == add_idx).unwrap();
    let pos_relu = order.iter().position(|&i| i == relu_idx).unwrap();
    assert!(pos_add < pos_relu, "Add trebuie să preceadă Relu topologic");
}
