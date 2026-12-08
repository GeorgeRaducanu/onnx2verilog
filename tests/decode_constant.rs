//! Test: nodul `Constant` devine inițializer (ROM) cu valoarea din atributul `t`.

use std::path::Path;

use onnx2verilog::dtype::DType;
use onnx2verilog::ir::TensorKind;
use onnx2verilog::onnx_loader;

#[test]
fn constant_becomes_initializer() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/m1_constant.onnx");
    if !path.exists() {
        eprintln!("sar testul: lipsește {path:?}; rulează make_models.py m1_constant");
        return;
    }
    let graph = onnx_loader::load_path(&path).expect("decodare");

    // Tensorul K (ieșirea Constant) trebuie să fie inițializer cu 5 elemente i32.
    let k = graph
        .initializers
        .get("K")
        .expect("K trebuie să fie inițializer (din Constant)");
    assert_eq!(k.dtype, DType::I32);
    assert_eq!(k.shape, vec![1, 5]);
    assert_eq!(k.raw.len(), 20); // 5 * 4 octeți

    // Valorile: 10, -3, 7, 0, 100 (little-endian i32).
    let vals: Vec<i32> = k
        .raw
        .chunks(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals, vec![10, -3, 7, 0, 100]);

    assert_eq!(graph.tensors["K"].kind, TensorKind::Initializer);

    // Constant NU trebuie să apară ca nod de calcul (doar Add rămâne).
    assert_eq!(graph.nodes.len(), 1);
    assert_eq!(graph.nodes[0].op_type, "Add");
}
