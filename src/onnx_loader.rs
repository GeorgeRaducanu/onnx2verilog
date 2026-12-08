//! Încarcă un model ONNX decodat în IR (plan §4, §6).

use std::collections::HashMap;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ir::{Attribute, Graph, InitializerData, Node, Tensor, TensorKind};
use crate::onnx_pb::{self, ModelProto, TensorProto, ValueInfoProto};

/// Încarcă un model din octeți (conținutul fișierului .onnx).
pub fn load_bytes(buf: &[u8]) -> Result<Graph> {
    let model = ModelProto::decode(buf)?;
    load_model(model)
}

/// Încarcă un model dintr-o cale.
pub fn load_path(path: &std::path::Path) -> Result<Graph> {
    let buf = std::fs::read(path)?;
    load_bytes(&buf)
}

fn load_model(model: ModelProto) -> Result<Graph> {
    let graph = model
        .graph
        .ok_or_else(|| Error::Graph("modelul nu are graf".into()))?;

    // Opset-ul domeniului standard ("" sau "ai.onnx").
    let opset = model
        .opset_import
        .iter()
        .find(|o| o.domain.is_empty() || o.domain == "ai.onnx")
        .map(|o| o.version)
        .unwrap_or(0);

    let init_names: std::collections::HashSet<&str> =
        graph.initializer.iter().map(|t| t.name.as_str()).collect();

    // Colectăm shape+dtype din input/output/value_info.
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    let mut record_vi = |vi: &ValueInfoProto, kind: TensorKind| -> Result<()> {
        if vi.name.is_empty() {
            return Ok(());
        }
        let (dtype, shape) = parse_value_info(vi)?;
        tensors.insert(
            vi.name.clone(),
            Tensor {
                name: vi.name.clone(),
                dtype,
                shape,
                kind,
            },
        );
        Ok(())
    };

    for vi in &graph.input {
        let kind = if init_names.contains(vi.name.as_str()) {
            TensorKind::Initializer
        } else {
            TensorKind::Input
        };
        record_vi(vi, kind)?;
    }
    for vi in &graph.value_info {
        record_vi(vi, TensorKind::Intermediate)?;
    }
    for vi in &graph.output {
        // Ieșirea e tot un tensor intermediar la nivel de memorie.
        record_vi(vi, TensorKind::Intermediate)?;
    }

    // Inițializeri: shape+dtype din TensorProto, date brute.
    let mut initializers: HashMap<String, InitializerData> = HashMap::new();
    for t in &graph.initializer {
        let dtype = DType::from_onnx(t.data_type)?;
        let shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        let raw = extract_raw(t, dtype)?;
        initializers.insert(
            t.name.clone(),
            InitializerData {
                dtype,
                shape: shape.clone(),
                raw,
            },
        );
        // Asigură-te că tensorul inițializer are intrare în `tensors`.
        tensors.entry(t.name.clone()).or_insert_with(|| Tensor {
            name: t.name.clone(),
            dtype,
            shape,
            kind: TensorKind::Initializer,
        });
    }

    // Noduri.
    let mut nodes = Vec::with_capacity(graph.node.len());
    for (i, n) in graph.node.iter().enumerate() {
        if !n.domain.is_empty() && n.domain != "ai.onnx" {
            return Err(Error::Unsupported(format!(
                "domeniu non-standard {:?} la nodul {:?}",
                n.domain, n.name
            )));
        }

        // Constant: devine un inițializer (ROM), nu un nod de calcul.
        if n.op_type == "Constant" {
            let out = n
                .output
                .first()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| Error::Graph(format!("Constant {:?} fără ieșire", n.name)))?;
            let val = n
                .attribute
                .iter()
                .find(|a| a.name == "value")
                .and_then(|a| a.t.as_ref())
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "Constant {:?}: doar atributul `value` (tensor) e suportat în v0.1",
                        n.name
                    ))
                })?;
            let dtype = DType::from_onnx(val.data_type)?;
            let shape: Vec<usize> = val.dims.iter().map(|&d| d as usize).collect();
            let raw = extract_raw(val, dtype)?;
            initializers.insert(
                out.clone(),
                InitializerData {
                    dtype,
                    shape: shape.clone(),
                    raw,
                },
            );
            tensors.insert(
                out.clone(),
                Tensor {
                    name: out.clone(),
                    dtype,
                    shape,
                    kind: TensorKind::Initializer,
                },
            );
            continue;
        }

        let name = if n.name.is_empty() {
            format!("{}_{}", n.op_type.to_lowercase(), i)
        } else {
            n.name.clone()
        };
        let mut attributes = HashMap::new();
        for a in &n.attribute {
            attributes.insert(a.name.clone(), parse_attribute(a)?);
        }
        nodes.push(Node {
            name,
            op_type: n.op_type.clone(),
            inputs: n.input.clone(),
            outputs: n.output.clone(),
            attributes,
        });
    }

    let inputs: Vec<String> = graph
        .input
        .iter()
        .filter(|vi| !init_names.contains(vi.name.as_str()))
        .map(|vi| vi.name.clone())
        .collect();
    let outputs: Vec<String> = graph.output.iter().map(|vi| vi.name.clone()).collect();

    Ok(Graph {
        name: graph.name,
        opset,
        tensors,
        initializers,
        nodes,
        inputs,
        outputs,
    })
}

fn parse_value_info(vi: &ValueInfoProto) -> Result<(DType, Vec<usize>)> {
    let ty = vi.ty.as_ref().ok_or_else(|| Error::UnknownShape {
        name: vi.name.clone(),
    })?;
    let tt = ty
        .tensor_type
        .as_ref()
        .ok_or_else(|| Error::Unsupported(format!("tensorul {:?} nu e tensor_type", vi.name)))?;
    let dtype = DType::from_onnx(tt.elem_type)?;
    let shape_proto = tt.shape.as_ref().ok_or_else(|| Error::UnknownShape {
        name: vi.name.clone(),
    })?;
    let mut shape = Vec::with_capacity(shape_proto.dim.len());
    for d in &shape_proto.dim {
        match d.dim_value {
            Some(v) if v >= 0 => shape.push(v as usize),
            _ => {
                return Err(Error::UnknownShape {
                    name: vi.name.clone(),
                })
            }
        }
    }
    Ok((dtype, shape))
}

fn parse_attribute(a: &onnx_pb::AttributeProto) -> Result<Attribute> {
    // AttributeType: FLOAT=1, INT=2, STRING=3, FLOATS=6, INTS=7
    Ok(match a.attr_type {
        1 => Attribute::Float(a.f),
        2 => Attribute::Int(a.i),
        3 => Attribute::String(
            String::from_utf8(a.s.clone())
                .map_err(|e| Error::Wire(format!("atribut string non-UTF8: {e}")))?,
        ),
        6 => Attribute::Floats(a.floats.clone()),
        7 => Attribute::Ints(a.ints.clone()),
        other => {
            return Err(Error::Unsupported(format!(
                "tip de atribut {other} la {:?}",
                a.name
            )))
        }
    })
}

/// Extrage octeții bruți little-endian ai unui inițializer (plan §4).
fn extract_raw(t: &TensorProto, dtype: DType) -> Result<Vec<u8>> {
    let numel: usize = t.dims.iter().map(|&d| d as usize).product::<usize>().max(1);

    if let Some(raw) = &t.raw_data {
        let expected = numel * dtype.bytes();
        if raw.len() != expected {
            return Err(Error::Initializer {
                name: t.name.clone(),
                msg: format!("raw_data are {} octeți, aștept {}", raw.len(), expected),
            });
        }
        return Ok(raw.clone());
    }

    // Câmpuri tipate. Fiecare dtype are un câmp acceptat; altceva => eroare.
    let err = |msg: &str| {
        Err(Error::Initializer {
            name: t.name.clone(),
            msg: msg.into(),
        })
    };

    let mut out = Vec::with_capacity(numel * dtype.bytes());
    match dtype {
        DType::F32 => {
            if t.float_data.len() != numel {
                return err("float_data lipsă sau dimensiune greșită pentru f32");
            }
            for v in &t.float_data {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        DType::F64 => {
            if t.double_data.len() != numel {
                return err("double_data lipsă sau dimensiune greșită pentru f64");
            }
            for v in &t.double_data {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        DType::I64 => {
            if t.int64_data.len() != numel {
                return err("int64_data lipsă sau dimensiune greșită pentru i64");
            }
            for v in &t.int64_data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::U64 => {
            if t.uint64_data.len() != numel {
                return err("uint64_data lipsă sau dimensiune greșită pentru u64");
            }
            for v in &t.uint64_data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::U32 => {
            // u32 vine din uint64_data (ONNX)
            if t.uint64_data.len() != numel {
                return err("uint64_data lipsă sau dimensiune greșită pentru u32");
            }
            for v in &t.uint64_data {
                out.extend_from_slice(&(*v as u32).to_le_bytes());
            }
        }
        DType::I32 => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru i32");
            }
            for v in &t.int32_data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::I16 => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru i16");
            }
            for v in &t.int32_data {
                out.extend_from_slice(&(*v as i16).to_le_bytes());
            }
        }
        DType::U16 => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru u16");
            }
            for v in &t.int32_data {
                out.extend_from_slice(&(*v as u16).to_le_bytes());
            }
        }
        DType::I8 => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru i8");
            }
            for v in &t.int32_data {
                out.push(*v as i8 as u8);
            }
        }
        DType::U8 => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru u8");
            }
            for v in &t.int32_data {
                out.push(*v as u8);
            }
        }
        DType::Bool => {
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru bool");
            }
            for v in &t.int32_data {
                out.push(if *v != 0 { 1 } else { 0 });
            }
        }
        DType::F16 | DType::Bf16 => {
            // biții bruți în cei 16 de jos ai int32_data
            if t.int32_data.len() != numel {
                return err("int32_data lipsă sau dimensiune greșită pentru f16/bf16");
            }
            for v in &t.int32_data {
                out.extend_from_slice(&(*v as u16).to_le_bytes());
            }
        }
    }
    Ok(out)
}
