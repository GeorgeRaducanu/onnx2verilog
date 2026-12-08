//! Decoder protobuf wire-format minimal pentru ONNX (plan §3).
//!
//! Fără `.proto`, fără `protoc`, fără `build.rs`. Parsăm direct wire-format-ul,
//! doar câmpurile necesare. Numerele de câmp sunt verificate printr-un test pe
//! un model real produs de Python (vezi `tests/`).
//!
//! Referință numere de câmp (onnx.proto3):
//! - ModelProto: ir_version=1, opset_import=8, graph=7
//! - OperatorSetIdProto: domain=1, version=2
//! - GraphProto: node=1, name=2, initializer=5, input=11, output=12, value_info=13
//! - NodeProto: input=1, output=2, name=3, op_type=4, attribute=5, domain=7
//! - ValueInfoProto: name=1, type=2
//! - TypeProto: tensor_type=1
//! - TypeProto.Tensor: elem_type=1, shape=2
//! - TensorShapeProto: dim=1
//! - TensorShapeProto.Dimension: dim_value=1, dim_param=2
//! - TensorProto: dims=1, data_type=2, raw_data=9, float_data=4, int32_data=5,
//!   int64_data=7, name=8, double_data=10, uint64_data=11
//! - AttributeProto: name=1, f=2, i=3, s=4, type=20, floats=7, ints=8, strings=9

use crate::error::{Error, Result};

/// Tipul de wire al unui câmp protobuf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireType {
    Varint,
    Fixed64,
    Len,
    Fixed32,
}

/// Cititor de octeți protobuf cu urmărirea offset-ului (pentru mesaje de eroare).
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader {
            buf,
            pos: 0,
            base: 0,
        }
    }

    fn sub(buf: &'a [u8], base: usize) -> Self {
        Reader { buf, pos: 0, base }
    }

    fn err(&self, msg: impl Into<String>) -> Error {
        Error::Protobuf {
            offset: self.base + self.pos,
            msg: msg.into(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut result: u64 = 0;
        let mut shift = 0u32;
        loop {
            if self.pos >= self.buf.len() {
                return Err(self.err("varint depășește buffer-ul"));
            }
            if shift >= 64 {
                return Err(self.err("varint prea lung"));
            }
            let byte = self.buf[self.pos];
            self.pos += 1;
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        Ok(result)
    }

    fn read_fixed32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.buf.len() {
            return Err(self.err("fixed32 depășește buffer-ul"));
        }
        let b = &self.buf[self.pos..self.pos + 4];
        self.pos += 4;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_fixed64(&mut self) -> Result<u64> {
        if self.pos + 8 > self.buf.len() {
            return Err(self.err("fixed64 depășește buffer-ul"));
        }
        let b = &self.buf[self.pos..self.pos + 8];
        self.pos += 8;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_len(&mut self) -> Result<&'a [u8]> {
        let len = self.read_varint()? as usize;
        if self.pos + len > self.buf.len() {
            return Err(self.err("câmp length-delimited depășește buffer-ul"));
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    /// Citește tag-ul următor; întoarce (field_number, wire_type).
    fn read_tag(&mut self) -> Result<Option<(u32, WireType)>> {
        if self.is_empty() {
            return Ok(None);
        }
        let key = self.read_varint()?;
        let field = (key >> 3) as u32;
        let wt = match key & 0x7 {
            0 => WireType::Varint,
            1 => WireType::Fixed64,
            2 => WireType::Len,
            5 => WireType::Fixed32,
            w => return Err(self.err(format!("wire type nesuportat: {w}"))),
        };
        Ok(Some((field, wt)))
    }

    /// Sare peste valoarea câmpului curent (de tipul dat).
    fn skip(&mut self, wt: WireType) -> Result<()> {
        match wt {
            WireType::Varint => {
                self.read_varint()?;
            }
            WireType::Fixed32 => {
                self.read_fixed32()?;
            }
            WireType::Fixed64 => {
                self.read_fixed64()?;
            }
            WireType::Len => {
                self.read_len()?;
            }
        }
        Ok(())
    }
}

// ---- Mesaje ONNX (doar câmpurile necesare) ----

#[derive(Debug, Default)]
pub struct ModelProto {
    pub ir_version: i64,
    pub opset_import: Vec<OperatorSetId>,
    pub graph: Option<GraphProto>,
}

#[derive(Debug, Default)]
pub struct OperatorSetId {
    pub domain: String,
    pub version: i64,
}

#[derive(Debug, Default)]
pub struct GraphProto {
    pub node: Vec<NodeProto>,
    pub name: String,
    pub initializer: Vec<TensorProto>,
    pub input: Vec<ValueInfoProto>,
    pub output: Vec<ValueInfoProto>,
    pub value_info: Vec<ValueInfoProto>,
}

#[derive(Debug, Default)]
pub struct NodeProto {
    pub input: Vec<String>,
    pub output: Vec<String>,
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub attribute: Vec<AttributeProto>,
}

#[derive(Debug, Default)]
pub struct ValueInfoProto {
    pub name: String,
    pub ty: Option<TypeProto>,
}

#[derive(Debug, Default)]
pub struct TypeProto {
    pub tensor_type: Option<TensorTypeProto>,
}

#[derive(Debug, Default)]
pub struct TensorTypeProto {
    pub elem_type: i32,
    pub shape: Option<TensorShapeProto>,
}

#[derive(Debug, Default)]
pub struct TensorShapeProto {
    pub dim: Vec<Dimension>,
}

#[derive(Debug, Default)]
pub struct Dimension {
    pub dim_value: Option<i64>,
    pub dim_param: Option<String>,
}

#[derive(Debug, Default)]
pub struct TensorProto {
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub name: String,
    pub raw_data: Option<Vec<u8>>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i32>,
    pub int64_data: Vec<i64>,
    pub double_data: Vec<f64>,
    pub uint64_data: Vec<u64>,
}

#[derive(Debug, Default)]
pub struct AttributeProto {
    pub name: String,
    pub f: f32,
    pub i: i64,
    pub s: Vec<u8>,
    /// AttributeType enum: FLOAT=1, INT=2, STRING=3, TENSOR=4, FLOATS=6, INTS=7, ...
    pub attr_type: i32,
    pub floats: Vec<f32>,
    pub ints: Vec<i64>,
    /// Tensorul `t` (pentru atributul `value` al lui `Constant`), field 5.
    pub t: Option<TensorProto>,
}

fn utf8(bytes: &[u8]) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|e| Error::Wire(format!("string non-UTF8: {e}")))
}

/// Citește varint-urile împachetate (packed) dintr-un câmp length-delimited.
fn packed_varints(bytes: &[u8]) -> Result<Vec<u64>> {
    let mut r = Reader::new(bytes);
    let mut out = Vec::new();
    while !r.is_empty() {
        out.push(r.read_varint()?);
    }
    Ok(out)
}

impl ModelProto {
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut m = ModelProto::default();
        let mut r = Reader::new(buf);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Varint) => m.ir_version = r.read_varint()? as i64,
                (8, WireType::Len) => {
                    let b = r.read_len()?;
                    m.opset_import.push(OperatorSetId::decode(b, r.base)?);
                }
                (7, WireType::Len) => {
                    let b = r.read_len()?;
                    m.graph = Some(GraphProto::decode(b, r.base)?);
                }
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(m)
    }
}

impl OperatorSetId {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut o = OperatorSetId::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => o.domain = utf8(r.read_len()?)?,
                (2, WireType::Varint) => o.version = r.read_varint()? as i64,
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(o)
    }
}

impl GraphProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut g = GraphProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => g.node.push(NodeProto::decode(r.read_len()?, r.base)?),
                (2, WireType::Len) => g.name = utf8(r.read_len()?)?,
                (5, WireType::Len) => g
                    .initializer
                    .push(TensorProto::decode(r.read_len()?, r.base)?),
                (11, WireType::Len) => g.input.push(ValueInfoProto::decode(r.read_len()?, r.base)?),
                (12, WireType::Len) => g
                    .output
                    .push(ValueInfoProto::decode(r.read_len()?, r.base)?),
                (13, WireType::Len) => g
                    .value_info
                    .push(ValueInfoProto::decode(r.read_len()?, r.base)?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(g)
    }
}

impl NodeProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut n = NodeProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => n.input.push(utf8(r.read_len()?)?),
                (2, WireType::Len) => n.output.push(utf8(r.read_len()?)?),
                (3, WireType::Len) => n.name = utf8(r.read_len()?)?,
                (4, WireType::Len) => n.op_type = utf8(r.read_len()?)?,
                (7, WireType::Len) => n.domain = utf8(r.read_len()?)?,
                (5, WireType::Len) => n
                    .attribute
                    .push(AttributeProto::decode(r.read_len()?, r.base)?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(n)
    }
}

impl ValueInfoProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut v = ValueInfoProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => v.name = utf8(r.read_len()?)?,
                (2, WireType::Len) => v.ty = Some(TypeProto::decode(r.read_len()?, r.base)?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(v)
    }
}

impl TypeProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut t = TypeProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => {
                    t.tensor_type = Some(TensorTypeProto::decode(r.read_len()?, r.base)?)
                }
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(t)
    }
}

impl TensorTypeProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut t = TensorTypeProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Varint) => t.elem_type = r.read_varint()? as i32,
                (2, WireType::Len) => {
                    t.shape = Some(TensorShapeProto::decode(r.read_len()?, r.base)?)
                }
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(t)
    }
}

impl TensorShapeProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut s = TensorShapeProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => s.dim.push(Dimension::decode(r.read_len()?, r.base)?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(s)
    }
}

impl Dimension {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut d = Dimension::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Varint) => d.dim_value = Some(r.read_varint()? as i64),
                (2, WireType::Len) => d.dim_param = Some(utf8(r.read_len()?)?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(d)
    }
}

impl TensorProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut t = TensorProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                // dims=1: pot fi packed sau repetate
                (1, WireType::Varint) => t.dims.push(r.read_varint()? as i64),
                (1, WireType::Len) => {
                    for v in packed_varints(r.read_len()?)? {
                        t.dims.push(v as i64);
                    }
                }
                (2, WireType::Varint) => t.data_type = r.read_varint()? as i32,
                (9, WireType::Len) => t.raw_data = Some(r.read_len()?.to_vec()),
                (8, WireType::Len) => t.name = utf8(r.read_len()?)?,
                // float_data=4 (packed fixed32 sau repetat)
                (4, WireType::Len) => {
                    let b = r.read_len()?;
                    let mut rr = Reader::new(b);
                    while !rr.is_empty() {
                        t.float_data.push(f32::from_bits(rr.read_fixed32()?));
                    }
                }
                (4, WireType::Fixed32) => t.float_data.push(f32::from_bits(r.read_fixed32()?)),
                // int32_data=5 (packed varint sau repetat)
                (5, WireType::Len) => {
                    for v in packed_varints(r.read_len()?)? {
                        t.int32_data.push(v as i32);
                    }
                }
                (5, WireType::Varint) => t.int32_data.push(r.read_varint()? as i32),
                // int64_data=7
                (7, WireType::Len) => {
                    for v in packed_varints(r.read_len()?)? {
                        t.int64_data.push(v as i64);
                    }
                }
                (7, WireType::Varint) => t.int64_data.push(r.read_varint()? as i64),
                // double_data=10 (packed fixed64 sau repetat)
                (10, WireType::Len) => {
                    let b = r.read_len()?;
                    let mut rr = Reader::new(b);
                    while !rr.is_empty() {
                        t.double_data.push(f64::from_bits(rr.read_fixed64()?));
                    }
                }
                (10, WireType::Fixed64) => t.double_data.push(f64::from_bits(r.read_fixed64()?)),
                // uint64_data=11
                (11, WireType::Len) => {
                    for v in packed_varints(r.read_len()?)? {
                        t.uint64_data.push(v);
                    }
                }
                (11, WireType::Varint) => t.uint64_data.push(r.read_varint()?),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(t)
    }
}

impl AttributeProto {
    fn decode(buf: &[u8], base: usize) -> Result<Self> {
        let mut a = AttributeProto::default();
        let mut r = Reader::sub(buf, base);
        while let Some((field, wt)) = r.read_tag()? {
            match (field, wt) {
                (1, WireType::Len) => a.name = utf8(r.read_len()?)?,
                (2, WireType::Fixed32) => a.f = f32::from_bits(r.read_fixed32()?),
                (3, WireType::Varint) => a.i = r.read_varint()? as i64,
                (4, WireType::Len) => a.s = r.read_len()?.to_vec(),
                (5, WireType::Len) => a.t = Some(TensorProto::decode(r.read_len()?, r.base)?),
                (20, WireType::Varint) => a.attr_type = r.read_varint()? as i32,
                (7, WireType::Len) => {
                    let b = r.read_len()?;
                    let mut rr = Reader::new(b);
                    while !rr.is_empty() {
                        a.floats.push(f32::from_bits(rr.read_fixed32()?));
                    }
                }
                (7, WireType::Fixed32) => a.floats.push(f32::from_bits(r.read_fixed32()?)),
                (8, WireType::Len) => {
                    for v in packed_varints(r.read_len()?)? {
                        a.ints.push(v as i64);
                    }
                }
                (8, WireType::Varint) => a.ints.push(r.read_varint()? as i64),
                (_, wt) => r.skip(wt)?,
            }
        }
        Ok(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_roundtrip() {
        // 300 = 0xAC 0x02 în varint
        let buf = [0xac, 0x02];
        let mut r = Reader::new(&buf);
        assert_eq!(r.read_varint().unwrap(), 300);
    }
}
