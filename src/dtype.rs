//! Tipuri de date ONNX (plan §4). Mapează enum-ul ONNX la lățime, cifre hex și nume.

use crate::error::{Error, Result};

/// Un dtype ONNX suportat pentru stocare/transport. Calculul necesită template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F64,
    Bf16,
    F16,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
}

impl DType {
    /// Din enum-ul ONNX TensorProto.DataType.
    pub fn from_onnx(enum_val: i32) -> Result<Self> {
        Ok(match enum_val {
            1 => DType::F32,
            11 => DType::F64,
            16 => DType::Bf16,
            10 => DType::F16,
            3 => DType::I8,
            2 => DType::U8,
            5 => DType::I16,
            4 => DType::U16,
            6 => DType::I32,
            12 => DType::U32,
            7 => DType::I64,
            13 => DType::U64,
            9 => DType::Bool,
            other => return Err(Error::UnknownDtype(other)),
        })
    }

    /// Valoarea enum ONNX corespunzătoare.
    pub fn onnx_enum(self) -> i32 {
        match self {
            DType::F32 => 1,
            DType::F64 => 11,
            DType::Bf16 => 16,
            DType::F16 => 10,
            DType::I8 => 3,
            DType::U8 => 2,
            DType::I16 => 5,
            DType::U16 => 4,
            DType::I32 => 6,
            DType::U32 => 12,
            DType::I64 => 7,
            DType::U64 => 13,
            DType::Bool => 9,
        }
    }

    /// Numele scurt folosit în signaturi și `.hex` (ex. "f32", "i32").
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::Bf16 => "bf16",
            DType::F16 => "f16",
            DType::I8 => "i8",
            DType::U8 => "u8",
            DType::I16 => "i16",
            DType::U16 => "u16",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I64 => "i64",
            DType::U64 => "u64",
            DType::Bool => "bool",
        }
    }

    /// Lățimea în biți.
    pub fn bits(self) -> u32 {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 32,
            DType::F64 | DType::I64 | DType::U64 => 64,
            DType::Bf16 | DType::F16 | DType::I16 | DType::U16 => 16,
            DType::I8 | DType::U8 | DType::Bool => 8,
        }
    }

    /// Numărul de cifre hexazecimale pentru un cuvânt (bits/4).
    pub fn hex_digits(self) -> u32 {
        self.bits() / 4
    }

    /// Numărul de octeți per element.
    pub fn bytes(self) -> usize {
        (self.bits() / 8) as usize
    }

    /// Dacă dtype-ul este cu semn (întreg signed).
    pub fn is_signed_int(self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    /// Dacă dtype-ul este întreg (inclusiv bool).
    pub fn is_int(self) -> bool {
        matches!(
            self,
            DType::I8
                | DType::U8
                | DType::I16
                | DType::U16
                | DType::I32
                | DType::U32
                | DType::I64
                | DType::U64
                | DType::Bool
        )
    }

    /// Dacă dtype-ul este în virgulă mobilă.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F64 | DType::Bf16 | DType::F16)
    }

    /// Caută un dtype după numele scurt.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "f32" => DType::F32,
            "f64" => DType::F64,
            "bf16" => DType::Bf16,
            "f16" => DType::F16,
            "i8" => DType::I8,
            "u8" => DType::U8,
            "i16" => DType::I16,
            "u16" => DType::U16,
            "i32" => DType::I32,
            "u32" => DType::U32,
            "i64" => DType::I64,
            "u64" => DType::U64,
            "bool" => DType::Bool,
            _ => return None,
        })
    }
}

/// Rank maxim suportat în v0.1 (plan §2), într-un singur loc.
pub const RANK_MAX: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_enum() {
        for d in [
            DType::F32,
            DType::F64,
            DType::Bf16,
            DType::F16,
            DType::I8,
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::U32,
            DType::I64,
            DType::U64,
            DType::Bool,
        ] {
            assert_eq!(DType::from_onnx(d.onnx_enum()).unwrap(), d);
            assert_eq!(DType::from_name(d.name()), Some(d));
        }
    }

    #[test]
    fn hex_digits_table() {
        assert_eq!(DType::F32.hex_digits(), 8);
        assert_eq!(DType::F64.hex_digits(), 16);
        assert_eq!(DType::Bf16.hex_digits(), 4);
        assert_eq!(DType::Bool.hex_digits(), 2);
    }
}
