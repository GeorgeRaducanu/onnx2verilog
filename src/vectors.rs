//! Citirea `vectors.json` produs de `scripts/make_golden.py` (plan §8).

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::dtype::DType;
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
pub struct Vectors {
    pub model: String,
    pub oracle: Option<String>,
    pub cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
pub struct Case {
    pub inputs: HashMap<String, TensorVec>,
    pub expected: HashMap<String, TensorVec>,
}

#[derive(Debug, Deserialize)]
pub struct TensorVec {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Biți hex, un șir per element (plan §8).
    pub bits: Vec<String>,
}

impl TensorVec {
    pub fn dtype(&self) -> Result<DType> {
        DType::from_name(&self.dtype)
            .ok_or_else(|| Error::Graph(format!("dtype necunoscut în vectori: {}", self.dtype)))
    }

    /// Octeți bruți little-endian pentru acest tensor (din biții hex).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let d = self.dtype()?;
        let refs: Vec<&str> = self.bits.iter().map(|s| s.as_str()).collect();
        crate::hexio::hex_lines_to_bytes(&refs, d)
    }
}

impl Vectors {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let v: Vectors = serde_json::from_str(&text)
            .map_err(|e| Error::Graph(format!("vectors.json {path:?}: {e}")))?;
        Ok(v)
    }
}
