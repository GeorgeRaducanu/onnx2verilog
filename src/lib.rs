//! onnx2verilog — transcriere fidelă op-cu-op ONNX → Verilog-2001.
//!
//! Vezi `docs/SPEC.md` pentru deciziile blocate.

pub mod dtype;
pub mod error;
pub mod ir;
pub mod onnx_loader;
pub mod onnx_pb;
pub mod registry;
pub mod shapes;

pub use error::{Error, Result};
