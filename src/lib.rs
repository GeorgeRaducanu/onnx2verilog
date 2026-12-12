//! onnx2verilog — transcriere fidelă op-cu-op ONNX → Verilog-2001.
//!
//! Vezi `docs/SPEC.md` pentru deciziile blocate.

pub mod check;
pub mod dtype;
pub mod emit_verilog;
pub mod error;
pub mod fold;
pub mod hexio;
pub mod indexmap;
pub mod ir;
pub mod memplan;
pub mod onnx_loader;
pub mod onnx_pb;
pub mod params;
pub mod refs;
pub mod registry;
pub mod shape_ops;
pub mod shapes;
pub mod vectors;

pub use error::{Error, Result};
