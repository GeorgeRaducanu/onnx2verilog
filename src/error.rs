//! Tipurile de eroare ale bibliotecii (plan §3: `thiserror` în lib).

use thiserror::Error;

/// Rezultatul standard al bibliotecii.
pub type Result<T> = std::result::Result<T, Error>;

/// Eroare de nivel bibliotecă. Mesajele numesc nodul/dtype-ul/template-ul.
#[derive(Debug, Error)]
pub enum Error {
    #[error("eroare I/O: {0}")]
    Io(#[from] std::io::Error),

    #[error("decodare protobuf la offset {offset}: {msg}")]
    Protobuf { offset: usize, msg: String },

    #[error("câmp protobuf neașteptat: {0}")]
    Wire(String),

    #[error("dtype ONNX necunoscut sau nesuportat: enum {0}")]
    UnknownDtype(i32),

    #[error("inițializer {name:?}: {msg}")]
    Initializer { name: String, msg: String },

    #[error("shape necunoscut pentru tensorul {name:?}; rulează scripts/prep_model.py (shape inference) sau folosește --dim")]
    UnknownShape { name: String },

    #[error("rank {rank} depășește RANK_MAX={max} (tensor {name:?})")]
    RankTooHigh {
        name: String,
        rank: usize,
        max: usize,
    },

    #[error("nod {node:?} ({op}): lipsește template pentru signatura {sig:?} (MissingTemplate)")]
    MissingTemplate {
        node: String,
        op: String,
        sig: String,
    },

    #[error("regulă de shape pentru {op} la nodul {node:?}: {msg}")]
    Shape {
        op: String,
        node: String,
        msg: String,
    },

    #[error("construcție graf: {0}")]
    Graph(String),

    #[error("funcționalitate nesuportată în v0.1: {0}")]
    Unsupported(String),
}
