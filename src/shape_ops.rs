//! Clasificarea operatorilor de formă (plan §6), într-un singur loc.
//!
//! Acești operatori nu produc hardware: ieșirea devine un alias al memoriei de
//! intrare. Intrarea de tip „shape" (pentru `Reshape`/`Squeeze`/`Unsqueeze`)
//! trebuie să fie inițializer sau `Constant` (validat în `ir`).

/// Operatorii de formă suportați în v0.1.
pub const SHAPE_OPS: &[&str] = &[
    "Reshape",
    "Flatten",
    "Identity",
    "Squeeze",
    "Unsqueeze",
    "Dropout", // doar în inferență (ieșirea de date = intrarea; masca se ignoră)
];

/// Dacă operatorul e un operator de formă (alias, fără hardware).
pub fn is_shape_op(op: &str) -> bool {
    SHAPE_OPS.contains(&op)
}

/// Pentru operatorii de formă, indexul intrării de date (restul sunt „shape"
/// și trebuie să fie inițializeri/Constant). `Reshape`/`Unsqueeze` au data la 0,
/// shape la 1.
pub fn data_input_index(_op: &str) -> usize {
    0
}
