//! `ref`-uri în virgulă mobilă (plan §5): IEEE-754 RNE, fără FMA (mul și add
//! rotunjite separat), subnormale, ±inf. Orice NaN rezultat se canonizează la
//! șablonul silențios din §5 (f32 0x7FC00000).
//!
//! Implementarea folosește aritmetica nativă Rust (`f32`), care este IEEE-754
//! round-to-nearest-even pentru fiecare operație elementară. `ref`-ul este
//! specificația de referință; nucleul RTL trebuie să fie bit-exact cu el,
//! inclusiv la canonizarea NaN.

use super::{broadcast_src_index, RefInput, RefOutput};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shapes;

/// Șablonul NaN silențios canonic pentru f32 (§5).
const F32_CANON_NAN: u32 = 0x7FC0_0000;

/// Citește un element f32 din octeți little-endian la indexul `idx`.
fn read_f32(raw: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

/// Scrie un f32 ca octeți LE, canonizând orice NaN la 0x7FC00000.
fn write_f32(out: &mut Vec<u8>, v: f32) {
    let bits = if v.is_nan() {
        F32_CANON_NAN
    } else {
        v.to_bits()
    };
    out.extend_from_slice(&bits.to_le_bytes());
}

/// Operator binar elementwise f32 cu broadcast (Add/Sub/Mul/Max/Min).
pub fn binary(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "{op}: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "ref float::{op} suportă doar f32 în M2, am {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    let bshape = shapes::broadcast(a.shape, b.shape)
        .ok_or_else(|| Error::Unsupported(format!("{op}: broadcast imposibil")))?;
    if bshape != out_shape {
        return Err(Error::Shape {
            op: op.into(),
            node: "<ref>".into(),
            msg: format!("broadcast {bshape:?} ≠ ieșire {out_shape:?}"),
        });
    }

    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * 4);
    for k in 0..numel {
        let ia = broadcast_src_index(out_shape, a.shape, k);
        let ib = broadcast_src_index(out_shape, b.shape, k);
        let va = read_f32(a.raw, ia);
        let vb = read_f32(b.raw, ib);
        let r = match op {
            "Add" => va + vb,
            "Sub" => va - vb,
            "Mul" => va * vb,
            "Max" => fmax(va, vb),
            "Min" => fmin(va, vb),
            _ => return Err(Error::Unsupported(format!("float::binary op {op}"))),
        };
        write_f32(&mut out, r);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Max după semantica maxNum IEEE (ordinea nu contează): NaN propagat (=> NaN
/// canonic); pentru ±0 întoarce +0 (bitul de semn 0). Aceasta e autoritatea
/// pentru RTL (nucleul o2v_fp_binary reproduce exact același comportament);
/// comparația ref vs oracol tratează ±0==±0, deci diferența de semn ±0 față de
/// comparațiile simple ale ORT nu contează la verificare.
fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(F32_CANON_NAN);
    }
    // f32::max = maxNum IEEE: max(-0,+0)=+0, independent de ordine.
    a.max(b)
}

fn fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(F32_CANON_NAN);
    }
    a.min(b)
}

/// Operator unar elementwise f32 (Relu/Neg/Abs).
pub fn unary(
    op: &str,
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() != 1 {
        return Err(Error::Unsupported(format!(
            "{op}: aștept 1 intrare, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "ref float::{op} suportă doar f32 în M2, am {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    if a.shape != out_shape {
        return Err(Error::Shape {
            op: op.into(),
            node: "<ref>".into(),
            msg: format!("unar: intrare {:?} ≠ ieșire {out_shape:?}", a.shape),
        });
    }
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * 4);
    for k in 0..numel {
        let v = read_f32(a.raw, k);
        let r = match op {
            // Relu: NaN propagat; negativ nenul => +0; altfel neschimbat
            // (păstrează ±0; ORT întoarce −0 pentru Relu(−0)).
            "Relu" => {
                if v.is_nan() {
                    f32::from_bits(F32_CANON_NAN)
                } else if v.is_sign_negative() && v != 0.0 {
                    0.0
                } else {
                    v
                }
            }
            // Neg: flip bit de semn (inclusiv ±0, ±inf; NaN -> canonic).
            "Neg" => {
                if v.is_nan() {
                    f32::from_bits(F32_CANON_NAN)
                } else {
                    f32::from_bits(v.to_bits() ^ 0x8000_0000)
                }
            }
            // Abs: șterge bit de semn; NaN -> canonic pozitiv.
            "Abs" => {
                if v.is_nan() {
                    f32::from_bits(F32_CANON_NAN)
                } else {
                    f32::from_bits(v.to_bits() & 0x7FFF_FFFF)
                }
            }
            _ => return Err(Error::Unsupported(format!("float::unary op {op}"))),
        };
        write_f32(&mut out, r);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `MatMul` 2D f32 (plan §5, clasa R): C[i,j] = sum_k A[i,k]*B[k,j], acumulare
/// secvențială în ordinea crescătoare a lui k, fără FMA (mul apoi add, fiecare
/// rotunjit separat în f32).
pub fn matmul(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "MatMul: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "ref float::matmul suportă doar f32 în M2, am {}",
            out_dtype.name()
        )));
    }
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Unsupported(format!(
            "ref float::matmul cere rank 2, am {:?} x {:?}",
            a.shape, b.shape
        )));
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: "<ref>".into(),
            msg: format!("K incompatibil: {:?} x {:?}", a.shape, b.shape),
        });
    }
    if out_shape != [m, n] {
        return Err(Error::Shape {
            op: "MatMul".into(),
            node: "<ref>".into(),
            msg: format!("ieșire {out_shape:?} ≠ [{m},{n}]"),
        });
    }
    let mut out = Vec::with_capacity(m * n * 4);
    for i in 0..m {
        for j in 0..n {
            let mut acc: f32 = 0.0;
            for kk in 0..ka {
                let va = read_f32(a.raw, i * ka + kk);
                let vb = read_f32(b.raw, kk * n + j);
                // fără FMA: produs rotunjit, apoi adunare rotunjită.
                let prod = va * vb;
                acc += prod;
            }
            write_f32(&mut out, acc);
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Gemm` f32 (plan M2, clasa R): Y = alpha * (A' @ B') + beta * C, unde A' și B'
/// sunt A, B eventual transpuse (transA/transB). C (bias) opțional, cu broadcast.
/// Acumulare secvențială, mul și add rotunjite separat (fără FMA).
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) -> Result<RefOutput> {
    if inputs.len() < 2 {
        return Err(Error::Unsupported(format!(
            "Gemm: aștept ≥2 intrări, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "ref float::gemm suportă doar f32 în M2, am {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Unsupported(format!(
            "ref float::gemm cere rank 2, am {:?} x {:?}",
            a.shape, b.shape
        )));
    }
    // Dimensiuni efective după transpunere.
    let (m, ka) = if trans_a {
        (a.shape[1], a.shape[0])
    } else {
        (a.shape[0], a.shape[1])
    };
    let (kb, n) = if trans_b {
        (b.shape[1], b.shape[0])
    } else {
        (b.shape[0], b.shape[1])
    };
    if ka != kb {
        return Err(Error::Shape {
            op: "Gemm".into(),
            node: "<ref>".into(),
            msg: format!(
                "K incompatibil după transpunere: A{:?} B{:?}",
                a.shape, b.shape
            ),
        });
    }
    if out_shape != [m, n] {
        return Err(Error::Shape {
            op: "Gemm".into(),
            node: "<ref>".into(),
            msg: format!("ieșire {out_shape:?} ≠ [{m},{n}]"),
        });
    }

    // Element A[i,k] respectiv B[k,j], ținând cont de transpunere și layout row-major.
    let a_at = |i: usize, k: usize| -> f32 {
        let idx = if trans_a {
            // A stocat [ka, m]: element (k, i)
            k * m + i
        } else {
            i * ka + k
        };
        read_f32(a.raw, idx)
    };
    let b_at = |k: usize, j: usize| -> f32 {
        let idx = if trans_b {
            // B stocat [n, kb]: element (j, k)
            j * kb + k
        } else {
            k * n + j
        };
        read_f32(b.raw, idx)
    };

    // C opțional, cu broadcast la [m, n].
    let c = inputs.get(2);
    let c_shape = c.map(|t| t.shape);

    let mut out = Vec::with_capacity(m * n * 4);
    for i in 0..m {
        for j in 0..n {
            let mut acc: f32 = 0.0;
            for k in 0..ka {
                let prod = a_at(i, k) * b_at(k, j);
                acc += prod;
            }
            // alpha * acc (rotunjit).
            let mut y = alpha * acc;
            if let (Some(cin), Some(csh)) = (c, c_shape) {
                let out2 = [m, n];
                let flat = i * n + j;
                let ci = broadcast_src_index(&out2, csh, flat);
                let cv = read_f32(cin.raw, ci);
                // beta * C (rotunjit), apoi adunare (rotunjită).
                y += beta * cv;
            }
            write_f32(&mut out, y);
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Cast` între f32 și întregi (plan §5): float->int trunchiere spre zero (în
/// domeniu); int->float RNE. În M2 doar f32 <-> {i32, i64}.
pub fn cast(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 1 {
        return Err(Error::Unsupported(format!(
            "Cast: aștept 1 intrare, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());

    match (a.dtype, out_dtype) {
        // f32 -> int: trunchiere spre zero, saturare la domeniu (ca ONNX/Rust `as`).
        (DType::F32, d) if matches!(d, DType::I32 | DType::I64) => {
            for k in 0..numel {
                let v = read_f32(a.raw, k);
                let iv: i128 = if v.is_nan() {
                    0
                } else {
                    f32_to_int_saturating(v, d)
                };
                write_int_le(&mut out, d, iv);
            }
        }
        // int -> f32: RNE (conversia nativă Rust `as f32` este round-to-nearest-even).
        (d, DType::F32) if matches!(d, DType::I32 | DType::I64) => {
            for k in 0..numel {
                let iv = read_int_le(a.raw, d, k);
                let v = if d == DType::I32 {
                    iv as i32 as f32
                } else {
                    iv as i64 as f32
                };
                write_f32(&mut out, v);
            }
        }
        (din, dout) => {
            return Err(Error::Unsupported(format!(
                "ref float::cast {} -> {} nesuportat în M2 (doar f32 <-> i32/i64)",
                din.name(),
                dout.name()
            )));
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// f32 -> întreg cu trunchiere spre zero și saturare la domeniul tipului țintă.
/// Reproduce semantica `as` din Rust (care saturează), identică cu RTL-ul.
fn f32_to_int_saturating(v: f32, d: DType) -> i128 {
    match d {
        DType::I32 => v as i32 as i128,
        DType::I64 => v as i64 as i128,
        _ => 0,
    }
}

fn write_int_le(out: &mut Vec<u8>, d: DType, value: i128) {
    let bytes = (value as u64).to_le_bytes();
    out.extend_from_slice(&bytes[..d.bytes()]);
}

fn read_int_le(raw: &[u8], d: DType, idx: usize) -> i128 {
    let bpe = d.bytes();
    let off = idx * bpe;
    let mut val: u64 = 0;
    for i in 0..bpe {
        val |= u64::from(raw[off + i]) << (8 * i);
    }
    let bits = d.bits();
    let shift = 64 - bits;
    (((val << shift) as i64) >> shift) as i128
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(vals: &[f32]) -> Vec<u8> {
        let mut v = Vec::new();
        for x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }
    fn f(raw: &[u8]) -> Vec<f32> {
        raw.chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn u(raw: &[u8]) -> Vec<u32> {
        raw.chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn add_basic_and_rounding() {
        let a = b(&[1.0, 0.1, 3.0e38]);
        let bb = b(&[2.0, 0.2, 3.0e38]);
        let sh = vec![3];
        let out = binary(
            "Add",
            DType::F32,
            &sh,
            &[
                RefInput {
                    dtype: DType::F32,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        let r = f(&out.raw);
        assert_eq!(r[0], 3.0);
        assert_eq!(r[1], 0.1f32 + 0.2f32);
        assert!(r[2].is_infinite()); // overflow -> +inf
    }

    #[test]
    fn nan_canonical() {
        let a = b(&[f32::NAN]);
        let bb = b(&[1.0]);
        let sh = vec![1];
        let out = binary(
            "Add",
            DType::F32,
            &sh,
            &[
                RefInput {
                    dtype: DType::F32,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        assert_eq!(u(&out.raw)[0], F32_CANON_NAN);
    }

    #[test]
    fn relu_neg_abs() {
        let a = b(&[-3.0, 0.0, 2.5]);
        let sh = vec![3];
        let relu = unary(
            "Relu",
            DType::F32,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &a,
            }],
        )
        .unwrap();
        assert_eq!(f(&relu.raw), vec![0.0, 0.0, 2.5]);
        let neg = unary(
            "Neg",
            DType::F32,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &a,
            }],
        )
        .unwrap();
        assert_eq!(f(&neg.raw), vec![3.0, -0.0, -2.5]);
        let abs = unary(
            "Abs",
            DType::F32,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &a,
            }],
        )
        .unwrap();
        assert_eq!(f(&abs.raw), vec![3.0, 0.0, 2.5]);
    }

    #[test]
    fn relu_neg_zero_preserved() {
        let a = b(&[-0.0]);
        let sh = vec![1];
        let relu = unary(
            "Relu",
            DType::F32,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &a,
            }],
        )
        .unwrap();
        assert_eq!(u(&relu.raw)[0], 0x8000_0000); // -0 preserved
    }

    #[test]
    fn matmul_rounding_pinned() {
        // Pin pe rotunjirea și ordinea de acumulare: produs scalar
        // [a, 1] · [a, -1]^T cu a = 1 + 2^-12, acumulat secvențial fără FMA.
        // acc = round(round(0 + round(a*a)) + round(1*(-1))) = 0x3a800800.
        // Orice schimbare a ordinii/rotunjirii (ex. introducerea unui FMA sau
        // acumulare în altă ordine) schimbă acest bit-pattern.
        let a_val = f32::from_bits(0x3f801000); // 1 + 2^-12
        let a = b(&[a_val, 1.0]);
        let bb = b(&[a_val, -1.0]);
        let out = matmul(
            DType::F32,
            &[1, 1],
            &[
                RefInput {
                    dtype: DType::F32,
                    shape: &[1, 2],
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &[2, 1],
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        assert_eq!(u(&out.raw)[0], 0x3a800800);
    }

    #[test]
    fn matmul_no_fma_order() {
        let a = b(&[1.0, 2.0, 3.0]);
        let bb = b(&[4.0, 5.0, 6.0]);
        let out = matmul(
            DType::F32,
            &[1, 1],
            &[
                RefInput {
                    dtype: DType::F32,
                    shape: &[1, 3],
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &[3, 1],
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        assert_eq!(f(&out.raw)[0], 32.0); // 4+10+18
    }

    #[test]
    fn gemm_trans_bias() {
        // A [2,3], B [3,2], C [2] bias broadcast, alpha=1, beta=1, no trans.
        let a = b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bb = b(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let c = b(&[10.0, 20.0]);
        let out = gemm(
            DType::F32,
            &[2, 2],
            &[
                RefInput {
                    dtype: DType::F32,
                    shape: &[2, 3],
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &[3, 2],
                    raw: &bb,
                },
                RefInput {
                    dtype: DType::F32,
                    shape: &[2],
                    raw: &c,
                },
            ],
            1.0,
            1.0,
            false,
            false,
        )
        .unwrap();
        // row0: [1*1+2*0+3*1, 1*0+2*1+3*1] = [4,5] + [10,20] = [14,25]
        // row1: [4+6, 5+6] = [10,11] + [10,20] = [20,31]
        assert_eq!(f(&out.raw), vec![14.0, 25.0, 20.0, 31.0]);
    }

    #[test]
    fn cast_f32_i32_roundtrip() {
        let a = b(&[3.9, -2.1, 100.0]);
        let sh = vec![3];
        let ci = cast(
            DType::I32,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &a,
            }],
        )
        .unwrap();
        let ints: Vec<i32> = ci
            .raw
            .chunks(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(ints, vec![3, -2, 100]); // trunchiere spre zero
    }
}
