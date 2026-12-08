//! `ref`-uri pe întregi (plan §5): aritmetica Add/Sub/Mul face wrap în complement
//! față de 2 la lățimea dtype-ului. Max/Min, Relu/Neg/Abs după semantica ONNX.

use super::{broadcast_src_index, RefInput, RefOutput};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shapes;

/// Citește un element pe 64 de biți (sign-extins dacă signed) din octeți LE.
fn read_elem(raw: &[u8], dtype: DType, idx: usize) -> i128 {
    let bpe = dtype.bytes();
    let off = idx * bpe;
    let mut val: u64 = 0;
    for i in 0..bpe {
        val |= u64::from(raw[off + i]) << (8 * i);
    }
    if dtype.is_signed_int() {
        // sign-extend de la `bits` la i128
        let bits = dtype.bits();
        let shift = 64 - bits;
        let signed = ((val << shift) as i64) >> shift;
        signed as i128
    } else {
        val as i128
    }
}

/// Scrie un element wrap la lățimea dtype-ului în octeți LE.
fn write_elem(out: &mut Vec<u8>, dtype: DType, value: i128) {
    let bpe = dtype.bytes();
    let mask: u128 = if dtype.bits() == 64 {
        u64::MAX as u128
    } else {
        (1u128 << dtype.bits()) - 1
    };
    let wrapped = (value as u128) & mask;
    let bytes = (wrapped as u64).to_le_bytes();
    out.extend_from_slice(&bytes[..bpe]);
}

/// Operator binar elementwise cu broadcast (Add/Sub/Mul/Max/Min).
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
    if !out_dtype.is_int() {
        return Err(Error::Unsupported(format!(
            "ref int::{op} pe dtype non-întreg {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];

    // Shape de ieșire = broadcast (validat față de out_shape dat).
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
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for k in 0..numel {
        let ia = broadcast_src_index(out_shape, a.shape, k);
        let ib = broadcast_src_index(out_shape, b.shape, k);
        let va = read_elem(a.raw, a.dtype, ia);
        let vb = read_elem(b.raw, b.dtype, ib);
        let r: i128 = match op {
            "Add" => va.wrapping_add(vb),
            "Sub" => va.wrapping_sub(vb),
            "Mul" => va.wrapping_mul(vb),
            "Max" => va.max(vb),
            "Min" => va.min(vb),
            _ => return Err(Error::Unsupported(format!("int::binary op {op}"))),
        };
        write_elem(&mut out, out_dtype, r);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Operator unar elementwise (Relu/Neg/Abs).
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
    if !out_dtype.is_int() {
        return Err(Error::Unsupported(format!(
            "ref int::{op} pe dtype non-întreg {}",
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
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for k in 0..numel {
        let v = read_elem(a.raw, a.dtype, k);
        let r: i128 = match op {
            "Relu" => v.max(0),
            "Neg" => v.wrapping_neg(),
            "Abs" => {
                if v < 0 {
                    v.wrapping_neg()
                } else {
                    v
                }
            }
            _ => return Err(Error::Unsupported(format!("int::unary op {op}"))),
        };
        write_elem(&mut out, out_dtype, r);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Cast` între întregi (plan §5): păstrează biții de jos. read_elem
/// sign-extinde după dtype-ul sursei, write_elem taie la lățimea ieșirii.
pub fn cast(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 1 {
        return Err(Error::Unsupported(format!(
            "Cast: aștept 1 intrare, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    if !a.dtype.is_int() || !out_dtype.is_int() {
        return Err(Error::Unsupported(format!(
            "ref int::cast cere întregi, am {} -> {}",
            a.dtype.name(),
            out_dtype.name()
        )));
    }
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for k in 0..numel {
        let v = read_elem(a.raw, a.dtype, k);
        write_elem(&mut out, out_dtype, v);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `MatMul` 2D pe întregi (plan §5): C[i,j] = sum_k A[i,k]*B[k,j], acumulare
/// secvențială în ordinea crescătoare a lui k, wrap la lățimea ieșirii.
pub fn matmul(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "MatMul: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Unsupported(format!(
            "ref int::matmul cere rank 2, am {:?} x {:?}",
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
    let mut out = Vec::with_capacity(m * n * out_dtype.bytes());
    for i in 0..m {
        for j in 0..n {
            let mut acc: i128 = 0;
            for kk in 0..ka {
                let va = read_elem(a.raw, a.dtype, i * ka + kk);
                let vb = read_elem(b.raw, b.dtype, kk * n + j);
                // produs și acumulare cu wrap la lățimea ieșirii
                acc = wrap(acc.wrapping_add(va.wrapping_mul(vb)), out_dtype);
            }
            write_elem(&mut out, out_dtype, acc);
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// Reduce o valoare la lățimea dtype-ului (interpretare cu/fără semn).
fn wrap(value: i128, dtype: DType) -> i128 {
    let bits = dtype.bits();
    let mask: u128 = if bits == 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    };
    let u = (value as u128) & mask;
    if dtype.is_signed_int() {
        // reinterpretează ca signed pe `bits`
        let shift = 128 - bits;
        ((u << shift) as i128) >> shift
    } else {
        u as i128
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes_i32(vals: &[i32]) -> Vec<u8> {
        let mut v = Vec::new();
        for x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn as_i32(raw: &[u8]) -> Vec<i32> {
        raw.chunks(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn add_wrap_i32() {
        let a = bytes_i32(&[i32::MAX, -1, 5]);
        let b = bytes_i32(&[1, 1, 3]);
        let shape = vec![3];
        let out = binary(
            "Add",
            DType::I32,
            &shape,
            &[
                RefInput {
                    dtype: DType::I32,
                    shape: &shape,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::I32,
                    shape: &shape,
                    raw: &b,
                },
            ],
        )
        .unwrap();
        // i32::MAX + 1 wrap => i32::MIN
        assert_eq!(as_i32(&out.raw), vec![i32::MIN, 0, 8]);
    }

    #[test]
    fn relu_i32() {
        let a = bytes_i32(&[-3, 0, 7, i32::MIN]);
        let shape = vec![4];
        let out = unary(
            "Relu",
            DType::I32,
            &shape,
            &[RefInput {
                dtype: DType::I32,
                shape: &shape,
                raw: &a,
            }],
        )
        .unwrap();
        assert_eq!(as_i32(&out.raw), vec![0, 0, 7, 0]);
    }

    #[test]
    fn add_broadcast() {
        // [1,3] + [1,1] (scalar-ish bias)
        let a = bytes_i32(&[10, 20, 30]);
        let b = bytes_i32(&[5]);
        let out = binary(
            "Add",
            DType::I32,
            &[1, 3],
            &[
                RefInput {
                    dtype: DType::I32,
                    shape: &[1, 3],
                    raw: &a,
                },
                RefInput {
                    dtype: DType::I32,
                    shape: &[1, 1],
                    raw: &b,
                },
            ],
        )
        .unwrap();
        assert_eq!(as_i32(&out.raw), vec![15, 25, 35]);
    }
}
