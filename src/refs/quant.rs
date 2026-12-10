//! `ref`-uri pentru operatorii cuantizați pe întregi (plan §5, M4).
//!
//! Semantica este cea verificată în `docs/M4_CONTRACT.md` față de ONNX Runtime
//! (opset 13). RTL-ul trebuie să fie bit-exact cu aceste `ref`-uri (regula de
//! aur). Diviziunea/înmulțirea float se fac în f32 nativ, fără FMA (fiecare
//! operație rotunjită separat). Rotunjirea la întreg este round-half-to-even,
//! identică cu `np.rint`.

use super::{RefInput, RefOutput};
use crate::dtype::DType;
use crate::error::{Error, Result};

/// Citește un element întreg pe 64 de biți (sign-extins după dtype) din octeți LE.
///
/// Presupune că feed-urile sunt validate (numel × bytes) — vezi `validate_feeds`
/// din `refs::mod`. Oglindește `int::read_elem`, dar e local acestui modul.
fn read_int(raw: &[u8], dtype: DType, idx: usize) -> i64 {
    let bpe = dtype.bytes();
    let off = idx * bpe;
    let mut val: u64 = 0;
    for i in 0..bpe {
        val |= u64::from(raw.get(off + i).copied().unwrap_or(0)) << (8 * i);
    }
    if dtype.is_signed_int() {
        let bits = dtype.bits();
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    } else {
        val as i64
    }
}

/// Citește un element f32 din octeți LE.
fn read_f32(raw: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    let b = |k: usize| raw.get(off + k).copied().unwrap_or(0);
    f32::from_le_bytes([b(0), b(1), b(2), b(3)])
}

/// Round-half-to-even al unui f32 la cel mai apropiat întreg, întors ca i64.
///
/// Echivalent cu `np.rint` (și cu `f32::round_ties_even`, instabil pe stable).
/// La jumătate exactă se rotunjește spre valoarea pară. Valorile ne-finite și
/// cele în afara intervalului i64 sunt saturate/îngrădite de apelant (în
/// practică modelele noastre evită NaN/inf, iar produsul cuantizat încape).
pub fn rne_f32_to_i64(v: f32) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let floor = v.floor();
    let diff = v - floor; // în [0, 1)
    let rounded = if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else {
        // Exact la jumătate: alege întregul par.
        let fl = floor as i64;
        if fl % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    };
    rounded as i64
}

/// Saturează o valoare întreagă la domeniul dtype-ului țintă (int8/uint8).
fn saturate(value: i64, dtype: DType) -> i64 {
    let (lo, hi) = int_domain(dtype);
    value.clamp(lo, hi)
}

/// Intervalul [min, max] al unui dtype întreg (folosit la cuantizare).
fn int_domain(dtype: DType) -> (i64, i64) {
    let bits = dtype.bits();
    if dtype.is_signed_int() {
        let hi = (1i64 << (bits - 1)) - 1;
        let lo = -(1i64 << (bits - 1));
        (lo, hi)
    } else {
        let hi = if bits >= 64 {
            i64::MAX
        } else {
            (1i64 << bits) - 1
        };
        (0, hi)
    }
}

/// Scrie un element întreg wrap la lățimea dtype-ului în octeți LE.
fn write_int(out: &mut Vec<u8>, dtype: DType, value: i64) {
    let bpe = dtype.bytes();
    let mask: u64 = if dtype.bits() >= 64 {
        u64::MAX
    } else {
        (1u64 << dtype.bits()) - 1
    };
    let wrapped = (value as u64) & mask;
    let bytes = wrapped.to_le_bytes();
    out.extend_from_slice(&bytes[..bpe]);
}

/// Scrie un f32 ca octeți LE (NaN canonic 0x7FC00000).
fn write_f32(out: &mut Vec<u8>, v: f32) {
    let bits = if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() };
    out.extend_from_slice(&bits.to_le_bytes());
}

/// Produsul matriceal cuantizat `i32 = (A - a_zp) @ (B - b_zp)`, acumulare
/// secvențială în ordinea crescătoare a lui k, în i128 (nu poate depăși i32 la
/// intrări 8-bit, dar acumulăm larg pentru claritate). Întoarce vectorul [M*N].
fn qmatmul_i64(
    a: &RefInput,
    b: &RefInput,
    a_zp: i64,
    b_zp: i64,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<i64> {
    let mut acc_out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let mut acc: i128 = 0;
            for kk in 0..k {
                let va = read_int(a.raw, a.dtype, i * k + kk) - a_zp;
                let vb = read_int(b.raw, b.dtype, kk * n + j) - b_zp;
                acc += (va as i128) * (vb as i128);
            }
            acc_out.push(acc as i64);
        }
    }
    acc_out
}

/// Dimensiunile [M, K, N] ale unui produs matriceal 2D, validate față de
/// shape-ul de ieșire [M, N].
fn mkn(a: &RefInput, b: &RefInput, out_shape: &[usize], op: &str) -> Result<(usize, usize, usize)> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Unsupported(format!(
            "{op}: cere rank 2, am {:?} x {:?}",
            a.shape, b.shape
        )));
    }
    let (m, ka) = (a.shape[0], a.shape[1]);
    let (kb, n) = (b.shape[0], b.shape[1]);
    if ka != kb {
        return Err(Error::Shape {
            op: op.into(),
            node: "<ref>".into(),
            msg: format!("K incompatibil: {:?} x {:?}", a.shape, b.shape),
        });
    }
    if out_shape != [m, n] {
        return Err(Error::Shape {
            op: op.into(),
            node: "<ref>".into(),
            msg: format!("ieșire {out_shape:?} ≠ [{m},{n}]"),
        });
    }
    Ok((m, ka, n))
}

/// Zero-point scalar al unei intrări opționale (int). Absent ⇒ 0.
fn zp_scalar(input: Option<&RefInput>) -> i64 {
    match input {
        Some(t) => read_int(t.raw, t.dtype, 0),
        None => 0,
    }
}

/// `MatMulInteger`(A, B, a_zp?, b_zp?) -> i32.
///
/// `Y = (i32(A) - a_zp) @ (i32(B) - b_zp)`, acumulare secvențială ascendentă pe
/// k. A/B sunt int8 sau uint8; zero-point-urile au același dtype; implicit 0.
pub fn matmul_integer(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() < 2 {
        return Err(Error::Unsupported(format!(
            "MatMulInteger: aștept ≥2 intrări, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::I32 {
        return Err(Error::Unsupported(format!(
            "MatMulInteger: ieșire i32 cerută, am {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    let a_zp = zp_scalar(inputs.get(2));
    let b_zp = zp_scalar(inputs.get(3));
    let (m, k, n) = mkn(a, b, out_shape, "MatMulInteger")?;
    let acc = qmatmul_i64(a, b, a_zp, b_zp, m, k, n);
    let mut out = Vec::with_capacity(m * n * out_dtype.bytes());
    for v in acc {
        write_int(&mut out, out_dtype, v);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `QuantizeLinear`(x(f32), y_scale(f32), y_zp?) -> int8/uint8.
///
/// `y = saturate( rne(x / y_scale) + y_zp )`. Diviziunea în f32 nativ, RNE pe
/// cât; dtype-ul de ieșire = dtype-ul lui y_zp (uint8 dacă absent).
pub fn quantize_linear(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() < 2 {
        return Err(Error::Unsupported(format!(
            "QuantizeLinear: aștept ≥2 intrări, am {}",
            inputs.len()
        )));
    }
    if !matches!(out_dtype, DType::I8 | DType::U8) {
        return Err(Error::Unsupported(format!(
            "QuantizeLinear: ieșire int8/uint8 cerută, am {}",
            out_dtype.name()
        )));
    }
    let x = &inputs[0];
    let scale = read_f32(inputs[1].raw, 0);
    let zp = zp_scalar(inputs.get(2));
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for idx in 0..numel {
        let q = read_f32(x.raw, idx) / scale;
        let y = rne_f32_to_i64(q) + zp;
        write_int(&mut out, out_dtype, saturate(y, out_dtype));
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `DequantizeLinear`(x(int8/uint8/int32), x_scale(f32), x_zp?) -> f32.
///
/// `y = (f32(x) - f32(x_zp)) * x_scale`, în f32 nativ.
pub fn dequantize_linear(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() < 2 {
        return Err(Error::Unsupported(format!(
            "DequantizeLinear: aștept ≥2 intrări, am {}",
            inputs.len()
        )));
    }
    if out_dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "DequantizeLinear: ieșire f32 cerută, am {}",
            out_dtype.name()
        )));
    }
    let x = &inputs[0];
    let scale = read_f32(inputs[1].raw, 0);
    let zp = zp_scalar(inputs.get(2));
    let numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for idx in 0..numel {
        let xi = read_int(x.raw, x.dtype, idx);
        let y = (xi as f32 - zp as f32) * scale;
        write_f32(&mut out, y);
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `QLinearMatMul`(a, a_scale, a_zp, b, b_scale, b_zp, y_scale, y_zp) -> int8/uint8.
///
/// `i32 = (i32(a) - a_zp) @ (i32(b) - b_zp)` (secvențial, ascendent k);
/// `real = ((f32(i32) * a_scale) * b_scale) / y_scale` (asociere la stânga în
/// f32, fiecare operație rotunjită separat, FĂRĂ FMA);
/// `y = saturate( rne(real) + y_zp )` în domeniul lui y.
pub fn qlinear_matmul(
    out_dtype: DType,
    out_shape: &[usize],
    inputs: &[RefInput],
) -> Result<RefOutput> {
    if inputs.len() < 8 {
        return Err(Error::Unsupported(format!(
            "QLinearMatMul: aștept 8 intrări, am {}",
            inputs.len()
        )));
    }
    if !matches!(out_dtype, DType::I8 | DType::U8) {
        return Err(Error::Unsupported(format!(
            "QLinearMatMul: ieșire int8/uint8 cerută, am {}",
            out_dtype.name()
        )));
    }
    let a = &inputs[0];
    let a_scale = read_f32(inputs[1].raw, 0);
    let a_zp = read_int(inputs[2].raw, inputs[2].dtype, 0);
    let b = &inputs[3];
    let b_scale = read_f32(inputs[4].raw, 0);
    let b_zp = read_int(inputs[5].raw, inputs[5].dtype, 0);
    let y_scale = read_f32(inputs[6].raw, 0);
    let y_zp = read_int(inputs[7].raw, inputs[7].dtype, 0);

    let (m, k, n) = mkn(a, b, out_shape, "QLinearMatMul")?;
    let acc = qmatmul_i64(a, b, a_zp, b_zp, m, k, n);
    let mut out = Vec::with_capacity(m * n * out_dtype.bytes());
    for v in acc {
        // Asociere la stânga, fiecare operație f32 rotunjită separat (fără FMA).
        let real = ((v as f32 * a_scale) * b_scale) / y_scale;
        let y = rne_f32_to_i64(real) + y_zp;
        write_int(&mut out, out_dtype, saturate(y, out_dtype));
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes_u8(v: &[u8]) -> Vec<u8> {
        v.to_vec()
    }
    fn bytes_i8(v: &[i8]) -> Vec<u8> {
        v.iter().map(|&x| x as u8).collect()
    }
    fn bytes_f32(v: &[f32]) -> Vec<u8> {
        let mut o = Vec::new();
        for x in v {
            o.extend_from_slice(&x.to_le_bytes());
        }
        o
    }
    fn as_i32(raw: &[u8]) -> Vec<i32> {
        raw.chunks(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn as_f32(raw: &[u8]) -> Vec<f32> {
        raw.chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn inp<'a>(dtype: DType, shape: &'a [usize], raw: &'a [u8]) -> RefInput<'a> {
        RefInput { dtype, shape, raw }
    }

    #[test]
    fn rne_ties_to_even() {
        // Tabel de ties: 0.5→0, 1.5→2, 2.5→2, -0.5→0, -1.5→-2.
        assert_eq!(rne_f32_to_i64(0.5), 0);
        assert_eq!(rne_f32_to_i64(1.5), 2);
        assert_eq!(rne_f32_to_i64(2.5), 2);
        assert_eq!(rne_f32_to_i64(-0.5), 0);
        assert_eq!(rne_f32_to_i64(-1.5), -2);
        assert_eq!(rne_f32_to_i64(-2.5), -2);
        // Ne-ties obișnuite.
        assert_eq!(rne_f32_to_i64(0.4), 0);
        assert_eq!(rne_f32_to_i64(0.6), 1);
        assert_eq!(rne_f32_to_i64(-0.6), -1);
        assert_eq!(rne_f32_to_i64(3.0), 3);
    }

    #[test]
    fn rne_matches_numpy_rint_table() {
        // Valori confirmate cu np.rint în proba contractului.
        let table = [
            (0.5f32, 0i64),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (-2.5, -2),
            (0.25 / 0.5, 0),
            (0.75 / 0.5, 2),
        ];
        for (v, want) in table {
            assert_eq!(rne_f32_to_i64(v), want, "rne({v}) ≠ {want}");
        }
    }

    #[test]
    fn matmul_integer_u8_pinned() {
        // A=[[1,2,3],[4,5,6]] az=2, B=[[7,8],[9,10],[11,12]] bz=3 -> [[4,4],[58,67]].
        let a = bytes_u8(&[1, 2, 3, 4, 5, 6]);
        let b = bytes_u8(&[7, 8, 9, 10, 11, 12]);
        let az = bytes_u8(&[2]);
        let bz = bytes_u8(&[3]);
        let out = matmul_integer(
            DType::I32,
            &[2, 2],
            &[
                inp(DType::U8, &[2, 3], &a),
                inp(DType::U8, &[3, 2], &b),
                inp(DType::U8, &[1], &az),
                inp(DType::U8, &[1], &bz),
            ],
        )
        .unwrap();
        assert_eq!(as_i32(&out.raw), vec![4, 4, 58, 67]);
    }

    #[test]
    fn matmul_integer_default_zp() {
        // Fără zero-point: produs întreg obișnuit.
        let a = bytes_u8(&[1, 2, 3, 4, 5, 6]);
        let b = bytes_u8(&[7, 8, 9, 10, 11, 12]);
        let out = matmul_integer(
            DType::I32,
            &[2, 2],
            &[inp(DType::U8, &[2, 3], &a), inp(DType::U8, &[3, 2], &b)],
        )
        .unwrap();
        // [[1*7+2*9+3*11, 1*8+2*10+3*12],[4*7+5*9+6*11,4*8+5*10+6*12]]
        assert_eq!(as_i32(&out.raw), vec![58, 64, 139, 154]);
    }

    #[test]
    fn quantize_linear_u8_pinned() {
        // x=[-1,-0.5,0,0.25,0.75,300] scale=0.5 zp=128 uint8 -> [126,127,128,128,130,255].
        let x = bytes_f32(&[-1.0, -0.5, 0.0, 0.25, 0.75, 300.0]);
        let scale = bytes_f32(&[0.5]);
        let zp = bytes_u8(&[128]);
        let out = quantize_linear(
            DType::U8,
            &[6],
            &[
                inp(DType::F32, &[6], &x),
                inp(DType::F32, &[1], &scale),
                inp(DType::U8, &[1], &zp),
            ],
        )
        .unwrap();
        assert_eq!(out.raw, vec![126, 127, 128, 128, 130, 255]);
    }

    #[test]
    fn dequantize_linear_pinned() {
        // x=[0,128,130,255] scale=0.5 zp=128 -> [-64,0,1,63.5].
        let x = bytes_u8(&[0, 128, 130, 255]);
        let scale = bytes_f32(&[0.5]);
        let zp = bytes_u8(&[128]);
        let out = dequantize_linear(
            DType::F32,
            &[4],
            &[
                inp(DType::U8, &[4], &x),
                inp(DType::F32, &[1], &scale),
                inp(DType::U8, &[1], &zp),
            ],
        )
        .unwrap();
        assert_eq!(as_f32(&out.raw), vec![-64.0, 0.0, 1.0, 63.5]);
    }

    #[test]
    fn qlinear_matmul_pinned() {
        // Probă verificată cu ONNX Runtime (opset 13). A,B uint8, zero-point 128
        // pe ambele, y_zp=0. a_scale=b_scale=0.5, y_scale=0.1.
        //   (A-128)@(B-128) = [[1,2,3],[4,5,6]] @ [[3,4],[5,6],[7,8]] = [[34,40],[79,94]]
        //   real = i32 * 0.5 * 0.5 / 0.1 = i32 * 2.5 -> [[85,100],[197.5,235]]
        //   rne(197.5) -> 198 (par) => Y = [[85,100],[198,235]] (identic cu ORT).
        let a = bytes_u8(&[129, 130, 131, 132, 133, 134]); // [[1,2,3],[4,5,6]] + 128
        let b = bytes_u8(&[131, 132, 133, 134, 135, 136]); // [[3,4],[5,6],[7,8]] + 128
        let a_scale = bytes_f32(&[0.5]);
        let b_scale = bytes_f32(&[0.5]);
        let y_scale = bytes_f32(&[0.1]);
        let a_zp = bytes_u8(&[128]);
        let b_zp = bytes_u8(&[128]);
        let y_zp = bytes_u8(&[0]);
        let out = qlinear_matmul(
            DType::U8,
            &[2, 2],
            &[
                inp(DType::U8, &[2, 3], &a),
                inp(DType::F32, &[1], &a_scale),
                inp(DType::U8, &[1], &a_zp),
                inp(DType::U8, &[3, 2], &b),
                inp(DType::F32, &[1], &b_scale),
                inp(DType::U8, &[1], &b_zp),
                inp(DType::F32, &[1], &y_scale),
                inp(DType::U8, &[1], &y_zp),
            ],
        )
        .unwrap();
        assert_eq!(out.raw, vec![85, 100, 198, 235]);
    }

    #[test]
    fn qlinear_matmul_saturates() {
        // int8 output saturates at 127.
        let a = bytes_i8(&[10, 10]);
        let b = bytes_i8(&[10, 10]);
        let a_scale = bytes_f32(&[1.0]);
        let b_scale = bytes_f32(&[1.0]);
        let y_scale = bytes_f32(&[1.0]);
        let a_zp = bytes_i8(&[0]);
        let b_zp = bytes_i8(&[0]);
        let y_zp = bytes_i8(&[0]);
        let out = qlinear_matmul(
            DType::I8,
            &[1, 1],
            &[
                inp(DType::I8, &[1, 2], &a),
                inp(DType::F32, &[1], &a_scale),
                inp(DType::I8, &[1], &a_zp),
                inp(DType::I8, &[2, 1], &b),
                inp(DType::F32, &[1], &b_scale),
                inp(DType::I8, &[1], &b_zp),
                inp(DType::F32, &[1], &y_scale),
                inp(DType::I8, &[1], &y_zp),
            ],
        )
        .unwrap();
        // 10*10 + 10*10 = 200 -> saturate int8 -> 127
        assert_eq!(out.raw[0] as i8, 127);
    }
}
