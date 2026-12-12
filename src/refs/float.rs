//! `ref`-uri în virgulă mobilă (plan §5): IEEE-754 RNE, fără FMA (mul și add
//! rotunjite separat), subnormale, ±inf. Orice NaN rezultat se canonizează la
//! șablonul silențios din §5 (f32 0x7FC00000, f64 0x7FF8000000000000,
//! f16 0x7E00, bf16 0x7FC0).
//!
//! Implementarea folosește aritmetica nativă Rust: `f32` pentru f32, `f64`
//! pentru f64 (ambele IEEE-754 RNE per-operație, fără FMA pe stable). Pentru
//! f16 și bf16 nu există tip nativ: elementwise se lucrează în f32 (upcast
//! exact, o singură rotunjire finală la țintă), iar reducerile acumulează în
//! f32 cu o singură rotunjire finală. `ref`-ul este specificația de referință;
//! nucleul RTL trebuie să fie bit-exact cu el, inclusiv la canonizarea NaN.

use super::{broadcast_src_index, RefInput, RefOutput};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shapes;

/// Șablonul NaN silențios canonic pentru f32 (§5).
const F32_CANON_NAN: u32 = 0x7FC0_0000;
/// Șablonul NaN silențios canonic pentru f64 (§5).
const F64_CANON_NAN: u64 = 0x7FF8_0000_0000_0000;
/// Șablonul NaN silențios canonic pentru f16 (§5).
const F16_CANON_NAN: u16 = 0x7E00;
/// Șablonul NaN silențios canonic pentru bf16 (§5).
const BF16_CANON_NAN: u16 = 0x7FC0;

// ---------------------------------------------------------------------------
// Conversii f16/bf16 <-> f32 (bit-exacte, cu subnormale + overflow + NaN).
// Expuse `pub(crate)` pentru a fi refolosite de checker (src/check.rs).
// ---------------------------------------------------------------------------

/// Lărgește un f16 (IEEE-754 binary16) la f32. Conversie exactă: renormalizează
/// subnormalele f16, păstrează ±inf și canonizează NaN la f32 quiet NaN.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            // ±0.
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normal f32. Valoarea = mant * 2^-24. Renormalizează:
        // găsește poziția bitului de sus al mantisei, construiește exponentul.
        let mut m = mant;
        let mut e: i32 = 0;
        while m & 0x0400 == 0 {
            m <<= 1;
            e += 1;
        }
        // Acum m are bitul 10 setat (bitul implicit). Mantisa fracțională = m & 0x3FF.
        m &= 0x03FF;
        // Valoare normal f16 echivalentă: 1.m * 2^(-14 - e). Exponent f32:
        // (-14 - e) + 127.
        let exp32 = (127 - 14 - e) as u32;
        let bits = sign | (exp32 << 23) | (m << 13);
        return f32::from_bits(bits);
    }
    if exp == 0x1F {
        // ±inf sau NaN.
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(F32_CANON_NAN | sign);
    }
    // Normal: ajustează biasul (15 -> 127) și extinde mantisa.
    let exp32 = (exp as u32) + (127 - 15);
    let bits = sign | (exp32 << 23) | (mant << 13);
    f32::from_bits(bits)
}

/// Lărgește un bf16 la f32. Exact: bf16 este trunchierea celor 16 biți de sus
/// ai unui f32, deci lărgirea e doar o deplasare. NaN -> f32 quiet NaN canonic.
pub(crate) fn bf16_to_f32(h: u16) -> f32 {
    let bits = u32::from(h) << 16;
    let f = f32::from_bits(bits);
    if f.is_nan() {
        return f32::from_bits(F32_CANON_NAN | (bits & 0x8000_0000));
    }
    f
}

/// Rotunjește un f32 la f16 (RNE), cu subnormale, overflow -> ±inf și
/// NaN -> f16 quiet NaN canonic (0x7E00, semnul păstrat).
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    if v.is_nan() {
        return F16_CANON_NAN | sign;
    }
    let exp = ((x >> 23) & 0xFF) as i32; // 0..255
    let mant = x & 0x007F_FFFF; // 23 biți
                                // Exponent real f32 fără bias.
    let e = exp - 127;
    if v.is_infinite() {
        return sign | 0x7C00;
    }
    // Cel mai mare normal f16 este 2^15*(2-2^-10). Peste prag -> inf.
    // Exponent țintă (bias 15).
    let e16 = e + 15;
    if e16 >= 0x1F {
        // Overflow la inf.
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        // Subnormal sau underflow. Mantisa completă (cu bitul implicit) e
        // 1.mant * 2^e. Trebuie reprezentată ca 2^-14 * (mant10/2^10).
        if e16 < -10 {
            // Prea mic chiar și pentru cel mai mic subnormal; rotunjire la ±0
            // (sau la cel mai mic subnormal dacă e exact la jumătate în sus).
            // Cazul extrem (sub jumătate din 2^-24) -> 0.
            // Construim cu deplasare generală mai jos; aici e sigur 0.
            return sign;
        }
        // Mantisa cu bit implicit (24 biți): 1.xxxx.
        let full = 0x0080_0000 | mant;
        // Deplasare spre dreapta pentru a alinia la subnormal f16.
        // Numărul de biți de deplasat: (1 - e16) + (23 - 10) = 14 - e16 + ... .
        // f16 subnormal: valoare = full * 2^(e-23) ; țintă 2^-24 * m.
        // shift = (e-23) - (-24) negat => biți de aruncat = -24 - (e-23)
        //       = -1 - e = 14 - (e16).
        let shift = 14 - e16; // 14..24
        let shift = shift as u32;
        let low_mask = (1u32 << shift) - 1;
        let half = 1u32 << (shift - 1);
        let rounded_down = full >> shift;
        let rem = full & low_mask;
        let mut m16 = rounded_down;
        if rem > half || (rem == half && (rounded_down & 1) == 1) {
            m16 += 1;
        }
        // m16 poate ajunge la 0x400 (bit 10 setat) => devine cel mai mic normal.
        return sign | (m16 as u16);
    }
    // Normal. Rotunjește mantisa de la 23 la 10 biți (RNE).
    let shift = 13u32;
    let low_mask = (1u32 << shift) - 1;
    let half = 1u32 << (shift - 1);
    let rem = mant & low_mask;
    let mut m10 = mant >> shift;
    let mut e16 = e16 as u32;
    if rem > half || (rem == half && (m10 & 1) == 1) {
        m10 += 1;
        if m10 == 0x400 {
            // Carry out în exponent.
            m10 = 0;
            e16 += 1;
            if e16 >= 0x1F {
                return sign | 0x7C00; // overflow -> inf
            }
        }
    }
    sign | ((e16 << 10) as u16) | (m10 as u16)
}

/// Rotunjește un f32 la bf16 (RNE), cu overflow -> ±inf și NaN -> bf16 quiet
/// NaN canonic (0x7FC0, semnul păstrat). Subnormalele bf16 ies natural din
/// rotunjirea celor 16 biți de jos (bf16 are același exponent ca f32).
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    if v.is_nan() {
        return BF16_CANON_NAN | sign;
    }
    if v.is_infinite() {
        return ((x >> 16) & 0xFFFF) as u16;
    }
    // RNE pe cei 16 biți de sus. Carry-ul poate propaga în exponent natural
    // (inclusiv normal -> inf dacă exponentul e deja maxim finit).
    let low = x & 0xFFFF;
    let half = 0x8000u32;
    let upper = x >> 16;
    let round_up = low > half || (low == half && (upper & 1) == 1);
    let bits16 = if round_up {
        // Adunarea se face pe 32 de biți ca să propage carry-ul corect, apoi
        // luăm cei 16 biți de sus ai rezultatului rotunjit.
        ((x.wrapping_add(0x8000)) >> 16) as u16
    } else {
        upper as u16
    };
    // Dacă rotunjirea a împins exponentul la 0xFF cu mantisă 0 -> deja inf,
    // ceea ce e corect. Mantisă nenulă la 0xFF nu poate apărea dintr-un finit.
    let _ = sign;
    bits16
}

/// Rotunjește un f64 DIRECT la f16 (RNE), cu o SINGURĂ rotunjire (fără a trece
/// prin f32 — altfel ar apărea dublă rotunjire, ex. f64 1+2^-11+2^-40 trebuie
/// să dea 0x3C01, nu 0x3C00). Structură identică cu `f32_to_f16`, dar sursa are
/// 52 de biți de mantisă și bias 1023. NaN -> f16 quiet NaN canonic.
pub(crate) fn f64_to_f16(v: f64) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 48) & 0x8000) as u16;
    if v.is_nan() {
        return F16_CANON_NAN | sign;
    }
    if v.is_infinite() {
        return sign | 0x7C00;
    }
    let exp = ((x >> 52) & 0x7FF) as i32; // 0..2047
    let mant = x & 0x000F_FFFF_FFFF_FFFF; // 52 biți
    let e = exp - 1023;
    let e16 = e + 15;
    if e16 >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if e16 <= 0 {
        // Subnormal f16 sau underflow.
        if e16 < -10 {
            return sign;
        }
        // Mantisa cu bit implicit (53 biți): 1.mant(52).
        let full = 0x0010_0000_0000_0000u64 | mant;
        // Biți de aruncat: alinierea celor 52 de biți de mantisă la f16
        // subnormal. shift = (52 - 10) + (1 - e16) = 43 - e16.
        let shift = (43 - e16) as u32; // 43..53
        let low_mask = (1u64 << shift) - 1;
        let half = 1u64 << (shift - 1);
        let rounded_down = full >> shift;
        let rem = full & low_mask;
        let mut m16 = rounded_down;
        if rem > half || (rem == half && (rounded_down & 1) == 1) {
            m16 += 1;
        }
        return sign | (m16 as u16);
    }
    // Normal. Rotunjește mantisa de la 52 la 10 biți (RNE).
    let shift = 42u32;
    let low_mask = (1u64 << shift) - 1;
    let half = 1u64 << (shift - 1);
    let rem = mant & low_mask;
    let mut m10 = mant >> shift;
    let mut e16 = e16 as u64;
    if rem > half || (rem == half && (m10 & 1) == 1) {
        m10 += 1;
        if m10 == 0x400 {
            m10 = 0;
            e16 += 1;
            if e16 >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((e16 << 10) as u16) | (m10 as u16)
}

/// Rotunjește un f64 DIRECT la bf16 (RNE), o singură rotunjire. bf16 are 7 biți
/// de mantisă și același interval de exponent ca f32 (bias 127). NaN canonic.
pub(crate) fn f64_to_bf16(v: f64) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 48) & 0x8000) as u16;
    if v.is_nan() {
        return BF16_CANON_NAN | sign;
    }
    if v.is_infinite() {
        return sign | 0x7F80;
    }
    let exp = ((x >> 52) & 0x7FF) as i32; // 0..2047
    let mant = x & 0x000F_FFFF_FFFF_FFFF; // 52 biți
    let e = exp - 1023;
    let e_bf = e + 127;
    if e_bf >= 0xFF {
        return sign | 0x7F80; // overflow -> inf
    }
    if e_bf <= 0 {
        // Subnormal bf16 sau underflow.
        if e_bf < -7 {
            return sign;
        }
        let full = 0x0010_0000_0000_0000u64 | mant;
        // shift = (52 - 7) + (1 - e_bf) = 46 - e_bf.
        let shift = (46 - e_bf) as u32; // 46..53
        let low_mask = (1u64 << shift) - 1;
        let half = 1u64 << (shift - 1);
        let rounded_down = full >> shift;
        let rem = full & low_mask;
        let mut m7 = rounded_down;
        if rem > half || (rem == half && (rounded_down & 1) == 1) {
            m7 += 1;
        }
        return sign | (m7 as u16);
    }
    // Normal. Rotunjește mantisa de la 52 la 7 biți (RNE).
    let shift = 45u32;
    let low_mask = (1u64 << shift) - 1;
    let half = 1u64 << (shift - 1);
    let rem = mant & low_mask;
    let mut m7 = mant >> shift;
    let mut e_bf = e_bf as u64;
    if rem > half || (rem == half && (m7 & 1) == 1) {
        m7 += 1;
        if m7 == 0x80 {
            m7 = 0;
            e_bf += 1;
            if e_bf >= 0xFF {
                return sign | 0x7F80;
            }
        }
    }
    sign | ((e_bf << 7) as u16) | (m7 as u16)
}

// ---------------------------------------------------------------------------
// Helpere de citire/scriere generice pe dtype.
// ---------------------------------------------------------------------------

/// Valoarea de lucru a unui element float, în f64 (suficient pentru a
/// reprezenta exact f32/f16/bf16 și nativ f64).
pub(crate) fn read_fp(raw: &[u8], idx: usize, dtype: DType) -> f64 {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as f64
        }
        DType::F64 => {
            let off = idx * 8;
            f64::from_le_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
                raw[off + 4],
                raw[off + 5],
                raw[off + 6],
                raw[off + 7],
            ])
        }
        DType::F16 => {
            let off = idx * 2;
            f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])) as f64
        }
        DType::Bf16 => {
            let off = idx * 2;
            bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])) as f64
        }
        _ => 0.0,
    }
}

/// Citește un element f32 din octeți LE (pentru căile native f32).
pub(crate) fn read_f32(raw: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

/// Scrie un f32 ca octeți LE, canonizând orice NaN la 0x7FC00000.
pub(crate) fn write_f32(out: &mut Vec<u8>, v: f32) {
    let bits = if v.is_nan() {
        F32_CANON_NAN
    } else {
        v.to_bits()
    };
    out.extend_from_slice(&bits.to_le_bytes());
}

/// Scrie o valoare float (dată ca f32 de lucru) în dtype-ul țintă, cu
/// canonizarea NaN per tip. Folosit pentru căile f16/bf16 (rotunjire o singură
/// dată) și f32.
pub(crate) fn write_fp_f32(out: &mut Vec<u8>, v: f32, dtype: DType) {
    match dtype {
        DType::F32 => write_f32(out, v),
        DType::F16 => {
            let bits = f32_to_f16(v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        DType::Bf16 => {
            let bits = f32_to_bf16(v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        _ => {}
    }
}

/// Scrie o valoare f64 nativă ca octeți LE, canonizând NaN la 0x7FF8...0.
fn write_f64(out: &mut Vec<u8>, v: f64) {
    let bits = if v.is_nan() {
        F64_CANON_NAN
    } else {
        v.to_bits()
    };
    out.extend_from_slice(&bits.to_le_bytes());
}

/// Dtype-urile float suportate de M3 (acceptate de operatorii de mai jos).
fn supported_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64 | DType::F16 | DType::Bf16)
}

/// Operator binar elementwise float cu broadcast (Add/Sub/Mul/Max/Min).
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
    if !supported_float(out_dtype) {
        return Err(Error::Unsupported(format!(
            "ref float::{op} suportă f32/f64/f16/bf16 în M3, am {}",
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
    let mut out = Vec::with_capacity(numel * out_dtype.bytes());
    for k in 0..numel {
        let ia = broadcast_src_index(out_shape, a.shape, k);
        let ib = broadcast_src_index(out_shape, b.shape, k);
        match out_dtype {
            DType::F32 => {
                let va = read_f32(a.raw, ia);
                let vb = read_f32(b.raw, ib);
                write_f32(&mut out, binary_op_f32(op, va, vb)?);
            }
            DType::F64 => {
                let va = read_fp(a.raw, ia, DType::F64);
                let vb = read_fp(b.raw, ib, DType::F64);
                write_f64(&mut out, binary_op_f64(op, va, vb)?);
            }
            // f16/bf16: upcast exact la f32, o singură operație f32, rotunjire
            // o singură dată la țintă.
            DType::F16 | DType::Bf16 => {
                let va = read_fp(a.raw, ia, a.dtype) as f32;
                let vb = read_fp(b.raw, ib, b.dtype) as f32;
                write_fp_f32(&mut out, binary_op_f32(op, va, vb)?, out_dtype);
            }
            _ => unreachable!(),
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// O singură operație binară f32 (produsul/suma rotunjite nativ).
fn binary_op_f32(op: &str, va: f32, vb: f32) -> Result<f32> {
    Ok(match op {
        "Add" => va + vb,
        "Sub" => va - vb,
        "Mul" => va * vb,
        "Div" => va / vb,
        "Max" => fmax32(va, vb),
        "Min" => fmin32(va, vb),
        _ => return Err(Error::Unsupported(format!("float::binary op {op}"))),
    })
}

/// O singură operație binară f64 nativă.
fn binary_op_f64(op: &str, va: f64, vb: f64) -> Result<f64> {
    Ok(match op {
        "Add" => va + vb,
        "Sub" => va - vb,
        "Mul" => va * vb,
        "Div" => va / vb,
        "Max" => fmax64(va, vb),
        "Min" => fmin64(va, vb),
        _ => return Err(Error::Unsupported(format!("float::binary op {op}"))),
    })
}

/// Max după semantica maxNum IEEE: NaN propagat (=> canonic); ±0 -> +0.
fn fmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(F32_CANON_NAN);
    }
    a.max(b)
}

fn fmin32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(F32_CANON_NAN);
    }
    a.min(b)
}

fn fmax64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::from_bits(F64_CANON_NAN);
    }
    a.max(b)
}

fn fmin64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::from_bits(F64_CANON_NAN);
    }
    a.min(b)
}

/// Operator unar elementwise float (Relu/Neg/Abs).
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
    if !supported_float(out_dtype) {
        return Err(Error::Unsupported(format!(
            "ref float::{op} suportă f32/f64/f16/bf16 în M3, am {}",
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
        // Operațiile unare float (Relu/Neg/Abs) sunt pur pe biți; le facem
        // direct pe reprezentarea nativă a fiecărui tip, fără rotunjire (sunt
        // exacte). Astfel f16/bf16 își păstrează exact reprezentarea.
        match out_dtype {
            DType::F32 => {
                let bits = read_f32(a.raw, k).to_bits();
                let r = unary_bits_32(op, bits)?;
                out.extend_from_slice(&r.to_le_bytes());
            }
            DType::F64 => {
                let off = k * 8;
                let bits = u64::from_le_bytes([
                    a.raw[off],
                    a.raw[off + 1],
                    a.raw[off + 2],
                    a.raw[off + 3],
                    a.raw[off + 4],
                    a.raw[off + 5],
                    a.raw[off + 6],
                    a.raw[off + 7],
                ]);
                let r = unary_bits_64(op, bits)?;
                out.extend_from_slice(&r.to_le_bytes());
            }
            DType::F16 => {
                let off = k * 2;
                let bits = u16::from_le_bytes([a.raw[off], a.raw[off + 1]]);
                let r = unary_bits_16(op, bits, true)?;
                out.extend_from_slice(&r.to_le_bytes());
            }
            DType::Bf16 => {
                let off = k * 2;
                let bits = u16::from_le_bytes([a.raw[off], a.raw[off + 1]]);
                let r = unary_bits_16(op, bits, false)?;
                out.extend_from_slice(&r.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

fn unary_bits_32(op: &str, bits: u32) -> Result<u32> {
    let v = f32::from_bits(bits);
    Ok(match op {
        "Relu" => {
            if v.is_nan() {
                F32_CANON_NAN
            } else if v.is_sign_negative() && v != 0.0 {
                0.0f32.to_bits()
            } else {
                bits
            }
        }
        "Neg" => {
            if v.is_nan() {
                F32_CANON_NAN
            } else {
                bits ^ 0x8000_0000
            }
        }
        "Abs" => {
            if v.is_nan() {
                F32_CANON_NAN
            } else {
                bits & 0x7FFF_FFFF
            }
        }
        _ => return Err(Error::Unsupported(format!("float::unary op {op}"))),
    })
}

fn unary_bits_64(op: &str, bits: u64) -> Result<u64> {
    let v = f64::from_bits(bits);
    Ok(match op {
        "Relu" => {
            if v.is_nan() {
                F64_CANON_NAN
            } else if v.is_sign_negative() && v != 0.0 {
                0.0f64.to_bits()
            } else {
                bits
            }
        }
        "Neg" => {
            if v.is_nan() {
                F64_CANON_NAN
            } else {
                bits ^ 0x8000_0000_0000_0000
            }
        }
        "Abs" => {
            if v.is_nan() {
                F64_CANON_NAN
            } else {
                bits & 0x7FFF_FFFF_FFFF_FFFF
            }
        }
        _ => return Err(Error::Unsupported(format!("float::unary op {op}"))),
    })
}

/// Unar pe biții unui tip pe 16 biți. `is_f16` alege lărgirea (pentru detectarea
/// NaN/semn) și canonul NaN corect. Relu/Neg/Abs sunt pur pe biți.
fn unary_bits_16(op: &str, bits: u16, is_f16: bool) -> Result<u16> {
    let f = if is_f16 {
        f16_to_f32(bits)
    } else {
        bf16_to_f32(bits)
    };
    let canon = if is_f16 {
        F16_CANON_NAN
    } else {
        BF16_CANON_NAN
    };
    Ok(match op {
        "Relu" => {
            if f.is_nan() {
                canon
            } else if f.is_sign_negative() && f != 0.0 {
                0 // +0
            } else {
                bits
            }
        }
        "Neg" => {
            if f.is_nan() {
                canon
            } else {
                bits ^ 0x8000
            }
        }
        "Abs" => {
            if f.is_nan() {
                canon
            } else {
                bits & 0x7FFF
            }
        }
        _ => return Err(Error::Unsupported(format!("float::unary op {op}"))),
    })
}

/// `MatMul` 2D float (plan §5, clasa R): C[i,j] = sum_k A[i,k]*B[k,j], acumulare
/// secvențială în ordinea crescătoare a lui k, fără FMA. Acumulare: f32 nativ
/// pentru f32; f64 nativ pentru f64; f32 cu o singură rotunjire finală pentru
/// f16/bf16.
pub fn matmul(out_dtype: DType, out_shape: &[usize], inputs: &[RefInput]) -> Result<RefOutput> {
    if inputs.len() != 2 {
        return Err(Error::Unsupported(format!(
            "MatMul: aștept 2 intrări, am {}",
            inputs.len()
        )));
    }
    let a = &inputs[0];
    let b = &inputs[1];
    if !supported_float(out_dtype) {
        return Err(Error::Unsupported(format!(
            "ref float::matmul suportă f32/f64/f16/bf16 în M3, am {}",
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
    let mut out = Vec::with_capacity(m * n * out_dtype.bytes());
    for i in 0..m {
        for j in 0..n {
            match out_dtype {
                DType::F32 => {
                    let mut acc: f32 = 0.0;
                    for kk in 0..ka {
                        let prod = read_f32(a.raw, i * ka + kk) * read_f32(b.raw, kk * n + j);
                        acc += prod;
                    }
                    write_f32(&mut out, acc);
                }
                DType::F64 => {
                    let mut acc: f64 = 0.0;
                    for kk in 0..ka {
                        let prod = read_fp(a.raw, i * ka + kk, DType::F64)
                            * read_fp(b.raw, kk * n + j, DType::F64);
                        acc += prod;
                    }
                    write_f64(&mut out, acc);
                }
                DType::F16 | DType::Bf16 => {
                    // Acumulare în f32, o singură rotunjire finală la țintă.
                    let mut acc: f32 = 0.0;
                    for kk in 0..ka {
                        let va = read_fp(a.raw, i * ka + kk, a.dtype) as f32;
                        let vb = read_fp(b.raw, kk * n + j, b.dtype) as f32;
                        let prod = va * vb;
                        acc += prod;
                    }
                    write_fp_f32(&mut out, acc, out_dtype);
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Gemm` float (clasa R): Y = alpha * (A' @ B') + beta * C. Acumulare ca la
/// MatMul (f32/f64/f32-pentru-f16/bf16), alpha/beta aplicate în precizia de
/// acumulare, o singură rotunjire finală pentru f16/bf16.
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
    if !supported_float(out_dtype) {
        return Err(Error::Unsupported(format!(
            "ref float::gemm suportă f32/f64/f16/bf16 în M3, am {}",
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

    let a_idx = |i: usize, k: usize| -> usize {
        if trans_a {
            k * m + i
        } else {
            i * ka + k
        }
    };
    let b_idx = |k: usize, j: usize| -> usize {
        if trans_b {
            j * kb + k
        } else {
            k * n + j
        }
    };

    let c = inputs.get(2);
    let c_shape = c.map(|t| t.shape);

    let mut out = Vec::with_capacity(m * n * out_dtype.bytes());
    for i in 0..m {
        for j in 0..n {
            match out_dtype {
                DType::F32 => {
                    let mut acc: f32 = 0.0;
                    for k in 0..ka {
                        acc += read_f32(a.raw, a_idx(i, k)) * read_f32(b.raw, b_idx(k, j));
                    }
                    let mut y = alpha * acc;
                    if let (Some(cin), Some(csh)) = (c, c_shape) {
                        let ci = broadcast_src_index(&[m, n], csh, i * n + j);
                        y += beta * read_f32(cin.raw, ci);
                    }
                    write_f32(&mut out, y);
                }
                DType::F64 => {
                    let mut acc: f64 = 0.0;
                    for k in 0..ka {
                        acc += read_fp(a.raw, a_idx(i, k), DType::F64)
                            * read_fp(b.raw, b_idx(k, j), DType::F64);
                    }
                    let mut y = (alpha as f64) * acc;
                    if let (Some(cin), Some(csh)) = (c, c_shape) {
                        let ci = broadcast_src_index(&[m, n], csh, i * n + j);
                        y += (beta as f64) * read_fp(cin.raw, ci, DType::F64);
                    }
                    write_f64(&mut out, y);
                }
                DType::F16 | DType::Bf16 => {
                    let mut acc: f32 = 0.0;
                    for k in 0..ka {
                        let va = read_fp(a.raw, a_idx(i, k), a.dtype) as f32;
                        let vb = read_fp(b.raw, b_idx(k, j), b.dtype) as f32;
                        acc += va * vb;
                    }
                    let mut y = alpha * acc;
                    if let (Some(cin), Some(csh)) = (c, c_shape) {
                        let ci = broadcast_src_index(&[m, n], csh, i * n + j);
                        let cv = read_fp(cin.raw, ci, cin.dtype) as f32;
                        y += beta * cv;
                    }
                    write_fp_f32(&mut out, y, out_dtype);
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// `Cast` între float și întregi, plus float→float (plan §5): float→int
/// trunchiere spre zero + saturare (NaN→0); int→float RNE; float→float RNE
/// (lărgire exactă, îngustare cu o singură rotunjire).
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

    let din = a.dtype;
    let dout = out_dtype;

    if din.is_float() && dout.is_int() {
        // float -> int: valoarea de lucru f64, trunchiere spre zero + saturare.
        for k in 0..numel {
            let v = read_fp(a.raw, k, din);
            let iv: i128 = if v.is_nan() {
                0
            } else {
                f64_to_int_saturating(v, dout)
            };
            write_int_le(&mut out, dout, iv);
        }
    } else if din.is_int() && dout.is_float() {
        // int -> float: RNE (conversiile native Rust sunt RNE).
        for k in 0..numel {
            let iv = read_int_le(a.raw, din, k);
            write_int_as_float(&mut out, dout, din, iv);
        }
    } else if din.is_float() && dout.is_float() {
        // float -> float: valoarea de lucru f32 (sau f64 pentru f64), o singură
        // rotunjire la țintă. f64 implicat -> trecem prin f64 pentru precizie.
        for k in 0..numel {
            cast_float_to_float(&mut out, a.raw, k, din, dout);
        }
    } else {
        return Err(Error::Unsupported(format!(
            "ref float::cast {} -> {} nesuportat",
            din.name(),
            dout.name()
        )));
    }

    Ok(RefOutput {
        dtype: out_dtype,
        shape: out_shape.to_vec(),
        raw: out,
    })
}

/// float -> float cu precizia corectă și o singură rotunjire finală.
fn cast_float_to_float(out: &mut Vec<u8>, raw: &[u8], k: usize, din: DType, dout: DType) {
    if dout == DType::F64 {
        // Lărgire exactă la f64.
        write_f64(out, read_fp(raw, k, din));
    } else if din == DType::F64 {
        // Îngustare din f64: rotunjire DIRECTĂ la țintă (o singură rotunjire).
        let v = read_fp(raw, k, DType::F64);
        match dout {
            DType::F32 => write_f32(out, v as f32),
            DType::F16 => {
                let bits = f64_to_f16(v);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            DType::Bf16 => {
                let bits = f64_to_bf16(v);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            _ => {}
        }
    } else {
        // Ambele ≤ f32: lucrăm în f32 (exact pentru f16/bf16 -> f32).
        let v = read_fp(raw, k, din) as f32;
        write_fp_f32(out, v, dout);
    }
}

/// f64 (valoare de lucru) -> întreg cu trunchiere spre zero și saturare.
/// Reproduce semantica `as` din Rust (saturantă).
fn f64_to_int_saturating(v: f64, d: DType) -> i128 {
    match d {
        DType::I8 => v as i8 as i128,
        DType::U8 => v as u8 as i128,
        DType::I16 => v as i16 as i128,
        DType::U16 => v as u16 as i128,
        DType::I32 => v as i32 as i128,
        DType::U32 => v as u32 as i128,
        DType::I64 => v as i64 as i128,
        DType::U64 => v as u64 as i128,
        DType::Bool => i128::from(v != 0.0),
        _ => 0,
    }
}

/// întreg -> float (RNE), prin valoarea nativă a dtype-ului sursă.
fn write_int_as_float(out: &mut Vec<u8>, dout: DType, din: DType, iv: i128) {
    // Valoarea sursă ca f64 (exactă pentru i32/u32 și mai mici; f64 e suficient
    // pentru ținte f16/bf16/f32; pentru i64->f64 folosim conversia nativă i64).
    match dout {
        DType::F64 => {
            let v = int_to_f64(din, iv);
            write_f64(out, v);
        }
        DType::F32 => {
            let v = int_to_f32(din, iv);
            write_f32(out, v);
        }
        DType::F16 => {
            // Rotunjire DIRECTĂ întreg -> f16 prin f64 exact (o singură
            // rotunjire; f64 reprezintă exact orice i32/u32, iar valorile prea
            // mari pentru f16 saturează la inf oricum).
            let v = int_to_f64(din, iv);
            let bits = f64_to_f16(v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        DType::Bf16 => {
            let v = int_to_f64(din, iv);
            let bits = f64_to_bf16(v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        _ => {}
    }
}

/// Conversie întreg nativ -> f32 (RNE), respectând signed/unsigned și lățimea.
fn int_to_f32(din: DType, iv: i128) -> f32 {
    if din.is_signed_int() {
        iv as i64 as f32
    } else {
        iv as u128 as u64 as f32
    }
}

/// Conversie întreg nativ -> f64 (RNE).
fn int_to_f64(din: DType, iv: i128) -> f64 {
    if din.is_signed_int() {
        iv as i64 as f64
    } else {
        iv as u128 as u64 as f64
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
    if d.is_signed_int() {
        let bits = d.bits();
        let shift = 64 - bits;
        (((val << shift) as i64) >> shift) as i128
    } else {
        i128::from(val)
    }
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
    fn b64(vals: &[f64]) -> Vec<u8> {
        let mut v = Vec::new();
        for x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }
    fn u16v(raw: &[u8]) -> Vec<u16> {
        raw.chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
    fn ri_f32<'a>(sh: &'a [usize], raw: &'a [u8]) -> RefInput<'a> {
        RefInput {
            dtype: DType::F32,
            shape: sh,
            raw,
        }
    }

    #[test]
    fn add_basic_and_rounding() {
        let a = b(&[1.0, 0.1, 3.0e38]);
        let bb = b(&[2.0, 0.2, 3.0e38]);
        let sh = vec![3];
        let out = binary("Add", DType::F32, &sh, &[ri_f32(&sh, &a), ri_f32(&sh, &bb)]).unwrap();
        let r = f(&out.raw);
        assert_eq!(r[0], 3.0);
        assert_eq!(r[1], 0.1f32 + 0.2f32);
        assert!(r[2].is_infinite());
    }

    #[test]
    fn nan_canonical() {
        let a = b(&[f32::NAN]);
        let bb = b(&[1.0]);
        let sh = vec![1];
        let out = binary("Add", DType::F32, &sh, &[ri_f32(&sh, &a), ri_f32(&sh, &bb)]).unwrap();
        assert_eq!(u(&out.raw)[0], F32_CANON_NAN);
    }

    #[test]
    fn relu_neg_abs() {
        let a = b(&[-3.0, 0.0, 2.5]);
        let sh = vec![3];
        let relu = unary("Relu", DType::F32, &sh, &[ri_f32(&sh, &a)]).unwrap();
        assert_eq!(f(&relu.raw), vec![0.0, 0.0, 2.5]);
        let neg = unary("Neg", DType::F32, &sh, &[ri_f32(&sh, &a)]).unwrap();
        assert_eq!(f(&neg.raw), vec![3.0, -0.0, -2.5]);
        let abs = unary("Abs", DType::F32, &sh, &[ri_f32(&sh, &a)]).unwrap();
        assert_eq!(f(&abs.raw), vec![3.0, 0.0, 2.5]);
    }

    #[test]
    fn relu_neg_zero_preserved() {
        let a = b(&[-0.0]);
        let sh = vec![1];
        let relu = unary("Relu", DType::F32, &sh, &[ri_f32(&sh, &a)]).unwrap();
        assert_eq!(u(&relu.raw)[0], 0x8000_0000);
    }

    #[test]
    fn matmul_rounding_pinned() {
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
        assert_eq!(f(&out.raw)[0], 32.0);
    }

    #[test]
    fn gemm_trans_bias() {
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
        assert_eq!(f(&out.raw), vec![14.0, 25.0, 20.0, 31.0]);
    }

    #[test]
    fn cast_f32_i32_roundtrip() {
        let a = b(&[3.9, -2.1, 100.0]);
        let sh = vec![3];
        let ci = cast(DType::I32, &sh, &[ri_f32(&sh, &a)]).unwrap();
        let ints: Vec<i32> = ci
            .raw
            .chunks(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(ints, vec![3, -2, 100]);
    }

    // ---------------- M3: f64 ----------------

    #[test]
    fn f64_add_and_matmul_native() {
        let sh = vec![2];
        let a = b64(&[0.1, 1.0]);
        let bb = b64(&[0.2, 2.0]);
        let out = binary(
            "Add",
            DType::F64,
            &sh,
            &[
                RefInput {
                    dtype: DType::F64,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F64,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        let r: Vec<f64> = out
            .raw
            .chunks(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        assert_eq!(r[0], 0.1f64 + 0.2f64);
        assert_eq!(r[1], 3.0);

        // MatMul f64 nativ: [1,2,3]·[4,5,6] = 32.
        let am = b64(&[1.0, 2.0, 3.0]);
        let bm = b64(&[4.0, 5.0, 6.0]);
        let mm = matmul(
            DType::F64,
            &[1, 1],
            &[
                RefInput {
                    dtype: DType::F64,
                    shape: &[1, 3],
                    raw: &am,
                },
                RefInput {
                    dtype: DType::F64,
                    shape: &[3, 1],
                    raw: &bm,
                },
            ],
        )
        .unwrap();
        let v = f64::from_le_bytes([
            mm.raw[0], mm.raw[1], mm.raw[2], mm.raw[3], mm.raw[4], mm.raw[5], mm.raw[6], mm.raw[7],
        ]);
        assert_eq!(v, 32.0);
    }

    #[test]
    fn f64_nan_canonical() {
        let sh = vec![1];
        let a = b64(&[f64::NAN]);
        let bb = b64(&[1.0]);
        let out = binary(
            "Add",
            DType::F64,
            &sh,
            &[
                RefInput {
                    dtype: DType::F64,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F64,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        let bits = u64::from_le_bytes([
            out.raw[0], out.raw[1], out.raw[2], out.raw[3], out.raw[4], out.raw[5], out.raw[6],
            out.raw[7],
        ]);
        assert_eq!(bits, F64_CANON_NAN);
    }

    // ---------------- M3: f16/bf16 conversii ----------------

    #[test]
    fn f16_widen_known() {
        assert_eq!(f16_to_f32(0x3C00), 1.0); // 1.0
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
        // cel mai mic subnormal f16 = 2^-24.
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        // cel mai mare subnormal f16 = (2^10-1)*2^-24.
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
    }

    #[test]
    fn f16_round_known_and_ties() {
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
        // Overflow: 65520 rotunjește la inf; 65504 este max-normal (0x7BFF).
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        // Subnormal boundary: 2^-24 este cel mai mic subnormal; 2^-25 -> ±0
        // (tie to even: 0 este par). 2^-25 * 1.5 -> rotunjește la 2^-24.
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0f32.powi(-26)), 0x0000);
        // Tie RNE normal: 1 + 2^-11 este exact la jumătate între 1 și 1+2^-10;
        // rotunjește la par (1.0 -> 0x3C00).
        let tie = 1.0f32 + 2.0f32.powi(-11);
        assert_eq!(f32_to_f16(tie), 0x3C00);
        // 1 + 3*2^-12 -> mai aproape de 1+2^-10 (0x3C01).
        let up = 1.0f32 + 3.0 * 2.0f32.powi(-12);
        assert_eq!(f32_to_f16(up), 0x3C01);
    }

    #[test]
    fn f64_to_f16_bf16_single_rounding() {
        // Cazul de dublă-rotunjire semnalat la review: f64 = 1 + 2^-11 + 2^-40
        // trebuie să dea 0x3C01 (rotunjire directă), NU 0x3C00 (f64->f32->f16).
        let v = 1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-40);
        assert_eq!(f64_to_f16(v), 0x3C01);
        // Valori simple.
        assert_eq!(f64_to_f16(1.0), 0x3C00);
        assert_eq!(f64_to_f16(-2.0), 0xC000);
        assert_eq!(f64_to_f16(0.0), 0x0000);
        assert_eq!(f64_to_f16(-0.0), 0x8000);
        assert_eq!(f64_to_f16(f64::INFINITY), 0x7C00);
        assert_eq!(f64_to_f16(f64::NAN), 0x7E00);
        assert_eq!(f64_to_f16(65504.0), 0x7BFF);
        assert_eq!(f64_to_f16(65520.0), 0x7C00); // tie-to-even -> inf
        assert_eq!(f64_to_f16(2.0f64.powi(-24)), 0x0001);
        assert_eq!(f64_to_f16(2.0f64.powi(-25)), 0x0000);
        // bf16: 7 biți de mantisă.
        assert_eq!(f64_to_bf16(1.0), 0x3F80);
        assert_eq!(f64_to_bf16(-2.0), 0xC000);
        assert_eq!(f64_to_bf16(f64::INFINITY), 0x7F80);
        assert_eq!(f64_to_bf16(f64::NAN), 0x7FC0);
        // Consistență cu f32_to_* când valoarea e exact reprezentabilă în f32.
        for &b in &[0x3C00u16, 0x4000, 0xC000, 0x7BFF, 0x0001, 0x03FF] {
            let f = f16_to_f32(b);
            assert_eq!(f64_to_f16(f as f64), b, "f64->f16 exact {b:#06x}");
        }
    }

    #[test]
    fn f16_roundtrip_exact_values() {
        // Valorile reprezentabile exact fac round-trip.
        for &bits in &[
            0x3C00u16, 0x4000, 0xC000, 0x0001, 0x03FF, 0x7BFF, 0x0000, 0x8000,
        ] {
            let f = f16_to_f32(bits);
            assert_eq!(f32_to_f16(f), bits, "roundtrip {bits:#06x}");
        }
    }

    #[test]
    fn bf16_widen_and_round() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0x4000), 2.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert!(bf16_to_f32(0x7F80).is_infinite());
        assert!(bf16_to_f32(0x7FC0).is_nan());
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-2.0), 0xC000);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16(f32::NAN), 0x7FC0);
        // RNE: cei 16 biți de jos = 0x8000 cu bit par => rămâne (tie to even).
        // 1.0 bits = 0x3F800000; low=0 => fără rotunjire => 0x3F80.
        // Un f32 cu low = 0x8000 și upper par: 0x3F800000 (par) -> 0x3F80.
        // upper impar: 0x3F810000 + 0x8000 => 0x3F818000; tie upper impar -> up.
        let v = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16(v), 0x3F82);
        let v2 = f32::from_bits(0x3F80_8000); // upper par -> stay
        assert_eq!(f32_to_bf16(v2), 0x3F80);
    }

    #[test]
    fn bf16_roundtrip_exact() {
        for &bits in &[0x3F80u16, 0x4000, 0xC000, 0x0000, 0x8000, 0x7F7F] {
            let f = bf16_to_f32(bits);
            assert_eq!(f32_to_bf16(f), bits, "roundtrip {bits:#06x}");
        }
    }

    // ---------------- M3: f16/bf16 elementwise round-once ----------------

    fn mk16(vals: &[u16]) -> Vec<u8> {
        let mut v = Vec::new();
        for x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    #[test]
    fn f16_add_mul_round_once() {
        let sh = vec![1];
        // 1.0 + 1.0 = 2.0 (0x4000).
        let a = mk16(&[0x3C00]);
        let bb = mk16(&[0x3C00]);
        let add = binary(
            "Add",
            DType::F16,
            &sh,
            &[
                RefInput {
                    dtype: DType::F16,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F16,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        assert_eq!(u16v(&add.raw)[0], 0x4000);
        // 1.5 * 1.5 = 2.25 (0x4080).
        let a2 = mk16(&[0x3E00]); // 1.5
        let b2 = mk16(&[0x3E00]);
        let mul = binary(
            "Mul",
            DType::F16,
            &sh,
            &[
                RefInput {
                    dtype: DType::F16,
                    shape: &sh,
                    raw: &a2,
                },
                RefInput {
                    dtype: DType::F16,
                    shape: &sh,
                    raw: &b2,
                },
            ],
        )
        .unwrap();
        assert_eq!(u16v(&mul.raw)[0], 0x4080);
    }

    #[test]
    fn bf16_add_round_once() {
        let sh = vec![1];
        let a = mk16(&[0x3F80]); // 1.0
        let bb = mk16(&[0x3F80]);
        let add = binary(
            "Add",
            DType::Bf16,
            &sh,
            &[
                RefInput {
                    dtype: DType::Bf16,
                    shape: &sh,
                    raw: &a,
                },
                RefInput {
                    dtype: DType::Bf16,
                    shape: &sh,
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        assert_eq!(u16v(&add.raw)[0], 0x4000); // 2.0
    }

    #[test]
    fn f16_matmul_f32_accumulation_pinned() {
        // Caz confirmat vs ORT: [1,1,1,-1]·[1, 2^-11, 2^-11, 1] -> f16 0x1400.
        // 2^-11 ca f16 = 0x1000.
        let f16_1 = 0x3C00u16;
        let f16_neg1 = 0xBC00u16;
        let f16_2m11 = 0x1000u16; // 2^-11
        let a = mk16(&[f16_1, f16_1, f16_1, f16_neg1]);
        let bb = mk16(&[f16_1, f16_2m11, f16_2m11, f16_1]);
        let out = matmul(
            DType::F16,
            &[1, 1],
            &[
                RefInput {
                    dtype: DType::F16,
                    shape: &[1, 4],
                    raw: &a,
                },
                RefInput {
                    dtype: DType::F16,
                    shape: &[4, 1],
                    raw: &bb,
                },
            ],
        )
        .unwrap();
        // acc_f32 = 1 + 2^-11 + 2^-11 - 1 = 2^-10 = 0.0009765625.
        // round to f16 -> 0x1400 (2^-10).
        assert_eq!(u16v(&out.raw)[0], 0x1400);
    }

    #[test]
    fn cast_f16_f32_and_back() {
        let sh = vec![2];
        let src = mk16(&[0x3C00, 0x4000]); // 1.0, 2.0
        let up = cast(
            DType::F32,
            &sh,
            &[RefInput {
                dtype: DType::F16,
                shape: &sh,
                raw: &src,
            }],
        )
        .unwrap();
        assert_eq!(f(&up.raw), vec![1.0, 2.0]);
        let down = cast(
            DType::F16,
            &sh,
            &[RefInput {
                dtype: DType::F32,
                shape: &sh,
                raw: &up.raw,
            }],
        )
        .unwrap();
        assert_eq!(u16v(&down.raw), vec![0x3C00, 0x4000]);
    }

    #[test]
    fn cast_f64_i64_and_int_to_f16() {
        let sh = vec![3];
        let src = b64(&[3.9, -2.1, 100.0]);
        let ci = cast(
            DType::I64,
            &sh,
            &[RefInput {
                dtype: DType::F64,
                shape: &sh,
                raw: &src,
            }],
        )
        .unwrap();
        let ints: Vec<i64> = ci
            .raw
            .chunks(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        assert_eq!(ints, vec![3, -2, 100]);

        // i32 -> f16: 5 -> 0x4500.
        let i = {
            let mut v = Vec::new();
            v.extend_from_slice(&5i32.to_le_bytes());
            v
        };
        let shf = vec![1];
        let hf = cast(
            DType::F16,
            &shf,
            &[RefInput {
                dtype: DType::I32,
                shape: &shf,
                raw: &i,
            }],
        )
        .unwrap();
        assert_eq!(u16v(&hf.raw)[0], 0x4500); // 5.0 in f16
    }

    #[test]
    fn widen_narrow_random_crosscheck() {
        // Cross-check: pentru f16, round(f32) trebuie să fie idempotent pe
        // valori deja reprezentabile, și widen(round(x)) este cea mai apropiată
        // valoare f16. Verificăm pe multe valori că round->widen->round e stabil.
        let mut state: u32 = 0x1234_5678;
        for _ in 0..200_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = f32::from_bits(state);
            if !x.is_finite() {
                continue;
            }
            let h = f32_to_f16(x);
            let w = f16_to_f32(h);
            // round(widen(h)) == h (idempotență pe valori f16).
            assert_eq!(f32_to_f16(w), h, "f16 idempotence x={x:e} h={h:#06x}");
            let bh = f32_to_bf16(x);
            let bw = bf16_to_f32(bh);
            assert_eq!(f32_to_bf16(bw), bh, "bf16 idempotence x={x:e}");
        }
    }
}
