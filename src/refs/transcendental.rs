//! Nuclee transcendente partajate (plan v5 M7), clasa T.
//!
//! Un singur algoritm documentat per funcție, în f32, cu operații primitive
//! explicite (add/mul/div) în ordinea EXACTĂ pe care o reproduce RTL-ul
//! (`templates/lib/o2v_exp.v` etc.). Fiindcă nucleele IEEE-754 o2v_fp_add/mul/div
//! sunt deja bit-exacte față de operațiile f32 din Rust (verificat M2), compoziția
//! lor e bit-exactă: RTL == `ref`. Față de oracol (ORT) rămâne în toleranța
//! clasei T (vezi `tolerances.toml`, calibrat în M7).
//!
//! Numerica e definită DOAR în f32. Pentru f16/bf16 un operator transcendent
//! calculează în f32 și rotunjește o singură dată la țintă (ca binarele M3).

/// Constante pentru reducerea de interval a lui `exp` (f32), date ca biți f32
/// EXACȚI — identici cu localparam-urile din RTL (`o2v_exp.v`): LN2=0x3F317218,
/// INV_LN2=0x3FB8AA3B. (Folosim `from_bits` ca să nu depindem de literal și ca
/// biții să coincidă garantat cu hardware-ul.)
const LN2: f32 = f32::from_bits(0x3F31_7218); // ≈ ln(2)
const INV_LN2: f32 = f32::from_bits(0x3FB8_AA3B); // ≈ 1/ln(2)

/// `exp(x)` în f32. Reducere de interval `x = k·ln2 + r`, apoi `exp(r)` cu un
/// polinom Horner de grad 6 pe `r ∈ [-ln2/2, ln2/2]`, scalat cu `2^k`.
///
/// Ordinea operațiilor e fixată (Horner), ca RTL-ul să o reproducă op-cu-op.
/// Cazuri speciale: `x = NaN → NaN`; `x = +inf → +inf`; `x = -inf → 0`;
/// overflow (`k` prea mare) → `+inf`; underflow → `0`.
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    // Reducere de interval. k = round_to_nearest_even(x / ln2), ca RTL-ul
    // (o2v_fp_to_int_rne). Calculăm produsul în f32, apoi RNE la întreg.
    let prod = x * INV_LN2;
    let k = rne_f32_to_i32(prod);
    let kf = k as f32;
    let r = x - kf * LN2;
    // exp(r) ≈ Σ r^n/n!, Horner grad 6 (coeficienți f32).
    const C: [f32; 7] = [
        1.0,
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
    ];
    let mut p = C[6];
    p = p * r + C[5];
    p = p * r + C[4];
    p = p * r + C[3];
    p = p * r + C[2];
    p = p * r + C[1];
    p = p * r + C[0];
    // Scalare cu 2^k. Folosim libm-free: construim 2^k ca f32 prin exponent.
    let scale = pow2_f32(k);
    let y = p * scale;
    // Overflow/underflow la limitele f32.
    if y.is_infinite() {
        f32::INFINITY
    } else {
        y
    }
}

/// Rotunjire f32 → i32 round-half-to-even (ca `o2v_fp_to_int_rne`). Pentru
/// domeniul lui `exp` (|prod| < ~128) nu apare depășire.
fn rne_f32_to_i32(v: f32) -> i32 {
    // round-half-to-even nativ: Rust `f32` nu are RNE direct; îl facem prin f64.
    let d = v as f64;
    let floor = d.floor();
    let diff = d - floor;
    let r = if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else {
        // exact 0.5: spre par
        let fl = floor as i64;
        if fl % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    };
    r as i32
}

/// `2^k` exact ca f32 pentru k întreg (−149..127 normalizat; clamp la 0/inf).
fn pow2_f32(k: i32) -> f32 {
    if k > 127 {
        return f32::INFINITY;
    }
    if k < -149 {
        return 0.0;
    }
    if k >= -126 {
        // normal: exponent biased = k + 127
        f32::from_bits(((k + 127) as u32) << 23)
    } else {
        // subnormal: 2^k = 2^(-126) * 2^(k+126)
        let mut v = f32::from_bits(1u32 << 23); // 2^-126
        let mut e = k + 126;
        while e < 0 {
            v *= 0.5;
            e += 1;
        }
        v
    }
}

/// `sigmoid(x) = 1 / (1 + exp(-x))`, f32, folosind `exp_f32`.
pub fn sigmoid_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    let e = exp_f32(-x);
    1.0f32 / (1.0f32 + e)
}

/// `tanh(x) = (e^{2x} − 1)/(e^{2x} + 1)`, f32, folosind `exp_f32`.
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    // Saturare pentru |x| mare (evită inf/inf = NaN).
    if x >= 15.0 {
        return 1.0;
    }
    if x <= -15.0 {
        return -1.0;
    }
    let e2 = exp_f32(2.0f32 * x);
    (e2 - 1.0f32) / (e2 + 1.0f32)
}

/// `softplus(x) = log(1 + exp(x))`. Necesită `log`; implementat când log e gata.
/// (Momentan lăsat ca stub explicit.)
#[allow(dead_code)]
pub fn softplus_f32(_x: f32) -> f32 {
    f32::NAN
}

/// `gelu(x)` aproximarea `tanh` (ONNX `approximate="tanh"`), f32:
///   0.5·x·(1 + tanh( √(2/π)·(x + 0.044715·x³) )).
/// Ordinea operațiilor fixată pentru RTL. Constante ca biți f32 EXACȚI.
pub fn gelu_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    const SQRT_2_OVER_PI: f32 = f32::from_bits(0x3F4C_422A); // √(2/π) ≈ 0.7978846
    const C: f32 = f32::from_bits(0x3D37_2713); // 0.044715
    const HALF: f32 = 0.5;
    let x2 = x * x;
    let x3 = x2 * x;
    let inner = SQRT_2_OVER_PI * (x + C * x3);
    let t = tanh_f32(inner);
    HALF * x * (1.0f32 + t)
}

/// `reciprocal(x) = 1/x`, f32 (exact IEEE prin diviziune). Clasa E de fapt, dar
/// grupat cu activările fiindcă folosește același schelet (o2v_fp_div).
pub fn reciprocal_f32(x: f32) -> f32 {
    1.0f32 / x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f32, b: f32) -> f64 {
        let (a, b) = (a as f64, b as f64);
        if b == 0.0 {
            a.abs()
        } else {
            (a - b).abs() / b.abs()
        }
    }

    #[test]
    fn exp_matches_libm_within_tol() {
        let mut max = 0.0f64;
        let mut x = -10.0f32;
        while x <= 10.0 {
            let got = exp_f32(x);
            let want = (x as f64).exp() as f32;
            max = max.max(rel(got, want));
            x += 0.013;
        }
        assert!(max < 1e-5, "exp max rel err {max:e}");
    }

    #[test]
    fn sigmoid_matches_within_tol() {
        let mut max = 0.0f64;
        let mut x = -20.0f32;
        while x <= 20.0 {
            let got = sigmoid_f32(x);
            let want = (1.0 / (1.0 + (-x as f64).exp())) as f32;
            max = max.max((got as f64 - want as f64).abs());
            x += 0.05;
        }
        assert!(max < 1e-5, "sigmoid max abs err {max:e}");
    }

    #[test]
    fn tanh_matches_within_tol() {
        let mut max = 0.0f64;
        let mut x = -10.0f32;
        while x <= 10.0 {
            let got = tanh_f32(x);
            let want = (x as f64).tanh() as f32;
            max = max.max((got as f64 - want as f64).abs());
            x += 0.013;
        }
        assert!(max < 1e-5, "tanh max abs err {max:e}");
    }
}
