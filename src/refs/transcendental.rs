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
/// NOTĂ: această funcție implementează DOAR modul `tanh`. Modul `none` (erf,
/// implicit în ONNX) e respins de `params::fp_activation` ÎNAINTE de emitere,
/// deci ref-ul nu e apelat niciodată pe un Gelu mod `none` (invariant păzit la
/// compilare). Gelu mod `none` cu erf se poate adăuga acum că `erf` există.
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

/// `log(x)` natural, f32. `x = m·2^e`, `m ∈ [1,2)`; reducem `m` la ~[√½,√2) și
/// evaluăm `log(1+t)` cu Horner grad 8; `log(x) = e·ln2 + log(1+t)`. Clasa T.
pub fn log_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    if x < 0.0 {
        return f32::from_bits(0x7FC0_0000); // log(neg) = NaN
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 23) as i32 - 127) as f32;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // [1,2)
    const SQRT2: f32 = f32::from_bits(0x3FB5_04F3); // √2 ≈ 1.4142135
    if m > SQRT2 {
        m *= 0.5;
        e += 1.0;
    }
    let t = m - 1.0f32;
    // log(1+t) ≈ t - t²/2 + t³/3 - ... (Horner grad 8), coeficienți f32.
    const C: [f32; 9] = [
        0.0,
        1.0,
        -1.0 / 2.0,
        1.0 / 3.0,
        -1.0 / 4.0,
        1.0 / 5.0,
        -1.0 / 6.0,
        1.0 / 7.0,
        -1.0 / 8.0,
    ];
    let mut p = C[8];
    p = p * t + C[7];
    p = p * t + C[6];
    p = p * t + C[5];
    p = p * t + C[4];
    p = p * t + C[3];
    p = p * t + C[2];
    p = p * t + C[1];
    p = p * t + C[0];
    e * LN2 + p
}

/// `sqrt(x)`, f32, prin Newton-4 pe inversul rădăcinii (seed „fast inverse
/// sqrt"), apoi `x·rsqrt`. Clasa T (≤ ~1.4e-7 rel). `x<0 → NaN`, `0 → 0`.
pub fn sqrt_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    if x < 0.0 {
        return f32::from_bits(0x7FC0_0000);
    }
    if x == 0.0 {
        return x; // ±0 păstrat
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let mut y = f32::from_bits(0x5F37_59DF - (x.to_bits() >> 1));
    let half = 0.5f32 * x;
    // 4 iterații Newton: y = y·(1.5 − half·(y·y)). Asocierea EXACTĂ ca RTL
    // (o2v_sqrt): yy=y·y, hyy=half·yy, s=1.5−hyy, y=y·s.
    for _ in 0..4 {
        let yy = y * y;
        let hyy = half * yy;
        let s = 1.5f32 - hyy;
        y *= s;
    }
    x * y
}

/// `erf(x)`, f32, prin aproximarea Abramowitz-Stegun 7.1.26 (max err ~1.5e-7),
/// folosind `exp_f32` pentru `exp(-x²)`. Clasa T.
pub fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    // Coeficienți Abramowitz-Stegun ca biți f32 EXACȚI (identici cu o2v_erf.v).
    const P: f32 = f32::from_bits(0x3EA7_BA05); // 0.3275911
    let t = 1.0f32 / (1.0f32 + P * ax);
    const A: [f32; 5] = [
        f32::from_bits(0x3E82_7906), // 0.254829592
        f32::from_bits(0xBE91_A98E), // -0.284496736
        f32::from_bits(0x3FB5_F0E3), // 1.421413741
        f32::from_bits(0xBFBA_00E3), // -1.453152027
        f32::from_bits(0x3F87_DC22), // 1.061405429
    ];
    let mut poly = A[4];
    poly = poly * t + A[3];
    poly = poly * t + A[2];
    poly = poly * t + A[1];
    poly = poly * t + A[0];
    let y = 1.0f32 - (poly * t) * exp_f32(-(ax * ax));
    sign * y
}

/// Reducere comună pentru sin/cos: `x = k·(π/2) + r`, `r ∈ [-π/4,π/4]`. Întoarce
/// `(k mod 4, r)`. Pentru bit-exactitate cu RTL (`o2v_sincos`): `k` se obține prin
/// `k = RNE(x · (2/π))` (NU `x/HALF_PI` cu round-away) — aceeași operație f32 și
/// aceeași rotunjire ca hardware-ul. π/2 și 2/π ca biți f32 exacți.
fn trig_reduce(x: f32) -> (i32, f32) {
    const HALF_PI: f32 = f32::from_bits(0x3FC9_0FDB); // π/2
    const INV_HALF_PI: f32 = f32::from_bits(0x3F22_F983); // 2/π ≈ 0.63661975
    let k = rne_f32_to_i32(x * INV_HALF_PI);
    let r = x - (k as f32) * HALF_PI;
    (k & 3, r)
}

/// Polinoamele sin/cos pe `r ∈ [-π/4,π/4]` (Taylor f32). Scrise pas-cu-pas în
/// ORDINEA și ASOCIEREA exacte din RTL (`o2v_sincos`), cu constante ca biți f32.
fn sin_poly(r: f32) -> f32 {
    let r2 = r * r;
    const S3: f32 = f32::from_bits(0x3E2A_AAAB); // 1/6
    const S5: f32 = f32::from_bits(0x3C08_8889); // 1/120
    const S7: f32 = f32::from_bits(0x3950_0D01); // 1/5040
                                                 // sa=r2·S7; sb=S5−sa; sc=r2·sb; sd=S3−sc; se=r2·sd; sf=1−se; sp=r·sf.
    let sa = r2 * S7;
    let sb = S5 - sa;
    let sc = r2 * sb;
    let sd = S3 - sc;
    let se = r2 * sd;
    let sf = 1.0f32 - se;
    r * sf
}
fn cos_poly(r: f32) -> f32 {
    let r2 = r * r;
    const K2: f32 = f32::from_bits(0x3F00_0000); // 1/2
    const K4: f32 = f32::from_bits(0x3D2A_AAAB); // 1/24
    const K6: f32 = f32::from_bits(0x3AB6_0B61); // 1/720
    const K8: f32 = f32::from_bits(0x37D0_0D01); // 1/40320
    let ca = r2 * K8;
    let cb = K6 - ca;
    let cc = r2 * cb;
    let cd = K4 - cc;
    let ce = r2 * cd;
    let cf = K2 - ce;
    let cg = r2 * cf;
    1.0f32 - cg
}

/// `sin(x)`, f32, cu reducere de interval la π/2. Clasa T.
pub fn sin_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::from_bits(0x7FC0_0000);
    }
    let (q, r) = trig_reduce(x);
    match q {
        0 => sin_poly(r),
        1 => cos_poly(r),
        2 => -sin_poly(r),
        _ => -cos_poly(r),
    }
}

/// `cos(x)`, f32, cu reducere de interval la π/2. Clasa T.
pub fn cos_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::from_bits(0x7FC0_0000);
    }
    let (q, r) = trig_reduce(x);
    match q {
        0 => cos_poly(r),
        1 => -sin_poly(r),
        2 => -cos_poly(r),
        _ => sin_poly(r),
    }
}

/// `pow(a,b) = exp(b·log(a))`, f32, pentru `a>0`. Clasa T. Cazuri speciale ONNX
/// uzuale: `a==0 → 0` (b>0), `b==0 → 1`.
pub fn pow_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    if b == 0.0 {
        return 1.0;
    }
    if a == 0.0 {
        return 0.0;
    }
    if a < 0.0 {
        // pow cu bază negativă: NaN în v0.1 (ar cere exponent întreg).
        return f32::from_bits(0x7FC0_0000);
    }
    exp_f32(b * log_f32(a))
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

    #[test]
    fn log_matches_within_tol() {
        let mut max = 0.0f64;
        let mut x = 0.01f32;
        while x <= 1000.0 {
            let got = log_f32(x);
            let want = (x as f64).ln();
            let rel = (got as f64 - want).abs() / want.abs().max(1e-6);
            max = max.max(rel);
            x *= 1.07;
        }
        assert!(max < 1e-4, "log max rel err {max:e}");
    }

    #[test]
    fn sqrt_matches_within_tol() {
        let mut max = 0.0f64;
        let mut x = 0.0f32;
        while x <= 10000.0 {
            let got = sqrt_f32(x);
            let want = (x as f64).sqrt();
            let rel = if want == 0.0 {
                got as f64
            } else {
                (got as f64 - want).abs() / want
            };
            max = max.max(rel);
            x += 1.3;
        }
        assert!(max < 1e-6, "sqrt max rel err {max:e}");
    }

    #[test]
    fn erf_matches_within_tol() {
        let mut max = 0.0f64;
        let mut x = -4.0f32;
        while x <= 4.0 {
            let got = erf_f32(x);
            let want = libm_erf(x as f64);
            max = max.max((got as f64 - want).abs());
            x += 0.01;
        }
        assert!(max < 5e-6, "erf max abs err {max:e}");
    }

    #[test]
    fn sin_cos_match_within_tol() {
        let mut max = 0.0f64;
        let mut x = -20.0f32;
        while x <= 20.0 {
            let ms = sin_f32(x) as f64;
            let mc = cos_f32(x) as f64;
            max = max.max((ms - (x as f64).sin()).abs());
            max = max.max((mc - (x as f64).cos()).abs());
            x += 0.011;
        }
        assert!(max < 1e-5, "sin/cos max abs err {max:e}");
    }

    #[test]
    fn pow_matches_within_tol() {
        let mut max = 0.0f64;
        for &a in &[0.5f32, 1.0, 2.0, 3.7, 10.0] {
            for &b in &[0.0f32, 1.0, 2.0, 0.5, -1.0, 3.0] {
                let got = pow_f32(a, b) as f64;
                let want = (a as f64).powf(b as f64);
                let rel = (got - want).abs() / want.abs().max(1e-6);
                max = max.max(rel);
            }
        }
        assert!(max < 1e-3, "pow max rel err {max:e}");
    }

    // erf de referință (serie) pentru test — nu e în std.
    fn libm_erf(x: f64) -> f64 {
        // Abramowitz-Stegun în f64 (ref independent de implementarea f32).
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
        s * (1.0 - poly * (-ax * ax).exp())
    }
}
