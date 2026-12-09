//! Verificarea rezultatelor (plan §9): RTL vs `vec_ref.hex` (exact) și `ref` vs
//! `vec_exp.hex` (conform clasei). Raportează primul caz divergent și eroarea max.

use std::path::Path;

use crate::error::{Error, Result};

/// Rezultatul unei comparații.
#[derive(Debug)]
pub struct CheckResult {
    pub total: usize,
    pub mismatches: usize,
    /// Primul index care diverge (dacă există).
    pub first_diff: Option<usize>,
}

impl CheckResult {
    pub fn ok(&self) -> bool {
        self.mismatches == 0
    }
}

/// Citește liniile non-goale ale unui fișier hex.
fn read_hex_lines(path: &Path) -> Result<Vec<String>> {
    let text =
        std::fs::read_to_string(path).map_err(|e| Error::Graph(format!("citire {path:?}: {e}")))?;
    Ok(text
        .lines()
        .map(|l| l.trim())
        // $writememh poate emite linii de comentariu "// 0x..."
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .map(|l| l.to_string())
        .collect())
}

/// Compară bit-exact două fișiere hex (clasa E, sau RTL vs ref pentru orice clasă).
pub fn compare_exact(a: &Path, b: &Path) -> Result<CheckResult> {
    let la = read_hex_lines(a)?;
    let lb = read_hex_lines(b)?;
    if la.len() != lb.len() {
        return Err(Error::Graph(format!(
            "lungimi diferite: {a:?} are {} linii, {b:?} are {}",
            la.len(),
            lb.len()
        )));
    }
    let mut mismatches = 0;
    let mut first_diff = None;
    for (i, (x, y)) in la.iter().zip(lb.iter()).enumerate() {
        // Compară valorile pe 64 de biți. Parse eșuat (ex. "xxxx" din X în sim)
        // => nepotrivire explicită, nu coliziune de santinele.
        let nx = u64::from_str_radix(x, 16).ok();
        let ny = u64::from_str_radix(y, 16).ok();
        let eq = matches!((nx, ny), (Some(a), Some(b)) if a == b);
        if !eq {
            mismatches += 1;
            if first_diff.is_none() {
                first_diff = Some(i);
            }
        }
    }
    Ok(CheckResult {
        total: la.len(),
        mismatches,
        first_diff,
    })
}

/// Verifică un director `out/`: RTL (sim_out.hex) vs ref (vec_ref.hex), exact,
/// și ref vs oracol (vec_exp.hex), după clasa fiecărei ieșiri (din outmeta.json).
pub fn check_dir(out_dir: &Path) -> Result<(CheckResult, CheckResult)> {
    let sim = out_dir.join("sim_out.hex");
    let vref = out_dir.join("vec_ref.hex");
    let vexp = out_dir.join("vec_exp.hex");

    // RTL vs ref: întotdeauna bit-exact (regula de aur).
    let rtl_vs_ref = compare_exact(&sim, &vref)?;

    // ref vs oracol: după clasă și dtype (din outmeta.json dacă există).
    let ref_vs_exp = match std::fs::read_to_string(out_dir.join("outmeta.json")) {
        Ok(meta) => compare_oracle(&vref, &vexp, &parse_outmeta(&meta)?)?,
        // Compatibil M0/M1 (fără outmeta): comparație exactă.
        Err(_) => compare_exact(&vref, &vexp)?,
    };
    Ok((rtl_vs_ref, ref_vs_exp))
}

/// Descriptorul unei ieșiri pentru comparația ref vs oracol.
#[derive(Debug, Clone)]
struct OutMeta {
    dtype: String,
    numel: usize,
    class: String,
}

/// Parse minimal al `outmeta.json` (în ordinea ieșirilor de graf).
fn parse_outmeta(text: &str) -> Result<Vec<OutMeta>> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(p) = text[i..].find("\"dtype\":\"") {
        let ds = i + p + "\"dtype\":\"".len();
        let de = text[ds..]
            .find('"')
            .ok_or_else(|| Error::Graph("outmeta.json: dtype neterminat".into()))?;
        let dtype = text[ds..ds + de].to_string();
        let rest = &text[ds + de..];
        let np = rest
            .find("\"numel\":")
            .ok_or_else(|| Error::Graph("outmeta.json: lipsește numel".into()))?;
        let ns = np + "\"numel\":".len();
        let nb = &rest.as_bytes()[ns..];
        let mut j = 0;
        while j < nb.len() && nb[j].is_ascii_digit() {
            j += 1;
        }
        let numel: usize = rest[ns..ns + j]
            .parse()
            .map_err(|e| Error::Graph(format!("outmeta.json numel invalid: {e}")))?;
        let cp = rest
            .find("\"class\":\"")
            .ok_or_else(|| Error::Graph("outmeta.json: lipsește class".into()))?;
        let cs = cp + "\"class\":\"".len();
        let ce = rest[cs..]
            .find('"')
            .ok_or_else(|| Error::Graph("outmeta.json: class neterminat".into()))?;
        let class = rest[cs..cs + ce].to_string();
        out.push(OutMeta {
            dtype,
            numel,
            class,
        });
        i = ds + de + cs + ce;
    }
    Ok(out)
}

/// Compară ref vs oracol folosind descriptorul de ieșiri. Pentru fiecare caz,
/// fiecare ieșire ocupă `numel` cuvinte, în ordinea din outmeta.
/// - float + clasa E: egal dacă NaN==NaN, ±0==±0, altfel biți identici.
/// - float + clasa R/T: egal în toleranța dtype-ului (sau NaN/±0).
/// - întreg: exact (clasa E) sau ±lsb (R/T).
fn compare_oracle(vref: &Path, vexp: &Path, meta: &[OutMeta]) -> Result<CheckResult> {
    let la = read_hex_lines(vref)?;
    let lb = read_hex_lines(vexp)?;
    if la.len() != lb.len() {
        return Err(Error::Graph(format!(
            "lungimi diferite ref/oracol: {} vs {}",
            la.len(),
            lb.len()
        )));
    }
    let per_case: usize = meta.iter().map(|m| m.numel).sum();
    if per_case == 0 {
        return compare_exact(vref, vexp);
    }
    if la.len() % per_case != 0 {
        return Err(Error::Graph(format!(
            "linii ref ({}) nu sunt multiplu de per_case ({})",
            la.len(),
            per_case
        )));
    }
    let n_cases = la.len() / per_case;

    let mut mismatches = 0usize;
    let mut first_diff = None;
    let mut idx = 0usize;
    for _case in 0..n_cases {
        for m in meta {
            for _ in 0..m.numel {
                let r = la[idx].as_str();
                let e = lb[idx].as_str();
                if !values_match(r, e, m) {
                    mismatches += 1;
                    if first_diff.is_none() {
                        first_diff = Some(idx);
                    }
                }
                idx += 1;
            }
        }
    }
    Ok(CheckResult {
        total: la.len(),
        mismatches,
        first_diff,
    })
}

/// Toleranța (rtol, atol) per dtype float și clasă (oglindă a tolerances.toml).
/// Clasa R/T folosește o toleranță relativă mai largă (reduceri: ordinea de
/// acumulare a oracolului diferă de `ref`).
fn float_tol(dtype: &str, class_r: bool) -> (f64, f64) {
    match (dtype, class_r) {
        ("f64", false) => (1e-12, 1e-14),
        ("f64", true) => (1e-11, 1e-14),
        ("f32", false) => (1e-5, 1e-6),
        ("f32", true) => (1e-4, 1e-6),
        ("f16", false) => (2e-3, 1e-4),
        ("f16", true) => (5e-3, 1e-4),
        ("bf16", false) => (2e-2, 1e-3),
        ("bf16", true) => (5e-2, 1e-3),
        _ => (0.0, 0.0),
    }
}

/// Compară două cuvinte hex conform descriptorului unei ieșiri.
fn values_match(r: &str, e: &str, m: &OutMeta) -> bool {
    match m.dtype.as_str() {
        "f32" => f32_match(r, e, m.class == "E"),
        "f64" | "f16" | "bf16" => {
            // Nefolosit în M2 (doar f32), dar tratat pentru viitor: comparație
            // bit-exact (clasa E) sau egalitate numerică (R/T) — M3 le rafinează.
            let nr = u64::from_str_radix(r, 16).ok();
            let ne = u64::from_str_radix(e, 16).ok();
            matches!((nr, ne), (Some(a), Some(b)) if a == b)
        }
        // Întregi: exact pentru E; ±lsb pentru R/T.
        _ => {
            let nr = u64::from_str_radix(r, 16).ok();
            let ne = u64::from_str_radix(e, 16).ok();
            match (nr, ne) {
                (Some(a), Some(b)) => {
                    if m.class == "E" {
                        a == b
                    } else {
                        a == b || a.wrapping_sub(b) == 1 || b.wrapping_sub(a) == 1
                    }
                }
                _ => false,
            }
        }
    }
}

/// Compară două cuvinte hex f32 (8 cifre). Clasa E: NaN==NaN, ±0==±0, altfel biți
/// egali. Clasa R/T: în plus, egalitate numerică în toleranța f32.
fn f32_match(r: &str, e: &str, exact: bool) -> bool {
    let (br, be) = match (u32::from_str_radix(r, 16), u32::from_str_radix(e, 16)) {
        (Ok(a), Ok(b)) => (a, b),
        _ => return false,
    };
    let fr = f32::from_bits(br);
    let fe = f32::from_bits(be);
    if fr.is_nan() && fe.is_nan() {
        return true;
    }
    if fr.is_nan() != fe.is_nan() {
        return false;
    }
    if br == be {
        return true;
    }
    // ±0 == ±0.
    if fr == 0.0 && fe == 0.0 {
        return true;
    }
    if exact {
        // Clasa E: doar egalitate exactă de biți (deja verificată) sau ±0/NaN.
        return false;
    }
    // Clasa R/T: toleranță mai largă (reduceri).
    let (rtol, atol) = float_tol("f32", true);
    let (a, b) = (fr as f64, fe as f64);
    if a.is_infinite() || b.is_infinite() {
        return a == b;
    }
    (a - b).abs() <= atol + rtol * b.abs()
}

/// Rezultatul comparației per-nod.
#[derive(Debug)]
pub struct PerNodeResult {
    pub total: usize,
    pub mismatches: usize,
    pub first_bad_node: Option<String>,
    pub first_bad_case: Option<usize>,
}

impl PerNodeResult {
    pub fn ok(&self) -> bool {
        self.mismatches == 0
    }
}

/// Compară per-nod RTL vs ref folosind pernode_ref.hex / sim_pernode.hex și
/// descriptorul pernode.json (compile --dump-all). Raportează primul nod divergent.
pub fn check_per_node(out_dir: &Path) -> Result<PerNodeResult> {
    let descr_text = std::fs::read_to_string(out_dir.join("pernode.json"))
        .map_err(|e| Error::Graph(format!("lipsă pernode.json (compile --dump-all?): {e}")))?;
    // Parse minimal: extrage numele nodurilor și numel-urile în ordine.
    let nodes = parse_pernode(&descr_text)?;
    let n_cases = parse_cases(&descr_text)?;

    let refl = read_hex_lines(&out_dir.join("pernode_ref.hex"))?;
    let siml = read_hex_lines(&out_dir.join("sim_pernode.hex"))?;

    let per_case: usize = nodes.iter().map(|(_, numel)| numel).sum();
    let expected = per_case * n_cases;
    if refl.len() != expected {
        return Err(Error::Graph(format!(
            "pernode_ref.hex are {} linii, aștept {}",
            refl.len(),
            expected
        )));
    }

    let mut total = 0usize;
    let mut mismatches = 0usize;
    let mut first_bad_node = None;
    let mut first_bad_case = None;

    let mut idx = 0usize;
    for case in 0..n_cases {
        for (name, numel) in &nodes {
            for _ in 0..*numel {
                total += 1;
                let r = refl.get(idx).map(|s| s.as_str()).unwrap_or("");
                let v = siml.get(idx).map(|s| s.as_str()).unwrap_or("");
                let nr = u64::from_str_radix(r, 16).ok();
                let nv = u64::from_str_radix(v, 16).ok();
                let eq = matches!((nr, nv), (Some(a), Some(b)) if a == b);
                if !eq {
                    mismatches += 1;
                    if first_bad_node.is_none() {
                        first_bad_node = Some(name.clone());
                        first_bad_case = Some(case);
                    }
                }
                idx += 1;
            }
        }
    }

    Ok(PerNodeResult {
        total,
        mismatches,
        first_bad_node,
        first_bad_case,
    })
}

/// Parse minimal al listei de noduri din pernode.json: (nume, numel) în ordine.
fn parse_pernode(text: &str) -> Result<Vec<(String, usize)>> {
    let mut out = Vec::new();
    // Caută fiecare "node":"..." urmat de "numel":N.
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(p) = text[i..].find("\"node\":\"") {
        let start = i + p + "\"node\":\"".len();
        let end = text[start..]
            .find('"')
            .ok_or_else(|| Error::Graph("pernode.json: nume de nod neterminat".into()))?;
        let name = text[start..start + end].to_string();
        // găsește "numel": după acest nod
        let after = start + end;
        let np = text[after..]
            .find("\"numel\":")
            .ok_or_else(|| Error::Graph("pernode.json: lipsește numel".into()))?;
        let num_start = after + np + "\"numel\":".len();
        let mut j = num_start;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        let numel: usize = text[num_start..j]
            .parse()
            .map_err(|e| Error::Graph(format!("pernode.json numel invalid: {e}")))?;
        out.push((name, numel));
        i = j;
    }
    Ok(out)
}

fn parse_cases(text: &str) -> Result<usize> {
    let p = text
        .find("\"cases\":")
        .ok_or_else(|| Error::Graph("pernode.json: lipsește cases".into()))?;
    let start = p + "\"cases\":".len();
    let bytes = text.as_bytes();
    let mut j = start;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    text[start..j]
        .parse()
        .map_err(|e| Error::Graph(format!("pernode.json cases invalid: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(tag: &str, lines: &[&str]) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("o2v_check_{}_{tag}.hex", std::process::id()));
        let mut f = std::fs::File::create(&p).unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
        p
    }

    #[test]
    fn exact_match_ignores_leading_zeros() {
        let a = tmp("a1", &["0000000a", "ffffffff"]);
        let b = tmp("b1", &["a", "ffffffff"]);
        let r = compare_exact(&a, &b).unwrap();
        assert!(r.ok());
        assert_eq!(r.total, 2);
    }

    #[test]
    fn detects_first_diff() {
        let a = tmp("a2", &["01", "02", "03"]);
        let b = tmp("b2", &["01", "09", "03"]);
        let r = compare_exact(&a, &b).unwrap();
        assert_eq!(r.mismatches, 1);
        assert_eq!(r.first_diff, Some(1));
    }
}
