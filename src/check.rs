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
        // Normalizează: compară valorile numerice (ignoră zerourile din față).
        let nx = u64::from_str_radix(x, 16).unwrap_or(u64::MAX);
        let ny = u64::from_str_radix(y, 16).unwrap_or(u64::MAX - 1);
        if nx != ny {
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
/// și ref vs oracol (vec_exp.hex), exact pentru clasa E (M0).
pub fn check_dir(out_dir: &Path) -> Result<(CheckResult, CheckResult)> {
    let sim = out_dir.join("sim_out.hex");
    let vref = out_dir.join("vec_ref.hex");
    let vexp = out_dir.join("vec_exp.hex");

    let rtl_vs_ref = compare_exact(&sim, &vref)?;
    // ref vs oracol: pentru M0 (clasa E) comparație exactă.
    let ref_vs_exp = compare_exact(&vref, &vexp)?;
    Ok((rtl_vs_ref, ref_vs_exp))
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
