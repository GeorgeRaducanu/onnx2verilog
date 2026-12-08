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
