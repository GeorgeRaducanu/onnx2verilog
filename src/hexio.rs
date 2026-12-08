//! Citire/scriere fișiere `.hex` (plan §4, §11): un cuvânt per linie, biți bruți
//! ai dtype-ului, numărul de cifre din tabel, fără prefix.

use crate::dtype::DType;
use crate::error::{Error, Result};

/// Transformă octeți bruți little-endian (numel elemente) în linii hex.
///
/// Fiecare element devine un cuvânt de `dtype.hex_digits()` cifre, big-endian
/// ca text (cifra cea mai semnificativă prima), cum cere `$readmemh`.
pub fn bytes_to_hex_lines(raw: &[u8], dtype: DType) -> Result<Vec<String>> {
    let bpe = dtype.bytes();
    if !raw.len().is_multiple_of(bpe) {
        return Err(Error::Graph(format!(
            "lungimea datelor {} nu e multiplu de {} octeți/element",
            raw.len(),
            bpe
        )));
    }
    let digits = dtype.hex_digits() as usize;
    let mut out = Vec::with_capacity(raw.len() / bpe);
    for chunk in raw.chunks(bpe) {
        // chunk e little-endian; construim valoarea u64 (bpe ≤ 8).
        let mut val: u64 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            val |= u64::from(b) << (8 * i);
        }
        out.push(format!("{val:0width$x}", width = digits));
    }
    Ok(out)
}

/// Inversul: linii hex -> octeți bruți little-endian.
pub fn hex_lines_to_bytes(lines: &[&str], dtype: DType) -> Result<Vec<u8>> {
    let bpe = dtype.bytes();
    let mut out = Vec::with_capacity(lines.len() * bpe);
    for line in lines {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let val = u64::from_str_radix(s, 16)
            .map_err(|e| Error::Graph(format!("linie hex invalidă {s:?}: {e}")))?;
        out.extend_from_slice(&val.to_le_bytes()[..bpe]);
    }
    Ok(out)
}

/// Scrie liniile hex într-un fișier (o linie per cuvânt).
pub fn write_hex_file(path: &std::path::Path, lines: &[String]) -> Result<()> {
    let mut s = String::with_capacity(lines.iter().map(|l| l.len() + 1).sum());
    for l in lines {
        s.push_str(l);
        s.push('\n');
    }
    std::fs::write(path, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i32_roundtrip() {
        // -1 i32 => octeți LE ff ff ff ff => hex "ffffffff"
        let raw = (-1i32).to_le_bytes().to_vec();
        let lines = bytes_to_hex_lines(&raw, DType::I32).unwrap();
        assert_eq!(lines, vec!["ffffffff"]);
        let back = hex_lines_to_bytes(&["ffffffff"], DType::I32).unwrap();
        assert_eq!(back, raw);
    }

    #[test]
    fn i32_positive() {
        let raw = 258i32.to_le_bytes().to_vec(); // 0x00000102
        let lines = bytes_to_hex_lines(&raw, DType::I32).unwrap();
        assert_eq!(lines, vec!["00000102"]);
    }
}
