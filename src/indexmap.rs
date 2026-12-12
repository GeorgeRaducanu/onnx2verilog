//! Hărți de indici pentru operatorii de mișcare de date (plan v5 M6).
//!
//! Ideea M6: operatorii fără aritmetică sunt toți „copiază elementul de la
//! adresa `f(i)`". Un singur template Verilog (`o2v_indexmap_copy`) citește o
//! hartă de indici dintr-un ROM privat și, pentru fiecare element de ieșire `k`,
//! scrie `out[k] = in[map[k]]`. Harta se calculează aici, în Rust, câte un
//! furnizor per operator.
//!
//! Valoarea sentinelă `map[k] == numel_in` înseamnă „scrie constanta de
//! umplere" (`pad_value_bits`), folosită de `Pad` în mod `constant`. Pentru
//! operatorii pur-permutare (Transpose/Slice/Tile/Expand) sentinela nu apare.

use crate::error::{Error, Result};
use crate::ir::{Attribute, Graph, Node};
use crate::params::pad4;

/// O hartă de indici statică (cunoscută la compilare) pentru un nod.
#[derive(Debug, Clone)]
pub struct IndexMap {
    /// `map[k]` = indicele plat al sursei pentru elementul de ieșire `k`,
    /// sau `numel_in` (sentinelă) pentru „scrie `pad_value_bits`".
    pub map: Vec<u32>,
    /// Numărul de elemente al intrării de date (= valoarea sentinelă).
    pub numel_in: usize,
    /// Biții constantei de umplere (Pad constant); 0 dacă nu se folosește.
    pub pad_value_bits: u64,
    /// Dacă harta folosește sentinela (are nevoie de `pad_value_bits`).
    pub has_pad: bool,
}

impl IndexMap {
    fn pure(map: Vec<u32>, numel_in: usize) -> Self {
        IndexMap {
            map,
            numel_in,
            pad_value_bits: 0,
            has_pad: false,
        }
    }
}

/// Dacă operatorul e un index-map cu hartă STATICĂ (ROM privat). Gather cu
/// indici din date (runtime) NU e aici — acela citește indicii dintr-un tensor.
pub fn is_static_indexmap(op: &str) -> bool {
    matches!(op, "Transpose" | "Tile" | "Expand" | "Slice" | "Pad")
}

/// Calculează harta statică a unui nod. `Ok(None)` = operatorul nu e un
/// index-map static (tiparul nu e acoperit încă → se va trata altfel).
pub fn static_map(graph: &Graph, node: &Node) -> Result<Option<IndexMap>> {
    match node.op_type.as_str() {
        "Transpose" => transpose(graph, node).map(Some),
        "Tile" => tile(graph, node).map(Some),
        "Expand" => expand(graph, node).map(Some),
        "Slice" => slice(graph, node).map(Some),
        "Pad" => pad(graph, node).map(Some),
        _ => Ok(None),
    }
}

/// Coordonatele row-major ale indicelui plat `k` în `shape` (rank ≤ 4).
fn coords_of(k: usize, shape: &[usize]) -> Vec<usize> {
    let rank = shape.len();
    let mut c = vec![0usize; rank];
    let mut rem = k;
    for ax in (0..rank).rev() {
        let d = shape[ax].max(1);
        c[ax] = rem % d;
        rem /= d;
    }
    c
}

/// Indicele plat row-major al coordonatelor `c` în `shape`.
fn flat_of(c: &[usize], shape: &[usize]) -> usize {
    let mut idx = 0usize;
    for (ci, &d) in c.iter().zip(shape.iter()) {
        idx = idx * d + ci;
    }
    idx
}

fn in_out<'a>(graph: &'a Graph, node: &'a Node) -> Result<(&'a [usize], &'a [usize])> {
    let data = node
        .inputs
        .first()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Graph(format!("{}: fără intrare de date", node.op_type)))?;
    let out = node
        .outputs
        .first()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Graph(format!("{}: fără ieșire", node.op_type)))?;
    let i = graph
        .tensors
        .get(data)
        .ok_or_else(|| Error::Graph(format!("{}: tensor intrare necunoscut", node.op_type)))?;
    let o = graph
        .tensors
        .get(out)
        .ok_or_else(|| Error::Graph(format!("{}: tensor ieșire necunoscut", node.op_type)))?;
    Ok((&i.shape, &o.shape))
}

/// `Transpose`: `perm` permută axele. out[k] = in[perm_inv aplicat].
fn transpose(graph: &Graph, node: &Node) -> Result<IndexMap> {
    let (in_shape, out_shape) = in_out(graph, node)?;
    let rank = in_shape.len();
    // perm implicit = inversarea axelor.
    let perm: Vec<usize> = match node.attributes.get("perm") {
        Some(Attribute::Ints(v)) => v.iter().map(|&x| x as usize).collect(),
        _ => (0..rank).rev().collect(),
    };
    if perm.len() != rank {
        return Err(Error::Graph(format!(
            "Transpose {}: perm are {} axe, tensorul are {rank}",
            node.name,
            perm.len()
        )));
    }
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut map = Vec::with_capacity(out_numel);
    for k in 0..out_numel {
        // Coordonate de ieșire; axa de ieșire `a` = axa de intrare `perm[a]`.
        let oc = coords_of(k, out_shape);
        let mut ic = vec![0usize; rank];
        for a in 0..rank {
            ic[perm[a]] = oc[a];
        }
        map.push(flat_of(&ic, in_shape) as u32);
    }
    let numel_in: usize = in_shape.iter().product::<usize>().max(1);
    Ok(IndexMap::pure(map, numel_in))
}

/// `Tile`: repetă intrarea de `repeats[ax]` ori pe fiecare axă. out[k] = in[k mod dims].
fn tile(graph: &Graph, node: &Node) -> Result<IndexMap> {
    let (in_shape, out_shape) = in_out(graph, node)?;
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut map = Vec::with_capacity(out_numel);
    for k in 0..out_numel {
        let oc = coords_of(k, out_shape);
        let ic: Vec<usize> = oc
            .iter()
            .zip(in_shape.iter())
            .map(|(&c, &d)| c % d.max(1))
            .collect();
        map.push(flat_of(&ic, in_shape) as u32);
    }
    let numel_in: usize = in_shape.iter().product::<usize>().max(1);
    Ok(IndexMap::pure(map, numel_in))
}

/// `Expand`: broadcast la o formă mai mare. out[k] = in[coord cu 0 pe axele de dim 1].
fn expand(graph: &Graph, node: &Node) -> Result<IndexMap> {
    let (in_shape, out_shape) = in_out(graph, node)?;
    // Aliniere la dreapta (broadcast numpy).
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let in4 = pad4(in_shape);
    let out4 = pad4(out_shape);
    let mut map = Vec::with_capacity(out_numel);
    for k in 0..out_numel {
        let oc = coords_of(k, &out4);
        let mut ic = [0usize; 4];
        for ax in 0..4 {
            ic[ax] = if in4[ax] == 1 { 0 } else { oc[ax] };
        }
        map.push(flat_of(&ic, &in4) as u32);
    }
    let numel_in: usize = in_shape.iter().product::<usize>().max(1);
    Ok(IndexMap::pure(map, numel_in))
}

/// `Slice(data, starts, ends, axes?, steps?)`: intrările de indici trebuie să fie
/// inițializeri (constant folding le lasă așa). out[k] = in[start + k*step pe axă].
fn slice(graph: &Graph, node: &Node) -> Result<IndexMap> {
    let (in_shape, out_shape) = in_out(graph, node)?;
    let rank = in_shape.len();
    // Citește intrările de indici după poziția ORIGINALĂ (nu compactat): 1=starts,
    // 2=ends, 3=axes, 4=steps. Fiecare trebuie să fie inițializer.
    let read_vec = |pos: usize| -> Result<Option<Vec<i64>>> {
        match node.inputs.get(pos) {
            Some(name) if !name.is_empty() => {
                let init = graph.initializers.get(name).ok_or_else(|| {
                    Error::Graph(format!(
                        "Slice {}: intrarea {name:?} trebuie inițializer (constant)",
                        node.name
                    ))
                })?;
                Ok(Some(read_i64_raw(&init.raw, init.dtype)?))
            }
            _ => Ok(None),
        }
    };
    let starts = read_vec(1)?
        .ok_or_else(|| Error::Graph(format!("Slice {}: lipsește `starts`", node.name)))?;
    let _ends = read_vec(2)?
        .ok_or_else(|| Error::Graph(format!("Slice {}: lipsește `ends`", node.name)))?;
    let n = starts.len();
    let axes = read_vec(3)?.unwrap_or_else(|| (0..n as i64).collect());
    let steps = read_vec(4)?.unwrap_or_else(|| vec![1i64; n]);
    // ONNX cere starts/ends/axes/steps de aceeași lungime. Verificăm înainte de
    // a indexa cu `j` din iterarea pe `axes` (altfel panică pe index).
    if axes.len() != n || steps.len() != n {
        return Err(Error::Graph(format!(
            "Slice {}: starts/ends/axes/steps trebuie de aceeași lungime (starts={}, axes={}, steps={})",
            node.name,
            n,
            axes.len(),
            steps.len()
        )));
    }

    // Per axă: start normalizat și step (implicit 1 pe axele neatinse).
    let mut start_ax = vec![0i64; rank];
    let mut step_ax = vec![1i64; rank];
    for (j, &ax_raw) in axes.iter().enumerate() {
        let ax = if ax_raw < 0 {
            ax_raw + rank as i64
        } else {
            ax_raw
        } as usize;
        if ax >= rank {
            return Err(Error::Graph(format!(
                "Slice {}: axă {ax} invalidă",
                node.name
            )));
        }
        let dim = in_shape[ax] as i64;
        let step = steps[j];
        if step == 0 {
            return Err(Error::Graph(format!(
                "Slice {}: step 0 pe axa {ax}",
                node.name
            )));
        }
        // Normalizare start (clamp ca în ONNX).
        let mut s = starts[j];
        if s < 0 {
            s += dim;
        }
        s = s.clamp(0, dim.max(1) - if step > 0 { 1 } else { 0 });
        start_ax[ax] = s;
        step_ax[ax] = step;
    }

    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut map = Vec::with_capacity(out_numel);
    for k in 0..out_numel {
        let oc = coords_of(k, out_shape);
        let mut ic = vec![0usize; rank];
        for ax in 0..rank {
            let src = start_ax[ax] + oc[ax] as i64 * step_ax[ax];
            if src < 0 || src >= in_shape[ax] as i64 {
                return Err(Error::Graph(format!(
                    "Slice {}: index sursă {src} în afara dim {} pe axa {ax}",
                    node.name, in_shape[ax]
                )));
            }
            ic[ax] = src as usize;
        }
        map.push(flat_of(&ic, in_shape) as u32);
    }
    let numel_in: usize = in_shape.iter().product::<usize>().max(1);
    Ok(IndexMap::pure(map, numel_in))
}

/// `Pad(data, pads, constant_value?, axes?)` mod `constant`: out[k] = in[k-offset]
/// în regiunea originală, altfel sentinela (pad_value). `pads`/`axes` inițializeri.
fn pad(graph: &Graph, node: &Node) -> Result<IndexMap> {
    let (in_shape, out_shape) = in_out(graph, node)?;
    let rank = in_shape.len();
    let mode = match node.attributes.get("mode") {
        Some(Attribute::String(s)) => s.clone(),
        _ => "constant".to_string(),
    };
    if mode != "constant" {
        return Err(Error::Unsupported(format!(
            "Pad {}: mod {mode:?} (doar `constant` în prima iterație M6)",
            node.name
        )));
    }
    let read_init = |pos: usize| -> Result<Option<Vec<i64>>> {
        match node.inputs.get(pos) {
            Some(name) if !name.is_empty() => {
                let init = graph.initializers.get(name).ok_or_else(|| {
                    Error::Graph(format!("Pad {}: {name:?} trebuie inițializer", node.name))
                })?;
                Ok(Some(read_i64_raw(&init.raw, init.dtype)?))
            }
            _ => Ok(None),
        }
    };
    let pads =
        read_init(1)?.ok_or_else(|| Error::Graph(format!("Pad {}: lipsește `pads`", node.name)))?;
    let axes = read_init(3)?;
    // pads = [începuturi(rank), sfârșituri(rank)] pe toate axele, SAU doar pe `axes`.
    let mut begin = vec![0i64; rank];
    if let Some(ax) = &axes {
        // pads are 2*len(axes) intrări (begins apoi ends); folosim doar begins.
        if pads.len() < ax.len() {
            return Err(Error::Graph(format!(
                "Pad {}: `pads` are {} intrări, aștept ≥ {} (= len(axes))",
                node.name,
                pads.len(),
                ax.len()
            )));
        }
        for (j, &a_raw) in ax.iter().enumerate() {
            let a = if a_raw < 0 {
                a_raw + rank as i64
            } else {
                a_raw
            } as usize;
            if a >= rank {
                return Err(Error::Graph(format!("Pad {}: axă {a} invalidă", node.name)));
            }
            begin[a] = pads[j];
        }
    } else {
        // pads = [begins(rank), ends(rank)]: 2*rank intrări.
        if pads.len() < rank {
            return Err(Error::Graph(format!(
                "Pad {}: `pads` are {} intrări, aștept ≥ {} (= rank)",
                node.name,
                pads.len(),
                rank
            )));
        }
        begin[..rank].copy_from_slice(&pads[..rank]);
    }

    // Constanta de umplere (biți bruți ai dtype-ului de ieșire).
    let out_name = node
        .outputs
        .first()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Graph(format!("Pad {}: fără ieșire", node.name)))?;
    let out_dtype = graph
        .tensors
        .get(out_name)
        .ok_or_else(|| Error::Graph(format!("Pad {}: tensor ieșire necunoscut", node.name)))?
        .dtype;
    let pad_value_bits = match node.inputs.get(2) {
        Some(name) if !name.is_empty() => {
            let init = graph.initializers.get(name).ok_or_else(|| {
                Error::Graph(format!(
                    "Pad {}: constant_value trebuie inițializer",
                    node.name
                ))
            })?;
            le_bits(&init.raw, out_dtype.bytes())
        }
        _ => 0,
    };

    let numel_in: usize = in_shape.iter().product::<usize>().max(1);
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let mut map = Vec::with_capacity(out_numel);
    let mut used_pad = false;
    for k in 0..out_numel {
        let oc = coords_of(k, out_shape);
        let mut ic = vec![0usize; rank];
        let mut is_pad = false;
        for ax in 0..rank {
            let src = oc[ax] as i64 - begin[ax];
            if src < 0 || src >= in_shape[ax] as i64 {
                is_pad = true;
                break;
            }
            ic[ax] = src as usize;
        }
        if is_pad {
            used_pad = true;
            map.push(numel_in as u32); // sentinelă
        } else {
            map.push(flat_of(&ic, in_shape) as u32);
        }
    }
    Ok(IndexMap {
        map,
        numel_in,
        pad_value_bits,
        has_pad: used_pad,
    })
}

/// Citește octeți LE ca valoare u64 (≤ 8 octeți).
fn le_bits(raw: &[u8], bytes: usize) -> u64 {
    let mut v = 0u64;
    for (i, &b) in raw.iter().take(bytes).enumerate() {
        v |= u64::from(b) << (8 * i);
    }
    v
}

/// Citește un vector i64 din biți bruți (i64 sau i32).
fn read_i64_raw(raw: &[u8], dtype: crate::dtype::DType) -> Result<Vec<i64>> {
    use crate::dtype::DType;
    let mut out = Vec::new();
    match dtype {
        DType::I64 => {
            for c in raw.chunks(8) {
                if c.len() == 8 {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(c);
                    out.push(i64::from_le_bytes(b));
                }
            }
        }
        DType::I32 => {
            for c in raw.chunks(4) {
                if c.len() == 4 {
                    let mut b = [0u8; 4];
                    b.copy_from_slice(c);
                    out.push(i32::from_le_bytes(b) as i64);
                }
            }
        }
        other => {
            return Err(Error::Graph(format!(
                "index-map: tip indici {} nesuportat (i32/i64)",
                other.name()
            )))
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_2d() {
        // [2,3] perm [1,0] -> [3,2]. out[k] coord (r,c) <- in (c,r).
        // out flat 0..6: (0,0)(0,1)(1,0)(1,1)(2,0)(2,1) -> in flat
        // in [2,3] flat(i,j)=i*3+j. (0,0)->0 (0,1)->3 (1,0)->1 (1,1)->4 (2,0)->2 (2,1)->5
        assert_eq!(perm_map(&[2, 3], &[3, 2], &[1, 0]), vec![0, 3, 1, 4, 2, 5]);
    }

    fn perm_map(in_s: &[usize], out_s: &[usize], perm: &[usize]) -> Vec<u32> {
        let rank = in_s.len();
        let out_numel: usize = out_s.iter().product();
        let mut map = Vec::new();
        for k in 0..out_numel {
            let oc = coords_of(k, out_s);
            let mut ic = vec![0usize; rank];
            for a in 0..rank {
                ic[perm[a]] = oc[a];
            }
            map.push(flat_of(&ic, in_s) as u32);
        }
        map
    }
}
