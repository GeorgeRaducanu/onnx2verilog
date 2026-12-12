//! Registrul de template-uri (plan §7): citește manifestele din `templates/ops/`
//! și alege template-ul pentru un nod după op + signatura de dtype-uri.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ir::{Graph, Node};

/// Clasa de verificare a unui operator (plan §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpClass {
    /// Exact.
    E,
    /// Depinde de ordine (reduceri).
    R,
    /// Transcendentale.
    T,
}

impl OpClass {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "E" => OpClass::E,
            "R" => OpClass::R,
            "T" => OpClass::T,
            other => {
                return Err(Error::Graph(format!(
                    "clasă necunoscută în manifest: {other:?}"
                )))
            }
        })
    }
}

/// Starea unui template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ready,
    Stub,
}

/// Numărul de intrări declarat de un template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inputs {
    /// Un număr fix de intrări.
    Fixed(usize),
    /// Număr variabil (Sum/Concat/Max/Min variadici). Emitterul leagă toate
    /// intrările non-vide ale nodului.
    Variadic,
}

impl Inputs {
    /// Numărul minim de intrări de legat (pentru fixed = valoarea; variadic = 0).
    pub fn min_count(&self) -> usize {
        match self {
            Inputs::Fixed(n) => *n,
            Inputs::Variadic => 0,
        }
    }

    /// Dacă e variadic.
    pub fn is_variadic(&self) -> bool {
        matches!(self, Inputs::Variadic)
    }
}

/// Un template înregistrat, descris de manifest.toml.
#[derive(Debug, Clone)]
pub struct Template {
    pub op: String,
    /// Signatura, ex. "f32,f32->f32".
    pub sig: String,
    pub module: String,
    pub deps: Vec<String>,
    pub inputs: Inputs,
    /// Numărul de ieșiri (implicit 1). Multi-output (M5e): portul 0 e `out_*`,
    /// restul `out1_*`, `out2_*`.
    pub outputs: usize,
    pub params: Vec<String>,
    pub class: OpClass,
    pub acc: Option<String>,
    pub opset: (i64, i64),
    pub special: bool,
    pub status: Status,
    /// Directorul template-ului (pentru a găsi op.v).
    pub dir: PathBuf,
}

impl Template {
    /// Calea către fișierul op.v.
    pub fn verilog_path(&self) -> PathBuf {
        self.dir.join("op.v")
    }

    /// Rădăcina `templates/` (dir = templates/ops/<Op>/<sig>, deci 3 nivele sus).
    pub fn templates_root(&self) -> PathBuf {
        self.dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| self.dir.clone())
    }
}

/// Registrul complet.
#[derive(Debug, Default)]
pub struct Registry {
    /// Cheie: (op, sig) -> template.
    templates: BTreeMap<(String, String), Template>,
}

impl Registry {
    /// Citește toate manifestele din `<root>/ops/<Op>/<sig>/manifest.toml`.
    pub fn load(root: &Path) -> Result<Self> {
        let mut reg = Registry::default();
        let ops_dir = root.join("ops");
        if !ops_dir.is_dir() {
            return Ok(reg); // registru gol (ex. înainte de M0c)
        }
        for op_entry in read_dir_sorted(&ops_dir)? {
            if !op_entry.is_dir() {
                continue;
            }
            for sig_entry in read_dir_sorted(&op_entry)? {
                let manifest = sig_entry.join("manifest.toml");
                if manifest.is_file() {
                    let t = parse_manifest(&manifest, &sig_entry)?;
                    reg.templates.insert((t.op.clone(), t.sig.clone()), t);
                }
            }
        }
        Ok(reg)
    }

    /// Caută un template potrivit pentru un nod, după op și signatura de dtype-uri.
    ///
    /// Signatura cerută se construiește din dtype-urile intrărilor și ieșirii.
    /// Căutarea are două etape:
    ///   1. potrivire exactă `(op, sig)` — comportamentul M0–M4 (un template per
    ///      combinație de dtype-uri, ex. `o2v_ew_binary`);
    ///   2. rezervă `(op, "*")` — un template **dtype-polimorf** (M6): un singur
    ///      modul (ex. `o2v_indexmap_copy`) servește orice dtype și orice aritate
    ///      (Transpose/Concat/Gather/...), fiindcă nu face aritmetică, doar mută
    ///      octeți. Evită sutele de manifeste subțiri per dtype.
    pub fn find(&self, graph: &Graph, node: &Node) -> Option<&Template> {
        if let Some(sig) = node_signature(graph, node) {
            if let Some(t) = self.templates.get(&(node.op_type.clone(), sig)) {
                return Some(t);
            }
        }
        // Rezervă dtype-polimorfă.
        self.templates.get(&(node.op_type.clone(), "*".to_string()))
    }

    /// Signatura de dtype-uri a unui nod (pentru raportare), ex. "i32,i32->i32".
    pub fn node_sig_string(&self, graph: &Graph, node: &Node) -> String {
        node_signature(graph, node).unwrap_or_else(|| "?".into())
    }

    /// Toate template-urile, sortate.
    pub fn all(&self) -> impl Iterator<Item = &Template> {
        self.templates.values()
    }
}

/// Construiește signatura "in0,in1->out" din dtype-urile tensorilor.
fn node_signature(graph: &Graph, node: &Node) -> Option<String> {
    let dt = |name: &str| -> Option<DType> {
        if name.is_empty() {
            None
        } else {
            graph.tensors.get(name).map(|t| t.dtype)
        }
    };
    let ins: Vec<&str> = node
        .inputs
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_str())
        .collect();
    let mut in_names = Vec::new();
    for i in &ins {
        in_names.push(dt(i)?.name());
    }
    let out = node.outputs.first()?;
    let out_name = dt(out)?.name();
    Some(format!("{}->{}", in_names.join(","), out_name))
}

fn read_dir_sorted(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    v.sort();
    Ok(v)
}

fn parse_manifest(path: &Path, dir: &Path) -> Result<Template> {
    let text = std::fs::read_to_string(path)?;
    let value: toml::Value = text
        .parse()
        .map_err(|e| Error::Graph(format!("manifest {path:?}: {e}")))?;
    let tbl = value
        .as_table()
        .ok_or_else(|| Error::Graph(format!("manifest {path:?} nu e tabel")))?;

    let get_str = |key: &str| -> Result<String> {
        tbl.get(key)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| {
                Error::Graph(format!("manifest {path:?}: lipsește câmpul string {key:?}"))
            })
    };

    let string_array = |key: &str| -> Vec<String> {
        tbl.get(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };

    let opset = {
        let a = tbl
            .get("opset")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Graph(format!("manifest {path:?}: lipsește opset [lo,hi]")))?;
        let lo = a
            .first()
            .and_then(|v| v.as_integer())
            .ok_or_else(|| Error::Graph(format!("manifest {path:?}: opset[0] invalid")))?;
        let hi = a
            .get(1)
            .and_then(|v| v.as_integer())
            .ok_or_else(|| Error::Graph(format!("manifest {path:?}: opset[1] invalid")))?;
        (lo, hi)
    };

    let status = match get_str("status")?.as_str() {
        "ready" => Status::Ready,
        "stub" => Status::Stub,
        other => {
            return Err(Error::Graph(format!(
                "manifest {path:?}: status necunoscut {other:?}"
            )))
        }
    };

    // `inputs`: întreg fix sau șirul "variadic" (M5e).
    let inputs = match tbl.get("inputs") {
        Some(toml::Value::Integer(n)) => Inputs::Fixed(*n as usize),
        Some(toml::Value::String(s)) if s == "variadic" => Inputs::Variadic,
        Some(other) => {
            return Err(Error::Graph(format!(
                "manifest {path:?}: `inputs` trebuie întreg sau \"variadic\", am {other:?}"
            )))
        }
        None => {
            return Err(Error::Graph(format!(
                "manifest {path:?}: lipsește câmpul `inputs`"
            )))
        }
    };

    // `outputs`: implicit 1.
    let outputs = tbl
        .get("outputs")
        .and_then(|v| v.as_integer())
        .map(|n| n as usize)
        .unwrap_or(1);

    Ok(Template {
        op: get_str("op")?,
        sig: get_str("sig")?,
        module: get_str("module")?,
        deps: string_array("deps"),
        inputs,
        outputs,
        params: string_array("params"),
        class: OpClass::parse(&get_str("class")?)?,
        acc: tbl.get("acc").and_then(|v| v.as_str()).map(String::from),
        opset,
        special: tbl
            .get("special")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        status,
        dir: dir.to_path_buf(),
    })
}
