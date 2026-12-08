//! Reprezentarea internă a grafului (plan §6): tensori, noduri, ordine topologică.

use std::collections::{HashMap, HashSet};

use crate::dtype::{DType, RANK_MAX};
use crate::error::{Error, Result};

/// Un tensor din graf: dtype, shape și proveniență.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub kind: TensorKind,
}

/// Proveniența unui tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorKind {
    /// Intrare a grafului (RAM, scrisă prin protocolul I/O).
    Input,
    /// Inițializer sau Constant (ROM cu `$readmemh`).
    Initializer,
    /// Ieșire a unui nod (RAM intermediară).
    Intermediate,
}

impl Tensor {
    /// Numărul de elemente (produsul shape-ului; scalar => 1).
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

/// Un nod al grafului.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: HashMap<String, Attribute>,
}

/// Valoarea unui atribut ONNX (doar tipurile necesare în v0.1).
#[derive(Debug, Clone)]
pub enum Attribute {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    String(String),
}

/// Datele brute ale unui inițializer (biții bruți ai dtype-ului, little-endian).
#[derive(Debug, Clone)]
pub struct InitializerData {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Octeți bruți, little-endian, în ordine row-major.
    pub raw: Vec<u8>,
}

/// Graful complet, gata pentru emitere.
#[derive(Debug)]
pub struct Graph {
    pub name: String,
    pub opset: i64,
    /// Toți tensorii, indexați după nume.
    pub tensors: HashMap<String, Tensor>,
    /// Datele inițializerilor, indexate după nume.
    pub initializers: HashMap<String, InitializerData>,
    /// Nodurile, în ordinea din model (ordinea topologică se calculează separat).
    pub nodes: Vec<Node>,
    /// Numele intrărilor grafului (fără inițializeri), în ordine.
    pub inputs: Vec<String>,
    /// Numele ieșirilor grafului, în ordine.
    pub outputs: Vec<String>,
}

impl Graph {
    /// Verifică rank-ul tuturor tensorilor față de RANK_MAX.
    pub fn check_ranks(&self) -> Result<()> {
        for t in self.tensors.values() {
            if t.rank() > RANK_MAX {
                return Err(Error::RankTooHigh {
                    name: t.name.clone(),
                    rank: t.rank(),
                    max: RANK_MAX,
                });
            }
        }
        Ok(())
    }

    /// Ordinea topologică a nodurilor (indici în `self.nodes`).
    ///
    /// Un nod e gata când toate intrările lui sunt produse: intrări de graf,
    /// inițializeri, sau ieșiri ale unor noduri deja plasate.
    pub fn topo_order(&self) -> Result<Vec<usize>> {
        // Ce producător are fiecare tensor (indicele nodului).
        let mut producer: HashMap<&str, usize> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            for o in &n.outputs {
                if !o.is_empty() {
                    producer.insert(o.as_str(), i);
                }
            }
        }

        // Tensori disponibili de la start.
        let mut ready: HashSet<&str> = HashSet::new();
        for name in &self.inputs {
            ready.insert(name.as_str());
        }
        for name in self.initializers.keys() {
            ready.insert(name.as_str());
        }

        let n = self.nodes.len();
        let mut placed = vec![false; n];
        let mut order = Vec::with_capacity(n);

        // Algoritm de tip Kahn fără structuri complexe: iterează până nu mai progresează.
        loop {
            let mut progressed = false;
            for (i, node) in self.nodes.iter().enumerate() {
                if placed[i] {
                    continue;
                }
                let deps_ok = node.inputs.iter().all(|inp| {
                    inp.is_empty() // intrare opțională absentă
                        || ready.contains(inp.as_str())
                });
                if deps_ok {
                    placed[i] = true;
                    order.push(i);
                    for o in &node.outputs {
                        if !o.is_empty() {
                            ready.insert(o.as_str());
                        }
                    }
                    progressed = true;
                }
            }
            if order.len() == n {
                break;
            }
            if !progressed {
                // Rămân noduri neplasate: ciclu sau intrare lipsă.
                let stuck: Vec<&str> = self
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !placed[*i])
                    .map(|(_, nd)| nd.name.as_str())
                    .collect();
                return Err(Error::Graph(format!(
                    "ordine topologică imposibilă (ciclu sau intrare lipsă) la nodurile: {stuck:?}"
                )));
            }
        }
        Ok(order)
    }

    /// Rezolvă aliasurile operatorilor de formă (plan §6).
    ///
    /// Întoarce o mapare `tensor -> tensor canonic` (memoria care-l stochează).
    /// Un operator de formă face din ieșirea lui un alias al intrării de date.
    /// Validează că intrările „shape" ale `Reshape`/`Squeeze`/`Unsqueeze` sunt
    /// inițializeri/Constant (altfel eroare).
    pub fn resolve_aliases(&self) -> Result<AliasMap> {
        let mut parent: HashMap<String, String> = HashMap::new();

        for node in &self.nodes {
            if !crate::shape_ops::is_shape_op(&node.op_type) {
                continue;
            }
            let di = crate::shape_ops::data_input_index(&node.op_type);
            let data_in = node
                .inputs
                .get(di)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    Error::Graph(format!(
                        "operatorul de formă {:?} ({}) nu are intrare de date",
                        node.name, node.op_type
                    ))
                })?;
            let out = node
                .outputs
                .first()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    Error::Graph(format!("operatorul de formă {:?} nu are ieșire", node.name))
                })?;

            // Intrările „shape" (celelalte) trebuie să fie inițializeri.
            for (i, inp) in node.inputs.iter().enumerate() {
                if i == di || inp.is_empty() {
                    continue;
                }
                if !self.initializers.contains_key(inp) {
                    return Err(Error::Graph(format!(
                        "operatorul de formă {:?} ({}): intrarea de shape {inp:?} trebuie să fie inițializer sau Constant",
                        node.name, node.op_type
                    )));
                }
            }

            parent.insert(out.clone(), data_in.clone());
        }

        // Rezolvă lanțurile de aliasuri la rădăcina canonică (compresie).
        let canonical = |mut name: String, parent: &HashMap<String, String>| -> String {
            let mut seen = HashSet::new();
            while let Some(p) = parent.get(&name) {
                if !seen.insert(name.clone()) {
                    break; // protecție la cicluri (nu ar trebui să apară)
                }
                name = p.clone();
            }
            name
        };

        let mut map = HashMap::new();
        for t in self.tensors.keys() {
            map.insert(t.clone(), canonical(t.clone(), &parent));
        }
        Ok(AliasMap { map })
    }

    /// Nodurile de calcul (non-shape) în ordine topologică.
    pub fn compute_nodes(&self, order: &[usize]) -> Vec<usize> {
        order
            .iter()
            .copied()
            .filter(|&i| !crate::shape_ops::is_shape_op(&self.nodes[i].op_type))
            .collect()
    }
}

/// Maparea aliasurilor: fiecare tensor -> tensorul canonic care-l stochează.
#[derive(Debug, Clone)]
pub struct AliasMap {
    map: HashMap<String, String>,
}

impl AliasMap {
    /// Tensorul canonic (memoria de fapt) pentru un nume de tensor.
    pub fn canonical<'a>(&'a self, name: &'a str) -> &'a str {
        self.map.get(name).map(|s| s.as_str()).unwrap_or(name)
    }

    /// Dacă tensorul e doar un alias (nu are memorie proprie).
    pub fn is_alias(&self, name: &str) -> bool {
        self.canonical(name) != name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tt(name: &str, kind: TensorKind) -> Tensor {
        Tensor {
            name: name.into(),
            dtype: DType::I32,
            shape: vec![1, 8],
            kind,
        }
    }

    #[test]
    fn topo_add_relu() {
        let mut tensors = HashMap::new();
        for (n, k) in [
            ("X", TensorKind::Input),
            ("C", TensorKind::Initializer),
            ("T", TensorKind::Intermediate),
            ("Y", TensorKind::Intermediate),
        ] {
            tensors.insert(n.to_string(), tt(n, k));
        }
        let mut initializers = HashMap::new();
        initializers.insert(
            "C".to_string(),
            InitializerData {
                dtype: DType::I32,
                shape: vec![1, 8],
                raw: vec![0; 32],
            },
        );
        let g = Graph {
            name: "t".into(),
            opset: 20,
            tensors,
            initializers,
            nodes: vec![
                Node {
                    name: "relu0".into(),
                    op_type: "Relu".into(),
                    inputs: vec!["T".into()],
                    outputs: vec!["Y".into()],
                    attributes: HashMap::new(),
                },
                Node {
                    name: "add0".into(),
                    op_type: "Add".into(),
                    inputs: vec!["X".into(), "C".into()],
                    outputs: vec!["T".into()],
                    attributes: HashMap::new(),
                },
            ],
            inputs: vec!["X".into()],
            outputs: vec!["Y".into()],
        };
        let order = g.topo_order().unwrap();
        // add0 (index 1) trebuie să vină înaintea relu0 (index 0)
        assert_eq!(order, vec![1, 0]);
    }
}
