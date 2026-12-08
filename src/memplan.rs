//! Planul de memorie al unui graf (plan §6): rezolvă aliasurile operatorilor de
//! formă și decide ce tensori primesc o memorie proprie (canonici) și câte
//! porturi de citire are fiecare.
//!
//! Modul separat ca emitterul să nu reimplementeze aceeași logică.

use std::collections::{HashMap, HashSet};

use crate::error::Result;
use crate::ir::{AliasMap, Graph};

/// Planul de memorie pregătit pentru emitere.
#[derive(Debug)]
pub struct MemPlan {
    /// Maparea aliasurilor (tensor -> tensor canonic).
    pub alias: AliasMap,
    /// Tensorii canonici (cei care primesc o memorie), sortați stabil.
    pub canonical: Vec<String>,
    /// Numărul de porturi de citire per tensor canonic.
    pub read_ports: HashMap<String, usize>,
    /// Indicii nodurilor de calcul (non-shape), în ordine topologică.
    pub compute_order: Vec<usize>,
}

impl MemPlan {
    /// Construiește planul pentru un graf.
    pub fn build(graph: &Graph) -> Result<Self> {
        let alias = graph.resolve_aliases()?;
        let order = graph.topo_order()?;
        let compute_order = graph.compute_nodes(&order);

        // Tensorii canonici: numele distincte la care rezolvă toți tensorii.
        let mut set: HashSet<String> = HashSet::new();
        for name in graph.tensors.keys() {
            set.insert(alias.canonical(name).to_string());
        }
        let mut canonical: Vec<String> = set.into_iter().collect();
        canonical.sort();

        // Porturi de citire: max intrări ale aceluiași nod de calcul care citesc
        // tensorul canonic (cazul x*x). Se numără pe memoria canonică.
        let mut read_ports: HashMap<String, usize> = HashMap::new();
        for c in &canonical {
            read_ports.insert(c.clone(), 1);
        }
        for &ni in &compute_order {
            let node = &graph.nodes[ni];
            let mut local: HashMap<&str, usize> = HashMap::new();
            for inp in node.inputs.iter().filter(|s| !s.is_empty()) {
                let canon = alias.canonical(inp);
                *local.entry(canon).or_insert(0) += 1;
            }
            for (name, c) in local {
                let e = read_ports.entry(name.to_string()).or_insert(1);
                *e = (*e).max(c);
            }
        }

        Ok(MemPlan {
            alias,
            canonical,
            read_ports,
            compute_order,
        })
    }

    /// Porturile de citire pentru un tensor canonic (≥1).
    pub fn nrd(&self, canonical_tensor: &str) -> usize {
        *self.read_ports.get(canonical_tensor).unwrap_or(&1)
    }
}
