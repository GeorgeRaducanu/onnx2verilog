//! Emitterul Verilog (plan §6, §11): memorii (RAM/ROM), sequencer FSM, top și
//! testbench. Lățimile se calculează în Rust și se emit ca literali (fără $clog2).

use std::collections::HashMap;
use std::path::Path;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::hexio;
use crate::ir::{Graph, Node, TensorKind};
use crate::memplan::MemPlan;
use crate::params::addr_width;
use crate::refs;
use crate::registry::Registry;
use crate::shapes;
use crate::vectors::Vectors;

/// Numele memoriei unui tensor.
fn mem_name(tensor: &str) -> String {
    format!("mem_{}", sanitize(tensor))
}

/// Numele modulului memoriei (unic per tensor).
fn mem_module(tensor: &str) -> String {
    format!("o2v_mem_{}", sanitize(tensor))
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// Rezultatul compilării: fișierele scrise + raport.
#[derive(Debug)]
pub struct CompileReport {
    pub files: Vec<String>,
    pub cycles_note: String,
}

/// Opțiuni de compilare (plan §9).
#[derive(Debug, Default, Clone, Copy)]
pub struct CompileOptions {
    /// `--dump-all`: dump per-nod pentru `check --per-node`.
    pub dump_all: bool,
}

/// Compilează un graf în `out_dir`. Dacă `vectors` e dat, scrie vec_*.hex și tb.
pub fn compile(
    graph: &Graph,
    registry: &Registry,
    out_dir: &Path,
    vectors: Option<&Vectors>,
    opts: CompileOptions,
) -> Result<CompileReport> {
    std::fs::create_dir_all(out_dir)?;
    graph.check_ranks()?;

    // Validare shape pe fiecare nod.
    for n in &graph.nodes {
        shapes::check_node(graph, n)?;
    }

    // Planul de memorie: aliasuri, tensori canonici, porturi, noduri de calcul.
    let plan = MemPlan::build(graph)?;

    // Verifică faptul că fiecare nod DE CALCUL are template ready.
    for &i in &plan.compute_order {
        let node = &graph.nodes[i];
        let t = registry
            .find(graph, node)
            .ok_or_else(|| Error::MissingTemplate {
                node: node.name.clone(),
                op: node.op_type.clone(),
                sig: registry.node_sig_string(graph, node),
            })?;
        if t.status == crate::registry::Status::Stub {
            return Err(Error::MissingTemplate {
                node: node.name.clone(),
                op: node.op_type.clone(),
                sig: format!("{} (status=stub)", t.sig),
            });
        }
    }

    let mut files = Vec::new();

    // 1. Copiază fișierele Verilog folosite (deduplicat după modul).
    //    Un template poate avea op.v propriu SAU folosi un schelet din deps.
    let mut copied_modules: HashMap<String, ()> = HashMap::new();
    for &i in &plan.compute_order {
        let node = &graph.nodes[i];
        let t = registry.find(graph, node).expect("verificat mai sus");

        // op.v propriu (dacă există) — copiat ca {module}.v o singură dată.
        let src = t.verilog_path();
        if src.is_file() && !copied_modules.contains_key(&t.module) {
            let content = std::fs::read_to_string(&src)
                .map_err(|e| Error::Graph(format!("citire template {src:?}: {e}")))?;
            let dst_name = format!("{}.v", t.module);
            std::fs::write(out_dir.join(&dst_name), content)?;
            files.push(dst_name);
            copied_modules.insert(t.module.clone(), ());
        }

        // Dependențe (schelete/nuclee din lib/) — relativ la rădăcina templates/.
        let root = t.templates_root();
        for dep in &t.deps {
            let dep_src = root.join(dep);
            let base = Path::new(dep)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(dep);
            if !copied_modules.contains_key(base) {
                let c = std::fs::read_to_string(&dep_src)
                    .map_err(|e| Error::Graph(format!("citire dep {dep_src:?}: {e}")))?;
                std::fs::write(out_dir.join(base), c)?;
                files.push(base.to_string());
                copied_modules.insert(base.to_string(), ());
            }
        }
    }

    // 2. Memorii per tensor CANONIC (aliasurile nu primesc memorie).
    for name in &plan.canonical {
        let t = graph
            .tensors
            .get(name)
            .ok_or_else(|| Error::Graph(format!("tensor canonic necunoscut {name:?}")))?;
        let is_rom = t.kind == TensorKind::Initializer;
        let nrd = plan.nrd(name);
        let hexfile = if is_rom {
            Some(format!("{}.hex", mem_name(name)))
        } else {
            None
        };
        let v = emit_memory(name, t.numel(), t.dtype, is_rom, nrd, hexfile.as_deref());
        let fname = format!("{}.v", mem_module(name));
        std::fs::write(out_dir.join(&fname), v)?;
        files.push(fname);

        // ROM: scrie fișierul .hex din inițializer.
        if is_rom {
            let init = graph
                .initializers
                .get(name)
                .ok_or_else(|| Error::Graph(format!("inițializer lipsă pentru ROM {name:?}")))?;
            let lines = hexio::bytes_to_hex_lines(&init.raw, init.dtype)?;
            let hf = hexfile.unwrap();
            hexio::write_hex_file(&out_dir.join(&hf), &lines)?;
            files.push(hf);
        }
    }

    // 2b. Hărți de indici (M6): pentru fiecare operator index-map static,
    // calculează harta și scrie ROM-ul privat `idx_op{k}.hex`. ROM-ul e emis
    // inline în top (reg + $readmemh), deci aici doar scriem .hex-ul.
    let mut idx_maps: HashMap<usize, crate::indexmap::IndexMap> = HashMap::new();
    for (k, &ni) in plan.compute_order.iter().enumerate() {
        let node = &graph.nodes[ni];
        if !crate::indexmap::is_static_indexmap(&node.op_type) {
            continue;
        }
        if let Some(im) = crate::indexmap::static_map(graph, node)? {
            // ROM de indici pe 32 de biți (u32), o linie per element de ieșire.
            let mut raw = Vec::with_capacity(im.map.len() * 4);
            for &v in &im.map {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let lines = hexio::bytes_to_hex_lines(&raw, DType::U32)?;
            let hf = format!("idx_op{k}.hex");
            hexio::write_hex_file(&out_dir.join(&hf), &lines)?;
            files.push(hf);
            idx_maps.insert(k, im);
        }
    }

    // 3. Top module.
    let top = emit_top(graph, registry, &plan, &idx_maps)?;
    std::fs::write(out_dir.join("onnx_top.v"), top)?;
    files.push("onnx_top.v".into());

    // 4. Vectori + testbench (dacă avem vectori).
    let cycles_note = if let Some(vecs) = vectors {
        write_vectors(graph, out_dir, vecs, &mut files)?;
        write_outmeta(graph, registry, &plan, out_dir, &mut files)?;
        if opts.dump_all {
            write_pernode_ref(graph, &plan, out_dir, vecs, &mut files)?;
        }
        let tb = emit_testbench(graph, &plan, vecs.cases.len(), opts.dump_all)?;
        std::fs::write(out_dir.join("tb_top.v"), tb)?;
        files.push("tb_top.v".into());
        "ciclurile se raportează de testbench".into()
    } else {
        "fără vectori: tb nescris".into()
    };

    files.sort();
    Ok(CompileReport { files, cycles_note })
}

/// Emite un modul de memorie (RAM sincronă sau ROM cu $readmemh).
fn emit_memory(
    tensor: &str,
    depth: usize,
    dtype: DType,
    is_rom: bool,
    nrd: usize,
    hexfile: Option<&str>,
) -> String {
    let w = dtype.bits();
    let aw = addr_width(depth);
    let module = mem_module(tensor);
    let mut s = String::new();
    s.push_str(&format!(
        "// Memorie pentru tensorul {tensor:?} ({}), depth={depth}, {} port(uri) citire.\n",
        dtype.name(),
        nrd
    ));
    s.push_str(&format!(
        "// Generator onnx2verilog v0.1. {}.\n",
        if is_rom {
            "ROM ($readmemh)"
        } else {
            "RAM sincronă"
        }
    ));
    s.push_str(&format!("module {module} (\n"));
    s.push_str("    input  wire clk,\n");
    for p in 0..nrd {
        s.push_str(&format!("    input  wire [{}:0] rd{p}_addr,\n", aw - 1));
        s.push_str(&format!("    output reg  [{}:0] rd{p}_data,\n", w - 1));
    }
    if !is_rom {
        s.push_str(&format!("    input  wire [{}:0] wr_addr,\n", aw - 1));
        s.push_str(&format!("    input  wire [{}:0] wr_data,\n", w - 1));
        s.push_str("    input  wire        wr_en\n");
    } else {
        // elimină ultima virgulă: reconstruim fără virgulă finală
        let trimmed = s.trim_end().trim_end_matches(',').to_string();
        s = trimmed;
        s.push('\n');
    }
    s.push_str(");\n");
    s.push_str(&format!("    reg [{}:0] mem [0:{}];\n", w - 1, depth - 1));
    if is_rom {
        let hf = hexfile.unwrap_or("rom.hex");
        s.push_str("    initial begin\n");
        s.push_str(&format!("        $readmemh(\"{hf}\", mem);\n"));
        s.push_str("    end\n");
    }
    // Porturi de citire sincrone.
    s.push_str("    always @(posedge clk) begin\n");
    for p in 0..nrd {
        s.push_str(&format!("        rd{p}_data <= mem[rd{p}_addr];\n"));
    }
    if !is_rom {
        s.push_str("        if (wr_en) mem[wr_addr] <= wr_data;\n");
    }
    s.push_str("    end\n");
    s.push_str("endmodule\n");
    s
}

/// Emite modulul top: memorii instanțiate, sequencer, mux-uri, protocol I/O.
fn emit_top(
    graph: &Graph,
    registry: &Registry,
    plan: &MemPlan,
    idx_maps: &HashMap<usize, crate::indexmap::IndexMap>,
) -> Result<String> {
    let mut s = String::new();
    s.push_str("// onnx_top — graf transcris op-cu-op (plan §6). Verilog-2001.\n");
    s.push_str("// Generator onnx2verilog v0.1.\n");

    // Port list: clk, rst_n, busy + per intrare + per ieșire.
    s.push_str("module onnx_top (\n");
    s.push_str("    input  wire clk,\n");
    s.push_str("    input  wire rst_n,\n");
    for (k, name) in graph.inputs.iter().enumerate() {
        let w = graph.tensors[name].dtype.bits();
        s.push_str(&format!("    input  wire in{k}_valid,\n"));
        s.push_str(&format!("    input  wire [{}:0] in{k}_data,\n", w - 1));
        s.push_str(&format!("    output wire in{k}_ready,\n"));
    }
    for (k, name) in graph.outputs.iter().enumerate() {
        let w = graph.tensors[name].dtype.bits();
        s.push_str(&format!("    output wire out{k}_valid,\n"));
        s.push_str(&format!("    output wire [{}:0] out{k}_data,\n", w - 1));
        s.push_str(&format!("    output wire out{k}_last,\n"));
    }
    s.push_str("    output wire busy\n");
    s.push_str(");\n\n");

    emit_top_body(&mut s, graph, registry, plan, idx_maps)?;

    s.push_str("endmodule\n");
    Ok(s)
}

fn emit_top_body(
    s: &mut String,
    graph: &Graph,
    registry: &Registry,
    plan: &MemPlan,
    idx_maps: &HashMap<usize, crate::indexmap::IndexMap>,
) -> Result<()> {
    let n_nodes = plan.compute_order.len();

    // Semnale de memorie per tensor CANONIC.
    s.push_str("    // --- Semnale de memorie ---\n");
    for name in &plan.canonical {
        let t = &graph.tensors[name];
        let w = t.dtype.bits();
        let aw = addr_width(t.numel());
        let nrd = plan.nrd(name);
        let m = sanitize(name);
        for p in 0..nrd {
            s.push_str(&format!("    wire [{}:0] {m}_rd{p}_addr;\n", aw - 1));
            s.push_str(&format!("    wire [{}:0] {m}_rd{p}_data;\n", w - 1));
        }
        if t.kind != TensorKind::Initializer {
            s.push_str(&format!("    reg  [{}:0] {m}_wr_addr;\n", aw - 1));
            s.push_str(&format!("    reg  [{}:0] {m}_wr_data;\n", w - 1));
            s.push_str(&format!("    reg        {m}_wr_en;\n"));
        }
    }
    s.push('\n');

    // Instanțiază memoriile canonice.
    s.push_str("    // --- Memorii ---\n");
    for name in &plan.canonical {
        let t = &graph.tensors[name];
        let m = sanitize(name);
        let nrd = plan.nrd(name);
        s.push_str(&format!("    {} {}_inst (\n", mem_module(name), m));
        s.push_str("        .clk(clk),\n");
        for p in 0..nrd {
            s.push_str(&format!("        .rd{p}_addr({m}_rd{p}_addr),\n"));
            s.push_str(&format!("        .rd{p}_data({m}_rd{p}_data),\n"));
        }
        if t.kind != TensorKind::Initializer {
            s.push_str(&format!("        .wr_addr({m}_wr_addr),\n"));
            s.push_str(&format!("        .wr_data({m}_wr_data),\n"));
            s.push_str(&format!("        .wr_en({m}_wr_en)\n"));
        } else {
            let t2 = s.trim_end().trim_end_matches(',').to_string();
            *s = t2;
            s.push('\n');
        }
        s.push_str("    );\n");
    }
    s.push('\n');

    // Sequencer FSM: LOAD, RUN_0..RUN_{n-1}, EMIT, FIN (noduri de calcul).
    s.push_str("    // --- Sequencer ---\n");
    let total_states = 3 + n_nodes;
    let sw = addr_width(total_states);
    s.push_str(&format!("    reg [{}:0] seq_state;\n", sw - 1));
    s.push_str(&format!("    localparam ST_LOAD = {sw}'d0;\n"));
    for k in 0..n_nodes {
        s.push_str(&format!("    localparam ST_RUN_{k} = {sw}'d{};\n", k + 1));
    }
    s.push_str(&format!(
        "    localparam ST_EMIT = {sw}'d{};\n",
        n_nodes + 1
    ));
    s.push_str(&format!(
        "    localparam ST_FIN  = {sw}'d{};\n",
        n_nodes + 2
    ));
    s.push_str("    assign busy = (seq_state != ST_FIN);\n\n");

    for k in 0..n_nodes {
        s.push_str(&format!("    reg  start_{k};\n"));
        s.push_str(&format!("    wire done_{k};\n"));
    }
    s.push('\n');

    // Instanțiază operatorii (doar nodurile de calcul).
    s.push_str("    // --- Operatori ---\n");
    for (k, &ni) in plan.compute_order.iter().enumerate() {
        let node = &graph.nodes[ni];
        let t = registry.find(graph, node).expect("template verificat");
        emit_op_instance(s, graph, plan, node, t, k, idx_maps.get(&k))?;
    }
    s.push('\n');

    emit_input_load(s, graph, plan)?;
    emit_port_muxes(s, graph, plan)?;
    emit_output_emit(s, graph, plan)?;
    emit_fsm(s, graph, plan)?;

    Ok(())
}

/// Instanțiază un operator și leagă porturile la wire-uri intermediare.
fn emit_op_instance(
    s: &mut String,
    graph: &Graph,
    plan: &MemPlan,
    node: &Node,
    t: &crate::registry::Template,
    k: usize,
    idx_map: Option<&crate::indexmap::IndexMap>,
) -> Result<()> {
    let _ = plan;
    let out_name = &node.outputs[0];
    let out_t = &graph.tensors[out_name];
    // Pentru operatorii index-map, DOAR intrarea de date (prima non-vidă) e port
    // hardware (`in0`); restul (starts/ends/pads/perm) sunt inițializeri consumate
    // la compilare de furnizorul de hartă. Altfel, toate intrările non-vide.
    let ins: Vec<&String> = if idx_map.is_some() {
        node.inputs
            .iter()
            .find(|x| !x.is_empty())
            .into_iter()
            .collect()
    } else {
        node.inputs.iter().filter(|x| !x.is_empty()).collect()
    };

    // Ieșirile non-vide ale nodului (multi-output M5e). Portul 0 = `out_*`,
    // restul `out1_*`, `out2_*`.
    let outs: Vec<&String> = node.outputs.iter().filter(|x| !x.is_empty()).collect();

    // Parametrii: pentru operatorii index-map (M6) îi derivăm din hartă; altfel
    // din furnizorii modulari (src/params.rs).
    let params = if let Some(im) = idx_map {
        indexmap_params(graph, node, im)
    } else {
        crate::params::provide(graph, node, out_t.dtype)?
    };

    // Declară wire-urile operatorului ÎNAINTE de instanță (evită plase implicite
    // de 1 bit sub regula Verilog-2001 a plaselor implicite — review RTL C1).
    for (ii, inp) in ins.iter().enumerate() {
        let w = graph.tensors[inp.as_str()].dtype.bits();
        let aw = addr_width(graph.tensors[inp.as_str()].numel());
        s.push_str(&format!("    wire [{}:0] op{k}_in{ii}_addr;\n", aw - 1));
        s.push_str(&format!("    wire [{}:0] op{k}_in{ii}_rdata;\n", w - 1));
    }
    for (jj, o) in outs.iter().enumerate() {
        let ot = &graph.tensors[o.as_str()];
        let ow = ot.dtype.bits();
        let oaw = addr_width(ot.numel());
        s.push_str(&format!("    wire [{}:0] op{k}_out{jj}_addr;\n", oaw - 1));
        s.push_str(&format!("    wire [{}:0] op{k}_out{jj}_wdata;\n", ow - 1));
        s.push_str(&format!("    wire op{k}_out{jj}_we;\n"));
    }

    // ROM privat de indici (M6): reg + $readmemh, citire sincronă, wire idx.
    if let Some(im) = idx_map {
        let depth = im.map.len().max(1);
        let aw_idx = addr_width(depth);
        s.push_str(&format!(
            "    // ROM de indici pentru op{k} ({}): {} elemente.\n",
            node.op_type, depth
        ));
        s.push_str(&format!("    reg [31:0] op{k}_idxrom [0:{}];\n", depth - 1));
        s.push_str("    initial begin\n");
        s.push_str(&format!(
            "        $readmemh(\"idx_op{k}.hex\", op{k}_idxrom);\n"
        ));
        s.push_str("    end\n");
        s.push_str(&format!("    wire [{}:0] op{k}_idx_addr;\n", aw_idx - 1));
        s.push_str(&format!("    reg  [31:0] op{k}_idx_rdata;\n"));
        s.push_str("    always @(posedge clk) begin\n");
        s.push_str(&format!(
            "        op{k}_idx_rdata <= op{k}_idxrom[op{k}_idx_addr];\n"
        ));
        s.push_str("    end\n");
    }

    s.push_str(&format!("    {} #(\n", t.module));
    for (i, (pname, pval)) in params.iter().enumerate() {
        let comma = if i + 1 < params.len() { "," } else { "" };
        s.push_str(&format!("        .{pname}({pval}){comma}\n"));
    }
    s.push_str(&format!("    ) op{k}_inst (\n"));
    s.push_str("        .clk(clk), .rst_n(rst_n),\n");
    s.push_str(&format!("        .start(start_{k}), .done(done_{k}),\n"));

    // Conexiuni porturi de citire.
    for (ii, _inp) in ins.iter().enumerate() {
        s.push_str(&format!(
            "        .in{ii}_addr(op{k}_in{ii}_addr), .in{ii}_rdata(op{k}_in{ii}_rdata),\n"
        ));
    }
    // Port de indici (M6).
    if idx_map.is_some() {
        s.push_str(&format!(
            "        .idx_addr(op{k}_idx_addr), .idx_rdata(op{k}_idx_rdata),\n"
        ));
    }
    // Porturi de intrare declarate de template dar absente din nod (ex. bias C
    // opțional la Gemm, a_zp/b_zp la MatMulInteger): porturile se lasă
    // NECONECTATE. Template-ul le ignoră (parametrul `HAS_*=0`), deci nu
    // propagă `x`. A lega rdata la `{ow{1'b0}}` (lățimea ieșirii 0) producea o
    // nepotrivire de lățime la porturile mai înguste (review M5: WIDTH la
    // MatMulInteger in2/in3 de 8 biți). Nelegate = lint-clean și corect.
    let min_in = t.inputs.min_count();
    if min_in > ins.len() {
        for ii in ins.len()..min_in {
            s.push_str(&format!("        .in{ii}_addr(), .in{ii}_rdata(),\n"));
        }
    }
    // Porturi de ieșire. Portul 0 folosește numele clasice `out_*` (compat cu
    // toate template-urile M0–M4); porturile 1+ folosesc `out1_*`, `out2_*`.
    let mut out_lines: Vec<String> = Vec::new();
    for (jj, _o) in outs.iter().enumerate() {
        let suf = out_suffix(jj);
        out_lines.push(format!(
            "        .out{suf}_addr(op{k}_out{jj}_addr), .out{suf}_wdata(op{k}_out{jj}_wdata), .out{suf}_we(op{k}_out{jj}_we)"
        ));
    }
    s.push_str(&out_lines.join(",\n"));
    s.push('\n');
    s.push_str("    );\n");

    Ok(())
}

/// Sufixul portului de ieșire: portul 0 e „" (nume `out_*`), restul „1","2",...
fn out_suffix(j: usize) -> String {
    if j == 0 {
        String::new()
    } else {
        j.to_string()
    }
}

/// Parametrii template-ului `o2v_indexmap_copy` derivați din harta de indici (M6).
fn indexmap_params(
    graph: &Graph,
    node: &Node,
    im: &crate::indexmap::IndexMap,
) -> Vec<(String, i64)> {
    let in_name = node
        .inputs
        .iter()
        .find(|s| !s.is_empty())
        .expect("index-map are intrare de date");
    let out_name = &node.outputs[0];
    let in_t = &graph.tensors[in_name.as_str()];
    let out_t = &graph.tensors[out_name];
    let out_numel = im.map.len();
    vec![
        ("W".into(), out_t.dtype.bits() as i64),
        ("NUMEL".into(), out_numel as i64),
        ("NUMEL_IN".into(), im.numel_in as i64),
        ("HAS_PAD".into(), if im.has_pad { 1 } else { 0 }),
        ("PAD_VAL".into(), im.pad_value_bits as i64),
        ("AW_IN0".into(), addr_width(in_t.numel()) as i64),
        ("AW_IDX".into(), addr_width(out_numel.max(1)) as i64),
        ("AW_OUT".into(), addr_width(out_t.numel()) as i64),
    ]
}

include!("emit_verilog_glue.rs");
