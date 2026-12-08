//! Emitterul Verilog (plan §6, §11): memorii (RAM/ROM), sequencer FSM, top și
//! testbench. Lățimile se calculează în Rust și se emit ca literali (fără $clog2).

use std::collections::HashMap;
use std::path::Path;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::hexio;
use crate::ir::{Graph, Node, TensorKind};
use crate::refs;
use crate::registry::Registry;
use crate::shapes;
use crate::vectors::Vectors;

/// Numărul minim de biți pentru a reprezenta adrese 0..depth-1 (≥1).
fn addr_width(depth: usize) -> u32 {
    let d = depth.max(1);
    if d <= 1 {
        1
    } else {
        // ceil(log2(d))
        (usize::BITS - (d - 1).leading_zeros()).max(1)
    }
}

/// Aliniază un shape la rank 4 (D0 cel mai lent), umplând cu 1 în față.
fn pad4(shape: &[usize]) -> [usize; 4] {
    let mut out = [1usize; 4];
    let off = 4 - shape.len();
    for (i, &d) in shape.iter().enumerate() {
        out[off + i] = d.max(1);
    }
    out
}

/// Strides row-major pentru un shape de intrare, raportate la shape-ul de ieșire,
/// cu 0 pe axele de broadcast (dim intrare 1 dar dim ieșire >1).
fn broadcast_strides4(out_shape: &[usize], in_shape: &[usize]) -> [usize; 4] {
    let out4 = pad4(out_shape);
    // strides row-major naturale pentru in_shape, aliniate la dreapta pe 4 axe
    let in4 = pad4(in_shape);
    // strides pe in4
    let mut in_strides = [0usize; 4];
    let mut acc = 1usize;
    for ax in (0..4).rev() {
        in_strides[ax] = acc;
        acc *= in4[ax];
    }
    // axă de broadcast: dim intrare 1 și dim ieșire >1 => stride 0
    let mut out = [0usize; 4];
    for ax in 0..4 {
        out[ax] = if in4[ax] == 1 && out4[ax] != 1 {
            0
        } else {
            in_strides[ax]
        };
    }
    out
}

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

/// Informație de port: câte citiri simultane are nevoie fiecare tensor.
fn read_port_counts(graph: &Graph) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for node in &graph.nodes {
        // Câte intrări ale ACESTUI nod citesc fiecare tensor (cazul x*x).
        let mut local: HashMap<&str, usize> = HashMap::new();
        for inp in node.inputs.iter().filter(|s| !s.is_empty()) {
            *local.entry(inp.as_str()).or_insert(0) += 1;
        }
        for (name, c) in local {
            let e = counts.entry(name.to_string()).or_insert(1);
            *e = (*e).max(c);
        }
    }
    // Fiecare tensor are cel puțin 1 port de citire.
    for t in graph.tensors.keys() {
        counts.entry(t.clone()).or_insert(1);
    }
    counts
}

/// Rezultatul compilării: fișierele scrise + raport.
#[derive(Debug)]
pub struct CompileReport {
    pub files: Vec<String>,
    pub cycles_note: String,
}

/// Compilează un graf în `out_dir`. Dacă `vectors` e dat, scrie vec_*.hex și tb.
pub fn compile(
    graph: &Graph,
    registry: &Registry,
    out_dir: &Path,
    vectors: Option<&Vectors>,
) -> Result<CompileReport> {
    std::fs::create_dir_all(out_dir)?;
    graph.check_ranks()?;

    // Validare shape pe fiecare nod.
    for n in &graph.nodes {
        shapes::check_node(graph, n)?;
    }

    // Verifică faptul că fiecare nod are template ready.
    let order = graph.topo_order()?;
    for &i in &order {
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

    // 1. Copiază template-urile op.v folosite (deduplicat după modul).
    let mut copied_modules: HashMap<String, ()> = HashMap::new();
    for &i in &order {
        let node = &graph.nodes[i];
        let t = registry.find(graph, node).expect("verificat mai sus");
        if copied_modules.contains_key(&t.module) {
            continue;
        }
        let src = t.verilog_path();
        let content = std::fs::read_to_string(&src)
            .map_err(|e| Error::Graph(format!("citire template {src:?}: {e}")))?;
        let dst_name = format!("{}.v", t.module);
        std::fs::write(out_dir.join(&dst_name), content)?;
        files.push(dst_name);
        copied_modules.insert(t.module.clone(), ());

        // Dependențe (lib/*.v) — deduplicat.
        for dep in &t.deps {
            let dep_src = t.dir.join(dep);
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

    // 2. Memorii per tensor.
    let read_ports = read_port_counts(graph);
    for (name, t) in &graph.tensors {
        let is_rom = t.kind == TensorKind::Initializer;
        let nrd = *read_ports.get(name).unwrap_or(&1);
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

    // 3. Top module.
    let top = emit_top(graph, registry, &order)?;
    std::fs::write(out_dir.join("onnx_top.v"), top)?;
    files.push("onnx_top.v".into());

    // 4. Vectori + testbench (dacă avem vectori).
    let cycles_note = if let Some(vecs) = vectors {
        write_vectors(graph, out_dir, vecs, &mut files)?;
        let tb = emit_testbench(graph, vecs.cases.len())?;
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
fn emit_top(graph: &Graph, registry: &Registry, order: &[usize]) -> Result<String> {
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

    emit_top_body(&mut s, graph, registry, order)?;

    s.push_str("endmodule\n");
    Ok(s)
}

fn emit_top_body(
    s: &mut String,
    graph: &Graph,
    registry: &Registry,
    order: &[usize],
) -> Result<()> {
    let read_ports = read_port_counts(graph);
    let n_nodes = order.len();

    // Semnale de memorie per tensor: wires de citire (per port) și scriere.
    s.push_str("    // --- Semnale de memorie ---\n");
    for (name, t) in &graph.tensors {
        let w = t.dtype.bits();
        let aw = addr_width(t.numel());
        let nrd = *read_ports.get(name).unwrap_or(&1);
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

    // Instanțiază memoriile.
    s.push_str("    // --- Memorii ---\n");
    for (name, t) in &graph.tensors {
        let m = sanitize(name);
        let nrd = *read_ports.get(name).unwrap_or(&1);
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
            // scoate virgula finală de pe ultima linie rd
            let t2 = s.trim_end().trim_end_matches(',').to_string();
            *s = t2;
            s.push('\n');
        }
        s.push_str("    );\n");
    }
    s.push('\n');

    // Sequencer FSM: stări 0..=n_nodes (plus încărcare intrări și emitere ieșiri).
    // State encoding:
    //   LOAD      : citește intrările prin protocolul I/O
    //   RUN_k     : start nod k, așteaptă done
    //   EMIT      : emite ieșirile
    //   FIN       : busy=0
    s.push_str("    // --- Sequencer ---\n");
    let total_states = 3 + n_nodes; // LOAD, RUN_0..RUN_{n-1}, EMIT, FIN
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

    // start/done per nod.
    for k in 0..n_nodes {
        s.push_str(&format!("    reg  start_{k};\n"));
        s.push_str(&format!("    wire done_{k};\n"));
    }
    s.push('\n');

    // Instanțiază operatorii.
    s.push_str("    // --- Operatori ---\n");
    for (k, &ni) in order.iter().enumerate() {
        let node = &graph.nodes[ni];
        let t = registry.find(graph, node).expect("template verificat");
        emit_op_instance(s, graph, node, t, k)?;
    }
    s.push('\n');

    // --- Protocol de intrare (LOAD) ---
    emit_input_load(s, graph)?;

    // --- Mux-uri porturi de citire și scriere, după nodul activ ---
    emit_port_muxes(s, graph, registry, order)?;

    // --- Protocol de ieșire (EMIT) ---
    emit_output_emit(s, graph)?;

    // --- FSM principal ---
    emit_fsm(s, graph, order)?;

    Ok(())
}

/// Instanțiază un operator și leagă porturile la wire-uri intermediare.
fn emit_op_instance(
    s: &mut String,
    graph: &Graph,
    node: &Node,
    t: &crate::registry::Template,
    k: usize,
) -> Result<()> {
    let out_name = &node.outputs[0];
    let out_t = &graph.tensors[out_name];
    let ins: Vec<&String> = node.inputs.iter().filter(|x| !x.is_empty()).collect();

    // Parametri per operator.
    let mut params: Vec<(String, i64)> = Vec::new();
    let numel = out_t.numel() as i64;
    params.push(("NUMEL".into(), numel));

    match node.op_type.as_str() {
        "Add" | "Sub" | "Mul" | "Max" | "Min" => {
            let a = &graph.tensors[ins[0].as_str()];
            let b = &graph.tensors[ins[1].as_str()];
            let d = pad4(&out_t.shape);
            let sa = broadcast_strides4(&out_t.shape, &a.shape);
            let sb = broadcast_strides4(&out_t.shape, &b.shape);
            params.push(("D0".into(), d[0] as i64));
            params.push(("D1".into(), d[1] as i64));
            params.push(("D2".into(), d[2] as i64));
            params.push(("D3".into(), d[3] as i64));
            params.push(("A0".into(), sa[0] as i64));
            params.push(("A1".into(), sa[1] as i64));
            params.push(("A2".into(), sa[2] as i64));
            params.push(("A3".into(), sa[3] as i64));
            params.push(("B0".into(), sb[0] as i64));
            params.push(("B1".into(), sb[1] as i64));
            params.push(("B2".into(), sb[2] as i64));
            params.push(("B3".into(), sb[3] as i64));
            params.push(("AW_IN0".into(), addr_width(a.numel()) as i64));
            params.push(("AW_IN1".into(), addr_width(b.numel()) as i64));
            params.push(("AW_OUT".into(), addr_width(out_t.numel()) as i64));
        }
        "Relu" | "Neg" | "Abs" => {
            let a = &graph.tensors[ins[0].as_str()];
            params.push(("AW_IN0".into(), addr_width(a.numel()) as i64));
            params.push(("AW_OUT".into(), addr_width(out_t.numel()) as i64));
        }
        other => {
            return Err(Error::Unsupported(format!(
                "furnizor de parametri pentru {other} (nod {:?})",
                node.name
            )))
        }
    }

    s.push_str(&format!("    {} #(\n", t.module));
    for (i, (pname, pval)) in params.iter().enumerate() {
        let comma = if i + 1 < params.len() { "," } else { "" };
        s.push_str(&format!("        .{pname}({pval}){comma}\n"));
    }
    s.push_str(&format!("    ) op{k}_inst (\n"));
    s.push_str("        .clk(clk), .rst_n(rst_n),\n");
    s.push_str(&format!("        .start(start_{k}), .done(done_{k}),\n"));

    // Porturi de citire: wire dedicate op{k}_inN_addr/rdata.
    for (ii, inp) in ins.iter().enumerate() {
        let w = graph.tensors[inp.as_str()].dtype.bits();
        let aw = addr_width(graph.tensors[inp.as_str()].numel());
        s.push_str(&format!(
            "        .in{ii}_addr(op{k}_in{ii}_addr), .in{ii}_rdata(op{k}_in{ii}_rdata),\n"
        ));
        // declarăm wire-urile înainte (le colectăm mai jos via declare set)
        let _ = (w, aw);
    }
    s.push_str(&format!(
        "        .out_addr(op{k}_out_addr), .out_wdata(op{k}_out_wdata), .out_we(op{k}_out_we)\n"
    ));
    s.push_str("    );\n");

    // Declară wire-urile operatorului.
    for (ii, inp) in ins.iter().enumerate() {
        let w = graph.tensors[inp.as_str()].dtype.bits();
        let aw = addr_width(graph.tensors[inp.as_str()].numel());
        s.push_str(&format!("    wire [{}:0] op{k}_in{ii}_addr;\n", aw - 1));
        s.push_str(&format!("    wire [{}:0] op{k}_in{ii}_rdata;\n", w - 1));
    }
    let ow = out_t.dtype.bits();
    let oaw = addr_width(out_t.numel());
    s.push_str(&format!("    wire [{}:0] op{k}_out_addr;\n", oaw - 1));
    s.push_str(&format!("    wire [{}:0] op{k}_out_wdata;\n", ow - 1));
    s.push_str(&format!("    wire op{k}_out_we;\n"));

    Ok(())
}

include!("emit_verilog_glue.rs");
