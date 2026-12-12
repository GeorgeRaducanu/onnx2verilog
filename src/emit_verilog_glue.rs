// Glue pentru emit_verilog.rs (inclus prin include!). Conține:
//   - asignarea porturilor de citire (tensor,port) <- (op,input)
//   - mux-urile de adrese de citire și de scriere după nodul activ
//   - protocolul de intrare (LOAD) și de ieșire (EMIT)
//   - FSM-ul principal
//   - scrierea vectorilor și a testbench-ului

/// Pentru un nod, atribuie fiecărei intrări un index de port de citire în memoria
/// tensorului CANONIC citit. Citirile repetate ale aceluiași tensor canonic
/// (x*x) primesc porturi distincte (0,1,...). Întoarce, per intrare non-vidă,
/// (nume_canonic, index_port).
fn node_read_ports(node: &Node, plan: &MemPlan) -> Vec<(String, usize)> {
    let mut used: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut out = Vec::new();
    // Operatorii index-map citesc hardware DOAR intrarea de date (prima non-vidă);
    // restul (starts/ends/pads/...) sunt inițializeri la compilare, nu porturi.
    let data_only = crate::indexmap::is_static_indexmap(&node.op_type);
    for inp in node.inputs.iter().filter(|s| !s.is_empty()) {
        let canon = plan.alias.canonical(inp).to_string();
        let p = used.entry(canon.clone()).or_insert(0);
        out.push((canon, *p));
        *p += 1;
        if data_only {
            break;
        }
    }
    out
}

/// Protocol de intrare: încarcă fiecare intrare de graf element cu element prin
/// in{k}_valid/data/ready, scriind în memoria RAM canonică a tensorului.
fn emit_input_load(s: &mut String, graph: &Graph, plan: &MemPlan) -> Result<()> {
    let _ = plan;
    s.push_str("    // --- Încărcare intrări (LOAD) ---\n");
    let max_numel = graph
        .inputs
        .iter()
        .map(|n| graph.tensors[n].numel())
        .max()
        .unwrap_or(1);
    let total_in: usize = graph.inputs.iter().map(|n| graph.tensors[n].numel()).sum();
    let cw = addr_width(total_in.max(max_numel) + 1);
    s.push_str(&format!("    reg [{}:0] load_cnt;\n", cw.max(1) - 1));
    for (k, _) in graph.inputs.iter().enumerate() {
        s.push_str(&format!(
            "    assign in{k}_ready = (seq_state == ST_LOAD) && (load_phase == {k});\n"
        ));
    }
    let pw = addr_width(graph.inputs.len().max(1) + 1);
    s.push_str(&format!("    reg [{}:0] load_phase;\n", pw.max(1) - 1));
    s.push('\n');
    Ok(())
}

/// Mux-urile porturilor de citire ale memoriilor canonice + scrierea.
fn emit_port_muxes(s: &mut String, graph: &Graph, plan: &MemPlan) -> Result<()> {
    s.push_str("    // --- Mux citire: fiecare port de memorie <- op-ul activ ---\n");

    use std::collections::HashMap as Map;
    // Pentru fiecare (tensor_canonic, port), lista de (op_index, input_index).
    let mut drivers: Map<(String, usize), Vec<(usize, usize)>> = Map::new();
    for (k, &ni) in plan.compute_order.iter().enumerate() {
        let node = &graph.nodes[ni];
        let rp = node_read_ports(node, plan);
        for (ii, (canon, port)) in rp.iter().enumerate() {
            drivers
                .entry((canon.clone(), *port))
                .or_default()
                .push((k, ii));
        }
    }

    // Faza EMIT pentru fiecare ieșire, pe memoria canonică a ieșirii.
    let out_phase: Map<&str, usize> = graph
        .outputs
        .iter()
        .enumerate()
        .map(|(i, n)| (plan.alias.canonical(n), i))
        .collect();

    for name in &plan.canonical {
        let m = sanitize(name);
        let nrd = plan.nrd(name);
        for p in 0..nrd {
            let key = (name.clone(), p);
            let empty = Vec::new();
            let drv = drivers.get(&key).unwrap_or(&empty);
            s.push_str(&format!("    assign {m}_rd{p}_addr =\n"));
            if p == 0 {
                if let Some(&ph) = out_phase.get(name.as_str()) {
                    s.push_str(&format!(
                        "        (seq_state == ST_EMIT && emit_phase == {ph}) ? emit_idx[{}:0] :\n",
                        addr_width(graph.tensors[name].numel()).max(1) - 1
                    ));
                }
            }
            for (k, ii) in drv {
                s.push_str(&format!(
                    "        (seq_state == ST_RUN_{k}) ? op{k}_in{ii}_addr :\n"
                ));
            }
            s.push_str("        0;\n");
            for (k, ii) in drv {
                s.push_str(&format!("    assign op{k}_in{ii}_rdata = {m}_rd{p}_data;\n"));
            }
        }
    }
    s.push('\n');

    // Scrierea: producătorul fiecărui tensor canonic. Un nod cu N ieșiri scrie
    // în N memorii; portul de ieșire j al op-ului k scrie memoria canonică a
    // ieșirii j. Cheie: tensor canonic -> (k, j).
    s.push_str("    // --- Scriere: producătorul fiecărui tensor ---\n");
    let mut producer: Map<String, (usize, usize)> = Map::new();
    for (k, &ni) in plan.compute_order.iter().enumerate() {
        let node = &graph.nodes[ni];
        let mut j = 0usize;
        for out in &node.outputs {
            if out.is_empty() {
                continue;
            }
            producer.insert(plan.alias.canonical(out).to_string(), (k, j));
            j += 1;
        }
    }

    s.push_str("    always @(*) begin\n");
    for name in &plan.canonical {
        let t = &graph.tensors[name];
        if t.kind == TensorKind::Initializer {
            continue;
        }
        let m = sanitize(name);
        s.push_str(&format!("        {m}_wr_en = 1'b0;\n"));
        s.push_str(&format!("        {m}_wr_addr = 0;\n"));
        s.push_str(&format!("        {m}_wr_data = 0;\n"));
    }
    // intrările de graf: scrise în LOAD în memoria canonică a intrării
    for (k, name) in graph.inputs.iter().enumerate() {
        let canon = plan.alias.canonical(name);
        let m = sanitize(canon);
        s.push_str(&format!(
            "        if (seq_state == ST_LOAD && load_phase == {k} && in{k}_valid) begin\n"
        ));
        s.push_str(&format!("            {m}_wr_en = 1'b1;\n"));
        s.push_str(&format!("            {m}_wr_addr = load_cnt[{}:0];\n", {
            addr_width(graph.tensors[canon].numel()).max(1) - 1
        }));
        s.push_str(&format!("            {m}_wr_data = in{k}_data;\n"));
        s.push_str("        end\n");
    }
    // ieșirile nodurilor: scrise de op în timpul RUN, în memoria canonică
    for (name, (kop, j)) in &producer {
        let m = sanitize(name);
        s.push_str(&format!("        if (seq_state == ST_RUN_{kop}) begin\n"));
        s.push_str(&format!("            {m}_wr_en = op{kop}_out{j}_we;\n"));
        s.push_str(&format!("            {m}_wr_addr = op{kop}_out{j}_addr;\n"));
        s.push_str(&format!("            {m}_wr_data = op{kop}_out{j}_wdata;\n"));
        s.push_str("        end\n");
    }
    s.push_str("    end\n\n");
    Ok(())
}

/// Protocol de ieșire: emite fiecare ieșire de graf element cu element, din
/// memoria canonică a tensorului de ieșire.
fn emit_output_emit(s: &mut String, graph: &Graph, plan: &MemPlan) -> Result<()> {
    s.push_str("    // --- Emitere ieșiri (EMIT) ---\n");
    let max_out = graph
        .outputs
        .iter()
        .map(|n| graph.tensors[n].numel())
        .max()
        .unwrap_or(1);
    let cw = addr_width(max_out + 1).max(1);
    s.push_str(&format!("    reg [{}:0] emit_cnt;\n", cw - 1));
    let pw = addr_width(graph.outputs.len().max(1) + 1).max(1);
    s.push_str(&format!("    reg [{}:0] emit_phase;\n", pw - 1));

    for (k, name) in graph.outputs.iter().enumerate() {
        let canon = plan.alias.canonical(name);
        let m = sanitize(canon);
        let numel = graph.tensors[name].numel();
        s.push_str(&format!(
            "    assign out{k}_valid = (seq_state == ST_EMIT) && (emit_phase == {k}) && emit_rd_valid;\n"
        ));
        s.push_str(&format!("    assign out{k}_data = {m}_rd0_data;\n"));
        s.push_str(&format!(
            "    assign out{k}_last = (emit_phase == {k}) && emit_rd_valid && (emit_idx == {});\n",
            numel
        ));
    }
    let miw = addr_width(max_out + 1).max(1);
    s.push_str(&format!("    reg [{}:0] emit_idx;\n", miw - 1));
    s.push_str("    reg emit_rd_valid;\n");
    s.push('\n');
    Ok(())
}

/// FSM-ul principal: LOAD -> RUN_0..RUN_{n-1} -> EMIT -> FIN.
fn emit_fsm(s: &mut String, graph: &Graph, plan: &MemPlan) -> Result<()> {
    let n = plan.compute_order.len();
    s.push_str("    // --- FSM principal ---\n");
    s.push('\n');

    s.push_str("    always @(posedge clk) begin\n");
    s.push_str("        if (!rst_n) begin\n");
    s.push_str("            seq_state <= ST_LOAD;\n");
    s.push_str("            load_cnt <= 0;\n");
    s.push_str("            load_phase <= 0;\n");
    s.push_str("            emit_cnt <= 0;\n");
    s.push_str("            emit_phase <= 0;\n");
    s.push_str("            emit_idx <= 0;\n");
    s.push_str("            emit_rd_valid <= 1'b0;\n");
    for k in 0..n {
        s.push_str(&format!("            start_{k} <= 1'b0;\n"));
    }
    s.push_str("        end else begin\n");
    for k in 0..n {
        s.push_str(&format!("            start_{k} <= 1'b0;\n"));
    }
    s.push_str("            case (seq_state)\n");

    // LOAD
    s.push_str("                ST_LOAD: begin\n");
    for (k, name) in graph.inputs.iter().enumerate() {
        let numel = graph.tensors[name].numel();
        s.push_str(&format!(
            "                    if (load_phase == {k} && in{k}_valid) begin\n"
        ));
        s.push_str(&format!(
            "                        if (load_cnt == {}) begin\n",
            numel - 1
        ));
        s.push_str("                            load_cnt <= 0;\n");
        if k + 1 < graph.inputs.len() {
            s.push_str("                            load_phase <= load_phase + 1;\n");
        } else {
            // ultima intrare încărcată: pornește primul nod
            if n > 0 {
                s.push_str("                            seq_state <= ST_RUN_0;\n");
                s.push_str("                            start_0 <= 1'b1;\n");
            } else {
                s.push_str("                            seq_state <= ST_EMIT;\n");
            }
        }
        s.push_str("                        end else begin\n");
        s.push_str("                            load_cnt <= load_cnt + 1;\n");
        s.push_str("                        end\n");
        s.push_str("                    end\n");
    }
    if graph.inputs.is_empty() {
        if n > 0 {
            s.push_str("                    seq_state <= ST_RUN_0; start_0 <= 1'b1;\n");
        } else {
            s.push_str("                    seq_state <= ST_EMIT;\n");
        }
    }
    s.push_str("                end\n");

    // RUN_k: așteaptă done_k, apoi start_{k+1} sau EMIT.
    for k in 0..n {
        s.push_str(&format!("                ST_RUN_{k}: begin\n"));
        s.push_str(&format!("                    if (done_{k}) begin\n"));
        if k + 1 < n {
            s.push_str(&format!("                        seq_state <= ST_RUN_{};\n", k + 1));
            s.push_str(&format!("                        start_{} <= 1'b1;\n", k + 1));
        } else {
            s.push_str("                        seq_state <= ST_EMIT;\n");
            s.push_str("                        emit_phase <= 0;\n");
            s.push_str("                        emit_idx <= 0;\n");
            s.push_str("                        emit_cnt <= 0;\n");
            s.push_str("                        emit_rd_valid <= 1'b0;\n");
        }
        s.push_str("                    end\n");
        s.push_str("                end\n");
    }

    // EMIT (streaming cu RAM sincronă): emit_idx = adresa prezentată (0..numel).
    // Datele la ciclul T corespund adresei prezentate la T-1, deci elementului
    // emit_idx-1. emit_rd_valid=1 când emit_idx>=1 (date reale pe magistrală).
    // Terminăm faza după ce elementul numel-1 a fost valid (emit_idx==numel).
    s.push_str("                ST_EMIT: begin\n");
    s.push_str("                    emit_rd_valid <= 1'b1;\n");
    for (k, name) in graph.outputs.iter().enumerate() {
        let numel = graph.tensors[name].numel();
        s.push_str(&format!(
            "                    if (emit_phase == {k}) begin\n"
        ));
        s.push_str(&format!(
            "                        if (emit_idx == {}) begin\n",
            numel
        ));
        if k + 1 < graph.outputs.len() {
            s.push_str("                            emit_phase <= emit_phase + 1;\n");
            s.push_str("                            emit_idx <= 0;\n");
            s.push_str("                            emit_rd_valid <= 1'b0;\n");
        } else {
            s.push_str("                            seq_state <= ST_FIN;\n");
            s.push_str("                            emit_rd_valid <= 1'b0;\n");
        }
        s.push_str("                        end else begin\n");
        s.push_str("                            emit_idx <= emit_idx + 1;\n");
        s.push_str("                        end\n");
        s.push_str("                    end\n");
    }
    s.push_str("                end\n");

    s.push_str("                ST_FIN: begin\n");
    s.push_str("                    seq_state <= ST_FIN;\n");
    s.push_str("                end\n");
    s.push_str("                default: seq_state <= ST_FIN;\n");
    s.push_str("            endcase\n");
    s.push_str("        end\n");
    s.push_str("    end\n\n");

    Ok(())
}

/// Scrie `pernode_ref.hex` (valorile ref pentru fiecare ieșire de nod de calcul,
/// pe fiecare caz) și `pernode.json` (descriptorul nodurilor), pentru --dump-all.
fn write_pernode_ref(
    graph: &Graph,
    plan: &MemPlan,
    out_dir: &Path,
    vecs: &Vectors,
    files: &mut Vec<String>,
) -> Result<()> {
    use std::collections::HashMap as Map;

    // Lista de noduri de calcul: (nume_nod, tensor_canonic_ieșire, dtype, numel).
    let mut descr: Vec<(String, String, DType, usize)> = Vec::new();
    for &ni in &plan.compute_order {
        let node = &graph.nodes[ni];
        let out = &node.outputs[0];
        let canon = plan.alias.canonical(out).to_string();
        let t = &graph.tensors[&canon];
        descr.push((node.name.clone(), canon, t.dtype, t.numel()));
    }

    let mut ref_lines: Vec<String> = Vec::new();
    for case in &vecs.cases {
        let mut feeds: Map<String, Vec<u8>> = Map::new();
        for name in &graph.inputs {
            let tv = case
                .inputs
                .get(name)
                .ok_or_else(|| Error::Graph(format!("vectorul nu are intrarea {name:?}")))?;
            feeds.insert(name.clone(), tv.to_bytes()?);
        }
        let all = refs::run_graph_all(graph, &feeds)?;
        for (_nname, canon, dtype, _numel) in &descr {
            let bytes = all
                .get(canon)
                .ok_or_else(|| Error::Graph(format!("ref nu a produs tensorul {canon:?}")))?;
            for l in hexio::bytes_to_hex_lines(bytes, *dtype)? {
                ref_lines.push(l);
            }
        }
    }
    hexio::write_hex_file(&out_dir.join("pernode_ref.hex"), &ref_lines)?;
    files.push("pernode_ref.hex".into());

    // pernode.json: lista nodurilor cu numel (pentru check --per-node).
    let mut json = String::from("{\"nodes\":[");
    for (i, (nname, canon, dtype, numel)) in descr.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"node\":\"{}\",\"tensor\":\"{}\",\"dtype\":\"{}\",\"numel\":{}}}",
            nname,
            canon,
            dtype.name(),
            numel
        ));
    }
    json.push_str("],\"cases\":");
    json.push_str(&vecs.cases.len().to_string());
    json.push('}');
    std::fs::write(out_dir.join("pernode.json"), json)?;
    files.push("pernode.json".into());
    Ok(())
}

/// Scrie `outmeta.json`: pentru fiecare ieșire de graf, (nume, dtype, numel,
/// clasa de verificare). Clasa unei ieșiri = cea mai largă clasă (E<R<T) a
/// oricărui operator de pe drumul care o produce (tolerances.toml: "toleranța
/// ieșirii = cea mai largă clasă prezentă pe drum"). `check` o folosește pentru
/// a compara ref vs oracol cu toleranța potrivită.
fn write_outmeta(
    graph: &Graph,
    registry: &Registry,
    plan: &MemPlan,
    out_dir: &Path,
    files: &mut Vec<String>,
) -> Result<()> {
    use std::collections::HashMap as Map;

    // rank: E=0, R=1, T=2.
    fn rank(c: crate::registry::OpClass) -> u8 {
        match c {
            crate::registry::OpClass::E => 0,
            crate::registry::OpClass::R => 1,
            crate::registry::OpClass::T => 2,
        }
    }
    fn unrank(r: u8) -> &'static str {
        match r {
            0 => "E",
            1 => "R",
            _ => "T",
        }
    }

    // Clasa proprie a producătorului fiecărui tensor canonic (0 dacă fără producător).
    let order = graph.topo_order()?;
    // Clasa efectivă acumulată per tensor canonic (max pe drum).
    let mut eff: Map<String, u8> = Map::new();

    for &ni in &order {
        let node = &graph.nodes[ni];
        let out = match node.outputs.first() {
            Some(o) if !o.is_empty() => o,
            _ => continue,
        };
        let out_canon = plan.alias.canonical(out).to_string();

        // Clasa proprie a nodului (operatorii de formă nu au template => E).
        let own = if crate::shape_ops::is_shape_op(&node.op_type) {
            0
        } else {
            registry.find(graph, node).map(|t| rank(t.class)).unwrap_or(0)
        };

        // Max peste clasa proprie și clasele efective ale intrărilor.
        let mut m = own;
        for inp in node.inputs.iter().filter(|s| !s.is_empty()) {
            let canon = plan.alias.canonical(inp);
            if let Some(&c) = eff.get(canon) {
                m = m.max(c);
            }
        }
        let cur = eff.entry(out_canon).or_insert(0);
        *cur = (*cur).max(m);
    }

    let mut json = String::from("{\"outputs\":[");
    for (i, name) in graph.outputs.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let t = &graph.tensors[name];
        let canon = plan.alias.canonical(name);
        let cls = unrank(eff.get(canon).copied().unwrap_or(0));
        json.push_str(&format!(
            "{{\"name\":\"{}\",\"dtype\":\"{}\",\"numel\":{},\"class\":\"{}\"}}",
            name,
            t.dtype.name(),
            t.numel(),
            cls
        ));
    }
    json.push_str("]}");
    std::fs::write(out_dir.join("outmeta.json"), json)?;
    files.push("outmeta.json".into());
    Ok(())
}

/// Scrie vec_in.hex, vec_ref.hex, vec_exp.hex din vectori (plan §8).
fn write_vectors(
    graph: &Graph,
    out_dir: &Path,
    vecs: &Vectors,
    files: &mut Vec<String>,
) -> Result<()> {
    use std::collections::HashMap as Map;

    let mut in_lines: Vec<String> = Vec::new();
    let mut ref_lines: Vec<String> = Vec::new();
    let mut exp_lines: Vec<String> = Vec::new();

    for case in &vecs.cases {
        // Intrări în ordinea grafului, numel cuvinte fiecare.
        let mut feeds: Map<String, Vec<u8>> = Map::new();
        for name in &graph.inputs {
            let tv = case.inputs.get(name).ok_or_else(|| {
                Error::Graph(format!("vectorul nu are intrarea {name:?}"))
            })?;
            let bytes = tv.to_bytes()?;
            feeds.insert(name.clone(), bytes.clone());
            for l in hexio::bytes_to_hex_lines(&bytes, graph.tensors[name].dtype)? {
                in_lines.push(l);
            }
        }

        // ref: rulează graful.
        let ref_out = refs::run_graph(graph, &feeds)?;
        for name in &graph.outputs {
            let bytes = ref_out.get(name).ok_or_else(|| {
                Error::Graph(format!("ref nu a produs ieșirea {name:?}"))
            })?;
            for l in hexio::bytes_to_hex_lines(bytes, graph.tensors[name].dtype)? {
                ref_lines.push(l);
            }
        }

        // exp: oracolul.
        for name in &graph.outputs {
            let tv = case.expected.get(name).ok_or_else(|| {
                Error::Graph(format!("vectorul nu are ieșirea așteptată {name:?}"))
            })?;
            let bytes = tv.to_bytes()?;
            for l in hexio::bytes_to_hex_lines(&bytes, graph.tensors[name].dtype)? {
                exp_lines.push(l);
            }
        }
    }

    hexio::write_hex_file(&out_dir.join("vec_in.hex"), &in_lines)?;
    hexio::write_hex_file(&out_dir.join("vec_ref.hex"), &ref_lines)?;
    hexio::write_hex_file(&out_dir.join("vec_exp.hex"), &exp_lines)?;
    files.push("vec_in.hex".into());
    files.push("vec_ref.hex".into());
    files.push("vec_exp.hex".into());
    Ok(())
}

/// Emite testbench-ul (plan §11): $readmemh vec_in.hex, rulează N cazuri, scrie
/// sim_out.hex, compară cu vec_ref.hex, afișează PASS / FAIL n/m, watchdog.
fn emit_testbench(
    graph: &Graph,
    plan: &MemPlan,
    n_cases: usize,
    dump_all: bool,
) -> Result<String> {
    let in_per_case: usize = graph.inputs.iter().map(|n| graph.tensors[n].numel()).sum();
    let out_per_case: usize = graph.outputs.iter().map(|n| graph.tensors[n].numel()).sum();
    let total_in = in_per_case * n_cases;
    let total_out = out_per_case * n_cases;

    // Lățimea maximă a datelor (toate intrările/ieșirile au aceeași lățime în M0;
    // pentru generalitate folosim lățimea celei mai late).
    let max_w = graph
        .tensors
        .values()
        .map(|t| t.dtype.bits())
        .max()
        .unwrap_or(32);

    let mut s = String::new();
    s.push_str("// tb_top — testbench generat (plan §11). Verilog-2001.\n");
    s.push_str("`timescale 1ns/1ps\n");
    s.push_str("module tb_top;\n");
    s.push_str("    reg clk = 0;\n    reg rst_n = 0;\n");
    s.push_str("    always #5 clk = ~clk;\n\n");

    // Semnale per intrare/ieșire.
    for (k, name) in graph.inputs.iter().enumerate() {
        let w = graph.tensors[name].dtype.bits();
        s.push_str(&format!("    reg in{k}_valid;\n"));
        s.push_str(&format!("    reg [{}:0] in{k}_data;\n", w - 1));
        s.push_str(&format!("    wire in{k}_ready;\n"));
    }
    for (k, name) in graph.outputs.iter().enumerate() {
        let w = graph.tensors[name].dtype.bits();
        s.push_str(&format!("    wire out{k}_valid;\n"));
        s.push_str(&format!("    wire [{}:0] out{k}_data;\n", w - 1));
        s.push_str(&format!("    wire out{k}_last;\n"));
    }
    s.push_str("    wire busy;\n\n");

    // DUT.
    s.push_str("    onnx_top dut (\n        .clk(clk), .rst_n(rst_n),\n");
    for (k, _) in graph.inputs.iter().enumerate() {
        s.push_str(&format!(
            "        .in{k}_valid(in{k}_valid), .in{k}_data(in{k}_data), .in{k}_ready(in{k}_ready),\n"
        ));
    }
    for (k, _) in graph.outputs.iter().enumerate() {
        s.push_str(&format!(
            "        .out{k}_valid(out{k}_valid), .out{k}_data(out{k}_data), .out{k}_last(out{k}_last),\n"
        ));
    }
    s.push_str("        .busy(busy)\n    );\n\n");

    // Memorii de vectori.
    s.push_str(&format!("    reg [{}:0] vin  [0:{}];\n", max_w - 1, total_in.max(1) - 1));
    s.push_str(&format!("    reg [{}:0] vref [0:{}];\n", max_w - 1, total_out.max(1) - 1));
    s.push_str(&format!("    reg [{}:0] sout [0:{}];\n", max_w - 1, total_out.max(1) - 1));
    s.push_str("    integer in_ptr, out_ptr, errors, cyc, i;\n\n");

    // Per-nod (--dump-all): dump al memoriei fiecărui nod de calcul, pe caz.
    let pernode_total = if dump_all {
        let per_case: usize = plan
            .compute_order
            .iter()
            .map(|&ni| {
                let out = &graph.nodes[ni].outputs[0];
                graph.tensors[plan.alias.canonical(out)].numel()
            })
            .sum();
        per_case * n_cases
    } else {
        0
    };
    if dump_all {
        s.push_str(&format!(
            "    reg [{}:0] spn [0:{}];\n",
            max_w - 1,
            pernode_total.max(1) - 1
        ));
        s.push_str("    integer pn_ptr, jj;\n\n");
    }

    // Per-caz numele și numel-urile (pentru încărcare/emitere).
    s.push_str("    integer c;\n");
    s.push_str("    integer watchdog;\n\n");

    s.push_str("    initial begin\n");
    s.push_str("        $readmemh(\"vec_in.hex\", vin);\n");
    s.push_str("        $readmemh(\"vec_ref.hex\", vref);\n");
    s.push_str("        errors = 0; in_ptr = 0; out_ptr = 0; cyc = 0;\n");
    if dump_all {
        s.push_str("        pn_ptr = 0;\n");
    }
    for (k, _) in graph.inputs.iter().enumerate() {
        s.push_str(&format!("        in{k}_valid = 0; in{k}_data = 0;\n"));
    }
    s.push_str("        rst_n = 0;\n");
    s.push_str("        @(negedge clk); @(negedge clk);\n");
    s.push_str(&format!("        for (c = 0; c < {n_cases}; c = c + 1) begin\n"));
    s.push_str("            run_case;\n");
    s.push_str("        end\n");
    s.push_str("        if (errors == 0)\n");
    s.push_str(&format!(
        "            $display(\"PASS rtl==ref {total_out}/{total_out}\");\n"
    ));
    s.push_str("        else\n");
    s.push_str(&format!(
        "            $display(\"FAIL %0d/{total_out}\", errors);\n"
    ));
    s.push_str("        $writememh(\"sim_out.hex\", sout);\n");
    if dump_all {
        s.push_str("        $writememh(\"sim_pernode.hex\", spn);\n");
    }
    s.push_str("        $display(\"cicluri: %0d\", cyc);\n");
    s.push_str("        $finish;\n");
    s.push_str("    end\n\n");

    // Task run_case: încarcă intrările, rulează, colectează ieșirile.
    s.push_str("    task run_case;\n");
    s.push_str("        begin\n");
    s.push_str("            // reset per caz pentru a readuce FSM în LOAD (pe negedge)\n");
    s.push_str("            @(negedge clk); rst_n = 0;\n");
    s.push_str("            @(negedge clk); rst_n = 1;\n");

    // Încărcare: pentru fiecare intrare, numel elemente. Stimul pe negedge,
    // un element pe ciclu (valid ținut sus, data schimbată pe negedge).
    for (k, name) in graph.inputs.iter().enumerate() {
        let numel = graph.tensors[name].numel();
        s.push_str(&format!("            // intrarea {k} ({name})\n"));
        s.push_str(&format!("            for (i = 0; i < {numel}; i = i + 1) begin\n"));
        s.push_str("                @(negedge clk);\n");
        s.push_str(&format!("                while (!in{k}_ready) @(negedge clk);\n"));
        s.push_str(&format!("                in{k}_valid = 1; in{k}_data = vin[in_ptr];\n"));
        s.push_str("                in_ptr = in_ptr + 1;\n");
        s.push_str("                @(posedge clk);\n");
        s.push_str("                cyc = cyc + 1;\n");
        s.push_str("            end\n");
        s.push_str(&format!("            @(negedge clk); in{k}_valid = 0;\n"));
    }

    // Colectare ieșiri: numără out_last.
    s.push_str("            // colectează ieșirile\n");
    s.push_str("            watchdog = 0;\n");
    for (k, name) in graph.outputs.iter().enumerate() {
        let numel = graph.tensors[name].numel();
        s.push_str("            i = 0;\n");
        s.push_str(&format!("            while (i < {numel}) begin\n"));
        s.push_str("                @(posedge clk);\n");
        s.push_str("                cyc = cyc + 1; watchdog = watchdog + 1;\n");
        s.push_str("                if (watchdog > 100000) begin $display(\"FAIL watchdog timeout\"); $finish; end\n");
        s.push_str(&format!("                if (out{k}_valid) begin\n"));
        s.push_str(&format!("                    sout[out_ptr] = out{k}_data;\n"));
        s.push_str(&format!(
            "                    if (out{k}_data !== vref[out_ptr]) errors = errors + 1;\n"
        ));
        s.push_str("                    out_ptr = out_ptr + 1;\n");
        s.push_str("                    i = i + 1;\n");
        s.push_str("                end\n");
        s.push_str("            end\n");
    }

    // Dump per-nod: după ce cazul s-a încheiat, citește memoria canonică a
    // fiecărui nod de calcul (fără reutilizare în v0.1, valoarea finală persistă).
    if dump_all {
        for &ni in &plan.compute_order {
            let out = &graph.nodes[ni].outputs[0];
            let canon = plan.alias.canonical(out);
            let m = sanitize(canon);
            let numel = graph.tensors[canon].numel();
            s.push_str(&format!(
                "            for (jj = 0; jj < {numel}; jj = jj + 1) begin\n"
            ));
            s.push_str(&format!(
                "                spn[pn_ptr] = dut.{m}_inst.mem[jj];\n"
            ));
            s.push_str("                pn_ptr = pn_ptr + 1;\n");
            s.push_str("            end\n");
        }
    }

    s.push_str("        end\n");
    s.push_str("    endtask\n");

    s.push_str("endmodule\n");
    Ok(s)
}
