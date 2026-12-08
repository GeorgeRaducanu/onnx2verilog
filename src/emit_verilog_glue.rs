// Glue pentru emit_verilog.rs (inclus prin include!). Conține:
//   - asignarea porturilor de citire (tensor,port) <- (op,input)
//   - mux-urile de adrese de citire și de scriere după nodul activ
//   - protocolul de intrare (LOAD) și de ieșire (EMIT)
//   - FSM-ul principal
//   - scrierea vectorilor și a testbench-ului

/// Pentru un nod, atribuie fiecărei intrări un index de port de citire în memoria
/// tensorului citit. Citirile repetate ale aceluiași tensor (x*x) primesc porturi
/// distincte (0,1,...). Întoarce, per intrare (în ordinea intrărilor non-vide),
/// (nume_tensor, index_port).
fn node_read_ports(node: &Node) -> Vec<(String, usize)> {
    let mut used: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut out = Vec::new();
    for inp in node.inputs.iter().filter(|s| !s.is_empty()) {
        let p = used.entry(inp.as_str()).or_insert(0);
        out.push((inp.clone(), *p));
        *p += 1;
    }
    out
}

/// Protocol de intrare: încarcă fiecare intrare de graf element cu element prin
/// in{k}_valid/data/ready, scriind în memoria RAM a tensorului.
fn emit_input_load(s: &mut String, graph: &Graph) -> Result<()> {
    s.push_str("    // --- Încărcare intrări (LOAD) ---\n");
    // Contor global de poziție în timpul LOAD (un element pe ciclu, pe rând).
    // Pentru simplitate: încărcăm intrările secvențial, intrarea 0 întâi.
    let max_numel = graph
        .inputs
        .iter()
        .map(|n| graph.tensors[n].numel())
        .max()
        .unwrap_or(1);
    let total_in: usize = graph.inputs.iter().map(|n| graph.tensors[n].numel()).sum();
    let cw = addr_width(total_in.max(max_numel) + 1);
    s.push_str(&format!("    reg [{}:0] load_cnt;\n", cw.max(1) - 1));
    // in_ready: gata să primească în starea LOAD.
    for (k, _) in graph.inputs.iter().enumerate() {
        s.push_str(&format!(
            "    assign in{k}_ready = (seq_state == ST_LOAD) && (load_phase == {k});\n"
        ));
    }
    // load_phase: care intrare se încarcă acum.
    let pw = addr_width(graph.inputs.len().max(1) + 1);
    s.push_str(&format!("    reg [{}:0] load_phase;\n", pw.max(1) - 1));
    s.push('\n');
    Ok(())
}

/// Mux-urile porturilor de citire ale memoriilor + scrierea, după nodul activ.
fn emit_port_muxes(
    s: &mut String,
    graph: &Graph,
    registry: &Registry,
    order: &[usize],
) -> Result<()> {
    let _ = registry;
    s.push_str("    // --- Mux citire: fiecare port de memorie <- op-ul activ ---\n");

    let read_ports = read_port_counts(graph);

    // Pentru fiecare (tensor, port), lista de (op_index_in_order, input_index).
    use std::collections::HashMap as Map;
    let mut drivers: Map<(String, usize), Vec<(usize, usize)>> = Map::new();
    for (k, &ni) in order.iter().enumerate() {
        let node = &graph.nodes[ni];
        let rp = node_read_ports(node);
        for (ii, (tensor, port)) in rp.iter().enumerate() {
            drivers
                .entry((tensor.clone(), *port))
                .or_default()
                .push((k, ii));
        }
    }

    // Adresa fiecărui port de citire: mux după start/activ. Folosim seq_state.
    // Pentru tensorii de ieșire, portul rd0 e folosit și în EMIT (emit_idx).
    let out_set: std::collections::HashSet<&str> =
        graph.outputs.iter().map(|s| s.as_str()).collect();
    let out_phase: Map<&str, usize> = graph
        .outputs
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    for name in graph.tensors.keys() {
        let m = sanitize(name);
        let nrd = *read_ports.get(name).unwrap_or(&1);
        for p in 0..nrd {
            let key = (name.clone(), p);
            let empty = Vec::new();
            let drv = drivers.get(&key).unwrap_or(&empty);
            s.push_str(&format!("    assign {m}_rd{p}_addr =\n"));
            // Termen EMIT pentru portul rd0 al tensorilor de ieșire.
            if p == 0 {
                if let Some(&ph) = out_phase.get(name.as_str()) {
                    let _ = out_set;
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
            // rdata înapoi la operatori.
            for (k, ii) in drv {
                s.push_str(&format!("    assign op{k}_in{ii}_rdata = {m}_rd{p}_data;\n"));
            }
        }
    }
    s.push('\n');

    // Scrierea: fiecare memorie RAM intermediară/ieșire e scrisă de un singur op
    // (producătorul ieșirii). Mux combinat + registru.
    s.push_str("    // --- Scriere: producătorul fiecărui tensor ---\n");
    // tensor -> (op_index_in_order)
    let mut producer: Map<String, usize> = Map::new();
    for (k, &ni) in order.iter().enumerate() {
        let node = &graph.nodes[ni];
        if let Some(out) = node.outputs.first() {
            if !out.is_empty() {
                producer.insert(out.clone(), k);
            }
        }
    }

    s.push_str("    always @(*) begin\n");
    // default-uri (fără latch-uri)
    for (name, t) in &graph.tensors {
        if t.kind == TensorKind::Initializer {
            continue;
        }
        let m = sanitize(name);
        s.push_str(&format!("        {m}_wr_en = 1'b0;\n"));
        s.push_str(&format!("        {m}_wr_addr = 0;\n"));
        s.push_str(&format!("        {m}_wr_data = 0;\n"));
    }
    // intrările de graf: scrise în LOAD din in{k}_data
    for (k, name) in graph.inputs.iter().enumerate() {
        let m = sanitize(name);
        s.push_str(&format!(
            "        if (seq_state == ST_LOAD && load_phase == {k} && in{k}_valid) begin\n"
        ));
        s.push_str(&format!("            {m}_wr_en = 1'b1;\n"));
        s.push_str(&format!("            {m}_wr_addr = load_cnt[{}:0];\n", {
            addr_width(graph.tensors[name].numel()).max(1) - 1
        }));
        s.push_str(&format!("            {m}_wr_data = in{k}_data;\n"));
        s.push_str("        end\n");
    }
    // ieșirile nodurilor: scrise de op în timpul RUN
    for (name, kop) in &producer {
        let m = sanitize(name);
        s.push_str(&format!("        if (seq_state == ST_RUN_{kop}) begin\n"));
        s.push_str(&format!("            {m}_wr_en = op{kop}_out_we;\n"));
        s.push_str(&format!("            {m}_wr_addr = op{kop}_out_addr;\n"));
        s.push_str(&format!("            {m}_wr_data = op{kop}_out_wdata;\n"));
        s.push_str("        end\n");
    }
    s.push_str("    end\n\n");
    Ok(())
}

/// Protocol de ieșire: emite fiecare ieșire de graf element cu element.
fn emit_output_emit(s: &mut String, graph: &Graph) -> Result<()> {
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

    // Citirea pentru emitere folosește portul rd0 al memoriei ieșirii.
    // out{k}_data = mem rd0_data al ieșirii k (valid un ciclu după adresă).
    for (k, name) in graph.outputs.iter().enumerate() {
        let m = sanitize(name);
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
    // emit_idx: elementul citit; emit_rd_valid: rdata valid (un ciclu după adresă).
    let miw = addr_width(max_out + 1).max(1);
    s.push_str(&format!("    reg [{}:0] emit_idx;\n", miw - 1));
    s.push_str("    reg emit_rd_valid;\n");
    s.push('\n');
    Ok(())
}

/// FSM-ul principal: LOAD -> RUN_0..RUN_{n-1} -> EMIT -> FIN.
fn emit_fsm(s: &mut String, graph: &Graph, order: &[usize]) -> Result<()> {
    let n = order.len();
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

    // Conectează rd0_addr al ieșirilor la emit_addr în EMIT (prioritate peste mux).
    // Suprascriem rd0_addr al tensorilor de ieșire: facem un wrapper.
    // Pentru simplitate, în emit_port_muxes rd0_addr e deja un mux pe RUN; aici
    // adăugăm termenul EMIT pentru memoriile de ieșire printr-un assign separat
    // NU e posibil (un singur driver). În schimb, am inclus EMIT direct în mux:
    // vezi patch_output_read_addr.
    patch_output_read_addr(s, graph, order);

    Ok(())
}

/// Nu mai e nevoie: adresa de citire în EMIT se tratează în mux (vezi notă).
fn patch_output_read_addr(_s: &mut String, _graph: &Graph, _order: &[usize]) {}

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
fn emit_testbench(graph: &Graph, n_cases: usize) -> Result<String> {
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

    // Per-caz numele și numel-urile (pentru încărcare/emitere).
    s.push_str("    integer c;\n");
    s.push_str("    integer watchdog;\n\n");

    s.push_str("    initial begin\n");
    s.push_str("        $readmemh(\"vec_in.hex\", vin);\n");
    s.push_str("        $readmemh(\"vec_ref.hex\", vref);\n");
    s.push_str("        errors = 0; in_ptr = 0; out_ptr = 0; cyc = 0;\n");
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
    s.push_str("        end\n");
    s.push_str("    endtask\n");

    s.push_str("endmodule\n");
    Ok(s)
}
