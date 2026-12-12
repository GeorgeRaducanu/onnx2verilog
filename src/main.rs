//! CLI onnx2verilog (plan §9). `anyhow` doar aici.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use onnx2verilog::ir::TensorKind;
use onnx2verilog::registry::{Registry, Status};
use onnx2verilog::vectors::Vectors;
use onnx2verilog::{emit_verilog, onnx_loader, shapes};

#[derive(Parser)]
#[command(
    name = "onnx2verilog",
    version,
    about = "ONNX → Verilog-2001, op-cu-op"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Afișează nodurile, dtype-urile, shape-urile și template-ul găsit (sau MISSING).
    Inspect {
        /// Calea către modelul .onnx.
        model: PathBuf,
        /// Directorul de template-uri.
        #[arg(long, default_value = "templates")]
        templates: PathBuf,
    },
    /// Listează registrul de template-uri cu status, clasă și signaturi.
    Templates {
        #[command(subcommand)]
        sub: TemplatesCmd,
    },
    /// Compilează un model în Verilog (+ vectori și testbench).
    Compile {
        /// Calea către modelul .onnx.
        model: PathBuf,
        #[arg(long, default_value = "out")]
        out_dir: PathBuf,
        #[arg(long, default_value = "templates")]
        templates: PathBuf,
        /// Fișier vectors.json (pentru vec_*.hex și testbench).
        #[arg(long)]
        vectors: Option<PathBuf>,
        /// Dump per-nod (pentru check --per-node).
        #[arg(long)]
        dump_all: bool,
    },
    /// Verifică rezultatele: RTL vs ref (exact) și ref vs oracol (per clasă).
    Check {
        #[arg(long, default_value = "out")]
        out_dir: PathBuf,
        /// Comparație per-nod (necesită compile --dump-all).
        #[arg(long)]
        per_node: bool,
    },
}

#[derive(Subcommand)]
enum TemplatesCmd {
    /// Listează toate template-urile.
    List {
        #[arg(long, default_value = "templates")]
        templates: PathBuf,
        /// Afișează și procentul de acoperire (rulează scripts/catalog.py).
        #[arg(long)]
        coverage: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inspect { model, templates } => inspect(&model, &templates),
        Cmd::Templates { sub } => match sub {
            TemplatesCmd::List {
                templates,
                coverage,
            } => templates_list(&templates, coverage),
        },
        Cmd::Compile {
            model,
            out_dir,
            templates,
            vectors,
            dump_all,
        } => compile(&model, &out_dir, &templates, vectors.as_deref(), dump_all),
        Cmd::Check { out_dir, per_node } => check(&out_dir, per_node),
    }
}

fn check(out_dir: &std::path::Path, per_node: bool) -> Result<()> {
    if per_node {
        let report = onnx2verilog::check::check_per_node(out_dir)?;
        if report.ok() {
            println!("PASS per-node {}/{} noduri", report.total, report.total);
            return Ok(());
        }
        println!(
            "FAIL per-node: primul nod divergent: {} (caz {}, {} nepotriviri)",
            report.first_bad_node.as_deref().unwrap_or("?"),
            report.first_bad_case.unwrap_or(0),
            report.mismatches
        );
        anyhow::bail!("verificare per-node eșuată");
    }
    let (rtl_vs_ref, ref_vs_exp) = onnx2verilog::check::check_dir(out_dir)?;
    if rtl_vs_ref.ok() {
        println!("PASS rtl==ref {}/{}", rtl_vs_ref.total, rtl_vs_ref.total);
    } else {
        println!(
            "FAIL rtl==ref {}/{} (primul caz: {:?})",
            rtl_vs_ref.total - rtl_vs_ref.mismatches,
            rtl_vs_ref.total,
            rtl_vs_ref.first_diff
        );
    }
    if ref_vs_exp.ok() {
        println!("PASS ref==oracle {}/{}", ref_vs_exp.total, ref_vs_exp.total);
    } else {
        println!(
            "FAIL ref==oracle {}/{} (primul caz: {:?})",
            ref_vs_exp.total - ref_vs_exp.mismatches,
            ref_vs_exp.total,
            ref_vs_exp.first_diff
        );
    }
    if rtl_vs_ref.ok() && ref_vs_exp.ok() {
        Ok(())
    } else {
        anyhow::bail!("verificare eșuată")
    }
}

fn compile(
    model: &std::path::Path,
    out_dir: &std::path::Path,
    templates: &std::path::Path,
    vectors: Option<&std::path::Path>,
    dump_all: bool,
) -> Result<()> {
    let graph =
        onnx_loader::load_path(model).with_context(|| format!("încărcare model {model:?}"))?;
    let mut graph = graph;
    onnx2verilog::fold::constant_fold(&mut graph).context("constant folding (M5d)")?;
    let reg = Registry::load(templates)
        .with_context(|| format!("încărcare template-uri din {templates:?}"))?;
    let vecs = match vectors {
        Some(p) => Some(Vectors::load(p).with_context(|| format!("vectori {p:?}"))?),
        None => None,
    };
    let opts = emit_verilog::CompileOptions { dump_all };
    let report = emit_verilog::compile(&graph, &reg, out_dir, vecs.as_ref(), opts)?;
    println!("compile: {} fișiere în {out_dir:?}", report.files.len());
    for f in &report.files {
        println!("  {f}");
    }
    println!("notă: {}", report.cycles_note);
    Ok(())
}

fn inspect(model: &std::path::Path, templates: &std::path::Path) -> Result<()> {
    let graph =
        onnx_loader::load_path(model).with_context(|| format!("încărcare model {model:?}"))?;
    let mut graph = graph;
    onnx2verilog::fold::constant_fold(&mut graph).context("constant folding (M5d)")?;
    graph.check_ranks()?;
    let reg = Registry::load(templates)
        .with_context(|| format!("încărcare template-uri din {templates:?}"))?;

    println!("graf: {} (opset {})", graph.name, graph.opset);
    println!("intrări:");
    for name in &graph.inputs {
        if let Some(t) = graph.tensors.get(name) {
            println!("  {name}: {} {:?}", t.dtype.name(), t.shape);
        }
    }
    println!("ieșiri:");
    for name in &graph.outputs {
        if let Some(t) = graph.tensors.get(name) {
            println!("  {name}: {} {:?}", t.dtype.name(), t.shape);
        }
    }

    let order = graph.topo_order()?;
    println!("noduri (ordine topologică):");
    let mut missing = 0usize;
    for &i in &order {
        let node = &graph.nodes[i];
        // Validarea de shape (nu oprește inspect-ul; raportează).
        if let Err(e) = shapes::check_node(&graph, node) {
            println!("  ! {e}");
        }
        let sig = reg.node_sig_string(&graph, node);
        if onnx2verilog::shape_ops::is_shape_op(&node.op_type) {
            println!(
                "  {} [{}]  {}  -> ALIAS (fără hardware)",
                node.name, node.op_type, sig
            );
            continue;
        }
        match reg.find(&graph, node) {
            Some(t) => {
                let st = match t.status {
                    Status::Ready => "ready",
                    Status::Stub => "stub",
                };
                println!(
                    "  {} [{}]  {}  -> {} ({st})",
                    node.name, node.op_type, sig, t.module
                );
            }
            None => {
                missing += 1;
                println!("  {} [{}]  {}  -> MISSING", node.name, node.op_type, sig);
            }
        }
    }

    // Rezumat memorii.
    let (mut ram, mut rom) = (0usize, 0usize);
    for t in graph.tensors.values() {
        match t.kind {
            TensorKind::Initializer => rom += 1,
            _ => ram += 1,
        }
    }
    println!("memorii: {ram} RAM, {rom} ROM");
    if missing > 0 {
        println!("{missing} nod(uri) fără template");
    }
    Ok(())
}

fn templates_list(templates: &std::path::Path, coverage: bool) -> Result<()> {
    let reg = Registry::load(templates)?;
    let mut any = false;
    for t in reg.all() {
        any = true;
        let st = match t.status {
            Status::Ready => "ready",
            Status::Stub => "stub",
        };
        println!(
            "{:16} {:20} class={:?} status={} opset={:?}",
            t.op, t.sig, t.class, st, t.opset
        );
    }
    if !any {
        println!("(niciun template în {templates:?})");
    }
    if coverage {
        print_coverage(templates)?;
    }
    Ok(())
}

/// Rulează `scripts/catalog.py --json` și afișează procentul de acoperire.
/// Catalogul are nevoie de `onnx.defs`, deci trăiește în Python; CLI-ul doar
/// îl invocă (via venv) și raportează rezumatul.
fn print_coverage(templates: &std::path::Path) -> Result<()> {
    use std::process::Command;

    // Caută scriptul relativ la directorul de template-uri (rădăcina repo-ului).
    let root = templates.parent().unwrap_or(std::path::Path::new("."));
    let script = root.join("scripts").join("catalog.py");
    let venv_py = root.join(".venv").join("bin").join("python");
    let py: std::ffi::OsString = if venv_py.is_file() {
        venv_py.into_os_string()
    } else {
        "python3".into()
    };

    let out = Command::new(&py)
        .arg(&script)
        .arg("--json")
        .arg("--templates")
        .arg(templates)
        .output()
        .with_context(|| format!("rulare {script:?} cu {py:?}"))?;
    if !out.status.success() {
        anyhow::bail!(
            "catalog.py a eșuat: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let v: serde_json::Value = serde_json::from_str(stdout.trim())
        .with_context(|| format!("JSON invalid de la catalog.py: {stdout}"))?;
    println!(
        "coverage: {}/{} operatori în scop = {}% ({} out-of-scope, {} total)",
        v["ready"], v["in_scope"], v["pct_ready"], v["out_of_scope"], v["total"]
    );
    Ok(())
}
