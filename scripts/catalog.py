#!/usr/bin/env python3
"""M5a — catalog de operatori generat din scheme (`onnx.defs`).

Citește TOATE schemele ONNX (domeniile `""`/`ai.onnx`, `ai.onnx.ml`), ia ultima
versiune a fiecărui operator, verifică dacă are `function_body` (operator-funcție
care se poate expanda, M5c), și reconciliază cu template-urile existente din
`templates/ops/` ca să marcheze starea: `ready`, `stub`, `missing`,
`out-of-scope` (cu motiv, din planul v5 §5) sau `alias` (operatori de formă).

Scrie `docs/coverage.md` și tipărește un rezumat procentual. Rezumatul
JSON (`--json`) e reutilizat de CLI-ul `templates list --coverage`.

Utilizare:
    catalog.py [--out docs/coverage.md] [--json] [--templates templates]
"""
import argparse
import json
import os
import sys

import onnx.defs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Operatori de formă tratați ca alias (fără hardware) — vezi src/shape_ops.rs.
SHAPE_OPS = {"Reshape", "Flatten", "Identity", "Squeeze", "Unsqueeze", "Dropout"}

# În afara scopului, cu motiv (planul v5 §5). Cheie: op (orice domeniu).
OUT_OF_SCOPE = {
    "NonZero": "formă de ieșire dependentă de date",
    "Unique": "formă de ieșire dependentă de date",
    "NonMaxSuppression": "formă dependentă de date; NMS rămâne în afara RTL",
    "Compress": "formă de ieșire dependentă de date",
    "RandomNormal": "nedeterminist; oracol nereproductibil bit cu bit",
    "RandomNormalLike": "nedeterminist",
    "RandomUniform": "nedeterminist",
    "RandomUniformLike": "nedeterminist",
    "Bernoulli": "nedeterminist",
    "Multinomial": "nedeterminist",
    "StringNormalizer": "string-uri",
    "TfIdfVectorizer": "string-uri",
    "RegexFullMatch": "string-uri",
    "StringConcat": "string-uri",
    "StringSplit": "string-uri",
    "ImageDecoder": "decodare de imagine",
    "ZipMap": "tip non-tensor (hartă)",
    "DictVectorizer": "tip non-tensor (hartă)",
    "CastMap": "tip non-tensor (hartă)",
    "CategoryMapper": "ieșiri cu string-uri",
    "LabelEncoder": "variantele cu string-uri sunt excluse (int64<->float suportat în M14)",
    "Conv3D": "backlog (rank 5)",
    "DeformConv": "backlog (indexare dependentă de date)",
}

# Domenii non-inferență / în afara scopului complet.
OUT_OF_SCOPE_DOMAINS = {
    "ai.onnx.preview.training": "domeniu de training",
    "com.microsoft": "în afara ai.onnx / ai.onnx.ml (vezi plan M11b)",
}


def installed_templates(templates_dir):
    """Mapare op -> set de stări găsite în manifeste ('ready'/'stub')."""
    ops_dir = os.path.join(templates_dir, "ops")
    found = {}
    if not os.path.isdir(ops_dir):
        return found
    for op in sorted(os.listdir(ops_dir)):
        opp = os.path.join(ops_dir, op)
        if not os.path.isdir(opp):
            continue
        states = set()
        for sig in os.listdir(opp):
            man = os.path.join(opp, sig, "manifest.toml")
            if not os.path.isfile(man):
                continue
            st = "ready"
            with open(man) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("status"):
                        # status = "ready" | "stub"
                        if '"stub"' in line:
                            st = "stub"
                        break
            states.add(st)
        if states:
            found[op] = states
    return found


def latest_schemas():
    """Ultima versiune a fiecărui operator per (domeniu, nume)."""
    latest = {}
    for s in onnx.defs.get_all_schemas_with_history():
        key = (s.domain, s.name)
        cur = latest.get(key)
        if cur is None or s.since_version > cur.since_version:
            latest[key] = s
    return latest


def classify(schema, installed):
    """Întoarce (state, note). state din: ready/stub/alias/out-of-scope/missing."""
    name = schema.name
    if schema.domain in OUT_OF_SCOPE_DOMAINS:
        return "out-of-scope", OUT_OF_SCOPE_DOMAINS[schema.domain]
    if name in OUT_OF_SCOPE:
        return "out-of-scope", OUT_OF_SCOPE[name]
    if name in SHAPE_OPS:
        return "alias", "operator de formă (fără hardware)"
    states = installed.get(name)
    if states:
        if "ready" in states:
            return "ready", ""
        return "stub", ""
    return "missing", ""


def has_function(schema):
    try:
        if schema.has_function:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        if schema.has_context_dependent_function:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def build_rows(templates_dir):
    installed = installed_templates(templates_dir)
    latest = latest_schemas()
    rows = []
    for (domain, name), s in sorted(latest.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        state, note = classify(s, installed)
        rows.append(
            {
                "op": name,
                "domain": domain or "ai.onnx",
                "since": s.since_version,
                "function": has_function(s),
                "state": state,
                "note": note,
            }
        )
    return rows


def summarize(rows):
    """Procent acoperit = ready / (toate care NU sunt out-of-scope)."""
    in_scope = [r for r in rows if r["state"] != "out-of-scope"]
    ready = [r for r in in_scope if r["state"] in ("ready", "alias")]
    total = len(rows)
    n_scope = len(in_scope)
    n_ready = len(ready)
    pct = (100.0 * n_ready / n_scope) if n_scope else 0.0
    return {
        "total": total,
        "in_scope": n_scope,
        "ready": n_ready,
        "out_of_scope": total - n_scope,
        "pct_ready": round(pct, 1),
    }


def write_markdown(rows, summary, out_path):
    onnx_opset = onnx.defs.onnx_opset_version()
    try:
        ml_opset = onnx.defs.onnx_ml_opset_version()
    except Exception:  # noqa: BLE001
        ml_opset = "?"
    lines = []
    lines.append("# Catalog de acoperire a operatorilor (generat de scripts/catalog.py)")
    lines.append("")
    lines.append(
        "NU edita manual: regenerează cu `.venv/bin/python scripts/catalog.py`. "
        "Reconciliază schemele `onnx.defs` cu template-urile din `templates/ops/`."
    )
    lines.append("")
    lines.append(
        f"Opset `ai.onnx` = {onnx_opset}, `ai.onnx.ml` = {ml_opset}. "
        f"Stare: **ready** (template ready sau alias de formă), **stub**, "
        "**missing** (fără template), **out-of-scope** (plan v5 §5)."
    )
    lines.append("")
    lines.append(
        f"**Acoperit:** {summary['ready']}/{summary['in_scope']} operatori în scop "
        f"= **{summary['pct_ready']}%** "
        f"({summary['out_of_scope']} în afara scopului, {summary['total']} total)."
    )
    lines.append("")
    lines.append("| Operator | Domeniu | Ultima ver. | Funcție? | Stare | Notă |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        fn = "da" if r["function"] else ""
        lines.append(
            f"| {r['op']} | {r['domain']} | {r['since']} | {fn} | {r['state']} | {r['note']} |"
        )
    lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "coverage.md"))
    ap.add_argument("--templates", default=os.path.join(ROOT, "templates"))
    ap.add_argument("--json", action="store_true", help="tipărește doar rezumatul JSON")
    args = ap.parse_args()

    rows = build_rows(args.templates)
    summary = summarize(rows)

    if args.json:
        print(json.dumps(summary))
        return

    write_markdown(rows, summary, args.out)
    print(
        f"catalog: {summary['ready']}/{summary['in_scope']} ready "
        f"({summary['pct_ready']}%), {summary['out_of_scope']} out-of-scope, "
        f"{summary['total']} total -> {args.out}"
    )


if __name__ == "__main__":
    main()
