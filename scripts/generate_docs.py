"""Generate complete multi-page MkDocs documentation and ``llms.txt`` from source AST.

Produces:
- ``docs/domains/<domain>.md`` — one page per domain namespace with EVERY
  public class, method, function, signature, and docstring summary.
- ``docs/api-reference.md`` — master index linking all domain pages.
- ``llms.txt`` — compact agent-readable index of all domains and symbols.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "kalibrium"
DOCS_DIR = ROOT / "docs"
DOMAINS_DIR = DOCS_DIR / "domains"

DOMAINS: list[tuple[str, str, str, list[str]]] = [
    (
        "data",
        "Data & Splits",
        "Datasets, YAML configs, purged chronological splits, hashing, SQLite store, and ontology.",
        [
            "dataset",
            "datasets",
            "configs",
            "splits",
            "leakage_audit",
            "hashing",
            "store",
            "ontology",
            "layout",
            "migrate",
        ],
    ),
    (
        "features",
        "Features & Time Series",
        "Feature selection (Chatterjee xi, mRMR, grouped permutation, SAGE, PCMCI), leak-free transforms (standard, robust, log1p, arcsinh, causal, Johnson SU), time-series engineering, regularization, and class imbalance.",
        [
            "transforms/__init__",
            "transforms/_base",
            "transforms/standard",
            "transforms/nonlinear",
            "transforms/causal",
            "transforms/johnson",
            "transforms/pipeline",
            "feature_selection/__init__",
            "feature_selection/schemas",
            "feature_selection/redundancy",
            "feature_selection/mrmr",
            "feature_selection/importance",
            "feature_selection/causal",
            "feature_selection/io",
            "feature_selection/pipeline",
            "timeseries",
            "regularization",
            "imbalance",
        ],
    ),
    (
        "nlp",
        "NLP & Serving",
        "Text and multi-label NLP primitives, label hierarchies, and trained encoder inference.",
        ["nlp", "serving"],
    ),
    (
        "training",
        "Training, Losses & HPO",
        "Multi-label PyTorch losses, SOTA optimizers, classification/ordinal/regression heads, PEFT LoRA, HF Trainer helpers, Numba-accelerated HEBO HPO, early stopping, and GPU auto-detection.",
        [
            "techniques",
            "technique_losses",
            "technique_optimizers",
            "technique_modules",
            "technique_trainer",
            "hpo/_base",
            "hpo/kernels_numba",
            "hpo/space",
            "hpo/math_utils",
            "hpo/gp",
            "hpo/optimizer",
            "early_stopping",
            "acceleration",
        ],
    ),
    (
        "uncertainty",
        "Calibration & Conformal",
        "Probability calibration (temperature, Platt, isotonic), split & CQR conformal prediction, quantile regression averaging (QRA), thresholds, and post-processing pipelines.",
        [
            "calibration",
            "conformal",
            "probabilistic",
            "thresholds",
            "multilabel_thresholds",
            "postprocess",
        ],
    ),
    (
        "forecasting",
        "Probabilistic Forecasting & Recalibration",
        "Distribution-free conformal time-series forecasting (AutoARIMA, AutoETS, AutoTheta, AutoMFLES, AutoTBATS, AutoCES, SCUM, intermittent, N-BEATS/N-HiTS, MSSA), Conformal Seasonal Pools (CSP/CSP+/CSP-Ultra), causal leakage audit, ForecastZero recalibration (Scaled CQR, ACI-CQR, recency-GEB quantiles), and calibration benchmark metrics.",
        [
            "forecasting/__init__",
            "forecasting/recalibration",
            "forecasting/metrics",
            "forecasting/causal_audit",
        ],
    ),
    (
        "eval",
        "Evaluation & Metrics",
        "Classification, ordinal, regression, and probabilistic metrics, paired bootstrap confidence intervals, and multi-stage cascade benchmarking.",
        ["evaluation", "metrics", "bootstrap_stats", "significance", "pipeline_benchmark"],
    ),
    (
        "viz",
        "Visualization",
        "Editorial matplotlib style engine, static study charts, imbalance/overfitting/probabilistic diagnostic plots, cascade charts, and galleries.",
        [
            "plot_style",
            "viz_plots/common",
            "viz_plots/confusion",
            "viz_plots/classification",
            "viz_plots/calibration",
            "viz_plots/comparison",
            "viz_ml/imbalance",
            "viz_ml/overfitting",
            "viz_ml/probabilistic",
            "plots_pipeline",
            "plots_gallery",
            "plots_ml_gallery",
        ],
    ),
    (
        "ops",
        "Tracking, Hub & Remote",
        "SQLite run tracking, Hugging Face Hub publishing policy, checkpoint release, Google Colab runner, and project scaffolding.",
        [
            "tracking",
            "hub",
            "checkpoint_publication",
            "remote/errors",
            "remote/driver",
            "remote/guards",
            "remote/bundle",
            "remote/transfer",
            "remote/runner",
            "scaffold",
        ],
    ),
    (
        "cli",
        "CLI (`kalibrium` / `kalibrium`)",
        "Typer command slices and TOON output helpers.",
        [
            "cli",
            "commands/data_config",
            "commands/eval_metrics",
            "commands/hub_cmd",
            "commands/plots",
            "commands/plot_renderers",
            "commands/reports",
            "commands/runs",
            "commands/shared",
            "commands/study",
        ],
    ),
]


def _first_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        clean = line.strip()
        if clean:
            return clean
    return ""


def _fmt_args(args: ast.arguments) -> str:
    parts: list[str] = []
    for a in args.posonlyargs:
        parts.append(a.arg)
    if args.posonlyargs:
        parts.append("/")
    for a in args.args:
        if a.arg not in ("self", "cls"):
            parts.append(a.arg)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for a in args.kwonlyargs:
        parts.append(a.arg)
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    text = ", ".join(parts)
    return text if len(text) <= 90 else text[:87] + "..."


def _parse_module(rel_stem: str) -> dict[str, object] | None:
    path = SRC_DIR / f"{rel_stem}.py"
    if not path.is_file():
        return None
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    line_count = len(source.splitlines())
    mod_name = f"kalibrium.{rel_stem.replace('/', '.')}"
    if mod_name.endswith(".__init__"):
        mod_name = mod_name.removesuffix(".__init__")

    classes: list[dict[str, object]] = []
    funcs: list[tuple[str, str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods: list[tuple[str, str, str]] = []
            for m in node.body:
                if isinstance(
                    m, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and not m.name.startswith("_"):
                    methods.append(
                        (m.name, _fmt_args(m.args), _first_line(ast.get_docstring(m)))
                    )
            classes.append(
                {
                    "name": node.name,
                    "doc": _first_line(ast.get_docstring(node)),
                    "methods": methods,
                }
            )
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and not node.name.startswith("_"):
            funcs.append(
                (node.name, _fmt_args(node.args), _first_line(ast.get_docstring(node)))
            )
    return {
        "module": mod_name,
        "path": path.relative_to(ROOT).as_posix(),
        "lines": line_count,
        "doc": _first_line(ast.get_docstring(tree)),
        "classes": classes,
        "functions": funcs,
    }


def _render_domain_page(
    slug: str, title: str, desc: str, stems: list[str]
) -> tuple[str, list[dict[str, object]]]:
    parsed = [m for stem in stems if (m := _parse_module(stem)) is not None]
    total_lines = sum(int(m["lines"]) for m in parsed)  # type: ignore[arg-type]
    total_classes = sum(len(m["classes"]) for m in parsed)  # type: ignore[arg-type]
    total_funcs = sum(len(m["functions"]) for m in parsed)  # type: ignore[arg-type]
    namespace = f"kalibrium.{slug}" if slug != "cli" else "kalibrium"

    lines = [
        f"# {title}",
        "",
        f"> {desc}",
        "",
        f"- **Namespace:** `{namespace}`",
        f"- **Modules:** `{len(parsed)}` · **Classes:** `{total_classes}` · **Functions:** `{total_funcs}` · **Lines:** `{total_lines:,}`",
        "",
        "## Overview",
        "",
        "| Module | Lines | Classes | Functions | Summary |",
        "|---|---:|---:|---:|---|",
    ]
    for m in parsed:
        lines.append(
            f"| `{m['module']}` | {m['lines']} | {len(m['classes'])} | {len(m['functions'])} | {m['doc']} |"  # type: ignore[arg-type]
        )
    lines.append("")

    for m in parsed:
        lines.append(f"## `{m['module']}`")
        lines.append("")
        if m["doc"]:
            lines.append(str(m["doc"]))
            lines.append("")
        lines.append(f"*Source:* `{m['path']}` ({m['lines']} lines)")
        lines.append("")
        classes: list[dict[str, object]] = m["classes"]  # type: ignore[assignment]
        funcs: list[tuple[str, str, str]] = m["functions"]  # type: ignore[assignment]
        if classes:
            lines.append("### Classes")
            lines.append("")
            for cls in classes:
                cdoc = f" — {cls['doc']}" if cls["doc"] else ""
                lines.append(f"#### `class {cls['name']}`{cdoc}")
                methods: list[tuple[str, str, str]] = cls["methods"]  # type: ignore[assignment]
                if methods:
                    lines.append("")
                    for mname, msig, mdoc in methods:
                        suffix = f": {mdoc}" if mdoc else ""
                        lines.append(f"- `{mname}({msig})`{suffix}")
                lines.append("")
        if funcs:
            lines.append("### Functions")
            lines.append("")
            for fname, fsig, fdoc in funcs:
                suffix = f": {fdoc}" if fdoc else ""
                lines.append(f"- **`{fname}({fsig})`**{suffix}")
            lines.append("")
    return "\n".join(lines) + "\n", parsed


def build_all() -> None:
    DOMAINS_DIR.mkdir(parents=True, exist_ok=True)
    index_lines = [
        "# API Reference (auto-generated)",
        "",
        f"Complete AST-generated reference across all **{len(DOMAINS)} domains** of Kalibrium.",
        "Regenerate with `uv run scripts/generate_docs.py`.",
        "",
        "| Domain | Namespace | Modules | Classes | Functions | Lines |",
        "|---|---|---:|---:|---:|---:|",
    ]
    llm_lines = [
        "# Kalibrium",
        "",
        "> Modular ML toolkit covering data versioning, purged splits, time-series features,",
        "> Numba-accelerated feature selection, NLP primitives & encoder serving, PyTorch losses",
        "> & optimizers, Numba HEBO HPO, calibration, conformal prediction, GPU probing, and charts.",
        "",
        "## Live Documentation",
        "- https://aiandcivilization.github.io/kalibrium/",
        "- [docs/architecture-audit.md](docs/architecture-audit.md): critical modularity review & refactoring roadmap.",
        "- [docs/feature-selection.md](docs/feature-selection.md): 3-stage pipeline replacing PPS matrices.",
        "- [docs/references.md](docs/references.md): 36 verified arXiv papers and peer-reviewed foundations.",
        "",
        "## Domains",
    ]

    total_bytes = 0
    for slug, title, desc, stems in DOMAINS:
        page_md, parsed = _render_domain_page(slug, title, desc, stems)
        out_path = DOMAINS_DIR / f"{slug}.md"
        out_path.write_text(page_md, encoding="utf-8")
        total_bytes += len(page_md)
        n_mod = len(parsed)
        n_cls = sum(len(m["classes"]) for m in parsed)  # type: ignore[arg-type]
        n_fn = sum(len(m["functions"]) for m in parsed)  # type: ignore[arg-type]
        n_ln = sum(int(m["lines"]) for m in parsed)  # type: ignore[arg-type]
        ns = f"`kalibrium.{slug}`" if slug != "cli" else "`kalibrium` / `kalibrium`"
        index_lines.append(
            f"| [{title}](domains/{slug}.md) | {ns} | {n_mod} | {n_cls} | {n_fn} | {n_ln:,} |"
        )
        llm_lines.append(f"### {title} (`docs/domains/{slug}.md`)")
        llm_lines.append(desc)
        for m in parsed:
            cnames = [str(c["name"]) for c in m["classes"]]  # type: ignore[index]
            fnames = [str(f[0]) for f in m["functions"]]  # type: ignore[index]
            symbols = ", ".join((cnames + fnames)[:10])
            llm_lines.append(f"- {m['module']}: {symbols}")
        llm_lines.append("")

    (DOCS_DIR / "api-reference.md").write_text(
        "\n".join(index_lines) + "\n", encoding="utf-8"
    )
    (ROOT / "llms.txt").write_text("\n".join(llm_lines) + "\n", encoding="utf-8")
    print(
        f"Generated {len(DOMAINS)} domain pages ({total_bytes:,} bytes), docs/api-reference.md, and llms.txt"
    )


if __name__ == "__main__":
    build_all()
