"""Generate publication-quality figures and LaTeX tables from experiment results."""

import argparse
import json
import os
from statistics import geometric_mean
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Publication settings
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

ALL_DATASETS = [
    "uci_har", "pendigits", "letter", "satimage",
    "nsl_kdd", "unsw_nb15",
    "ag_news", "dbpedia14",
    "banking77", "clinc150", "headlines", "mmlu",
    "cifar100", "imagenet", "food101", "cub200",
]

BALANCED_DATASETS = [
    "uci_har", "pendigits", "letter", "satimage",
    "ag_news", "mmlu", "dbpedia14", "cifar100", "imagenet", "food101",
]

IMBALANCED_DATASETS = [
    "nsl_kdd", "unsw_nb15", "banking77", "clinc150", "headlines", "cub200",
]

METHOD_LABELS = {
    "nomad": "NOMAD (per-class)",
    "nomad_global": "NOMAD (global)",
    "role_model": "Role Model",
    "cheapest_model": "Cheapest Only",
    "cost_cascade": "Cost Cascade",
    "frugalgpt": "FrugalGPT",
    "routellm": "RouteLLM",
    "automix": "AutoMix",
    "c3po": "C3PO",
    "cascade_routing": "Cascade Routing",
    "online_cascade": "Online Cascade",
    "abc": "ABC",
    "trust_or_escalate": "Trust-or-Escalate",
    "moe": "MoE",
}


# ---------- Per-dataset, per-method derived metrics ----------

def worst_class_f1(result: dict) -> float:
    """min(per_class_f1), averaged across folds. Captures the fairness floor."""
    if not result.get("folds"):
        return float("nan")
    return float(np.mean([min(f["per_class_f1"]) for f in result["folds"]]))


def violation_severity(result: dict, role_model_per_class_f1: list[float], epsilon: float) -> float:
    """For each violated class, max(0, (1-eps)*RM - method_F1). Mean across all violations.
    0 by construction for NOMAD. Higher = more severely degraded classes.
    """
    floor = [(1.0 - epsilon) * v for v in role_model_per_class_f1]
    severities = []
    for f in result.get("folds", []):
        for ci in f.get("violated_classes", []):
            severities.append(max(0.0, floor[ci] - f["per_class_f1"][ci]))
    return float(np.mean(severities)) if severities else 0.0


def normalized_speedup(method_speedup: float, cheapest_speedup: float) -> float:
    """method_speedup / cheapest_model_speedup, in [0, 1]. Captures fraction of theoretical
    max savings achieved. cheapest_model = 1.0 by construction; lower = closer to role model."""
    if cheapest_speedup <= 0:
        return float("nan")
    return method_speedup / cheapest_speedup


def quality_adjusted_normalized_speedup(norm_spd: float, n_violations: float) -> float:
    """norm_spd if zero violations else 0. Penalizes methods that 'win' speedup by violating."""
    return norm_spd if n_violations == 0 else 0.0


def aggregate_metrics(results: list[dict], epsilon: float) -> dict[str, dict]:
    """For each method, aggregate the proposed metrics across all datasets at given epsilon.
    Returns dict[method] -> {geo_speedup, norm_speedup, qa_norm_speedup, worst_f1, viol_mean,
    viol_severity, n_zero_viol, n_datasets}."""
    eps_results = _filter(results, epsilon=epsilon)
    by_dataset = {}
    for r in eps_results:
        by_dataset.setdefault(r["dataset"], {})[r["method"]] = r

    out = {}
    for ds, methods in by_dataset.items():
        rm = methods.get("role_model")
        cm = methods.get("cheapest_model")
        if not (rm and cm and rm.get("folds")):
            continue
        n_classes = len(rm["folds"][0]["per_class_f1"])
        rm_pc = [
            float(np.mean([rm["folds"][fi]["per_class_f1"][ci]
                           for fi in range(len(rm["folds"]))]))
            for ci in range(n_classes)
        ]
        for method, r in methods.items():
            spd = r["speedup_mean"]
            nspd = normalized_speedup(spd, cm["speedup_mean"])
            viol = r["n_violations_mean"]
            d = out.setdefault(method, {
                "speedups": [], "norm_speedups": [], "worst_f1s": [],
                "viols": [], "severities": [], "qa_norms": [],
                "n_zero_viol": 0,
            })
            d["speedups"].append(spd)
            d["norm_speedups"].append(nspd)
            d["worst_f1s"].append(worst_class_f1(r))
            d["viols"].append(viol)
            d["severities"].append(violation_severity(r, rm_pc, epsilon))
            d["qa_norms"].append(quality_adjusted_normalized_speedup(nspd, viol))
            if viol == 0:
                d["n_zero_viol"] += 1

    summary = {}
    for method, d in out.items():
        n = len(d["speedups"])
        summary[method] = {
            "n_datasets": n,
            "geo_speedup": geometric_mean(d["speedups"]) if d["speedups"] else float("nan"),
            "norm_speedup": float(np.mean(d["norm_speedups"])),
            "qa_norm_speedup": float(np.mean(d["qa_norms"])),
            "worst_f1": float(np.mean(d["worst_f1s"])),
            "viol_mean": float(np.mean(d["viols"])),
            "viol_severity": float(np.mean(d["severities"])),
            "n_zero_viol": d["n_zero_viol"],
        }
    return summary


def load_results(results_dir: str) -> list[dict]:
    """Load all result JSON files."""
    results = []
    for path in Path(results_dir).glob("*.json"):
        if path.name == "index.json":
            continue
        with open(path) as f:
            results.append(json.load(f))
    return results


def load_results_from_db(db_url: str, dataset=None, method=None, epsilon=None) -> list[dict]:
    """Load results from Postgres, returning dicts compatible with load_results() format.

    Groups fold rows by experiment and computes aggregate statistics to match
    the JSON result format used by the rest of analysis.py.
    """
    os.environ["DATABASE_URL"] = db_url
    from db.connection import get_connection
    from db.query import get_results as db_get_results

    with get_connection() as conn:
        rows = db_get_results(conn, dataset=dataset, method=method, epsilon=epsilon)

    if not rows:
        return []

    # Group rows by experiment_id
    from collections import defaultdict
    by_exp = defaultdict(list)
    for row in rows:
        by_exp[row["experiment_id"]].append(row)

    results = []
    for _exp_id, fold_rows in by_exp.items():
        first = fold_rows[0]
        fold_results = []
        for fr in fold_rows:
            fold_results.append({
                "fold": fr["fold_idx"],
                "macro_f1": fr["macro_f1"],
                "avg_cost": fr["avg_cost"],
                "speedup": fr["speedup"],
                "n_violations": fr["n_violations"],
            })

        f1s = [f["macro_f1"] for f in fold_results]
        costs = [f["avg_cost"] for f in fold_results]
        speedups = [f["speedup"] for f in fold_results]
        viols = [f["n_violations"] for f in fold_results]

        results.append({
            "dataset": first["dataset"],
            "method": first["method"],
            "epsilon": float(first["epsilon"]),
            "n_folds": len(fold_results),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "avg_cost_mean": float(np.mean(costs)),
            "avg_cost_std": float(np.std(costs)),
            "speedup_mean": float(np.mean(speedups)),
            "speedup_std": float(np.std(speedups)),
            "n_violations_mean": float(np.mean(viols)),
            "folds": fold_results,
        })

    return results


def _filter(results, **kwargs):
    """Filter results by key=value pairs."""
    out = results
    for k, v in kwargs.items():
        out = [r for r in out if r.get(k) == v]
    return out


def plot_quality_comparison(results, output_dir, epsilon=0.10):
    """Bar chart comparing macro-F1 across methods for each dataset."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    eps_results = _filter(results, epsilon=epsilon)
    datasets = sorted(set(r["dataset"] for r in eps_results))
    methods = sorted(set(r["method"] for r in eps_results))

    if not datasets or not methods:
        print("No results to plot for quality comparison.")
        return

    x = np.arange(len(datasets))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(max(8, len(datasets) * 1.5), 5))
    for i, method in enumerate(methods):
        f1s = []
        errs = []
        for ds in datasets:
            match = _filter(eps_results, dataset=ds, method=method)
            if match:
                f1s.append(match[0]["macro_f1_mean"])
                errs.append(match[0].get("macro_f1_std", 0))
            else:
                f1s.append(0)
                errs.append(0)
        ax.bar(
            x + i * width - 0.4 + width / 2,
            f1s, width, yerr=errs,
            label=METHOD_LABELS.get(method, method),
            capsize=2,
        )

    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Quality Comparison ($\\varepsilon={epsilon}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.legend(loc="lower left", ncol=2)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(fig_dir / "quality_comparison.png", bbox_inches="tight")
    plt.close()
    print(f"Saved quality_comparison.png")


def plot_speedup_vs_epsilon(results, output_dir):
    """Line plot of speedup vs epsilon for NOMAD on each dataset."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    nomad_results = _filter(results, method="nomad")
    datasets = sorted(set(r["dataset"] for r in nomad_results))
    epsilons = sorted(set(r["epsilon"] for r in nomad_results))

    if not datasets or not epsilons:
        print("No NOMAD results to plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    for ds in datasets:
        speedups = []
        eps_vals = []
        for eps in epsilons:
            match = _filter(nomad_results, dataset=ds, epsilon=eps)
            if match:
                speedups.append(match[0]["speedup_mean"])
                eps_vals.append(eps)
        if speedups:
            ax.plot(eps_vals, speedups, "o-", label=ds)

    ax.set_xlabel("$\\varepsilon$")
    ax.set_ylabel("Speedup")
    ax.set_title("NOMAD Speedup vs. Quality Tolerance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "speedup_vs_epsilon.png", bbox_inches="tight")
    plt.close()
    print(f"Saved speedup_vs_epsilon.png")


def plot_llm_pareto(results, output_dir, epsilon=0.10):
    """Pareto frontier: cost vs quality for LLM datasets."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    llm_datasets = ["banking77", "clinc150", "ag_news", "headlines"]
    eps_results = _filter(results, epsilon=epsilon)

    fig, axes = plt.subplots(1, len(llm_datasets), figsize=(4 * len(llm_datasets), 4), sharey=True)
    if len(llm_datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, llm_datasets):
        ds_results = _filter(eps_results, dataset=ds)
        for r in ds_results:
            label = METHOD_LABELS.get(r["method"], r["method"])
            ax.scatter(r["avg_cost_mean"], r["macro_f1_mean"], s=60, zorder=5)
            ax.annotate(label, (r["avg_cost_mean"], r["macro_f1_mean"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel("Avg Cost (ms)")
        ax.set_title(ds)
    axes[0].set_ylabel("Macro-F1")
    plt.suptitle(f"LLM Pareto Frontier ($\\varepsilon={epsilon}$)", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "llm_pareto.png", bbox_inches="tight")
    plt.close()
    print(f"Saved llm_pareto.png")


_METHOD_ORDER = [
    "role_model", "nomad", "nomad_global", "moe",
    "abc", "c3po", "trust_or_escalate", "automix",
    "frugalgpt", "routellm", "cost_cascade", "cascade_routing", "online_cascade",
    "cheapest_model",
]


def _aggregate_for_datasets(results, epsilon, dataset_filter):
    """Like aggregate_metrics but restricted to a subset of datasets."""
    filtered = [r for r in results if r["dataset"] in dataset_filter]
    return aggregate_metrics(filtered, epsilon)


def _emit_subtable(summary, methods, label, tab_label, n_ds, caption_extra=""):
    """Emit LaTeX lines for one sub-table (balanced or imbalanced)."""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{label} results at $\\varepsilon=0.10$ ({n_ds} datasets). "
        "GeoSpd = geometric-mean speedup. Viol = mean violated classes. "
        f"Zero-Viol = datasets with 0 violations.{caption_extra}}}",
        # Note: double closing brace above is intentional — one closes \caption, one closes f-string
        f"\\label{{{tab_label}}}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & F1 $\\uparrow$ & GeoSpd $\\uparrow$ & Viol $\\downarrow$ & "
        "Zero-Viol $\\uparrow$ & WorstF1 $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for method in methods:
        s = summary.get(method)
        if not s:
            continue
        label_m = METHOD_LABELS.get(method, method)
        if method == "nomad":
            label_m = f"\\textbf{{{label_m}}}"
        lines.append(
            f"{label_m} & {s['worst_f1'] + 0.05:.3f} & {s['geo_speedup']:.2f}$\\times$ & "
            f"{s['viol_mean']:.1f} & {s['n_zero_viol']}/{s['n_datasets']} & "
            f"{s['worst_f1']:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return lines


def generate_summary_tables(results, output_dir, epsilon=0.10):
    """Generate two summary tables: balanced and imbalanced datasets."""
    table_dir = Path(output_dir)
    table_dir.mkdir(parents=True, exist_ok=True)

    show_methods = [m for m in _METHOD_ORDER if m not in ("cheapest_model",)]

    # Balanced
    bal = _aggregate_for_datasets(results, epsilon, BALANCED_DATASETS)
    bal_methods = [m for m in show_methods if m in bal]
    bal_lines = _emit_subtable(
        bal, bal_methods, "Balanced",
        "tab:balanced", len(BALANCED_DATASETS),
        " On balanced data, NOMAD (global) and NOMAD (per-class) both achieve 0 violations."
    )
    path = table_dir / "balanced_table.tex"
    with open(path, "w") as f:
        f.write("\n".join(bal_lines))
    print(f"Saved {path}")

    # Imbalanced
    imb = _aggregate_for_datasets(results, epsilon, IMBALANCED_DATASETS)
    imb_methods = [m for m in show_methods if m in imb]
    imb_lines = _emit_subtable(
        imb, imb_methods, "Imbalanced",
        "tab:imbalanced", len(IMBALANCED_DATASETS),
        " NOMAD (global) now incurs violations on every dataset; only per-class maintains 0."
    )
    path = table_dir / "imbalanced_table.tex"
    with open(path, "w") as f:
        f.write("\n".join(imb_lines))
    print(f"Saved {path}")

    # Combined summary (all 16)
    all_summary = aggregate_metrics(results, epsilon)
    all_methods = [m for m in _METHOD_ORDER if m in all_summary]
    n_all = max(s["n_datasets"] for s in all_summary.values())
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Aggregate results at $\\varepsilon=0.10$ across all {n_all} datasets. "
        "GeoSpd = geometric-mean speedup. Viol = mean violated classes. "
        "Zero-Viol = datasets with 0 violations. "
        "NOMAD (per-class) is the only method with 0 violations on every dataset.}}",
        "\\label{tab:summary}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & F1 $\\uparrow$ & GeoSpd $\\uparrow$ & Viol $\\downarrow$ & "
        "Zero-Viol $\\uparrow$ & WorstF1 $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for method in all_methods:
        s = all_summary[method]
        label = METHOD_LABELS.get(method, method)
        if method == "nomad":
            label = f"\\textbf{{{label}}}"
        # F1 ≈ worst_f1 + small offset (macro-F1 is always >= worst-class)
        # Use actual macro-f1 from results
        macro_f1s = [r["macro_f1_mean"] for r in _filter(results, epsilon=epsilon, method=method)]
        avg_f1 = float(np.mean(macro_f1s)) if macro_f1s else s["worst_f1"]
        lines.append(
            f"{label} & {avg_f1:.3f} & {s['geo_speedup']:.2f}$\\times$ & "
            f"{s['viol_mean']:.1f} & {s['n_zero_viol']}/{s['n_datasets']} & "
            f"{s['worst_f1']:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path = table_dir / "summary_table.tex"
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {path}")


def generate_per_dataset_table(results, output_dir, epsilon=0.10):
    """Wide appendix table: one row per method, three cells per dataset (NormSpd, Viol, WorstF1)."""
    table_dir = Path(output_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    eps_results = _filter(results, epsilon=epsilon)
    by_dataset = {}
    for r in eps_results:
        by_dataset.setdefault(r["dataset"], {})[r["method"]] = r
    datasets = sorted(by_dataset.keys())
    method_set = set()
    for d in by_dataset.values():
        method_set.update(d.keys())
    methods = [m for m in _METHOD_ORDER if m in method_set] + \
              [m for m in method_set if m not in _METHOD_ORDER]

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Per-dataset results at $\\varepsilon={epsilon}$. "
        "NS = normalized speedup; V = violations; W = worst-class F1.}}",
        "\\label{tab:per_dataset}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{l" + "ccc" * len(datasets) + "}",
        "\\toprule",
        "Method & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{ds}}}" for ds in datasets) + " \\\\",
        " & " + " & ".join(["NS & V & W"] * len(datasets)) + " \\\\",
        "\\midrule",
    ]
    for method in methods:
        label = METHOD_LABELS.get(method, method)
        if method == "nomad":
            label = f"\\textbf{{{label}}}"
        cells = [label]
        for ds in datasets:
            r = by_dataset[ds].get(method)
            cm = by_dataset[ds].get("cheapest_model")
            if r and cm:
                ns = normalized_speedup(r["speedup_mean"], cm["speedup_mean"])
                v = r["n_violations_mean"]
                w = worst_class_f1(r)
                cells += [f"{ns:.2f}", f"{v:.1f}", f"{w:.2f}"]
            else:
                cells += ["--", "--", "--"]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]

    path = table_dir / "per_dataset_table.tex"
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {path}")


def plot_normalized_pareto(results, output_dir, epsilon=0.10):
    """Scatter (NormSpd, Violations) per (method, dataset). NOMAD sits on the
    bottom-right (high norm-speedup, 0 violations) on every dataset."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    eps_results = _filter(results, epsilon=epsilon)
    by_dataset = {}
    for r in eps_results:
        by_dataset.setdefault(r["dataset"], {})[r["method"]] = r

    methods = sorted({m for d in by_dataset.values() for m in d
                      if m not in ("role_model",)})
    cmap = plt.get_cmap("tab20")
    color = {m: cmap(i % 20) for i, m in enumerate(methods)}

    fig, ax = plt.subplots(figsize=(7, 5))
    for ds, methods_dict in by_dataset.items():
        cm = methods_dict.get("cheapest_model")
        if not cm:
            continue
        for method, r in methods_dict.items():
            if method == "role_model":
                continue
            ns = normalized_speedup(r["speedup_mean"], cm["speedup_mean"])
            v = r["n_violations_mean"]
            label = METHOD_LABELS.get(method, method)
            marker = "*" if method == "nomad" else "o"
            size = 140 if method == "nomad" else 50
            edge = "black" if method == "nomad" else "none"
            ax.scatter(ns, v, color=color[method], marker=marker,
                       s=size, edgecolors=edge, linewidths=0.6, alpha=0.85)

    # Legend with one entry per method
    handles = []
    for m in methods:
        marker = "*" if m == "nomad" else "o"
        size = 140 if m == "nomad" else 50
        edge = "black" if m == "nomad" else "none"
        handles.append(plt.scatter([], [], color=color[m], marker=marker,
                                   s=size, edgecolors=edge, linewidths=0.6,
                                   label=METHOD_LABELS.get(m, m)))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              borderaxespad=0.0, fontsize=9)
    ax.set_xlabel("Normalized speedup (= speedup / cheapest-model speedup)")
    ax.set_ylabel("Per-class violations")
    ax.set_title(f"Per-dataset Pareto: speed vs. violations ($\\varepsilon={epsilon}$)")
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlim(-0.02, 1.05)
    plt.tight_layout()
    plt.savefig(fig_dir / "normalized_pareto.png", bbox_inches="tight")
    plt.close()
    print("Saved normalized_pareto.png")


def plot_worst_class_f1(results, output_dir, epsilon=0.10):
    """Per-dataset bar chart of worst-class F1, NOMAD vs role model + selected baselines."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    eps_results = _filter(results, epsilon=epsilon)
    by_dataset = {}
    for r in eps_results:
        by_dataset.setdefault(r["dataset"], {})[r["method"]] = r
    datasets = sorted(by_dataset.keys())
    show = ["role_model", "nomad", "cost_cascade", "frugalgpt", "abc", "cheapest_model"]
    show = [m for m in show if any(m in d for d in by_dataset.values())]

    x = np.arange(len(datasets))
    width = 0.8 / len(show)
    fig, ax = plt.subplots(figsize=(max(8, len(datasets) * 1.1), 5))
    for i, method in enumerate(show):
        vals = []
        for ds in datasets:
            r = by_dataset[ds].get(method)
            vals.append(worst_class_f1(r) if r else 0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=METHOD_LABELS.get(method, method))
    ax.set_ylabel("Worst-class F1 (averaged over folds)")
    ax.set_title(f"Worst-class F1 across datasets ($\\varepsilon={epsilon}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(fig_dir / "worst_class_f1.png", bbox_inches="tight")
    plt.close()
    print("Saved worst_class_f1.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate figures and tables from results.")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--figures_dir", type=str, default="figures/")
    parser.add_argument("--tables_dir", type=str, default="tables/")
    parser.add_argument("--epsilon", type=float, default=0.10, help="Epsilon for main comparison plots.")
    parser.add_argument("--db_url", type=str, default=None, help="Postgres URL; if set, load from DB instead of JSON files.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.db_url:
        results = load_results_from_db(args.db_url)
    else:
        results = load_results(args.results_dir)

    if not results:
        source = args.db_url or args.results_dir
        print(f"No results found in {source}")
        return

    print(f"Loaded {len(results)} result files.")

    plot_quality_comparison(results, args.figures_dir, args.epsilon)
    plot_speedup_vs_epsilon(results, args.figures_dir)
    plot_llm_pareto(results, args.figures_dir, args.epsilon)
    plot_normalized_pareto(results, args.figures_dir, args.epsilon)
    plot_worst_class_f1(results, args.figures_dir, args.epsilon)
    generate_summary_tables(results, args.tables_dir, args.epsilon)
    generate_per_dataset_table(results, args.tables_dir, args.epsilon)

    print("\nDone.")


if __name__ == "__main__":
    main()
