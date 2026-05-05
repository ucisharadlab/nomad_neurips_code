"""LLM classification experiments (BANKING77, CLINC150, AG News, HEADLINES, MMLU, DBpedia-14).

Loads pre-computed LLM predictions/probabilities and runs NOMAD + baselines.
LLM inference is done separately via models/llm_classifier.py.
"""

import argparse
import json
import os
import numpy as np
from pathlib import Path

from datasets.loader import load_dataset
from models.wrapper import LLMModelWrapper
from nomad.cascade import NomadCascade
from nomad.confusion import ConfusionAnalyzer
from nomad.metrics import evaluate_cascade

RANDOM_SEED = 42

# Model names and expected latencies (ms) from vLLM benchmarks
LLM_MODELS = [
    ("qwen2.5-7b", 50.0),
    ("llama3.1-8b", 55.0),
    ("qwen2.5-32b", 180.0),
    ("llama3.1-70b", 800.0),
    ("qwen2.5-72b", 820.0),
]


def load_llm_portfolio(dataset: str, predictions_dir: str) -> list[tuple[str, LLMModelWrapper]]:
    """Load pre-computed LLM predictions from .npz files.

    Expected file format: {predictions_dir}/{dataset}_{model_name}.npz
    Each .npz contains: predictions (N,), probabilities (N, n_classes), latency_ms (scalar)
    """
    pred_dir = Path(predictions_dir)
    portfolio = []

    for model_name, default_cost in LLM_MODELS:
        npz_path = pred_dir / f"{dataset}_{model_name}.npz"
        if not npz_path.exists():
            print(f"  [SKIP] {model_name}: {npz_path} not found")
            continue

        data = np.load(npz_path)
        predictions = data["predictions"]
        probabilities = data["probabilities"]
        cost_ms = float(data["latency_ms"]) if "latency_ms" in data else default_cost

        wrapper = LLMModelWrapper(
            name=model_name,
            predictions=predictions,
            probabilities=probabilities,
            cost_ms=cost_ms,
        )
        portfolio.append((model_name, wrapper))
        print(f"  Loaded {model_name}: {len(predictions)} samples, cost={cost_ms:.1f} ms")

    if not portfolio:
        raise FileNotFoundError(
            f"No pre-computed predictions found in {pred_dir} for dataset '{dataset}'. "
            f"Run models/llm_classifier.py first."
        )

    # Sort by cost
    portfolio.sort(key=lambda x: x[1].cost)
    return portfolio


def run_experiment(dataset, method, epsilon, n_folds, output_dir, predictions_dir, db_conn=None):
    """Run LLM experiment."""
    print(f"\n=== {dataset} | {method} | eps={epsilon} ===")

    # DB idempotency check
    if db_conn is not None:
        from db.store import experiment_exists
        if experiment_exists(db_conn, dataset, method, epsilon):
            print(f"  [SKIP-DB] Already in database.")
            return None

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(dataset)
    n_classes = len(class_names)

    # Load pre-computed LLM predictions
    portfolio = load_llm_portfolio(dataset, predictions_dir)
    model_names = [name for name, _ in portfolio]
    models = [wrapper for _, wrapper in portfolio]
    role_model_idx = len(models) - 1  # Most expensive = best

    # For LLM experiments, X_val/X_test are text arrays.
    # We use integer indices so LLMModelWrapper can look up pre-computed results.
    n_val = len(y_val)
    n_test = len(y_test)
    X_val_idx = np.arange(n_val).reshape(-1, 1)
    X_test_idx = np.arange(n_val, n_val + n_test).reshape(-1, 1)

    from sklearn.model_selection import StratifiedKFold

    fold_results = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    # Cross-validate on val+test indices
    all_idx = np.arange(n_val + n_test).reshape(-1, 1)
    all_y = np.concatenate([y_val, y_test])

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(all_idx, all_y)):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        X_vl = all_idx[train_idx]
        y_vl = all_y[train_idx]
        X_te = all_idx[test_idx]
        y_te = all_y[test_idx]

        if method in ("nomad", "nomad_global", "nomad_fixed"):
            cascade = NomadCascade(
                models=models, role_model_idx=role_model_idx, epsilon=epsilon,
                safety_scope="global" if method == "nomad_global" else "per_class",
                dynamic_reorder=method != "nomad_fixed",
            )
            cascade.fit(X_vl, y_vl)
            preds, costs, _ = cascade.predict(X_te)
            metrics = evaluate_cascade(
                y_te, preds, costs,
                role_model_quality=cascade.role_model_quality,
                role_model_cost=models[role_model_idx].cost,
                epsilon=epsilon,
                n_classes=n_classes,
            )
        else:
            # Baseline
            from experiments.exp_tabular import _load_baseline
            baseline = _load_baseline(method)
            baseline.fit(X_vl, y_vl, models, role_model_idx)
            preds, costs = baseline.classify(X_te, models)

            analyzer = ConfusionAnalyzer(n_classes, epsilon)
            rm_cm = analyzer.compute_confusion_matrix(models[role_model_idx], X_vl, y_vl)
            class_counts = np.bincount(y_vl, minlength=n_classes).astype(float)
            rm_quality = analyzer.per_class_f1_weighted(rm_cm, class_counts)

            metrics = evaluate_cascade(
                y_te, preds, costs,
                role_model_quality=rm_quality,
                role_model_cost=models[role_model_idx].cost,
                epsilon=epsilon,
                n_classes=n_classes,
            )

        metrics["fold"] = fold_idx
        metrics["model_names"] = model_names
        fold_results.append(metrics)

    # Aggregate
    agg = {
        "dataset": dataset,
        "method": method,
        "epsilon": epsilon,
        "n_folds": n_folds,
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_results])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_results])),
        "avg_cost_mean": float(np.mean([r["avg_cost"] for r in fold_results])),
        "avg_cost_std": float(np.std([r["avg_cost"] for r in fold_results])),
        "speedup_mean": float(np.mean([r["speedup"] for r in fold_results])),
        "speedup_std": float(np.std([r["speedup"] for r in fold_results])),
        "n_violations_mean": float(np.mean([r["n_violations"] for r in fold_results])),
        "folds": fold_results,
    }

    output_path = Path(output_dir) / f"{dataset}_{method}_{epsilon:.2f}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Store to database
    if db_conn is not None:
        from db.store import store_experiment, store_fold, store_per_class_metrics
        exp_id = store_experiment(db_conn, dataset, method, epsilon)
        if exp_id is not None:
            for fr in fold_results:
                fold_id = store_fold(
                    db_conn, exp_id, fr["fold"], fr["macro_f1"], fr["avg_cost"],
                    fr["speedup"], fr["n_violations"],
                    violated_classes=fr.get("violated_classes"),
                )
                if fold_id is not None and fr.get("per_class_metrics"):
                    store_per_class_metrics(db_conn, fold_id, fr["per_class_metrics"])
            db_conn.commit()
            print(f"  Results stored to database (experiment_id={exp_id}).")

    return agg


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM classification experiments.")
    parser.add_argument(
        "--dataset", type=str, required=True,
        choices=["banking77", "clinc150", "ag_news", "headlines", "mmlu", "dbpedia14"],
    )
    parser.add_argument("--method", type=str, default="nomad")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--predictions_dir", type=str, default="predictions/")
    parser.add_argument("--db_url", type=str, default=None, help="Postgres URL (overrides DATABASE_URL env var).")
    return parser.parse_args()


def main():
    args = parse_args()

    db_conn = None
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url
    if os.environ.get("DATABASE_URL"):
        from db.connection import init_db, get_connection
        init_db()
        db_conn = get_connection().__enter__()

    run_experiment(
        args.dataset, args.method, args.epsilon, args.n_folds,
        args.output_dir, args.predictions_dir, db_conn=db_conn,
    )


if __name__ == "__main__":
    main()
