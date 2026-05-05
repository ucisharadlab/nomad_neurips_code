"""Tabular dataset experiments (NSL-KDD, UNSW-NB15, UCI HAR).

Trains a portfolio of sklearn models, measures inference costs, runs NOMAD + baselines.
"""

import argparse
import json
import os
import time
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from datasets.loader import load_dataset
from models.wrapper import SklearnModelWrapper
from nomad.cascade import NomadCascade
from nomad.metrics import evaluate_cascade
from baselines.base import Baseline
from baselines.role_model import RoleModelBaseline

RANDOM_SEED = 42
N_COST_SAMPLES = 1000


def select_role_model(models, X_val, y_val, n_classes):
    """Select the role model as the highest macro-F1 model on validation data."""
    from sklearn.metrics import f1_score
    best_idx = 0
    best_f1 = -1.0
    for i, model in enumerate(models):
        preds, _ = model.predict(X_val)
        f1 = f1_score(y_val, preds, labels=range(n_classes), average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_idx = i
    return best_idx


def _try_import_xgboost():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except ImportError:
        return None


def build_model_portfolio(X_train, y_train, n_classes):
    """Train model portfolio and measure inference costs.

    Returns list of (name, SklearnModelWrapper) sorted by cost (cheap to expensive).
    """
    XGBClassifier = _try_import_xgboost()

    model_specs = [
        ("LogReg", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, n_jobs=-1)),
        ("DecisionTree", DecisionTreeClassifier(random_state=RANDOM_SEED)),
        ("KNN", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)),
        ("MLP_64", MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, early_stopping=True, random_state=RANDOM_SEED)),
        ("MLP_128_64", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=RANDOM_SEED)),
        ("MLP_256_128_64", MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=200, early_stopping=True, random_state=RANDOM_SEED)),
    ]
    if XGBClassifier is not None:
        model_specs.insert(4, (
            "XGBoost",
            XGBClassifier(
                n_estimators=100,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ))

    portfolio = []
    for name, clf in model_specs:
        print(f"  Training {name}...")
        clf.fit(X_train, y_train)

        # Measure inference cost
        sample = X_train[:N_COST_SAMPLES]
        start = time.perf_counter()
        clf.predict(sample)
        clf.predict_proba(sample)
        elapsed_ms = (time.perf_counter() - start) * 1000 / len(sample)

        wrapper = SklearnModelWrapper(clf, cost_ms=elapsed_ms)
        portfolio.append((name, wrapper))
        print(f"    {name}: cost={elapsed_ms:.3f} ms/sample")

    # Sort by cost
    portfolio.sort(key=lambda x: x[1].cost)
    return portfolio


def _load_baseline(method_name: str, epsilon: float = 0.10) -> Baseline:
    """Load a baseline by name, passing epsilon to methods that use it."""
    if method_name == "role_model":
        return RoleModelBaseline()
    if method_name == "cheapest_model":
        from baselines.cheapest_model import CheapestModelBaseline
        return CheapestModelBaseline()
    if method_name == "cost_cascade":
        from baselines.cost_cascade import CostCascade
        return CostCascade(epsilon=epsilon)
    if method_name == "frugalgpt":
        from baselines.frugalgpt import FrugalGPT
        return FrugalGPT()
    if method_name == "routellm":
        from baselines.routellm import RouteLLM
        return RouteLLM()
    if method_name == "automix":
        from baselines.automix import AutoMix
        return AutoMix(epsilon=epsilon)
    if method_name == "c3po":
        from baselines.c3po import C3PO
        return C3PO()
    if method_name == "cascade_routing":
        from baselines.cascade_routing import CascadeRouting
        return CascadeRouting(epsilon=epsilon)
    if method_name == "online_cascade":
        from baselines.online_cascade import OnlineCascade
        return OnlineCascade()
    if method_name == "trust_or_escalate":
        from baselines.trust_or_escalate import TrustOrEscalate
        return TrustOrEscalate()
    if method_name == "abc":
        from baselines.abc import ABC
        return ABC()
    if method_name == "moe":
        from baselines.moe import MixtureOfExperts
        return MixtureOfExperts()
    if method_name == "c3po":
        from baselines.c3po import C3PO
        return C3PO()
    raise ValueError(f"Unknown method: {method_name}")


def _test_role_model_quality(models, role_model_idx, X_test, y_test, n_classes):
    """Compute role model per-class F1 on test data for fair violation checking."""
    from nomad.confusion import ConfusionAnalyzer
    analyzer = ConfusionAnalyzer(n_classes, epsilon=0.0)
    rm_cm = analyzer.compute_confusion_matrix(models[role_model_idx], X_test, y_test)
    class_counts = np.bincount(y_test, minlength=n_classes).astype(float)
    return analyzer.per_class_f1_weighted(rm_cm, class_counts)


def run_nomad(models, role_model_idx, epsilon, X_val, y_val, X_test, y_test, n_classes,
              safety_scope="per_class", dynamic_reorder=True):
    """Run NOMAD cascade and return evaluation metrics.

    safety_scope='global' selects the NOMAD-Global ablation (macro-F1
    contract instead of per-class). dynamic_reorder=False selects the
    NOMAD-Fixed ablation (cheap-to-expensive order with no per-input
    reordering).
    """
    cascade = NomadCascade(
        models=models,
        role_model_idx=role_model_idx,
        epsilon=epsilon,
        safety_scope=safety_scope,
        dynamic_reorder=dynamic_reorder,
    )
    cascade.fit(X_val, y_val)

    preds, costs, _ = cascade.predict(X_test)

    # Use test-set role model quality for fair violation checking
    rm_quality_test = _test_role_model_quality(models, role_model_idx, X_test, y_test, n_classes)
    metrics = evaluate_cascade(
        y_test, preds, costs,
        role_model_quality=rm_quality_test,
        role_model_cost=models[role_model_idx].cost,
        epsilon=epsilon,
        n_classes=n_classes,
    )
    return metrics


def run_baseline(method_name, models, role_model_idx, X_val, y_val, X_test, y_test, epsilon, n_classes):
    """Run a baseline method and return evaluation metrics."""
    baseline = _load_baseline(method_name, epsilon=epsilon)
    baseline.fit(X_val, y_val, models, role_model_idx)
    preds, costs = baseline.classify(X_test, models)

    # Use test-set role model quality for fair violation checking
    rm_quality_test = _test_role_model_quality(models, role_model_idx, X_test, y_test, n_classes)

    metrics = evaluate_cascade(
        y_test, preds, costs,
        role_model_quality=rm_quality_test,
        role_model_cost=models[role_model_idx].cost,
        epsilon=epsilon,
        n_classes=n_classes,
    )
    return metrics


def run_experiment(dataset, method, epsilon, n_folds, output_dir, db_conn=None):
    """Run a single (dataset, method, epsilon) experiment with cross-validation."""
    print(f"\n=== {dataset} | {method} | eps={epsilon} ===")

    # DB idempotency check
    if db_conn is not None:
        from db.store import experiment_exists
        if experiment_exists(db_conn, dataset, method, epsilon):
            print(f"  [SKIP-DB] Already in database.")
            return None

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(dataset)
    n_classes = len(class_names)

    from sklearn.model_selection import StratifiedKFold

    # For cross-validation, combine train+val and re-split
    X_all = np.concatenate([X_train, X_val], axis=0)
    y_all = np.concatenate([y_train, y_val], axis=0)

    fold_results = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_vl, y_vl = X_all[val_idx], y_all[val_idx]

        # Build model portfolio
        portfolio = build_model_portfolio(X_tr, y_tr, n_classes)
        model_names = [name for name, _ in portfolio]
        models = [wrapper for _, wrapper in portfolio]
        role_model_idx = select_role_model(models, X_vl, y_vl, n_classes)

        if method in ("nomad", "nomad_global", "nomad_fixed"):
            metrics = run_nomad(
                models, role_model_idx, epsilon, X_vl, y_vl, X_test, y_test, n_classes,
                safety_scope="global" if method == "nomad_global" else "per_class",
                dynamic_reorder=method != "nomad_fixed",
            )
        else:
            metrics = run_baseline(
                method, models, role_model_idx, X_vl, y_vl, X_test, y_test, epsilon, n_classes
            )

        metrics["fold"] = fold_idx
        metrics["model_names"] = model_names
        fold_results.append(metrics)

    # Aggregate across folds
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
    parser = argparse.ArgumentParser(description="Run tabular experiments.")
    parser.add_argument("--dataset", type=str, required=True, choices=["nsl_kdd", "unsw_nb15", "uci_har"])
    parser.add_argument("--method", type=str, default="nomad")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/")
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

    run_experiment(args.dataset, args.method, args.epsilon, args.n_folds, args.output_dir, db_conn=db_conn)


if __name__ == "__main__":
    main()
