"""Efficient batch runner for text classification experiments.

Trains BERT-family portfolio ONCE per fold, caches to disk,
then runs all methods x epsilons. Same pattern as run_tabular_batch.py.
"""

import json
import pickle
import numpy as np
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from datasets.loader import load_dataset
from experiments.exp_text import build_text_portfolio, RANDOM_SEED
from experiments.exp_tabular import (
    run_nomad, run_baseline, select_role_model, _test_role_model_quality,
)

ALL_METHODS = [
    "nomad", "role_model", "cheapest_model", "cost_cascade",
    "abc", "frugalgpt", "routellm", "automix", "c3po",
    "cascade_routing", "online_cascade", "trust_or_escalate", "moe",
]
ALL_EPSILONS = [0.05, 0.10, 0.15, 0.20]
N_FOLDS = 5
CACHE_DIR = Path("cache/portfolios")


def _cache_path(dataset: str, fold_idx: int) -> Path:
    return CACHE_DIR / f"text_{dataset}_fold{fold_idx}.pkl"


def _save_portfolio(dataset, fold_idx, fold_data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(dataset, fold_idx)
    # Move models to CPU before pickling to save GPU memory
    saved = {**fold_data}
    cpu_models = []
    for m in saved["models"]:
        m.model = m.model.cpu()
        cpu_models.append(m)
    saved["models"] = cpu_models
    with open(path, "wb") as f:
        pickle.dump(saved, f)
    # Move back to GPU
    for m in saved["models"]:
        m.model = m.model.to("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    [CACHED] {path}")


def _load_portfolio(dataset, fold_idx):
    path = _cache_path(dataset, fold_idx)
    if path.exists():
        with open(path, "rb") as f:
            data = pickle.load(f)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for m in data["models"]:
            m.model = m.model.to(device)
        print(f"    [LOADED] {path}")
        return data
    return None


def run_dataset(dataset: str, output_dir: str = "results/"):
    print(f"\n{'='*60}")
    print(f"  TEXT DATASET: {dataset}")
    print(f"  Methods: {len(ALL_METHODS)}, Epsilons: {len(ALL_EPSILONS)}")
    print(f"{'='*60}")

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(dataset)
    n_classes = len(class_names)
    print(f"  Classes: {n_classes}, Train: {len(X_train)}, Test: {len(X_test)}")

    X_all = np.concatenate([X_train, X_val], axis=0)
    y_all = np.concatenate([y_train, y_val], axis=0)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # Pre-train portfolios for all folds (with caching)
    fold_data = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        cached = _load_portfolio(dataset, fold_idx)
        if cached is not None:
            fold_data.append(cached)
            continue

        print(f"\n--- Training text portfolio for fold {fold_idx + 1}/{N_FOLDS} ---")
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_vl, y_vl = X_all[val_idx], y_all[val_idx]

        portfolio = build_text_portfolio(X_tr, y_tr, n_classes)
        model_names = [name for name, _ in portfolio]
        models = [wrapper for _, wrapper in portfolio]
        role_model_idx = select_role_model(models, X_vl, y_vl, n_classes)
        print(f"  Role model: {model_names[role_model_idx]}")

        fd = {
            "X_vl": X_vl, "y_vl": y_vl,
            "models": models, "model_names": model_names,
            "role_model_idx": role_model_idx,
        }
        _save_portfolio(dataset, fold_idx, fd)
        fold_data.append(fd)

    # Run all methods x epsilons
    for method in ALL_METHODS:
        for epsilon in ALL_EPSILONS:
            output_path = Path(output_dir) / f"{dataset}_{method}_{epsilon:.2f}.json"
            if output_path.exists():
                print(f"  [SKIP] {method}/eps={epsilon} (exists)")
                continue

            print(f"\n  >>> {method} | eps={epsilon}")
            fold_results = []

            for fold_idx, fd in enumerate(fold_data):
                models = fd["models"]
                role_model_idx = fd["role_model_idx"]
                X_vl, y_vl = fd["X_vl"], fd["y_vl"]

                if method == "nomad":
                    metrics = run_nomad(
                        models, role_model_idx, epsilon,
                        X_vl, y_vl, X_test, y_test, n_classes,
                    )
                else:
                    metrics = run_baseline(
                        method, models, role_model_idx,
                        X_vl, y_vl, X_test, y_test, epsilon, n_classes,
                    )

                metrics["fold"] = fold_idx
                metrics["model_names"] = fd["model_names"]
                fold_results.append(metrics)

            # Aggregate
            agg = {
                "dataset": dataset,
                "method": method,
                "epsilon": epsilon,
                "n_folds": N_FOLDS,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_results])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_results])),
                "avg_cost_mean": float(np.mean([r["avg_cost"] for r in fold_results])),
                "avg_cost_std": float(np.std([r["avg_cost"] for r in fold_results])),
                "speedup_mean": float(np.mean([r["speedup"] for r in fold_results])),
                "speedup_std": float(np.std([r["speedup"] for r in fold_results])),
                "n_violations_mean": float(np.mean([r["n_violations"] for r in fold_results])),
                "folds": fold_results,
            }

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(agg, f, indent=2)
            print(f"    -> Saved: {output_path}")
            print(f"       F1={agg['macro_f1_mean']:.4f}±{agg['macro_f1_std']:.4f}, "
                  f"Speedup={agg['speedup_mean']:.2f}x, "
                  f"Violations={agg['n_violations_mean']:.1f}")

    print(f"\n{'='*60}")
    print(f"  DONE: {dataset}")
    print(f"{'='*60}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["ag_news", "banking77", "clinc150", "headlines"])
    parser.add_argument("--output_dir", type=str, default="results/")
    args = parser.parse_args()
    run_dataset(args.dataset, args.output_dir)
