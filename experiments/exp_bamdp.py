"""BAMDP Thompson Sampling cascade experiment runner.

Runs BayesAdaptiveCascade on a data stream (no pre-split), with optional
NomadCascade baseline comparison on held-out data.
"""

import argparse
import json
import os
import time
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score

from datasets.loader import load_dataset
from experiments.exp_tabular import build_model_portfolio
from nomad.bamdp import BayesAdaptiveCascade, EpochResult
from nomad.cascade import NomadCascade
from nomad.metrics import evaluate_cascade
from db.connection import get_connection, init_db
from db.store import store_experiment, store_cascade_trace

RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Run BAMDP Thompson Sampling cascade experiment.")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name (nsl_kdd, unsw_nb15, uci_har, banking77, etc.)")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--oracle_mode", type=str, default="role_model",
                        choices=["role_model", "ground_truth"])
    parser.add_argument("--epoch_size", type=int, default=100)
    parser.add_argument("--alpha_0", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default="results/bamdp/")
    parser.add_argument("--db_url", type=str, default=None,
                        help="Postgres URL; overrides DATABASE_URL env var")
    parser.add_argument("--n_bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _detect_convergence(epoch_metrics: list[dict], baseline_cost: float,
                        tolerance: float = 0.10) -> int | None:
    """Return the first epoch index where avg_cost stabilizes within
    tolerance of baseline_cost, sustained for at least 3 consecutive epochs.
    Returns None if convergence is not reached."""
    if baseline_cost <= 0:
        return None
    streak = 0
    for ep in epoch_metrics:
        if abs(ep["avg_cost"] - baseline_cost) / baseline_cost <= tolerance:
            streak += 1
            if streak >= 3:
                return ep["epoch_idx"] - 2  # first epoch of the streak
        else:
            streak = 0
    return None


def run_bamdp(args, X_stream, y_stream, models, model_names, n_classes):
    """Run BayesAdaptiveCascade on the data stream.

    Returns list of per-epoch metric dicts.
    """
    role_model_idx = len(models) - 1  # most expensive

    cascade = BayesAdaptiveCascade(
        models=models,
        role_model_idx=role_model_idx,
        epsilon=args.epsilon,
        n_classes=n_classes,
        alpha_0=args.alpha_0,
        epoch_size=args.epoch_size,
        oracle_mode=args.oracle_mode,
    )

    # Phase 1: lazy bootstrap
    n_bs = min(args.n_bootstrap, len(X_stream))
    X_bootstrap = X_stream[:n_bs]
    y_bootstrap = y_stream[:n_bs] if y_stream is not None else None
    print(f"  Bootstrapping on {n_bs} samples...")
    cascade.lazy_bootstrap(X_bootstrap, y_bootstrap)

    # Phase 2: process remaining stream
    X_rest = X_stream[n_bs:]
    y_rest = y_stream[n_bs:] if y_stream is not None else None

    epoch_metrics = []

    def _epoch_callback(epoch_idx: int, result: EpochResult):
        rec = {
            "epoch_idx": epoch_idx,
            "n_events": result.n_events,
            "avg_cost": result.avg_cost,
            "macro_f1": result.macro_f1,
            "n_violations": result.n_violations,
            "n_oracle_calls": result.n_oracle_calls,
            "n_verifications": result.n_verifications,
        }
        epoch_metrics.append(rec)
        if (epoch_idx + 1) % 10 == 0:
            print(f"    Epoch {epoch_idx + 1}: cost={result.avg_cost:.3f}  "
                  f"F1={result.macro_f1 if result.macro_f1 is not None else 'N/A'}  "
                  f"oracle_calls={result.n_oracle_calls}")

    print(f"  Processing stream ({len(X_rest)} samples, epoch_size={args.epoch_size})...")
    results = cascade.process_stream(X_rest, y_rest, callback=_epoch_callback)

    return epoch_metrics, results


def run_baseline_nomad(models, n_classes, epsilon, X_val, y_val, X_test, y_test):
    """Run standard NomadCascade as oracle upper bound.

    Returns metrics dict.
    """
    role_model_idx = len(models) - 1

    cascade = NomadCascade(
        models=models,
        role_model_idx=role_model_idx,
        epsilon=epsilon,
    )
    cascade.fit(X_val, y_val)
    preds, costs, _ = cascade.predict(X_test)
    metrics = evaluate_cascade(
        y_test, preds, costs,
        role_model_quality=cascade.role_model_quality,
        role_model_cost=models[role_model_idx].cost,
        epsilon=epsilon,
        n_classes=n_classes,
    )
    return metrics


def run_experiment(args):
    np.random.seed(args.seed)

    # Override DATABASE_URL if --db_url provided
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url

    print(f"\n=== BAMDP Experiment: {args.dataset} | oracle={args.oracle_mode} | eps={args.epsilon} ===")

    # 1. Load dataset
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(args.dataset)
    n_classes = len(class_names)
    print(f"  Classes: {n_classes}, Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 2. Build model portfolio on training data
    print("  Building model portfolio...")
    portfolio = build_model_portfolio(X_train, y_train, n_classes)
    model_names = [name for name, _ in portfolio]
    models = [wrapper for _, wrapper in portfolio]
    print(f"  Portfolio: {model_names}")

    # 3. Prepare stream: shuffle train+val+test into single stream
    X_all = np.concatenate([X_train, X_val, X_test], axis=0)
    y_all = np.concatenate([y_train, y_val, y_test], axis=0)
    perm = np.random.permutation(len(X_all))
    X_stream = X_all[perm]
    y_stream = y_all[perm]
    print(f"  Stream size: {len(X_stream)}")

    # 4. Run BAMDP
    print("\n--- BAMDP Thompson Sampling ---")
    epoch_metrics, epoch_results = run_bamdp(
        args, X_stream, y_stream, models, model_names, n_classes
    )

    # 5. Run baseline NomadCascade (greedy with full data) on held-out portion
    #    Use original train/val/test splits for a fair oracle comparison
    print("\n--- Baseline: NomadCascade (greedy, full data) ---")
    baseline_metrics = run_baseline_nomad(
        models, n_classes, args.epsilon, X_val, y_val, X_test, y_test
    )
    print(f"  Baseline: F1={baseline_metrics['macro_f1']:.4f}  "
          f"cost={baseline_metrics['avg_cost']:.3f}  "
          f"violations={baseline_metrics['n_violations']}")

    # 6. Detect convergence
    convergence_epoch = _detect_convergence(epoch_metrics, baseline_metrics["avg_cost"])
    if convergence_epoch is not None:
        print(f"\n  Convergence detected at epoch {convergence_epoch}")
    else:
        print("\n  Convergence not detected within stream")

    # 7. Build output
    output = {
        "dataset": args.dataset,
        "method": "bamdp",
        "oracle_mode": args.oracle_mode,
        "epsilon": args.epsilon,
        "epoch_size": args.epoch_size,
        "alpha_0": args.alpha_0,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "n_classes": n_classes,
        "model_names": model_names,
        "stream_size": len(X_stream),
        "epochs": epoch_metrics,
        "baseline_comparison": {
            "nomad_greedy_f1": baseline_metrics["macro_f1"],
            "nomad_greedy_cost": baseline_metrics["avg_cost"],
            "nomad_greedy_violations": baseline_metrics["n_violations"],
        },
        "convergence_event": convergence_epoch,
    }

    # 8. Save JSON
    out_path = Path(args.output_dir) / f"{args.dataset}_bamdp_{args.oracle_mode}_{args.epsilon:.2f}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    # 9. Store to DB
    _store_to_db(args, output, epoch_results, y_stream[args.n_bootstrap:])

    return output


def _store_to_db(args, output, epoch_results, y_stream_rest):
    """Store experiment record and cascade traces to Postgres (if available)."""
    with get_connection() as conn:
        init_db()

        config = {
            "oracle_mode": args.oracle_mode,
            "epoch_size": args.epoch_size,
            "alpha_0": args.alpha_0,
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
        }
        exp_id = store_experiment(conn, args.dataset, "bamdp", args.epsilon, config)
        if exp_id is None:
            return

        # Store cascade traces for convergence analysis
        event_idx = 0
        for epoch_result in epoch_results:
            for i in range(epoch_result.n_events):
                true_class = int(y_stream_rest[event_idx]) if y_stream_rest is not None else -1
                store_cascade_trace(
                    conn,
                    experiment_id=exp_id,
                    event_idx=event_idx,
                    chain=[],  # chain details not stored per-event in EpochResult
                    prediction=int(epoch_result.predictions[i]),
                    true_class=true_class,
                    total_cost=float(epoch_result.costs[i]),
                    used_fallback=False,
                    epoch=epoch_result.epoch_idx,
                )
                event_idx += 1

        print(f"  Stored {event_idx} cascade traces to DB (experiment_id={exp_id})")


def main():
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
