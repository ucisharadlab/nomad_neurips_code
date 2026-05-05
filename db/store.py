"""Write functions for NOMAD experiment database.

All functions accept a connection object (real or NullConnection)
and use parameterized queries exclusively.
"""

import json
import logging
import platform
import subprocess

logger = logging.getLogger(__name__)


def _git_commit() -> str | None:
    """Return the current short git commit hash, or None."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _hardware_info() -> str:
    """Return a compact hardware description string."""
    parts = [platform.node(), platform.machine(), platform.system()]
    return " / ".join(parts)


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def store_experiment(
    conn,
    dataset: str,
    method: str,
    epsilon: float,
    config: dict | None = None,
) -> int | None:
    """Insert an experiment row and return its id.

    Automatically captures the current git commit and hardware info.
    Returns None when using NullConnection.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO experiments (dataset, method, epsilon, git_commit, hardware, config)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                dataset,
                method,
                epsilon,
                _git_commit(),
                _hardware_info(),
                json.dumps(config) if config else None,
            ),
        )
        row = cur.fetchone()
        return row[0] if row else None


# ---------------------------------------------------------------------------
# Fold
# ---------------------------------------------------------------------------

def store_fold(
    conn,
    experiment_id: int,
    fold_idx: int,
    macro_f1: float,
    avg_cost: float,
    speedup: float,
    n_violations: int,
    violated_classes: list[int] | None = None,
) -> int | None:
    """Insert a fold result row and return its id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO folds
                (experiment_id, fold_idx, macro_f1, avg_cost, speedup,
                 n_violations, violated_classes)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                experiment_id,
                fold_idx,
                macro_f1,
                avg_cost,
                speedup,
                n_violations,
                violated_classes,
            ),
        )
        row = cur.fetchone()
        return row[0] if row else None


# ---------------------------------------------------------------------------
# Per-class metrics (batch)
# ---------------------------------------------------------------------------

def store_per_class_metrics(conn, fold_id: int, class_metrics: list[dict]):
    """Batch-insert per-class metric rows for a given fold.

    Each dict in *class_metrics* should have keys:
        class_idx, class_name, f1_score, role_model_f1, is_violation, exit_model
    Missing keys default to None.
    """
    if not class_metrics:
        return

    rows = [
        (
            fold_id,
            m.get("class_idx"),
            m.get("class_name"),
            m.get("f1_score"),
            m.get("role_model_f1"),
            m.get("is_violation"),
            m.get("exit_model"),
        )
        for m in class_metrics
    ]

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO per_class_metrics
                (fold_id, class_idx, class_name, f1_score,
                 role_model_f1, is_violation, exit_model)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            rows,
        )


# ---------------------------------------------------------------------------
# Cascade trace (BAMDP)
# ---------------------------------------------------------------------------

def store_cascade_trace(
    conn,
    experiment_id: int,
    event_idx: int,
    chain: list[int],
    prediction: int,
    true_class: int,
    total_cost: float,
    used_fallback: bool,
    epoch: int | None = None,
):
    """Insert a single cascade trace row (BAMDP event)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO cascade_traces
                (experiment_id, event_idx, chain, prediction,
                 true_class, total_cost, used_fallback, epoch)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                experiment_id,
                event_idx,
                chain,
                prediction,
                true_class,
                total_cost,
                used_fallback,
                epoch,
            ),
        )


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

def experiment_exists(conn, dataset: str, method: str, epsilon: float) -> bool:
    """Return True if an experiment with matching (dataset, method, epsilon) exists."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT 1 FROM experiments
            WHERE dataset = %s AND method = %s AND epsilon = %s
            LIMIT 1
            """,
            (dataset, method, epsilon),
        )
        return cur.fetchone() is not None
