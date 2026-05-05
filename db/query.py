"""Read functions for NOMAD experiment database.

All functions accept a connection object (real or NullConnection)
and return plain dicts / lists. get_experiment_summary returns a
pandas DataFrame.
"""

import logging

logger = logging.getLogger(__name__)


def _dictfetchall(cur) -> list[dict]:
    """Convert cursor results to a list of dicts."""
    desc = cur.description
    if not desc:
        return []
    cols = [c.name for c in desc]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


# ---------------------------------------------------------------------------
# Filtered result retrieval
# ---------------------------------------------------------------------------

def get_results(
    conn,
    dataset: str | None = None,
    method: str | None = None,
    epsilon: float | None = None,
) -> list[dict]:
    """Return experiment + fold rows, optionally filtered.

    Each returned dict contains experiment-level fields joined with
    fold-level metrics.
    """
    clauses = []
    params = []
    if dataset is not None:
        clauses.append("e.dataset = %s")
        params.append(dataset)
    if method is not None:
        clauses.append("e.method = %s")
        params.append(method)
    if epsilon is not None:
        clauses.append("e.epsilon = %s")
        params.append(epsilon)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    sql = f"""
        SELECT e.id AS experiment_id, e.dataset, e.method, e.epsilon,
               e.created_at, e.git_commit, e.hardware, e.config,
               f.fold_idx, f.macro_f1, f.avg_cost, f.speedup,
               f.n_violations, f.violated_classes
        FROM experiments e
        JOIN folds f ON f.experiment_id = e.id
        {where}
        ORDER BY e.id, f.fold_idx
    """

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return _dictfetchall(cur)


# ---------------------------------------------------------------------------
# Violations
# ---------------------------------------------------------------------------

def get_violations(
    conn,
    dataset: str | None = None,
    method: str | None = None,
) -> list[dict]:
    """Return per-class rows where is_violation is True."""
    clauses = ["pc.is_violation = TRUE"]
    params: list = []
    if dataset is not None:
        clauses.append("e.dataset = %s")
        params.append(dataset)
    if method is not None:
        clauses.append("e.method = %s")
        params.append(method)

    where = "WHERE " + " AND ".join(clauses)

    sql = f"""
        SELECT e.dataset, e.method, e.epsilon,
               f.fold_idx, pc.class_idx, pc.class_name,
               pc.f1_score, pc.role_model_f1, pc.exit_model
        FROM per_class_metrics pc
        JOIN folds f ON f.id = pc.fold_id
        JOIN experiments e ON e.id = f.experiment_id
        {where}
        ORDER BY e.dataset, e.method, f.fold_idx, pc.class_idx
    """

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return _dictfetchall(cur)


# ---------------------------------------------------------------------------
# Convergence curve (BAMDP)
# ---------------------------------------------------------------------------

def get_convergence_curve(conn, experiment_id: int) -> list[dict]:
    """Return epoch-by-epoch aggregate metrics from cascade traces.

    Groups traces by epoch and computes mean cost, accuracy, and
    fallback rate per epoch.
    """
    sql = """
        SELECT epoch,
               COUNT(*)                                    AS n_events,
               AVG(total_cost)                             AS mean_cost,
               AVG(CASE WHEN prediction = true_class
                        THEN 1.0 ELSE 0.0 END)            AS accuracy,
               AVG(CASE WHEN used_fallback
                        THEN 1.0 ELSE 0.0 END)            AS fallback_rate
        FROM cascade_traces
        WHERE experiment_id = %s AND epoch IS NOT NULL
        GROUP BY epoch
        ORDER BY epoch
    """
    with conn.cursor() as cur:
        cur.execute(sql, (experiment_id,))
        return _dictfetchall(cur)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def get_experiment_summary(conn):
    """Return a pandas DataFrame summarising all experiments.

    Columns: dataset, method, epsilon, n_folds, mean_macro_f1,
    mean_avg_cost, mean_speedup, total_violations, created_at.
    """
    import pandas as pd

    sql = """
        SELECT e.id, e.dataset, e.method, e.epsilon,
               COUNT(f.id)          AS n_folds,
               AVG(f.macro_f1)      AS mean_macro_f1,
               AVG(f.avg_cost)      AS mean_avg_cost,
               AVG(f.speedup)       AS mean_speedup,
               SUM(f.n_violations)  AS total_violations,
               e.created_at
        FROM experiments e
        LEFT JOIN folds f ON f.experiment_id = e.id
        GROUP BY e.id, e.dataset, e.method, e.epsilon, e.created_at
        ORDER BY e.created_at DESC
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = _dictfetchall(cur)

    return pd.DataFrame(rows) if rows else pd.DataFrame()
