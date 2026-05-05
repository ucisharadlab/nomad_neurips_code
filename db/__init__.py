"""NOMAD experiment database infrastructure.

Portable Postgres storage for experiment results, fold metrics,
per-class metrics, and BAMDP cascade traces.

If DATABASE_URL is not set, all write/read operations degrade
gracefully (log warnings, return empty results) so JSON fallback works.
"""

from .connection import get_connection, init_db, get_pool
from .store import (
    store_experiment,
    store_fold,
    store_per_class_metrics,
    store_cascade_trace,
    experiment_exists,
)
from .query import (
    get_results,
    get_violations,
    get_convergence_curve,
    get_experiment_summary,
)

__all__ = [
    "get_connection",
    "init_db",
    "get_pool",
    "store_experiment",
    "store_fold",
    "store_per_class_metrics",
    "store_cascade_trace",
    "experiment_exists",
    "get_results",
    "get_violations",
    "get_convergence_curve",
    "get_experiment_summary",
]
