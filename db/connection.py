"""Connection management for NOMAD experiment database.

Reads DATABASE_URL from the environment. If unset, provides a
NullConnection that logs warnings but never crashes, allowing
JSON-based fallback workflows to proceed.
"""

import os
import logging
import warnings
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# ---------------------------------------------------------------------------
# Null fallback (no Postgres available)
# ---------------------------------------------------------------------------

class NullConnection:
    """Drop-in that logs warnings instead of hitting Postgres."""

    def cursor(self):
        return NullCursor()

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


class NullCursor:
    """Cursor stub that warns on every execute."""

    description = None

    def execute(self, query, params=None):
        warnings.warn(
            "DATABASE_URL not set; SQL operation skipped. "
            "Set DATABASE_URL to enable Postgres storage.",
            stacklevel=3,
        )

    def executemany(self, query, params_seq):
        warnings.warn(
            "DATABASE_URL not set; SQL operation skipped.",
            stacklevel=3,
        )

    def fetchone(self):
        return None

    def fetchall(self):
        return []

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


# ---------------------------------------------------------------------------
# Real pool (psycopg2)
# ---------------------------------------------------------------------------

_pool = None


def get_pool():
    """Return (or create) the module-level connection pool.

    Returns None if DATABASE_URL is not set.
    """
    global _pool
    if _pool is not None:
        return _pool

    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        logger.warning("DATABASE_URL not set; Postgres disabled.")
        return None

    try:
        from psycopg2.pool import SimpleConnectionPool
        _pool = SimpleConnectionPool(minconn=1, maxconn=5, dsn=db_url)
        return _pool
    except Exception as exc:
        logger.error("Failed to create connection pool: %s", exc)
        return None


@contextmanager
def get_connection():
    """Yield a Postgres connection (or a NullConnection).

    Usage::

        with get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1")
    """
    pool = get_pool()
    if pool is None:
        yield NullConnection()
        return

    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


def init_db():
    """Run schema.sql against the database.

    Safe to call repeatedly (all statements use IF NOT EXISTS).
    """
    pool = get_pool()
    if pool is None:
        logger.warning("Skipping init_db — no database connection.")
        return

    sql = _SCHEMA_PATH.read_text()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        logger.info("Database schema initialized.")
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)
