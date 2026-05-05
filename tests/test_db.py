"""Tests for database module (NullConnection fallback)."""

import numpy as np
import pytest
import os


class TestNullConnection:
    def test_null_connection_when_no_db(self):
        """Without DATABASE_URL, get_connection should yield NullConnection."""
        # Ensure no DATABASE_URL
        old = os.environ.pop("DATABASE_URL", None)
        try:
            from db.connection import get_connection, NullConnection
            with get_connection() as conn:
                assert isinstance(conn, NullConnection)
        finally:
            if old is not None:
                os.environ["DATABASE_URL"] = old

    def test_null_cursor_fetchone_returns_none(self):
        from db.connection import NullCursor
        cursor = NullCursor()
        cursor.execute("SELECT 1", None)
        assert cursor.fetchone() is None

    def test_null_cursor_fetchall_returns_empty(self):
        from db.connection import NullCursor
        cursor = NullCursor()
        cursor.execute("SELECT * FROM foo", None)
        assert cursor.fetchall() == []

    def test_null_cursor_context_manager(self):
        from db.connection import NullCursor
        cursor = NullCursor()
        with cursor:
            cursor.execute("INSERT INTO foo VALUES (1)", None)

    def test_null_connection_commit_rollback(self):
        from db.connection import NullConnection
        conn = NullConnection()
        conn.commit()  # Should not raise
        conn.rollback()  # Should not raise
        conn.close()  # Should not raise


class TestStoreWithNullConnection:
    def test_experiment_exists_returns_false(self):
        """experiment_exists should return False with NullConnection."""
        from db.connection import NullConnection
        from db.store import experiment_exists
        conn = NullConnection()
        result = experiment_exists(conn, "test_ds", "test_method", 0.10)
        assert result is False

    def test_store_experiment_returns_none(self):
        """store_experiment should return None with NullConnection."""
        from db.connection import NullConnection
        from db.store import store_experiment
        conn = NullConnection()
        result = store_experiment(conn, "test_ds", "nomad", 0.10, {"key": "val"})
        assert result is None
