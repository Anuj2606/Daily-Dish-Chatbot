"""Shared fixtures: a clean Store on SQLite, and on Postgres too when TEST_DATABASE_URL is set."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from storage import Store  # noqa: E402


def backend_params():
    params = ["sqlite"]
    if os.environ.get("TEST_DATABASE_URL"):
        params.append("postgres")
    return params


@pytest.fixture(params=backend_params())
def store(request, tmp_path):
    """A fresh, empty Store. Every storage-dependent test runs on every available backend."""
    if request.param == "sqlite":
        s = Store(f"sqlite:///{tmp_path / 'test.db'}")
    else:
        s = Store(os.environ["TEST_DATABASE_URL"])
        s._truncate_all()
    yield s
    s.close()
