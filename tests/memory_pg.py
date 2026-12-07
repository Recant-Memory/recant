"""The Postgres store under test: schema `recant_test` in the stack's test database on localhost:5435
(`RECANT_TEST_DATABASE_URL`). Dropped and recreated once a session, emptied before each store is made. Skipped when
the server is unreachable, unless RECANT_REQUIRE_POSTGRES=1."""
from __future__ import annotations

import os
from urllib.parse import urlparse

import pytest

URL = os.environ.get("RECANT_TEST_DATABASE_URL", "postgresql://localhost:5435/primordia_test")
SCHEMA = "recant_test"
_FORBIDDEN_PORTS = {5432, 5433, 5434}           # other projects' databases on the mini; never touched


def required() -> bool:
    return os.environ.get("RECANT_REQUIRE_POSTGRES") == "1"


def need(module: str):
    """Import a driver module; when Postgres is required, a missing one fails instead of skipping."""
    if required():
        import importlib
        return importlib.import_module(module)
    return pytest.importorskip(module)


def _connect():
    psycopg = need("psycopg")
    port = urlparse(URL).port or 5432
    if port in _FORBIDDEN_PORTS:
        pytest.fail(f"the test database must not be on port {port}")
    try:
        return psycopg.connect(URL, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError as exc:
        if required():
            raise
        pytest.skip(f"no Postgres for the tests at {urlparse(URL).hostname}:{port}: {type(exc).__name__}")


@pytest.fixture(scope="session")
def pg_schema():
    from recant.memory.postgres import PostgresStore
    conn = _connect()
    conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    PostgresStore(URL, schema=SCHEMA).migrate()
    yield conn
    conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    conn.close()


def empty(conn) -> None:
    conn.execute(f"TRUNCATE {SCHEMA}.entry_versions, {SCHEMA}.entries, {SCHEMA}.purged, {SCHEMA}.purged_sources")


@pytest.fixture
def pg_store(pg_schema):
    from recant.memory.postgres import PostgresStore

    def make(**kw):
        empty(pg_schema)
        return PostgresStore(URL, schema=SCHEMA, **kw)
    return make
