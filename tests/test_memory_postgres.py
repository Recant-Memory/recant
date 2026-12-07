"""What only the Postgres store has: migrations, records re-validated on read, the tenant lock under real
concurrency, connection options."""
import threading

import pytest

from recant.memory import ALL_SCOPES, Refused, StoreError
from recant.memory.conformance import memory, new_id

from memory_pg import SCHEMA, URL, pg_schema, pg_store  # noqa: F401 — the Postgres fixtures


def test_migrate_is_idempotent(pg_store):
    s = pg_store()
    assert s.migrate() == []                                 # the session fixture applied them already
    assert s.migrate() == []


def test_a_schema_name_must_be_a_plain_identifier():
    from recant.memory.postgres import PostgresStore
    with pytest.raises(StoreError):
        PostgresStore(URL, schema="x; drop table y")


def test_no_database_named_is_an_error(monkeypatch):
    from recant.memory.postgres import ENV, PostgresStore
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(StoreError):
        PostgresStore()


def test_the_url_may_come_from_the_environment(monkeypatch, pg_store):
    from recant.memory.postgres import ENV, PostgresStore
    pg_store()
    monkeypatch.setenv(ENV, URL)
    s = PostgresStore(schema=SCHEMA)
    rec = memory()
    s.put("t", "s", rec, writer="w")
    assert s.get("t", rec["id"], scopes=["s"]).id == rec["id"]


def test_a_row_that_no_longer_validates_fails_loudly(pg_store, pg_schema):
    s = pg_store()
    rec = memory()
    s.put("t", "s", rec, writer="w")
    pg_schema.execute(f"UPDATE {SCHEMA}.entries SET record = jsonb_set(record, '{{kind}}', '\"rumour\"')")
    with pytest.raises(StoreError):
        s.get("t", rec["id"], scopes=ALL_SCOPES)


def test_the_lock_is_per_tenant_and_a_racing_derived_write_never_orphans(pg_store, pg_schema):
    s = pg_store()
    for _ in range(8):
        root, child = memory(), memory(derived_from=())
        s.put("t", "s", root, writer="w")
        barrier = threading.Barrier(2)
        errors = []

        def purge():
            barrier.wait()
            s.purge("t", [root["id"]], writer="w")

        def write():
            barrier.wait()
            try:
                s.put("t", "s", {**child, "derived_from": [root["id"]]}, writer="w")
            except Refused as exc:
                errors.append(exc)

        threads = [threading.Thread(target=purge), threading.Thread(target=write)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        left = {e.id for e in s.list("t", scopes=ALL_SCOPES)}
        assert root["id"] not in left and child["id"] not in left     # either cascaded, or refused by the tombstone
    rows = pg_schema.execute(f"SELECT count(*) FROM {SCHEMA}.entries e, unnest(e.derived_ids) d "
                             f"JOIN {SCHEMA}.purged p ON p.id = d").fetchone()[0]
    assert rows == 0


def test_versions_go_with_their_entry_at_the_database_level(pg_store, pg_schema):
    s = pg_store()
    rec = memory()
    s.put("t", "s", rec, writer="w")
    s.put("t", "s", {**rec, "status": {"state": "probation"}}, writer="w")
    s.purge("t", [rec["id"]], writer="w")
    for table in ("entries", "entry_versions"):
        assert pg_schema.execute(f"SELECT count(*) FROM {SCHEMA}.{table} WHERE id = %s", (rec["id"],)).fetchone()[0] == 0
    # nothing of the content survives anywhere in the schema
    dump = pg_schema.execute(f"SELECT string_agg(t::text, ' ') FROM {SCHEMA}.purged t").fetchone()[0]
    assert "deploy" not in dump


def test_a_connection_pool_may_be_passed(pg_store):
    pool_mod = pytest.importorskip("psycopg_pool")
    from recant.memory.postgres import PostgresStore
    pg_store()
    with pool_mod.ConnectionPool(URL, min_size=1, max_size=2, open=True) as pool:
        s = PostgresStore(schema=SCHEMA, pool=pool)
        rec = memory()
        s.put("t", "s", rec, writer="w")
        assert s.get("t", rec["id"], scopes=["s"]).id == rec["id"]


def test_new_ids_are_unique():
    assert len({new_id() for _ in range(100)}) == 100
