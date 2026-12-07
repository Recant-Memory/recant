"""The Postgres store (D-004): the store interface on three tables in one schema.

    entries         the current state of each entry, keyed (tenant, id)
    entry_versions  every earlier state, keyed (tenant, id, n); removed with its entry
    purged          a tombstone per purged id, (tenant, id, purged_at), and nothing else

Writes and purges in one tenant are serialized by a transaction-scoped advisory lock. The record is kept as the
lifted format's JSON and validated again on every read. Needs `psycopg` 3 (`pip install "recant[postgres]"`).
`migrate()` creates or updates the schema; it is idempotent."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from ..records import RecordError, validate_record, validate_task
from .interface import Store, _Tx
from .model import SourceRef, StoreError, Stored, Version, derived_ids

ENV = "RECANT_DATABASE_URL"
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

MIGRATIONS: list[tuple[int, str]] = [
    (1, """
CREATE TABLE {s}.entries (
    tenant        text        NOT NULL,
    id            text        NOT NULL,
    scope         text        NOT NULL,
    record_type   text        NOT NULL CHECK (record_type IN ('memory', 'task')),
    state         text        NOT NULL,
    record        jsonb       NOT NULL,
    notes         text        NOT NULL DEFAULT '',
    source        jsonb,
    source_system text,
    source_ref    text,
    derived_ids   text[]      NOT NULL DEFAULT '{{}}',
    version       integer     NOT NULL CHECK (version >= 1),
    writer        text        NOT NULL,
    created_at    timestamptz NOT NULL,
    updated_at    timestamptz NOT NULL,
    PRIMARY KEY (tenant, id)
);
CREATE INDEX entries_scope ON {s}.entries (tenant, scope);
CREATE INDEX entries_source ON {s}.entries (tenant, source_system, source_ref);
CREATE INDEX entries_derived ON {s}.entries USING gin (derived_ids);

CREATE TABLE {s}.entry_versions (
    tenant        text        NOT NULL,
    id            text        NOT NULL,
    n             integer     NOT NULL CHECK (n >= 1),
    scope         text        NOT NULL,
    record_type   text        NOT NULL,
    state         text        NOT NULL,
    record        jsonb       NOT NULL,
    notes         text        NOT NULL DEFAULT '',
    source        jsonb,
    source_system text,
    source_ref    text,
    derived_ids   text[]      NOT NULL DEFAULT '{{}}',
    writer        text        NOT NULL,
    written_at    timestamptz NOT NULL,
    PRIMARY KEY (tenant, id, n),
    FOREIGN KEY (tenant, id) REFERENCES {s}.entries (tenant, id) ON DELETE CASCADE
);
CREATE INDEX entry_versions_scope ON {s}.entry_versions (tenant, scope);
CREATE INDEX entry_versions_source ON {s}.entry_versions (tenant, source_system, source_ref);
CREATE INDEX entry_versions_derived ON {s}.entry_versions USING gin (derived_ids);

CREATE TABLE {s}.purged (
    tenant    text        NOT NULL,
    id        text        NOT NULL,
    purged_at timestamptz NOT NULL,
    PRIMARY KEY (tenant, id)
);

CREATE TABLE {s}.purged_sources (
    tenant        text        NOT NULL,
    source_system text        NOT NULL,
    source_ref    text        NOT NULL,
    purged_at     timestamptz NOT NULL,
    PRIMARY KEY (tenant, source_system, source_ref)
);
"""),
]


def _psycopg():
    try:
        import psycopg
        from psycopg.types.json import Jsonb
    except ImportError as exc:                                   # pragma: no cover — the extra is not installed
        raise StoreError('the Postgres store needs psycopg 3: pip install "recant[postgres]"') from exc
    return psycopg, Jsonb


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _record(rtype: str, data: dict):
    try:
        return validate_record(data) if rtype == "memory" else validate_task(data)
    except RecordError as exc:
        raise StoreError(f"a stored {rtype} record no longer validates: {exc}") from exc


def _source(data: Optional[dict]) -> Optional[SourceRef]:
    return SourceRef.model_validate(data) if data is not None else None


_COLS = "tenant, id, scope, record_type, record, notes, source, version, writer, created_at, updated_at"
_VCOLS = "n, scope, record_type, record, notes, source, writer, written_at"


class _PgTx(_Tx):
    def __init__(self, cur, schema: str, tenant: str, jsonb):
        self.cur, self.s, self.t, self.J = cur, schema, tenant, jsonb

    def _q(self, sql: str, params: Any = ()) -> list:
        self.cur.execute(sql.format(s=self.s), params)
        return self.cur.fetchall() if self.cur.description else []

    @staticmethod
    def _stored(row) -> Stored:
        tenant, eid, scope, rtype, record, notes, source, version, writer, created, updated = row
        return Stored(tenant=tenant, scope=scope, record_type=rtype, record=_record(rtype, record), notes=notes,
                      source=_source(source), version=version, writer=writer, created_at=_iso(created),
                      updated_at=_iso(updated))

    def current(self, entry_id):
        rows = self._q(f"SELECT {_COLS} FROM {{s}}.entries WHERE tenant = %s AND id = %s", (self.t, entry_id))
        return self._stored(rows[0]) if rows else None

    def scope_of(self, entry_id):
        rows = self._q("SELECT scope FROM {s}.entries WHERE tenant = %s AND id = %s", (self.t, entry_id))
        return rows[0][0] if rows else None

    def footprint(self, entry_id):
        rows = self._q("SELECT scope, 0 FROM {s}.entries WHERE tenant = %(t)s AND id = %(i)s "
                       "UNION ALL SELECT scope, 1 FROM {s}.entry_versions WHERE tenant = %(t)s AND id = %(i)s",
                       {"t": self.t, "i": entry_id})
        return tuple(sorted({r[0] for r in rows})), sum(r[1] for r in rows)

    def purged(self, ids):
        ids = list(ids)
        if not ids:
            return []
        rows = self._q("SELECT id FROM {s}.purged WHERE tenant = %s AND id = ANY(%s)", (self.t, ids))
        return sorted(r[0] for r in rows)

    def source_purged(self, system, ref):
        return bool(self._q("SELECT 1 FROM {s}.purged_sources WHERE tenant = %s AND source_system = %s "
                            "AND source_ref = %s", (self.t, system, ref)))

    def tombstone_source(self, system, ref, purged_at):
        self._q("INSERT INTO {s}.purged_sources (tenant, source_system, source_ref, purged_at) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING", (self.t, system, ref, _ts(purged_at)))

    def _src(self, src: Optional[SourceRef]):
        return (self.J(src.to_dict()), src.system, src.ref) if src is not None else (None, None, None)

    def _insert_version(self, eid: str, v: Version, rtype: str) -> None:
        j, sys_, ref = self._src(v.source)
        self._q("INSERT INTO {s}.entry_versions (tenant, id, n, scope, record_type, state, record, notes, source, "
                "source_system, source_ref, derived_ids, writer, written_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (self.t, eid, v.n, v.scope, rtype, _state(v.record), self.J(v.record.to_dict()), v.notes, j, sys_,
                 ref, derived_ids(v.record), v.writer, _ts(v.written_at)))

    def write(self, new, previous):
        j, sys_, ref = self._src(new.source)
        if previous is not None:
            self._insert_version(new.id, Version(n=previous.version, scope=previous.scope, record=previous.record,
                                                 notes=previous.notes, source=previous.source, writer=previous.writer,
                                                 written_at=previous.updated_at), previous.record_type)
        self._q("INSERT INTO {s}.entries (tenant, id, scope, record_type, state, record, notes, source, source_system, "
                "source_ref, derived_ids, version, writer, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant, id) DO UPDATE SET scope = EXCLUDED.scope, state = EXCLUDED.state, "
                "record = EXCLUDED.record, notes = EXCLUDED.notes, source = EXCLUDED.source, "
                "source_system = EXCLUDED.source_system, source_ref = EXCLUDED.source_ref, "
                "derived_ids = EXCLUDED.derived_ids, version = EXCLUDED.version, writer = EXCLUDED.writer, "
                "updated_at = EXCLUDED.updated_at",
                (self.t, new.id, new.scope, new.record_type, new.state, self.J(new.record.to_dict()), new.notes, j,
                 sys_, ref, derived_ids(new.record), new.version, new.writer, _ts(new.created_at),
                 _ts(new.updated_at)))

    def restore(self, history, current):
        self.write(current, None)
        for v in history:
            self._insert_version(current.id, v, current.record_type)

    def dependants(self, ids):
        ids = list(ids)
        rows = self._q(
            "SELECT e.id, e.scope, e.record_type, d FROM {s}.entries e, unnest(e.derived_ids) d "
            "WHERE e.tenant = %(t)s AND e.derived_ids && %(ids)s::text[] AND d = ANY(%(ids)s) AND NOT e.id = ANY(%(ids)s) "
            "UNION "
            "SELECT e.id, e.scope, e.record_type, d FROM {s}.entry_versions v "
            "JOIN {s}.entries e ON e.tenant = v.tenant AND e.id = v.id, unnest(v.derived_ids) d "
            "WHERE v.tenant = %(t)s AND v.derived_ids && %(ids)s::text[] AND d = ANY(%(ids)s) AND NOT v.id = ANY(%(ids)s)",
            {"t": self.t, "ids": ids})
        first: dict[str, tuple] = {}
        for eid, scope, rtype, via in sorted(rows):
            first.setdefault(eid, (eid, scope, rtype, via))
        return list(first.values())

    def ids_by_source(self, system, ref):
        rows = self._q("SELECT id FROM {s}.entries WHERE tenant = %(t)s AND source_system = %(a)s AND source_ref = %(b)s "
                       "UNION SELECT id FROM {s}.entry_versions WHERE tenant = %(t)s AND source_system = %(a)s "
                       "AND source_ref = %(b)s", {"t": self.t, "a": system, "b": ref})
        return sorted(r[0] for r in rows)

    def delete(self, ids, purged_at):
        ids = list(ids)
        n = self._q("WITH gone AS (DELETE FROM {s}.entry_versions WHERE tenant = %s AND id = ANY(%s) RETURNING 1) "
                    "SELECT count(*) FROM gone", (self.t, ids))[0][0]
        self._q("DELETE FROM {s}.entries WHERE tenant = %s AND id = ANY(%s)", (self.t, ids))
        self._q("INSERT INTO {s}.purged (tenant, id, purged_at) SELECT %s, unnest(%s::text[]), %s "
                "ON CONFLICT DO NOTHING", (self.t, ids, _ts(purged_at)))
        return int(n)

    def list(self, scopes, record_type, states, source):
        where, params = ["tenant = %s"], [self.t]
        if scopes is not None:
            where.append("scope = ANY(%s)")
            params.append(list(scopes))
        if record_type is not None:
            where.append("record_type = %s")
            params.append(record_type)
        if states is not None:
            where.append("state = ANY(%s)")
            params.append(list(states))
        if source is not None:
            where.append("source_system = %s AND source_ref = %s")
            params += [source.system, source.ref]
        rows = self._q(f"SELECT {_COLS} FROM {{s}}.entries WHERE {' AND '.join(where)} ORDER BY id", params)
        return [self._stored(r) for r in rows]

    def versions(self, entry_id, scopes):
        if scopes is None:
            rows = self._q(f"SELECT {_VCOLS} FROM {{s}}.entry_versions WHERE tenant = %s AND id = %s ORDER BY n",
                           (self.t, entry_id))
        else:                                    # filtered in the query: a version outside the scopes is never read
            rows = self._q(f"SELECT {_VCOLS} FROM {{s}}.entry_versions WHERE tenant = %s AND id = %s "
                           f"AND scope = ANY(%s) ORDER BY n", (self.t, entry_id, list(scopes)))
        return [Version(n=n, scope=scope, record=_record(rtype, rec), notes=notes, source=_source(src), writer=w,
                        written_at=_iso(at)) for n, scope, rtype, rec, notes, src, w, at in rows]


def _state(record) -> str:
    from .model import state_of
    return state_of(record)


class PostgresStore(Store):
    """`conninfo` is a libpq URL or DSN (default `$RECANT_DATABASE_URL`); or pass a `psycopg_pool.ConnectionPool` as
    `pool`. Without a pool each call opens its own connection. `schema` names the Postgres schema the tables live in."""

    def __init__(self, conninfo: Optional[str] = None, *, schema: str = "recant", pool: Any = None, **kw):
        super().__init__(**kw)
        if not _IDENT.match(schema):
            raise StoreError(f"schema must be a plain lower-case identifier: {schema!r}")
        self.schema = schema
        self.pool = pool
        self.conninfo = conninfo or os.environ.get(ENV)
        if self.pool is None and not self.conninfo:
            raise StoreError(f"no database: pass conninfo or pool, or set {ENV}")
        self._psycopg, self._jsonb = _psycopg()

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        if self.pool is not None:
            with self.pool.connection() as conn:
                yield conn
        else:
            with self._psycopg.connect(self.conninfo) as conn:
                yield conn

    def _lock_key(self, tenant: str) -> str:
        return f"recant:{self.schema}:{tenant}"

    @contextmanager
    def _tx(self, tenant: str, *, write: bool) -> Iterator[_Tx]:
        with self._conn() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    # A write runs READ COMMITTED whatever the connection's default: under REPEATABLE READ the lock
                    # query would take its snapshot before waiting, and a write queued behind a purge would miss its
                    # tombstones. A read runs REPEATABLE READ: its statements see one snapshot.
                    cur.execute("SET TRANSACTION ISOLATION LEVEL " + ("READ COMMITTED" if write else "REPEATABLE READ"))
                    if write:
                        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (self._lock_key(tenant),))
                    yield _PgTx(cur, self.schema, tenant, self._jsonb)

    def migrate(self) -> list[int]:
        """Create the schema and apply any migration not yet applied. Returns the versions applied now."""
        applied = []
        with self._conn() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"recant:migrate:{self.schema}",))
                    cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
                    cur.execute(f"CREATE TABLE IF NOT EXISTS {self.schema}.schema_migrations "
                                "(version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
                    cur.execute(f"SELECT version FROM {self.schema}.schema_migrations")
                    have = {r[0] for r in cur.fetchall()}
                    for version, sql in MIGRATIONS:
                        if version in have:
                            continue
                        cur.execute(sql.format(s=self.schema))
                        cur.execute(f"INSERT INTO {self.schema}.schema_migrations (version) VALUES (%s)", (version,))
                        applied.append(version)
        return applied
