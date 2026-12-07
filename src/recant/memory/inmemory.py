"""The in-memory store: the reference implementation of the store interface, for tests and for a consumer with no
database. Nothing persists past the process. Postgres is the store for anything that must last (D-004)."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

from dataclasses import replace

from ..records import MemoryRecord, validate_record, validate_task
from .interface import Store, _Tx
from .model import RecordType, SourceRef, Stored, Version, derived_ids


def _detach(x):
    """A copy that shares no mutable part with what the store keeps: a returned record changed in place must not
    change stored provenance."""
    rec = x.record
    fresh = validate_record(rec.to_dict()) if isinstance(rec, MemoryRecord) else validate_task(rec.to_dict())
    return replace(x, record=fresh)


class _Data:
    def __init__(self) -> None:
        self.current: dict[str, Stored] = {}
        self.versions: dict[str, list[Version]] = {}
        self.purged: dict[str, str] = {}
        self.purged_sources: dict[tuple[str, str], str] = {}


class _MemTx(_Tx):
    def __init__(self, data: _Data):
        self.d = data
        self.staged: list = []

    def current(self, entry_id):
        cur = self.d.current.get(entry_id)
        return _detach(cur) if cur is not None else None

    def scope_of(self, entry_id):
        cur = self.d.current.get(entry_id)
        return cur.scope if cur is not None else None

    def footprint(self, entry_id):
        vs = self.d.versions.get(entry_id, [])
        cur = self.d.current.get(entry_id)
        return tuple(sorted({v.scope for v in vs} | ({cur.scope} if cur else set()))), len(vs)

    def purged(self, ids):
        return [i for i in ids if i in self.d.purged]

    def source_purged(self, system, ref):
        return (system, ref) in self.d.purged_sources

    def tombstone_source(self, system, ref, purged_at):
        self.staged.append(("source", (system, ref), purged_at))

    def write(self, new, previous):
        self.staged.append(("write", new, previous))

    def restore(self, history, current):
        self.staged.append(("restore", history, current))

    def dependants(self, ids):
        want, out = set(ids), []
        for eid, cur in self.d.current.items():
            if eid in want:
                continue
            recs = [cur.record] + [v.record for v in self.d.versions.get(eid, [])]
            hit = sorted(set().union(*(set(derived_ids(r)) & want for r in recs)))
            if hit:
                out.append((eid, cur.scope, cur.record_type, hit[0]))
        return out

    def ids_by_source(self, system, ref):
        out = []
        for eid, cur in self.d.current.items():
            srcs = [cur.source] + [v.source for v in self.d.versions.get(eid, [])]
            if any(s is not None and s.system == system and s.ref == ref for s in srcs):
                out.append(eid)
        return sorted(out)

    def delete(self, ids, purged_at):
        n = sum(len(self.d.versions.get(i, [])) for i in ids)
        self.staged.append(("delete", list(ids), purged_at))
        return n

    def list(self, scopes, record_type, states, source):
        out = []
        for cur in self.d.current.values():
            if scopes is not None and cur.scope not in scopes:
                continue
            if record_type is not None and cur.record_type != record_type:
                continue
            if states is not None and cur.state not in states:
                continue
            if source is not None and (cur.source is None or (cur.source.system, cur.source.ref) != (source.system, source.ref)):
                continue
            out.append(_detach(cur))
        return out

    def versions(self, entry_id, scopes):
        return [_detach(v) for v in self.d.versions.get(entry_id, []) if scopes is None or v.scope in scopes]

    def commit(self) -> None:
        for op in self.staged:
            if op[0] == "write":
                _, new, prev = op
                if prev is not None:
                    self.d.versions.setdefault(new.id, []).append(
                        Version(n=prev.version, scope=prev.scope, record=prev.record, notes=prev.notes,
                                source=prev.source, writer=prev.writer, written_at=prev.updated_at))
                self.d.current[new.id] = _detach(new)
            elif op[0] == "restore":
                _, history, cur = op
                self.d.versions[cur.id] = [_detach(v) for v in history]
                self.d.current[cur.id] = _detach(cur)
            elif op[0] == "source":
                self.d.purged_sources.setdefault(op[1], op[2])
            else:
                _, ids, at = op
                for i in ids:
                    self.d.current.pop(i, None)
                    self.d.versions.pop(i, None)
                    self.d.purged.setdefault(i, at)


class InMemoryStore(Store):
    def __init__(self, **kw):
        super().__init__(**kw)
        self._tenants: dict[str, _Data] = {}
        self._lock = threading.RLock()

    @contextmanager
    def _tx(self, tenant: str, *, write: bool) -> Iterator[_Tx]:
        with self._lock:                         # one lock for the store: the simplest serialisation there is
            data = self._tenants.setdefault(tenant, _Data())
            tx = _MemTx(data)
            yield tx
            if write:
                tx.commit()
