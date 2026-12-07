"""The store interface, and the logic every store shares.

A store implements a handful of primitives on a per-tenant transaction (`_Tx`); validation, the lifecycle, the
cascade walk, purge and search are here, written once, so two stores cannot disagree on them. The conformance suite
(`recant.memory.conformance`) checks any store against this behaviour."""
from __future__ import annotations

import abc
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional, Sequence

from ..records import (MemoryRecord, RecordError, TaskRecord, check_task_dates, check_task_transition,
                       check_transition, is_ulid, path_allowed, validate_record, validate_task)
from .model import (ALL_SCOPES, NotFound, PurgeBlocked, PurgeChanged, PurgePlan, PurgeReceipt, Reached, Record,
                    RecordType, Refused, SearchResult, SourceRef, Stored, Version, as_source, check_cascade,
                    check_scope, check_scopes, check_tenant, derived_ids, record_type_of)

TrustRank = Callable[[str, str], int]
_KEEP = object()          # `put` without a source keeps the entry's current one


def default_trust_rank(kind: str, actor_class: str) -> int:
    """The principal's word over the agent's; stated and directive over observed over concluded. A consumer with a
    machinery trust table passes `machinery.artifact.trust_rank` instead."""
    order = {"stated": 0, "directive": 0, "observed": 1, "concluded": 2}
    return 1 + order.get(kind, 2) + (0 if actor_class == "principal" else 3)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class _Tx(abc.ABC):
    """One tenant's transaction. Writes and purges in a tenant are serialised: a store holds the tenant's lock for the
    life of a write transaction. Everything a write transaction does is applied together or not at all."""

    @abc.abstractmethod
    def current(self, entry_id: str) -> Optional[Stored]: ...

    @abc.abstractmethod
    def scope_of(self, entry_id: str) -> Optional[str]:
        """The current scope, without reading the record; None if the entry is not there."""

    @abc.abstractmethod
    def footprint(self, entry_id: str) -> tuple[tuple[str, ...], int]:
        """(every scope the current state and kept versions were written in, sorted; the number of kept versions)."""

    @abc.abstractmethod
    def purged(self, ids: Iterable[str]) -> list[str]:
        """Which of these ids carry a tombstone."""

    @abc.abstractmethod
    def source_purged(self, system: str, ref: str) -> bool:
        """Was this source purged (`purge_source`)?"""

    @abc.abstractmethod
    def write(self, new: Stored, previous: Optional[Stored]) -> None:
        """Make `new` the current state; when `previous` is given, keep it as version `previous.version`."""

    @abc.abstractmethod
    def restore(self, history: list[Version], current: Stored) -> None:
        """Write an entry that is not in the store, with its earlier states as given."""

    @abc.abstractmethod
    def dependants(self, ids: Sequence[str]) -> list[tuple[str, str, RecordType, str]]:
        """(id, scope, record type, the id in `ids` it derives from) for every current entry whose `derived_from`,
        current or in any kept version, names one of `ids`. The entries in `ids` themselves are left out."""

    @abc.abstractmethod
    def ids_by_source(self, system: str, ref: str) -> list[str]:
        """Entries whose source, current or in any kept version, is (system, ref)."""

    @abc.abstractmethod
    def delete(self, ids: Sequence[str], purged_at: str) -> int:
        """Remove these entries and every version of them, leave a tombstone for each; return versions removed."""

    @abc.abstractmethod
    def tombstone_source(self, system: str, ref: str, purged_at: str) -> None: ...

    @abc.abstractmethod
    def list(self, scopes: Optional[tuple[str, ...]], record_type: Optional[str], states: Optional[tuple[str, ...]],
             source: Optional[SourceRef]) -> list[Stored]: ...

    @abc.abstractmethod
    def versions(self, entry_id: str, scopes: Optional[tuple[str, ...]]) -> list[Version]:
        """Kept versions written in `scopes` (None: all); a version outside them is never read."""


class Store(abc.ABC):
    """A memory store. Recant stores and filters by the tenant and the scope the caller supplies; it never decides
    who may read what. Every read names its scopes: a list (possibly empty), or `ALL_SCOPES` for the caller's own
    maintenance paths."""

    def __init__(self, *, allowlist: Optional[Sequence[str]] = None, events: Any = None):
        self.allowlist = tuple(allowlist) if allowlist is not None else None
        self.events = events

    # the primitive a store supplies -----------------------------------------------------------------
    @abc.abstractmethod
    def _tx(self, tenant: str, *, write: bool) -> AbstractContextManager[_Tx]: ...

    # writes ------------------------------------------------------------------------------------------
    def put(self, tenant: str, scope: str, record: Any, *, writer: str, notes: str = "", source: Any = _KEEP,
            record_type: Optional[RecordType] = None, move: bool = False, readmit_source: bool = False) -> Stored:
        """Validate and write one entry. A new entry enters the lifecycle at its start; a write over an existing one
        must be a row of the lifecycle and keeps the earlier state as a version. `source` left out keeps the entry's
        current source (none for a new entry); a source purged with `purge_source` is refused unless
        `readmit_source=True`."""
        tenant, scope = check_tenant(tenant), check_scope(scope)
        rec, rtype = self._validate(record, record_type)
        writer, notes, _ = self._check_meta(writer, notes, None)
        src_given = source is not _KEEP
        src = as_source(source) if src_given else None
        with self._tx(tenant, write=True) as tx:
            self._refuse_purged(tx, rec)
            old = tx.current(rec.id)
            if old is not None:
                if old.record_type != rtype:
                    raise Refused(f"{rec.id} is a {old.record_type} entry; its type does not change")
                if old.scope != scope and not move:
                    raise Refused(f"{rec.id} is in another scope; a write that moves it says move=True")
                if not src_given:
                    src = old.source
            if src is not None and src_given and not readmit_source and tx.source_purged(src.system, src.ref):
                raise Refused("this source was purged; a write that brings it back says readmit_source=True")
            self._check_lifecycle(rtype, old, rec)
            at = now()
            new = Stored(tenant=tenant, scope=scope, record_type=rtype, record=rec, notes=notes, source=src,
                         version=(old.version + 1) if old else 1, writer=writer,
                         created_at=old.created_at if old else at, updated_at=at)
            tx.write(new, old)
        self._emit("entry_written", tenant=tenant, entry=rec.id, record_type=rtype, version=new.version, writer=writer)
        old_state = old.state if old else None
        if old_state != new.state:
            self._emit("status_transition", tenant=tenant, entry=rec.id, from_state=old_state, to_state=new.state,
                       writer=writer)
        return new

    def import_history(self, tenant: str, scope: str, history: Sequence[tuple[Any, str]], *, writer: str,
                       source: Any = None, record_type: Optional[RecordType] = None) -> Stored:
        """Create an entry that is not in the store, with its earlier states, in one step: `history` is
        [(record, notes)], oldest first, the last the current state. Create-only. Every record is validated, is the
        same entry of the same type, and may name no purged id; transitions between them are not re-checked, since
        imported history may hold review corrections the lifecycle table does not have."""
        tenant, scope = check_tenant(tenant), check_scope(scope)
        writer, _, src = self._check_meta(writer, "", source)
        if not history:
            raise Refused("an import carries at least the current state")
        recs = []
        for raw, notes in history:
            rec, rtype = self._validate(raw, record_type)
            if not isinstance(notes, str):
                raise Refused("notes must be text")
            recs.append((rec, rtype, notes))
        ids = {r.id for r, _, _ in recs}
        types = {t for _, t, _ in recs}
        if len(ids) != 1 or len(types) != 1:
            raise Refused("an import's history is one entry of one type")
        entry_id, rtype = ids.pop(), types.pop()
        with self._tx(tenant, write=True) as tx:
            for rec, _, _ in recs:
                self._refuse_purged(tx, rec)
            if src is not None and tx.source_purged(src.system, src.ref):
                raise Refused("this source was purged")
            if tx.current(entry_id) is not None:
                raise Refused(f"{entry_id} is already in the store")
            at = now()
            versions = [Version(n=i, scope=scope, record=r, notes=nt, source=src, writer=writer, written_at=at)
                        for i, (r, _, nt) in enumerate(recs[:-1], 1)]
            rec, _, notes = recs[-1]
            cur = Stored(tenant=tenant, scope=scope, record_type=rtype, record=rec, notes=notes, source=src,
                         version=len(recs), writer=writer, created_at=at, updated_at=at)
            tx.restore(versions, cur)
        self._emit("entry_written", tenant=tenant, entry=entry_id, record_type=rtype, version=cur.version,
                   writer=writer, imported=True)
        return cur

    # reads -------------------------------------------------------------------------------------------
    def get(self, tenant: str, entry_id: str, *, scopes: Any) -> Stored:
        """The current state. An entry outside `scopes` is `NotFound`, as if it were not there."""
        tenant, sc = check_tenant(tenant), check_scopes(scopes)
        with self._tx(tenant, write=False) as tx:
            scope = tx.scope_of(entry_id) if isinstance(entry_id, str) else None
            if scope is None or (sc is not None and scope not in sc):
                raise NotFound(entry_id)               # checked before the record is read
            found = tx.current(entry_id)
        if found is None:
            raise NotFound(entry_id)
        return found

    def list(self, tenant: str, *, scopes: Any, record_type: Optional[RecordType] = None,
             states: Optional[Sequence[str]] = None, source: Any = None) -> list[Stored]:
        """Current entries in `scopes`, by id."""
        tenant, sc = check_tenant(tenant), check_scopes(scopes)
        if record_type is not None and record_type not in ("memory", "task"):
            raise Refused(f"record_type is memory or task, not {record_type!r}")
        st = tuple(states) if states is not None else None
        with self._tx(tenant, write=False) as tx:
            out = tx.list(sc, record_type, st, as_source(source))
        return sorted(out, key=lambda s: s.id)

    def versions(self, tenant: str, entry_id: str, *, scopes: Any) -> list[Version]:
        """The earlier states of an entry, oldest first; the current state is `get`. Each version is filtered by
        the scope it was written in, so a reader of an entry moved from another scope does not see its past there."""
        tenant, sc = check_tenant(tenant), check_scopes(scopes)
        with self._tx(tenant, write=False) as tx:
            scope = tx.scope_of(entry_id) if isinstance(entry_id, str) else None
            if scope is None or (sc is not None and scope not in sc):
                raise NotFound(entry_id)
            out = tx.versions(entry_id, sc)
        return sorted(out, key=lambda v: v.n)

    def is_purged(self, tenant: str, entry_id: str) -> bool:
        with self._tx(check_tenant(tenant), write=False) as tx:
            return bool(tx.purged([entry_id]))

    # purge -------------------------------------------------------------------------------------------
    def plan_purge(self, tenant: str, ids: Sequence[str], *, cascade: Any = "purge") -> PurgePlan:
        """What `purge` would do, without doing it."""
        tenant, mode = check_tenant(tenant), check_cascade(cascade)
        ids = self._ids(ids)
        with self._tx(tenant, write=False) as tx:
            return self._plan(tx, tenant, ids, mode, ("ids", tuple(ids)))

    def purge(self, tenant: str, ids: Sequence[str], *, writer: str, cascade: Any = "purge",
              expect: Optional[PurgePlan] = None) -> PurgeReceipt:
        """Remove each entry and every version of it, all or nothing. `cascade`:
        - "purge" (or True): every entry in the tenant derived from a removed one, through `derived_from` in any
          version, transitively, is removed too;
        - "retire": the entries derived directly from a removed one are retired (tasks dropped) for re-derivation,
          and kept;
        - "none" (or False): refused with `PurgeBlocked` if anything derives from what would be removed.
        `expect`: a plan from `plan_purge`; if the purge would now do anything else, `PurgeChanged` and nothing done."""
        tenant, mode = check_tenant(tenant), check_cascade(cascade)
        writer = self._check_meta(writer, "", None)[0]
        ids = self._ids(ids)
        with self._tx(tenant, write=True) as tx:
            receipt = self._purge(tx, tenant, ids, mode, writer, expect, ("ids", tuple(ids)))
        return self._purged(receipt, writer)

    def purge_source(self, tenant: str, system: str, ref: str, *, writer: str, cascade: Any = "purge",
                     expect: Optional[PurgePlan] = None) -> PurgeReceipt:
        """Purge every entry whose source, now or in any version, is (system, ref), and fence the source: a later
        write naming it is refused unless it says `readmit_source=True`."""
        tenant, mode = check_tenant(tenant), check_cascade(cascade)
        writer = self._check_meta(writer, "", None)[0]
        src = as_source({"system": system, "ref": ref})
        with self._tx(tenant, write=True) as tx:
            receipt = self._purge(tx, tenant, tx.ids_by_source(src.system, src.ref), mode, writer, expect,
                                  ("source", src.system, src.ref))
            tx.tombstone_source(src.system, src.ref, now())
        return self._purged(receipt, writer)

    def plan_purge_source(self, tenant: str, system: str, ref: str, *, cascade: Any = "purge") -> PurgePlan:
        tenant, mode = check_tenant(tenant), check_cascade(cascade)
        src = as_source({"system": system, "ref": ref})
        with self._tx(tenant, write=False) as tx:
            return self._plan(tx, tenant, tx.ids_by_source(src.system, src.ref), mode, ("source", src.system, src.ref))

    def purge_scope(self, tenant: str, scope: str, *, writer: str, cascade: Any = "purge",
                    expect: Optional[PurgePlan] = None) -> PurgeReceipt:
        """Purge every entry in one scope (and, by `cascade`, what derives from them in other scopes)."""
        tenant, scope, mode = check_tenant(tenant), check_scope(scope), check_cascade(cascade)
        writer = self._check_meta(writer, "", None)[0]
        with self._tx(tenant, write=True) as tx:
            receipt = self._purge(tx, tenant, self._scope_ids(tx, scope), mode, writer, expect, ("scope", scope))
        return self._purged(receipt, writer)

    def plan_purge_scope(self, tenant: str, scope: str, *, cascade: Any = "purge") -> PurgePlan:
        tenant, scope, mode = check_tenant(tenant), check_scope(scope), check_cascade(cascade)
        with self._tx(tenant, write=False) as tx:
            return self._plan(tx, tenant, self._scope_ids(tx, scope), mode, ("scope", scope))

    @staticmethod
    def _scope_ids(tx: _Tx, scope: str) -> list[str]:
        return [s.id for s in tx.list((scope,), None, None, None)]

    # search ------------------------------------------------------------------------------------------
    def search(self, tenant: str, terms: Sequence[str], *, scopes: Any, view: str = "as_reviewed",
               trust_rank: TrustRank = default_trust_rank, max_entries: int = 10, max_chars: int = 8000,
               include_tasks: bool = False, stale_after_days: int = 30, presumed_dropped_days: Optional[int] = None,
               today: Optional[str] = None, mode: str = "all") -> SearchResult:
        """`mode="all"` (the default): the lifted 0.4.2 lexical search (`recant.store.search`), unchanged, over the
        entries `scopes` may see; every term must be on an entry. `mode="any"` (1.0.0a2, `recant.memory.ranked`): an
        entry carrying any salient term matches, ranked by a BM25-style score, stopwords dropped. Either ranks the
        entries as one pool. The Platform's gateway searches one scope per call and merges (contracts 002 §6.2).
        Successors and replaced text come only from entries in `scopes`. Task staleness: `stale_after_days` and
        `presumed_dropped_days` against `today` (YYYY-MM-DD; default the latest day the tasks carry, as 0.4.2)."""
        from ..store.search import load_entries, load_tasks, search_memory
        if mode not in ("all", "any"):
            raise Refused(f"search mode is 'all' or 'any', not {mode!r}")
        stored = self.list(tenant, scopes=scopes)
        entries: list = load_entries(_Shim([s for s in stored if s.record_type == "memory"]), tenant, view, trust_rank)
        if include_tasks:
            entries += load_tasks(_Shim([s for s in stored if s.record_type == "task"]), tenant, trust_rank,
                                  stale_after_days=stale_after_days, today=today,
                                  presumed_dropped_days=presumed_dropped_days)
        if mode == "any":
            from .ranked import search_ranked
            text, ids = search_ranked(entries, [terms] if isinstance(terms, str) else list(terms), max_entries=max_entries, max_chars=max_chars)
        else:
            text, ids = search_memory(entries, list(terms), max_entries=max_entries, max_chars=max_chars)
        return SearchResult(text=text, ids=ids)

    # internals ---------------------------------------------------------------------------------------
    def _validate(self, record: Any, record_type: Optional[str]) -> tuple[Record, RecordType]:
        try:
            if isinstance(record, (MemoryRecord, TaskRecord)):
                rtype = record_type_of(record)
                if record_type is not None and record_type != rtype:
                    raise RecordError(f"record_type says {record_type}, the record is {rtype}")
                rec = validate_record(record.to_dict()) if rtype == "memory" else validate_task(record.to_dict())
            else:
                rtype = record_type or "memory"
                if rtype not in ("memory", "task"):
                    raise RecordError(f"record_type is memory or task, not {rtype!r}")
                rec = validate_record(record) if rtype == "memory" else validate_task(record)
            if self.allowlist is not None:
                for path in rec.episode_paths():
                    if not path_allowed(path, self.allowlist):
                        raise RecordError(f"episode path is outside the allowlist: {path!r}")
        except RecordError as exc:
            raise Refused(str(exc)) from exc
        return rec, rtype

    @staticmethod
    def _check_meta(writer: Any, notes: Any, source: Any) -> tuple[str, str, Optional[SourceRef]]:
        if not isinstance(writer, str) or not writer.strip():
            raise Refused("a write names its writer")
        if not isinstance(notes, str):
            raise Refused("notes must be text")
        return writer, notes, as_source(source)

    @staticmethod
    def _check_lifecycle(rtype: str, old: Optional[Stored], rec: Record) -> None:
        try:
            if rtype == "memory":
                check_transition(old.state if old else None, rec.status)
            else:
                check_task_transition(old.state if old else None, rec)
                check_task_dates(rec)
        except RecordError as exc:
            raise Refused(str(exc)) from exc

    @staticmethod
    def _refuse_purged(tx: _Tx, rec: Record) -> None:
        if tx.purged([rec.id]):
            raise Refused(f"{rec.id} was purged; a purged id is never written again")
        gone = tx.purged(derived_ids(rec))
        if gone:
            raise Refused(f"derived_from names purged entries: {', '.join(sorted(gone))}")

    @staticmethod
    def _ids(ids: Any) -> list[str]:
        if isinstance(ids, str):
            raise Refused("ids is a list of entry ids, not one string")
        out = []
        for i in ids:
            if not is_ulid(i):
                raise Refused(f"not an entry id: {i!r}")
            if i not in out:
                out.append(i)
        return out

    @staticmethod
    def _plan(tx: _Tx, tenant: str, ids: list[str], mode: str, selector: tuple) -> PurgePlan:
        def reach(i, scope, rtype, via=None):
            scopes, n = tx.footprint(i)
            return Reached(id=i, scope=scope, record_type=rtype, via=via, scopes=scopes, versions=n)

        reached: dict[str, Reached] = {}
        missing = []
        for i in ids:
            cur = tx.current(i)
            if cur is None:
                missing.append(i)
            else:
                reached[i] = reach(i, cur.scope, cur.record_type)
        retire: dict[str, Reached] = {}
        frontier = list(ids)                    # a missing id is walked too: what derives from it still goes
        while frontier:
            found = sorted(d for d in tx.dependants(frontier) if d[0] not in reached and d[0] not in ids)
            if found and mode == "none":
                raise PurgeBlocked(sorted({d[0] for d in found}))
            frontier = []
            for dep_id, scope, rtype, via in found:
                if mode == "retire":
                    if _terminal(tx.current(dep_id)):
                        continue
                    if dep_id not in retire:
                        retire[dep_id] = reach(dep_id, scope, rtype, via)
                elif dep_id not in reached:
                    reached[dep_id] = reach(dep_id, scope, rtype, via)
                    frontier.append(dep_id)
        return PurgePlan(tenant=tenant, mode=mode, selector=selector, entries=tuple(reached.values()),
                         missing=tuple(missing),
                         retired=tuple(r for r in retire.values() if r.id not in reached))

    def _purge(self, tx: _Tx, tenant: str, ids: list[str], mode: str, writer: str,
               expect: Optional[PurgePlan], selector: tuple) -> PurgeReceipt:
        plan = self._plan(tx, tenant, ids, mode, selector)
        if expect is not None and not plan.same_as(expect):
            raise PurgeChanged(plan)
        at = now()
        retired = []
        for r in plan.retired:
            cur = tx.current(r.id)
            new_rec = _retired(cur.record, r.via, at)
            if new_rec is None:                         # already terminal: nothing to retire
                continue
            tx.write(Stored(tenant=tenant, scope=cur.scope, record_type=cur.record_type, record=new_rec,
                            notes=cur.notes, source=cur.source, version=cur.version + 1, writer=writer,
                            created_at=cur.created_at, updated_at=at), cur)
            retired.append(r)
        gone = plan.ids + [i for i in plan.missing if not tx.purged([i])]   # a named id is fenced even if absent
        removed = tx.delete(gone, at) if gone else 0
        return PurgeReceipt(tenant=tenant, mode=mode, entries=plan.entries, versions_removed=removed,
                            missing=plan.missing, retired=tuple(retired))

    def _purged(self, receipt: PurgeReceipt, writer: str) -> PurgeReceipt:
        """Said once the purge is committed: ids and counts, never content."""
        self._emit("entry_purged", tenant=receipt.tenant, entries=receipt.ids,
                   cascaded=[r.id for r in receipt.cascaded], retired=[r.id for r in receipt.retired],
                   versions_removed=receipt.versions_removed, writer=writer)
        return receipt

    def _emit(self, kind: str, **fields: Any) -> None:
        if self.events is not None:
            self.events.emit(kind, **fields)


def _terminal(stored: Optional[Stored]) -> bool:
    if stored is None:
        return True
    return stored.state in ("retired", "superseded") if stored.record_type == "memory" else stored.state != "open"


def _retired(record: Record, via: Optional[str], at: str) -> Optional[Record]:
    """A derived entry set aside for re-derivation: memory retired, an open task dropped. A store-made move, like
    0.4.2's review corrections: contested entries are retired too, since what they rest on is gone."""
    reason = f"what it was derived from was purged ({via})"
    if isinstance(record, MemoryRecord):
        if record.status.state in ("retired", "superseded"):
            return None
        data = record.to_dict()
        data["status"] = {"state": "retired", "reason": reason, "failure_class": "premise_collapse",
                          "superseded_by": None}
        return validate_record(data)
    if record.status != "open":
        return None
    data = record.to_dict()
    day = max(at[:10], record.opened)
    data.update(status="dropped", closed=day,
                notes=list(data.get("notes") or []) + [{"day": day, "text": reason, "by": "recant"}])
    return validate_task(data)


class _Shim:
    """The 0.4.2 file store's read surface (`list`, `get`) over entries already loaded, so the lifted search loaders
    run unchanged."""

    def __init__(self, stored: list[Stored]):
        self._by_id = {s.id: s for s in stored}

    def list(self, tenant: str, state: Optional[str] = None) -> list[dict[str, str]]:
        return [{"id": s.id, "state": s.state} for s in self._by_id.values() if state is None or s.state == state]

    def get(self, tenant: str, entry_id: str):
        s = self._by_id.get(entry_id)
        if s is None:
            raise NotFound(entry_id)
        return s.record, s.notes


__all__ = ["Store", "ALL_SCOPES", "default_trust_rank", "TrustRank"]
