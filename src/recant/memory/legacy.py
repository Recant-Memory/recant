"""The 0.4.2 file store, from the 1.0 side: a one-way import into a 1.0 store, and a real purge for a file store still
in use. Neither changes the lifted file-store code (`recant.store`); both read its layout.

A file purge must run with the store's writers stopped: the lifted file store keeps no tombstones, so a writer that
runs on afterwards can write a purged id again."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from ..records import RecordError, is_ulid, parse_memory_file, parse_task_file
from ..store.files import file_lock
from ..store.layout import StoreLayout, check_tenant as check_file_tenant
from .interface import Store
from .model import ALL_SCOPES, NotFound, PurgeBlocked, Refused, derived_ids

ScopeFor = Union[str, Callable[[Any], str]]


@dataclass
class ImportResult:
    imported: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)        # already in the target, the same entry: a rerun
    deleted: list[str] = field(default_factory=list)        # deleted in 0.4.2 (versions, no live file): not imported
    conflicts: dict[str, str] = field(default_factory=dict)  # id -> why it was not imported


def _files(layout: StoreLayout, tenant: str) -> tuple[dict[str, Path], dict[str, Path], dict[str, list[Path]]]:
    warm = {p.stem: p for p in layout.tier_dir(tenant, "warm").glob("*.md") if is_ulid(p.stem)} \
        if layout.tier_dir(tenant, "warm").exists() else {}
    tdir = layout.tasks_dir(tenant)
    tasks = {p.stem: p for p in tdir.glob("*.md") if is_ulid(p.stem)} if tdir.exists() else {}
    vroot = layout.root / "versions" / check_file_tenant(tenant)
    versions = {d.name: sorted(d.glob("*.md")) for d in vroot.iterdir() if d.is_dir() and is_ulid(d.name)} \
        if vroot.exists() else {}
    return warm, tasks, versions


def import_file_store(layout: StoreLayout, tenant: str, store: Store, *, scope: ScopeFor, writer: str,
                      target_tenant: Optional[str] = None) -> ImportResult:
    """Copy one 0.4.2 tenant (warm tier and task ledger, each entry with every kept version) into a 1.0 store.
    `scope` is the scope for every entry, or a function of the current record. Safe to run again: an entry already in
    the target with the same current state is skipped; one that differs is a conflict. An id that is both a memory
    and a task (the 0.4.2 layout allowed it) is a conflict and neither is imported."""
    target = target_tenant or tenant
    warm, tasks, versions = _files(layout, tenant)
    out = ImportResult()
    for eid in sorted(set(warm) & set(tasks)):
        out.conflicts[eid] = "the id is both a memory and a task in the file store"
    out.deleted = sorted(set(versions) - set(warm) - set(tasks))
    for eid in sorted(set(warm) ^ set(tasks)):
        is_task = eid in tasks
        parse = parse_task_file if is_task else parse_memory_file
        try:
            history = [parse(p.read_text(encoding="utf-8")) for p in versions.get(eid, [])]
            history.append(parse((tasks if is_task else warm)[eid].read_text(encoding="utf-8")))
        except RecordError as exc:
            out.conflicts[eid] = f"a file does not parse as a {'task' if is_task else 'memory'}: {exc}"
            continue
        if any(rec.id != eid for rec, _ in history):
            out.conflicts[eid] = "a file names another id"
            continue
        current, notes = history[-1]
        sc = scope(current) if callable(scope) else scope
        try:
            have = store.get(target, eid, scopes=ALL_SCOPES)
        except NotFound:
            have = None
        if have is not None:
            if have.record.to_dict() == current.to_dict() and have.notes == notes and have.scope == sc:
                out.skipped.append(eid)
            else:
                out.conflicts[eid] = "already in the target with a different state"
            continue
        try:
            store.import_history(target, sc, [(rec.to_dict(), n) for rec, n in history], writer=writer,
                                 record_type="task" if is_task else "memory")
        except Refused as exc:
            out.conflicts[eid] = str(exc)
            continue
        out.imported.append(eid)
    return out


@dataclass
class FilePurgeResult:
    purged: list[str] = field(default_factory=list)
    cascaded: dict[str, str] = field(default_factory=dict)   # id -> the purged id it derives from
    versions_removed: int = 0
    missing: list[str] = field(default_factory=list)


def purge_file_store(layout: StoreLayout, tenant: str, ids: list[str], *, cascade: bool = True) -> FilePurgeResult:
    """Remove each entry (memory or task) from a 0.4.2 file store with every kept version, including entries the file
    store had already deleted (it keeps their last state as a version). With cascade, every entry whose
    `derived_from`, now or in any version, names a purged id goes too, transitively; without, a dependant refuses
    the purge. Run with the store's writers stopped."""
    for i in ids:
        if not is_ulid(i):
            raise Refused(f"not an entry id: {i!r}")
    out = FilePurgeResult()
    with file_lock(layout.lock_path(tenant)):
        warm, tasks, versions = _files(layout, tenant)
        known = set(warm) | set(tasks) | set(versions)
        refs: dict[str, set[str]] = {}
        unreadable: list[str] = []
        for eid in known:
            paths = [p for p in (warm.get(eid), tasks.get(eid)) if p is not None] + versions.get(eid, [])
            found: set[str] = set()
            for p in paths:
                text = p.read_text(encoding="utf-8")
                for parse in (parse_memory_file, parse_task_file):
                    try:
                        found.update(derived_ids(parse(text)[0]))
                        break
                    except RecordError:
                        continue
                else:                            # provenance that cannot be read could hide a dependant
                    unreadable.append(str(p.relative_to(layout.root)))
            refs[eid] = found
        if unreadable:
            raise Refused("nothing purged: these files do not parse, so what derives from them cannot be known: "
                          + ", ".join(sorted(unreadable)))
        reached = [i for i in dict.fromkeys(ids) if i in known]
        out.missing = [i for i in dict.fromkeys(ids) if i not in known]
        frontier = list(reached)
        while frontier:
            new = {}
            for eid, r in sorted(refs.items()):
                if eid in reached or eid in new:
                    continue
                hit = sorted(r & set(frontier))
                if hit:
                    new[eid] = hit[0]
            if new and not cascade:
                raise PurgeBlocked(sorted(new))
            out.cascaded.update(new)
            reached += list(new)
            frontier = list(new)
        for eid in reversed(reached):            # what derives first, the named ids last: a retry after a failure
            for p in (warm.get(eid), tasks.get(eid)):  # part-way still finds its way from the named ids
                if p is not None:
                    p.unlink()
            vdir = layout.versions_dir(tenant, eid)
            if vdir.exists():
                out.versions_removed += len(list(vdir.glob("*.md")))
                shutil.rmtree(vdir)
        out.purged = reached
    return out
