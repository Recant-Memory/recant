"""The 0.4.2 file store from the 1.0 side: the import with full history, and a real purge for files still in use."""
import pytest

from recant.memory import ALL_SCOPES, InMemoryStore, PurgeBlocked
from recant.memory.conformance import memory, new_id, task
from recant.memory.legacy import import_file_store, purge_file_store
from recant.store import TaskStore

from recant_fixtures import ALLOWLIST, TENANT


@pytest.fixture
def tasks(layout):
    return TaskStore(layout, ALLOWLIST)


def _history(store, log, rec):
    store.put(TENANT, rec, writer="t", log=log, notes="first")
    store.put(TENANT, {**rec, "status": {"state": "probation"}}, writer="t", log=log, notes="second")
    store.put(TENANT, {**rec, "status": {"state": "live"}}, writer="t", log=log, notes="third")


def test_import_carries_every_version_and_the_task_ledger(layout, store, tasks, log):
    a, gone, t = memory(), memory(), task()
    _history(store, log, a)
    store.put(TENANT, gone, writer="t", log=log)
    store.delete(TENANT, gone["id"], writer="t", log=log)              # 0.4.2 keeps a deleted entry as a version
    tasks.put(TENANT, t, writer="t", log=log)
    target = InMemoryStore()
    res = import_file_store(layout, TENANT, target, scope="scope:user:1", writer="import")
    assert sorted(res.imported) == sorted([a["id"], t["id"]]) and res.deleted == [gone["id"]] and not res.conflicts
    got = target.get(TENANT, a["id"], scopes=["scope:user:1"])
    assert got.state == "live" and got.notes == "third" and got.version == 3
    assert [v.notes for v in target.versions(TENANT, a["id"], scopes=ALL_SCOPES)] == ["first", "second"]
    assert target.get(TENANT, t["id"], scopes=ALL_SCOPES).record_type == "task"
    again = import_file_store(layout, TENANT, target, scope="scope:user:1", writer="import")
    assert again.imported == [] and sorted(again.skipped) == sorted([a["id"], t["id"]])


def test_import_takes_a_scope_per_record_and_reports_conflicts(layout, store, tasks, log):
    a, both = memory(claim="Team fact."), new_id()
    store.put(TENANT, a, writer="t", log=log)
    store.put(TENANT, memory(both), writer="t", log=log)
    tasks.put(TENANT, task(both), writer="t", log=log)                 # one id, a memory and a task: 0.4.2 allowed it
    target = InMemoryStore()
    target.put(TENANT, "scope:team", memory(a["id"], claim="Something else."), writer="w")
    res = import_file_store(layout, TENANT, target, scope=lambda r: "scope:team", writer="import", target_tenant=TENANT)
    assert set(res.conflicts) == {a["id"], both} and res.imported == []


def test_file_purge_removes_live_files_versions_and_deleted_entries(layout, store, tasks, log):
    root, kid, keep, gone = memory(), memory(), memory(), memory()
    _history(store, log, root)
    store.put(TENANT, {**kid, "derived_from": [root["id"]]}, writer="t", log=log)
    store.put(TENANT, keep, writer="t", log=log)
    t = task(derived_from=(kid["id"],))
    tasks.put(TENANT, t, writer="t", log=log)
    store.put(TENANT, gone, writer="t", log=log)
    store.delete(TENANT, gone["id"], writer="t", log=log)
    res = purge_file_store(layout, TENANT, [root["id"], gone["id"]])
    assert set(res.purged) == {root["id"], kid["id"], t["id"], gone["id"]}
    assert res.cascaded == {kid["id"]: root["id"], t["id"]: kid["id"]}
    assert res.versions_removed == 3                                   # root's two, gone's one
    assert [e["id"] for e in store.list(TENANT)] == [keep["id"]]
    assert tasks.list(TENANT) == []
    for eid in (root["id"], gone["id"], kid["id"]):
        assert not layout.versions_dir(TENANT, eid).exists()
    names = " ".join(str(p) for p in layout.root.rglob("*"))
    assert root["id"] not in names and gone["id"] not in names
    assert purge_file_store(layout, TENANT, [root["id"]]).missing == [root["id"]]


def test_file_purge_without_cascade_is_blocked(layout, store, log):
    root, kid = memory(), memory()
    store.put(TENANT, root, writer="t", log=log)
    store.put(TENANT, {**kid, "derived_from": [root["id"]]}, writer="t", log=log)
    with pytest.raises(PurgeBlocked):
        purge_file_store(layout, TENANT, [root["id"]], cascade=False)
    assert len(store.list(TENANT)) == 2


def test_file_purge_refuses_when_provenance_cannot_be_read(layout, store, log):
    from recant.memory import Refused
    root, kid = memory(), memory()
    store.put(TENANT, root, writer="t", log=log)
    store.put(TENANT, {**kid, "derived_from": [root["id"]]}, writer="t", log=log)
    layout.entry_path(TENANT, kid["id"]).write_text("---\nnot: a record\n---\n")
    with pytest.raises(Refused):
        purge_file_store(layout, TENANT, [root["id"]])
    assert layout.entry_path(TENANT, root["id"]).exists()
