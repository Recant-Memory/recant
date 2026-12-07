"""The conformance suite: what any store behind the 1.0 interface must do. Plain functions taking `make`, a callable
that returns a fresh, empty store; no test framework needed. A store author runs every check in `CHECKS`, e.g. with
pytest:

    @pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__)
    def test_conformance(check): check(make_my_store)
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from ulid import ULID

from .interface import Store
from .model import ALL_SCOPES, NotFound, PurgeBlocked, PurgeChanged, Refused

Make = Callable[[], Store]
T, T2 = "tenant-a", "tenant-b"
PRIVATE, SHARED, OTHER = "scope:user:1", "scope:team:1", "scope:user:2"


def new_id() -> str:
    return str(ULID())


def memory(entry_id: Optional[str] = None, *, claim: str = "The deploy runs on Fridays.", state: str = "proposed",
           derived_from: tuple = (), quote: str = "we deploy on Fridays", superseded_by: Optional[str] = None,
           reason: Optional[str] = None, timestamp: Optional[str] = "2026-01-02T10:00:00Z", **over: Any) -> dict:
    status: dict = {"state": state}
    if reason:
        status["reason"] = reason
    if state == "superseded":
        status.update(superseded_by=superseded_by, failure_class="staleness")
    rec = {"id": entry_id or new_id(), "claim": claim, "kind": "stated",
           "actor": {"class": "principal", "id": "p1"},
           "anchor": {"quote": quote, "episode": "notes/2026-01-02.md#L1-L2", "timestamp": timestamp},
           "scope": "how the team ships", "supersession_condition": "the schedule changes",
           "derived_from": list(derived_from), "status": status}
    rec.update(over)
    return rec


def task(entry_id: Optional[str] = None, *, claim: str = "Port the login page.", status: str = "open",
         derived_from: tuple = (), closed: Optional[str] = None, **over: Any) -> dict:
    rec = {"id": entry_id or new_id(), "claim": claim, "scope": "the port",
           "actor": {"class": "agent", "id": "a1"},
           "anchor": {"quote": "port the login page", "episode": "notes/2026-01-02.md#L3-L3"},
           "opened": "2026-01-02", "status": status, "closed": closed, "derived_from": list(derived_from)}
    rec.update(over)
    return rec


class Events:
    def __init__(self) -> None:
        self.seen: list[tuple[str, dict]] = []

    def emit(self, kind: str, **fields: Any) -> None:
        self.seen.append((kind, fields))


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"expected {exc.__name__} from {getattr(fn, '__name__', fn)}")


def _put(s: Store, rec: dict, scope: str = PRIVATE, tenant: str = T, **k):
    return s.put(tenant, scope, rec, writer="test", **k)


# --- writes, reads and the lifecycle ---------------------------------------------------------------------------

def check_round_trip(make: Make) -> None:
    s = make()
    rec = memory()
    got = _put(s, rec, notes="seen twice", source={"system": "github", "ref": "org/x#1", "uri": "https://x/1"})
    assert got.version == 1 and got.state == "proposed" and got.record_type == "memory"
    back = s.get(T, rec["id"], scopes=[PRIVATE])
    assert back.record.to_dict() == got.record.to_dict() and back.notes == "seen twice"
    assert back.scope == PRIVATE and back.source.system == "github" and back.source.uri == "https://x/1"
    assert back.created_at == got.created_at and back.writer == "test"
    t = task()
    assert _put(s, t, record_type="task").record_type == "task"
    assert s.get(T, t["id"], scopes=ALL_SCOPES).record.claim == t["claim"]


def check_writes_are_validated(make: Make) -> None:
    s = make()
    _raises(Refused, _put, s, memory(claim="  "))
    _raises(Refused, _put, s, memory(entry_id="not-a-ulid"))
    _raises(Refused, _put, s, task(), record_type="memory")
    _raises(Refused, s.put, T, PRIVATE, memory(), writer=" ")
    _raises(Refused, s.put, "", PRIVATE, memory(), writer="w")
    _raises(Refused, s.put, T, " ", memory(), writer="w")
    _raises(Refused, _put, s, memory(), source={"system": "", "ref": "x"})
    assert s.list(T, scopes=ALL_SCOPES) == []


def check_memory_lifecycle(make: Make) -> None:
    s = make()
    _raises(Refused, _put, s, memory(state="live"))               # a new entry enters as proposed
    rec = memory()
    _put(s, rec)
    _put(s, {**rec, "status": {"state": "probation"}})
    _put(s, {**rec, "status": {"state": "live"}})
    _raises(Refused, _put, s, {**rec, "status": {"state": "contested"}})   # out of live carries a reason
    got = _put(s, {**rec, "status": {"state": "contested", "reason": "a later line disagrees"}})
    assert got.version == 4
    _raises(Refused, _put, s, {**rec, "status": {"state": "proposed"}})
    _put(s, {**rec, "status": {"state": "live", "reason": "confirmed"}})
    _put(s, {**rec, "status": {"state": "retired", "reason": "no longer true"}})
    _raises(Refused, _put, s, {**rec, "status": {"state": "live", "reason": "back"}})   # retired is terminal


def check_task_lifecycle(make: Make) -> None:
    s = make()
    _raises(Refused, _put, s, task(status="dropped", closed="2026-01-03"), record_type="task")
    t = task()
    _put(s, t, record_type="task")
    _put(s, {**t, "status": "done", "closed": "2026-01-04"}, record_type="task")
    _raises(Refused, _put, s, {**t, "status": "open", "closed": None}, record_type="task")


def check_type_never_changes(make: Make) -> None:
    s = make()
    eid = new_id()
    _put(s, memory(eid))
    _raises(Refused, _put, s, task(eid), record_type="task")


def check_versions_keep_every_earlier_state(make: Make) -> None:
    s = make()
    rec = memory()
    _put(s, rec, notes="first")
    _put(s, {**rec, "claim": "The deploy runs on Thursdays."}, notes="second")
    _put(s, {**rec, "status": {"state": "probation"}}, notes="third")
    vs = s.versions(T, rec["id"], scopes=[PRIVATE])
    assert [v.n for v in vs] == [1, 2]
    assert [v.notes for v in vs] == ["first", "second"]
    assert vs[1].record.claim == "The deploy runs on Thursdays."
    assert s.get(T, rec["id"], scopes=[PRIVATE]).version == 3


# --- tenant and scope -------------------------------------------------------------------------------------------

def check_reads_name_their_scopes(make: Make) -> None:
    s = make()
    rec = memory()
    _put(s, rec)
    _raises(Refused, s.get, T, rec["id"], scopes=None)
    _raises(Refused, s.list, T, scopes=None)
    _raises(Refused, s.list, T, scopes=PRIVATE)                 # one string is not a list of scopes
    assert s.list(T, scopes=[]) == []
    _raises(NotFound, s.get, T, rec["id"], scopes=[SHARED])      # outside the scopes: as if not there
    _raises(NotFound, s.versions, T, rec["id"], scopes=[SHARED])
    assert [e.id for e in s.list(T, scopes=[PRIVATE, SHARED])] == [rec["id"]]


def check_scopes_filter_lists(make: Make) -> None:
    s = make()
    a, b, c = memory(), memory(), task()
    _put(s, a, PRIVATE)
    _put(s, b, SHARED)
    _put(s, c, SHARED, record_type="task")
    assert {e.id for e in s.list(T, scopes=[SHARED])} == {b["id"], c["id"]}
    assert [e.id for e in s.list(T, scopes=[SHARED], record_type="task")] == [c["id"]]
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES, states=["proposed"])] == [x["id"] for x in sorted([a, b], key=lambda r: r["id"])]


def check_tenants_are_isolated(make: Make) -> None:
    s = make()
    rec = memory()
    _put(s, rec, tenant=T)
    _raises(NotFound, s.get, T2, rec["id"], scopes=ALL_SCOPES)
    assert s.list(T2, scopes=ALL_SCOPES) == []
    _put(s, memory(rec["id"]), tenant=T2)                         # the same id in another tenant is another entry
    s.purge(T2, [rec["id"]], writer="test")
    assert s.get(T, rec["id"], scopes=ALL_SCOPES).id == rec["id"]


def check_a_move_says_so(make: Make) -> None:
    s = make()
    rec = memory()
    _put(s, rec, PRIVATE, notes="private note")
    _raises(Refused, _put, s, rec, SHARED)
    moved = _put(s, rec, SHARED, move=True, notes="")
    assert moved.scope == SHARED
    # a reader of the shared scope sees the entry now, and none of its past in the private scope
    assert s.versions(T, rec["id"], scopes=[SHARED]) == []
    assert [v.notes for v in s.versions(T, rec["id"], scopes=[PRIVATE, SHARED])] == ["private note"]


# --- source -----------------------------------------------------------------------------------------------------

def check_source_lookup_and_keep(make: Make) -> None:
    s = make()
    a, b = memory(), memory()
    _put(s, a, source={"system": "github", "ref": "org/x#1"})
    _put(s, b, source={"system": "github", "ref": "org/x#2"})
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES, source={"system": "github", "ref": "org/x#1"})] == [a["id"]]
    again = _put(s, {**a, "status": {"state": "probation"}})      # source left out: kept
    assert again.source.ref == "org/x#1"


# --- purge ------------------------------------------------------------------------------------------------------

def check_purge_removes_the_entry_and_every_version(make: Make) -> None:
    ev = Events()
    s = make()
    s.events = ev
    rec, keep = memory(claim="SECRET-CLAIM"), memory()
    _put(s, rec, notes="SECRET-NOTE")
    _put(s, {**rec, "status": {"state": "probation"}})
    _put(s, {**rec, "status": {"state": "live"}})
    _put(s, keep)
    r = s.purge(T, [rec["id"]], writer="gateway")
    assert r.ids == [rec["id"]] and r.versions_removed == 2 and r.cascaded == [] and r.outside_store
    _raises(NotFound, s.get, T, rec["id"], scopes=ALL_SCOPES)
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES)] == [keep["id"]]
    assert s.is_purged(T, rec["id"]) and not s.is_purged(T, keep["id"])
    assert "SECRET" not in repr(ev.seen) and "SECRET" not in repr(r)
    assert ("entry_purged" in [k for k, _ in ev.seen])


def check_purge_cascades_along_derived_from(make: Make) -> None:
    s = make()
    root, child, grandchild, other_scope, unrelated = memory(), memory(), memory(), memory(), memory()
    _put(s, root)
    _put(s, {**child, "derived_from": [root["id"]]})
    _put(s, {**grandchild, "derived_from": [child["id"], "notes/2026-01-02.md#L1-L1"]}, SHARED)
    _put(s, task(other_scope["id"], derived_from=(grandchild["id"],)), OTHER, record_type="task")
    _put(s, unrelated)
    r = s.purge(T, [root["id"]], writer="gateway")
    assert set(r.ids) == {root["id"], child["id"], grandchild["id"], other_scope["id"]}
    via = {c.id: (c.via, c.scope) for c in r.cascaded}
    assert via[child["id"]] == (root["id"], PRIVATE)
    assert via[grandchild["id"]] == (child["id"], SHARED)
    assert via[other_scope["id"]] == (grandchild["id"], OTHER)
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES)] == [unrelated["id"]]


def check_cascade_follows_derived_from_in_old_versions(make: Make) -> None:
    s = make()
    root, child = memory(), memory()
    _put(s, root)
    _put(s, {**child, "derived_from": [root["id"]]})
    _put(s, {**child, "derived_from": [], "status": {"state": "probation"}})   # no longer derives, but its history did
    r = s.purge(T, [root["id"]], writer="gateway")
    assert set(r.ids) == {root["id"], child["id"]} and r.versions_removed == 1


def check_cascade_survives_cycles_and_diamonds(make: Make) -> None:
    s = make()
    a, b, c, d = memory(), memory(), memory(), memory()
    _put(s, a)
    _put(s, {**b, "derived_from": [a["id"]]})
    _put(s, {**c, "derived_from": [a["id"]]})
    _put(s, {**d, "derived_from": [b["id"], c["id"]]})
    _put(s, {**a, "derived_from": [d["id"]]})                        # a cycle back to the root
    r = s.purge(T, [b["id"]], writer="gateway")
    assert set(r.ids) == {a["id"], b["id"], c["id"], d["id"]}
    assert s.list(T, scopes=ALL_SCOPES) == []


def check_cascade_never_crosses_tenants(make: Make) -> None:
    s = make()
    root, child = memory(), memory()
    _put(s, root, tenant=T)
    _put(s, {**child, "derived_from": [root["id"]]}, tenant=T2)
    r = s.purge(T, [root["id"]], writer="gateway")
    assert r.ids == [root["id"]]
    assert s.get(T2, child["id"], scopes=ALL_SCOPES).id == child["id"]


def check_purge_without_cascade_is_blocked_by_dependants(make: Make) -> None:
    s = make()
    root, child = memory(), memory()
    _put(s, root)
    _put(s, {**child, "derived_from": [root["id"]]})
    e = _raises(PurgeBlocked, s.purge, T, [root["id"]], writer="gateway", cascade=False)
    assert e.dependants == [child["id"]]
    assert s.get(T, root["id"], scopes=ALL_SCOPES)                    # nothing was removed
    r = s.purge(T, [root["id"], child["id"]], writer="gateway", cascade="none")
    assert set(r.ids) == {root["id"], child["id"]}


def check_purge_can_retire_what_derives(make: Make) -> None:
    s = make()
    root, live_child, done_task, open_task, grandchild = memory(), memory(), task(), task(), memory()
    _put(s, root)
    _put(s, {**live_child, "derived_from": [root["id"]]})
    _put(s, {**live_child, "derived_from": [root["id"]], "status": {"state": "probation"}})
    _put(s, {**grandchild, "derived_from": [live_child["id"]]})
    _put(s, {**open_task, "derived_from": [root["id"]]}, record_type="task")
    _put(s, {**done_task, "derived_from": [root["id"]], "status": "done", "closed": "2026-01-03"}, record_type="task")
    plan = s.plan_purge(T, [root["id"]], cascade="retire")
    assert plan.ids == [root["id"]] and {r.id for r in plan.retired} == {live_child["id"], open_task["id"]}
    r = s.purge(T, [root["id"]], writer="gateway", cascade="retire", expect=plan)
    assert {x.id for x in r.retired} == {live_child["id"], open_task["id"]}
    kid = s.get(T, live_child["id"], scopes=ALL_SCOPES)
    assert kid.state == "retired" and kid.version == 3 and root["id"] in kid.record.status.reason
    assert s.get(T, open_task["id"], scopes=ALL_SCOPES).state == "dropped"
    assert s.get(T, done_task["id"], scopes=ALL_SCOPES).state == "done"
    assert s.get(T, grandchild["id"], scopes=ALL_SCOPES).state == "proposed"   # rests on a kept entry


def check_tombstones_refuse_purged_ids(make: Make) -> None:
    s = make()
    root, late = memory(), memory()
    _put(s, root)
    s.purge(T, [root["id"]], writer="gateway")
    _raises(Refused, _put, s, memory(root["id"]))                       # the id is never written again
    _raises(Refused, _put, s, {**late, "derived_from": [root["id"]]})   # nor anything derived from it
    _raises(Refused, s.import_history, T, PRIVATE, [(memory(root["id"]), "")], writer="w")
    _raises(Refused, s.import_history, T, PRIVATE,
            [(memory(late["id"], derived_from=(root["id"],)), ""), (memory(late["id"]), "")], writer="w")
    r = s.purge(T, [root["id"]], writer="gateway")                       # purging again is a no-op
    assert r.ids == [] and r.missing == (root["id"],)


def check_plan_matches_purge_and_expect_guards_it(make: Make) -> None:
    s = make()
    root, child = memory(), memory()
    _put(s, root)
    _put(s, {**child, "derived_from": [root["id"]]})
    plan = s.plan_purge(T, [root["id"]])
    assert set(plan.ids) == {root["id"], child["id"]}
    assert s.get(T, root["id"], scopes=ALL_SCOPES)                       # planning removes nothing
    late = memory()
    _put(s, {**late, "derived_from": [child["id"]]}, OTHER)             # a dependant lands after the plan
    e = _raises(PurgeChanged, s.purge, T, [root["id"]], writer="gateway", expect=plan)
    assert late["id"] in e.plan.ids
    assert len(s.list(T, scopes=ALL_SCOPES)) == 3                        # nothing was purged
    r = s.purge(T, [root["id"]], writer="gateway", expect=e.plan)
    assert set(r.ids) == {root["id"], child["id"], late["id"]}


def check_purge_by_source(make: Make) -> None:
    s = make()
    a, b, kid, other = memory(), memory(), memory(), memory()
    _put(s, a, source={"system": "github", "ref": "org/x#1"})
    _put(s, {**a, "status": {"state": "probation"}}, source={"system": "github", "ref": "org/x#9"})  # source changed
    _put(s, b, source={"system": "github", "ref": "org/x#1"})
    _put(s, {**kid, "derived_from": [b["id"]]})
    _put(s, other, source={"system": "github", "ref": "org/x#2"})
    plan = s.plan_purge_source(T, "github", "org/x#1")
    r = s.purge_source(T, "github", "org/x#1", writer="gateway", expect=plan)
    assert set(r.ids) == {a["id"], b["id"], kid["id"]}                   # a: matched through its history
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES)] == [other["id"]]
    # a late ingestion job from the purged source is fenced, under a fresh id too
    _raises(Refused, _put, s, memory(), source={"system": "github", "ref": "org/x#1"})
    ok = _put(s, memory(), source={"system": "github", "ref": "org/x#1"}, readmit_source=True)
    assert ok.source.ref == "org/x#1"


def check_purge_by_scope(make: Make) -> None:
    s = make()
    a, b, kid, other = memory(), memory(), memory(), memory()
    _put(s, a, PRIVATE)
    _put(s, b, PRIVATE)
    _put(s, {**kid, "derived_from": [a["id"]]}, SHARED)
    _put(s, other, SHARED)
    r = s.purge_scope(T, PRIVATE, writer="gateway")
    assert set(r.ids) == {a["id"], b["id"], kid["id"]}
    assert [e.id for e in s.list(T, scopes=ALL_SCOPES)] == [other["id"]]


# --- import -----------------------------------------------------------------------------------------------------

def check_import_history_is_create_only(make: Make) -> None:
    s = make()
    eid = new_id()
    h = [(memory(eid), "one"), (memory(eid, state="retired", reason="dup"), "two"),
         (memory(eid, state="superseded", superseded_by=new_id(), reason="fixed"), "three")]   # a review correction
    got = s.import_history(T, PRIVATE, h, writer="import", source={"system": "recant-0.4", "ref": eid})
    assert got.version == 3 and got.state == "superseded" and got.notes == "three"
    assert [v.notes for v in s.versions(T, eid, scopes=[PRIVATE])] == ["one", "two"]
    _raises(Refused, s.import_history, T, PRIVATE, h, writer="import")              # create-only
    _raises(Refused, s.import_history, T, PRIVATE, [(memory(), ""), (memory(), "")], writer="import")
    _raises(Refused, s.import_history, T, PRIVATE, [], writer="import")


# --- search -----------------------------------------------------------------------------------------------------

def check_search_is_the_lifted_ranker_within_scopes(make: Make) -> None:
    s = make()
    live, hidden, contested = memory(claim="The deploy runs on Fridays."), memory(claim="The deploy runs nightly."), \
        memory(claim="The deploy runs on Mondays.")
    for rec in (live, contested):
        _put(s, rec)
        _put(s, {**rec, "status": {"state": "probation"}})
        _put(s, {**rec, "status": {"state": "live"}})
    _put(s, {**contested, "status": {"state": "contested", "reason": "a later line disagrees"}})
    _put(s, hidden, SHARED)
    _put(s, {**hidden, "status": {"state": "probation"}}, SHARED)
    res = s.search(T, ["deploy"], scopes=[PRIVATE])
    assert res.ids == [live["id"], contested["id"]]                    # contested ranked down; the other scope unseen
    assert hidden["id"] not in res.text and "nightly" not in res.text
    assert s.search(T, ["deploy"], scopes=[]).ids == []


def check_search_successors_come_only_from_readable_scopes(make: Make) -> None:
    s = make()
    old, new = memory(claim="The office is in Leeds."), memory(claim="The office moved.")
    _put(s, new, SHARED)
    _put(s, {**new, "status": {"state": "probation"}}, SHARED)
    _put(s, old)
    _put(s, {**old, "status": {"state": "probation"}})
    _put(s, {**old, "status": {"state": "superseded", "superseded_by": new["id"], "failure_class": "staleness"}})
    only_private = s.search(T, ["office"], scopes=[PRIVATE])          # nothing current: the past, marked
    assert only_private.ids == [old["id"]] and "The office moved" not in only_private.text
    assert "no longer in the store" in only_private.text
    both = s.search(T, ["office", "2026-01"], scopes=[PRIVATE, SHARED])  # a dated question reaches back
    assert "SUPERSEDED" in both.text and "The office moved" in both.text
    # replaced text: the successor carries what it replaced, so it is found by the old words
    assert s.search(T, ["leeds"], scopes=[PRIVATE, SHARED]).ids[0] == new["id"]
    assert s.search(T, ["leeds"], scopes=[SHARED]).ids == []


def check_search_tasks(make: Make) -> None:
    s = make()
    t = task(claim="Port the login page to the new client.")
    _put(s, t, record_type="task")
    assert s.search(T, ["login"], scopes=[PRIVATE]).ids == []
    res = s.search(T, ["login"], scopes=[PRIVATE], include_tasks=True, today="2026-03-01", stale_after_days=10)
    assert res.ids == [t["id"]] and "unconfirmed" in res.text


def check_search_any_ranks_by_salient_terms(make: Make) -> None:
    """1.0.0a2 `mode="any"`: any salient term matches, stopwords never do, a rare term outweighs a common one."""
    s = make()
    deploy = memory(claim="Aaron wants deploys scheduled on Tuesdays.", quote="deploy on Tuesdays")
    lunch = memory(claim="The team lunch is on Fridays.", quote="lunch on Fridays")
    other = memory(claim="The office has a new coffee machine.", quote="coffee")
    for rec in (deploy, lunch, other):
        _put(s, rec)
        _put(s, {**rec, "status": {"state": "probation"}})
    assert s.search(T, ["when should I schedule the deploy"], scopes=[PRIVATE]).ids == []     # all-terms: unchanged
    res = s.search(T, ["when should I schedule the deploy"], scopes=[PRIVATE], mode="any")
    assert res.ids == [deploy["id"]] and "match some term" in res.text
    assert s.search(T, ["who brings lunch?"], scopes=[PRIVATE], mode="any").ids == [lunch["id"]]
    assert s.search(T, ["the", "what", "is"], scopes=[PRIVATE], mode="any").ids == []          # stopwords only
    assert s.search(T, ["the and of"], scopes=[PRIVATE], mode="any").text == "No terms given."
    assert s.search(T, ["deploy"], scopes=[SHARED], mode="any").ids == []                      # scopes still bound
    _raises(Refused, s.search, T, ["deploy"], scopes=[PRIVATE], mode="fuzzy")


def check_search_any_is_deterministic_and_keeps_status_rules(make: Make) -> None:
    s = make()
    a, b = memory(claim="Billing runs monthly.", quote="x"), memory(claim="Billing runs monthly.", quote="x")
    contested = memory(claim="Billing runs monthly.", quote="x")
    old, new = memory(claim="Billing lives in Leeds."), memory(claim="Billing moved to York.")
    for rec in (a, b, contested, new):
        _put(s, rec)
        _put(s, {**rec, "status": {"state": "probation"}})
    _put(s, {**contested, "status": {"state": "live"}})
    _put(s, {**contested, "status": {"state": "contested", "reason": "disputed"}})
    _put(s, old)
    _put(s, {**old, "status": {"state": "probation"}})
    _put(s, {**old, "status": {"state": "superseded", "superseded_by": new["id"], "failure_class": "staleness"}})
    first = s.search(T, ["billing monthly"], scopes=[PRIVATE], mode="any")
    assert first.ids[:2] == sorted([a["id"], b["id"]]) and first.ids[2] == contested["id"]    # equal score: id order
    assert old["id"] not in first.ids                                                          # superseded: held back
    assert all(s.search(T, ["billing monthly"], scopes=[PRIVATE], mode="any").ids == first.ids for _ in range(3))
    past = s.search(T, ["where was billing before"], scopes=[PRIVATE], mode="any")              # a historical question
    assert old["id"] in past.ids and "SUPERSEDED" in past.text
    assert s.search(T, ["billing monthly"], scopes=[PRIVATE], mode="any", max_entries=2).ids == first.ids[:2]


def check_events_carry_no_content(make: Make) -> None:
    ev = Events()
    s = make()
    s.events = ev
    rec = memory(claim="SECRET-CLAIM", quote="SECRET-QUOTE")
    _put(s, rec, notes="SECRET-NOTES")
    _put(s, {**rec, "status": {"state": "probation"}}, notes="SECRET-NOTES")
    kinds = [k for k, _ in ev.seen]
    assert kinds == ["entry_written", "status_transition", "entry_written", "status_transition"]
    assert "SECRET" not in repr(ev.seen)


# --- from the code review (004-code-r1) -------------------------------------------------------------------------

def check_a_plan_names_every_scope_an_entry_was_in(make: Make) -> None:
    s = make()
    rec = memory()
    _put(s, rec, PRIVATE)
    _put(s, rec, SHARED, move=True)
    plan = s.plan_purge(T, [rec["id"]])
    (e,) = plan.entries
    assert e.scope == SHARED and e.scopes == tuple(sorted((PRIVATE, SHARED))) and e.versions == 1
    _put(s, rec, PRIVATE, move=True)
    _put(s, rec, SHARED, move=True)                                    # same scopes, another private snapshot
    _raises(PurgeChanged, s.purge, T, [rec["id"]], writer="gateway", expect=plan)
    assert s.get(T, rec["id"], scopes=ALL_SCOPES)


def check_a_plan_is_bound_to_what_it_was_made_for(make: Make) -> None:
    s = make()
    plan_a = s.plan_purge_source(T, "github", "org/x#A")
    _raises(PurgeChanged, s.purge_source, T, "github", "org/x#B", writer="gateway", expect=plan_a)
    _put(s, memory(), source={"system": "github", "ref": "org/x#B"})   # B was not fenced
    other = memory()
    _put(s, other)
    plan_ids = s.plan_purge(T, [other["id"]])
    _raises(PurgeChanged, s.purge_scope, T, PRIVATE, writer="gateway", expect=plan_ids)
    assert len(s.list(T, scopes=ALL_SCOPES)) == 2


def check_returned_records_cannot_rewrite_the_store(make: Make) -> None:
    s = make()
    root, child = memory(), memory()
    _put(s, root)
    got = _put(s, {**child, "derived_from": [root["id"]]})
    got.record.derived_from.clear()
    s.get(T, child["id"], scopes=ALL_SCOPES).record.derived_from.clear()
    for e in s.list(T, scopes=ALL_SCOPES):
        e.record.derived_from.clear()
    assert child["id"] in s.plan_purge(T, [root["id"]]).ids
    assert s.get(T, child["id"], scopes=ALL_SCOPES).record.derived_from == [root["id"]]


def check_a_missing_root_still_takes_what_derives_from_it(make: Make) -> None:
    s = make()
    absent, child = new_id(), memory()
    _put(s, {**child, "derived_from": [absent]})                        # derived from an id the store never held
    _raises(PurgeBlocked, s.purge, T, [absent], writer="gateway", cascade="none")
    r = s.purge(T, [absent], writer="gateway")
    assert r.missing == (absent,) and r.ids == [child["id"]] and r.cascaded[0].via == absent
    assert s.is_purged(T, absent)                                       # fenced: never written later
    _raises(Refused, _put, s, memory(absent))


CHECKS = [v for k, v in sorted(globals().items()) if k.startswith("check_") and callable(v)]
