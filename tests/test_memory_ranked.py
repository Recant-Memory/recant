"""Ranked any-term search (`recant.memory.ranked`, `Store.search(mode="any")`), 1.0.0a2."""
import pytest

from recant.memory import InMemoryStore
from recant.memory.conformance import PRIVATE, T, memory, task
from recant.memory.ranked import STOPWORDS, fold, query_tokens, tokens

from memory_pg import pg_schema, pg_store  # noqa: F401 — the Postgres fixtures


@pytest.mark.parametrize("a,b", [("deploys", "deploy"), ("deploying", "deployed"), ("scheduled", "schedule"),
                                 ("scheduling", "schedules"), ("notes", "note"), ("boxes", "box"),
                                 ("libraries", "library"), ("planned", "plan"), ("running", "run"),
                                 ("Aaron's", "aaron")])
def test_fold_meets_the_usual_forms(a, b):
    assert fold(a.lower()) == fold(b.lower())


@pytest.mark.parametrize("w", ["class", "glass", "falling", "2026", "v1", "bus"])
def test_fold_leaves_short_and_odd_words_alone_enough(w):
    assert fold(w) == fold(w)                 # stable
    assert len(fold(w)) >= min(3, len(w))


def test_tokens_drop_stopwords_and_single_letters_but_keep_numbers():
    assert tokens("What did I say about the Q3 budget? 7 items, a list.") == ["say", "q3", "budget", "7", "item", "list"]
    assert query_tokens(["the deploy", "Deploys", "and"]) == ["deploy"]
    assert {"the", "what", "when", "you", "i"} <= STOPWORDS


def _probation(s, rec, scope=PRIVATE):
    s.put(T, scope, rec, writer="t")
    s.put(T, scope, {**rec, "status": {"state": "probation"}}, writer="t")


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    return InMemoryStore() if request.param == "memory" else request.getfixturevalue("pg_store")()


def test_a_rare_term_outweighs_a_common_one(store):
    common = [memory(claim=f"Project note {i}: the client call went fine.") for i in range(4)]
    rare = memory(claim="The client prefers invoices in euros.")
    for rec in common + [rare]:
        _probation(store, rec)
    res = store.search(T, ["Which currency do invoices for the client use?"], scopes=[PRIVATE], mode="any")
    assert res.ids[0] == rare["id"] and set(res.ids) == {rare["id"], *[c["id"] for c in common]}


def test_a_differently_worded_question_finds_the_note(store):
    note = memory(claim="Aaron wants production deploys only on Tuesday mornings.", quote="deploys on Tuesday")
    noise = memory(claim="Lunch on Friday is pizza.", quote="pizza")
    for rec in (note, noise):
        _probation(store, rec)
    q = "Can I go ahead and deploy this to production today?"
    assert store.search(T, [q], scopes=[PRIVATE]).ids == []                      # all-terms: no entry carries them all
    assert store.search(T, [q], scopes=[PRIVATE], mode="any").ids == [note["id"]]
    assert store.search(T, q, scopes=[PRIVATE], mode="any").ids == [note["id"]]  # a bare string is one term string


def test_caps_hold_and_the_order_is_stable(store):
    recs = [memory(claim=f"Deploy checklist step {i}.") for i in range(6)]
    for rec in recs:
        _probation(store, rec)
    full = store.search(T, ["deploy checklist"], scopes=[PRIVATE], mode="any")
    assert full.ids == sorted(r["id"] for r in recs)                           # equal everything: the id decides
    assert store.search(T, ["deploy checklist"], scopes=[PRIVATE], mode="any", max_entries=3).ids == full.ids[:3]
    small = store.search(T, ["deploy checklist"], scopes=[PRIVATE], mode="any", max_chars=400)
    assert 0 < len(small.ids) < 6 and small.ids == full.ids[:len(small.ids)]
    for cap in range(50, 1200, 37):                                            # code review r1: the whole text fits
        assert len(store.search(T, ["deploy checklist"], scopes=[PRIVATE], mode="any", max_chars=cap).text) <= cap


def test_tasks_join_only_when_asked(store):
    t = task(claim="Port the login page to the new client.")
    store.put(T, PRIVATE, t, writer="t", record_type="task")
    q = ["what about the login work?"]
    assert store.search(T, q, scopes=[PRIVATE], mode="any").ids == []
    assert store.search(T, q, scopes=[PRIVATE], mode="any", include_tasks=True, today="2026-01-05").ids == [t["id"]]
