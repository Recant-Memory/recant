"""The 1.0 store interface's conformance suite, run on every store Recant ships."""
import pytest

from recant.memory import InMemoryStore
from recant.memory.conformance import CHECKS

from memory_pg import pg_schema, pg_store  # noqa: F401 — the Postgres fixtures


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
def test_in_memory_store(check):
    check(InMemoryStore)


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.removeprefix("check_"))
def test_postgres_store(check, pg_store):
    check(pg_store)


def test_the_suite_is_not_empty():
    assert len(CHECKS) >= 25
