"""The 1.0 memory layer's own shapes, and the lift: what 0.4.2 code the new layer runs unchanged."""
import json

import pytest

from recant.memory import ALL_SCOPES, InMemoryStore, Refused, SourceRef
from recant.memory import schema as source_schema
from recant.memory.model import check_cascade, check_scope, check_scopes, check_tenant


def test_source_ref_is_closed_and_non_blank():
    s = SourceRef(system="github", ref="org/x#1")
    assert s.to_dict() == {"system": "github", "ref": "org/x#1", "uri": None, "revision": None}
    for bad in ({"system": " ", "ref": "x"}, {"system": "g", "ref": ""}, {"system": "g", "ref": "x", "extra": 1}):
        with pytest.raises(Exception):
            SourceRef.model_validate(bad)


def test_the_pinned_source_ref_schema_matches_the_model():
    assert source_schema.PATH.read_text() == source_schema.render(), "run `python -m recant.memory.schema`"
    assert json.loads(source_schema.PATH.read_text())["additionalProperties"] is False


@pytest.mark.parametrize("bad", ["", " x", "x ", "x" * 600, None, 3])
def test_scope_and_tenant_are_opaque_but_clean(bad):
    with pytest.raises(Refused):
        check_scope(bad)
    with pytest.raises(Refused):
        check_tenant(bad if bad != "x" * 600 else "x" * 300)


def test_any_clean_string_is_a_scope():
    for s in ("scope:user:01J...", "3f2c-uuid", "store/42", "ünïcode scope"):
        assert check_scope(s) == s
    assert check_scopes(ALL_SCOPES) is None and check_scopes([]) == ()


def test_cascade_modes():
    assert check_cascade(True) == "purge" and check_cascade(False) == "none" and check_cascade("retire") == "retire"
    with pytest.raises(Refused):
        check_cascade("maybe")


def test_the_postgres_store_is_imported_only_when_asked_for():
    import recant.memory as m
    assert m.PostgresStore.__name__ == "PostgresStore"
    with pytest.raises(AttributeError):
        m.NoSuchThing


def test_the_package_exports_the_memory_layer_and_the_new_version():
    import recant
    assert recant.__version__ == "1.0.0a5"
    assert recant.memory.InMemoryStore is InMemoryStore
