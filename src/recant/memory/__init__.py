"""Recant 1.0 memory: one store interface, a Postgres store, an in-memory reference store, and the conformance suite
any store must pass.

Entries are the lifted 0.4.2 records (`recant.records.MemoryRecord`, `TaskRecord`). The store adds a tenant and a scope
the caller supplies (opaque strings: Recant filters by them and never decides access), an optional source reference,
versions, and a real purge that removes an entry with every version and cascades along `derived_from`.

    from recant.memory import PostgresStore, ALL_SCOPES
    store = PostgresStore("postgresql://localhost:5435/app"); store.migrate()
    store.put(tenant, scope, record, writer="gateway", source={"system": "github", "ref": "org/repo#12"})
    store.search(tenant, ["deploy"], scopes=[scope])
    store.purge(tenant, [entry_id], writer="gateway")          # the entry, every version, everything derived
"""
from .interface import Store, default_trust_rank
from .inmemory import InMemoryStore
from .model import (ALL_SCOPES, NotFound, PurgeBlocked, PurgeChanged, PurgePlan, PurgeReceipt, Reached, Refused,
                    SearchResult, SourceRef, StoreError, Stored, Version)


def __getattr__(name: str):
    if name == "PostgresStore":                 # psycopg is an optional extra; imported only when asked for
        from .postgres import PostgresStore
        return PostgresStore
    raise AttributeError(name)


__all__ = ["Store", "InMemoryStore", "PostgresStore", "ALL_SCOPES", "SourceRef", "Stored", "Version", "PurgePlan",
           "PurgeReceipt", "Reached", "SearchResult", "NotFound", "Refused", "PurgeBlocked", "PurgeChanged",
           "StoreError", "default_trust_rank"]
