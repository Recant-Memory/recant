"""The 1.0 memory layer's own shapes: the source reference, what a store returns, and the purge plan and receipt.

The records themselves are the lifted 0.4.2 format (`recant.records.MemoryRecord`, `TaskRecord`), unchanged."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

from pydantic import Field, field_validator

from ..records import MemoryRecord, RecordError, TaskRecord, _Strict

RecordType = Literal["memory", "task"]
RECORD_TYPES: tuple[str, ...] = ("memory", "task")
Record = Union[MemoryRecord, TaskRecord]

MAX_TENANT = 255
MAX_SCOPE = 512

# What a purge cannot reach, said on every receipt.
OUTSIDE_STORE = ("copies outside this store are not touched: a 0.4.2 run log, a consumer's prompt cache, "
                 "backups and replicas of the database")


class StoreError(RuntimeError):
    """A store operation could not be done as asked."""


class NotFound(KeyError):
    """No such entry in this tenant, or none the given scopes may see."""


class Refused(ValueError):
    """The write was refused: it does not validate, breaks the lifecycle, names a purged id or crosses a scope."""


class PurgeChanged(StoreError):
    """The purge would now do something other than the plan it was given; nothing was done."""

    def __init__(self, plan: "PurgePlan"):
        self.plan = plan
        super().__init__("the purge no longer matches the expected plan; nothing was purged; plan again and recheck")


class PurgeBlocked(StoreError):
    """A purge without cascade would leave entries derived from what it removes."""

    def __init__(self, dependants: list[str]):
        self.dependants = dependants
        super().__init__(f"{len(dependants)} entr{'y derives' if len(dependants) == 1 else 'ies derive'} from "
                         f"what would be purged; purge with cascade, or purge them first: {', '.join(dependants)}")


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class SourceRef(_Strict):
    """Where an entry came from outside Recant. Every part is opaque to Recant: `system` names the outside system
    ("github"), `ref` the stable id there ("greyi-inc/x#12"), `uri` a link, `revision` the version that was read."""
    system: str = Field(max_length=200)
    ref: str = Field(max_length=2000)
    uri: Optional[str] = Field(default=None, max_length=4000)
    revision: Optional[str] = Field(default=None, max_length=500)

    _system = field_validator("system")(_non_blank)
    _ref = field_validator("ref")(_non_blank)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def check_tenant(tenant: Any) -> str:
    if not isinstance(tenant, str) or not tenant.strip() or len(tenant) > MAX_TENANT or tenant != tenant.strip():
        raise Refused(f"a tenant is a non-blank string of at most {MAX_TENANT} characters, without edge whitespace")
    return tenant


def check_scope(scope: Any) -> str:
    if not isinstance(scope, str) or not scope.strip() or len(scope) > MAX_SCOPE or scope != scope.strip():
        raise Refused(f"a scope is a non-blank string of at most {MAX_SCOPE} characters, without edge whitespace")
    return scope


class _AllScopes:
    """Every scope in the tenant: for the caller's own maintenance paths, named on purpose."""

    def __repr__(self) -> str:
        return "ALL_SCOPES"


ALL_SCOPES = _AllScopes()
CASCADE_MODES = ("purge", "retire", "none")


def check_scopes(scopes: Any) -> Optional[tuple[str, ...]]:
    """`ALL_SCOPES` reads every scope in the tenant (returned as None). A list may be empty: it sees nothing."""
    if scopes is ALL_SCOPES:
        return None
    if scopes is None:
        raise Refused("a read names its scopes: a list, or ALL_SCOPES for every scope in the tenant")
    if isinstance(scopes, str):
        raise Refused("scopes is a list of scope strings, not one string")
    return tuple(check_scope(s) for s in scopes)


def check_cascade(cascade: Any) -> str:
    if cascade is True:
        return "purge"
    if cascade is False:
        return "none"
    if cascade not in CASCADE_MODES:
        raise Refused(f"cascade is one of {CASCADE_MODES}, not {cascade!r}")
    return cascade


def as_source(source: Any) -> Optional[SourceRef]:
    if source is None or isinstance(source, SourceRef):
        return source
    try:
        return SourceRef.model_validate(source)
    except Exception as exc:  # noqa: BLE001 — pydantic's error, as a refusal
        raise Refused(f"source: {exc}") from exc


@dataclass(frozen=True)
class Stored:
    """An entry as a store holds it: the lifted record, its notes, and what the store adds around it."""
    tenant: str
    scope: str
    record_type: RecordType
    record: Record
    notes: str
    source: Optional[SourceRef]
    version: int                 # writes so far, 1 for a new entry
    writer: str
    created_at: str
    updated_at: str

    @property
    def id(self) -> str:
        return self.record.id

    @property
    def state(self) -> str:
        return state_of(self.record)


@dataclass(frozen=True)
class Version:
    """An earlier state of an entry, kept when a later write replaced it. `n` counts from 1, oldest first."""
    n: int
    scope: str
    record: Record
    notes: str
    source: Optional[SourceRef]
    writer: str
    written_at: str


@dataclass(frozen=True)
class Reached:
    """One entry a purge would remove, and why."""
    id: str
    scope: str
    record_type: RecordType
    via: Optional[str] = None          # the purged id it derives from; None for an id the caller named
    scopes: tuple[str, ...] = ()       # every scope its current state and kept versions were written in
    versions: int = 0                  # kept versions (the current state not counted)


@dataclass(frozen=True)
class PurgePlan:
    tenant: str
    mode: str                           # "purge", "retire" or "none"
    selector: tuple                     # what was asked: ("ids", ids) / ("source", system, ref) / ("scope", scope)
    entries: tuple[Reached, ...]        # to be removed with every version
    missing: tuple[str, ...] = ()       # named ids not in the store (already purged or never there)
    retired: tuple[Reached, ...] = ()   # mode "retire": derived entries to be retired, kept

    def same_as(self, other: "PurgePlan") -> bool:
        return (self.tenant, self.mode, self.selector, set(self.entries), set(self.retired), set(self.missing)) == \
            (other.tenant, other.mode, other.selector, set(other.entries), set(other.retired), set(other.missing))

    @property
    def ids(self) -> list[str]:
        return [e.id for e in self.entries]

    @property
    def cascaded(self) -> list[Reached]:
        return [e for e in self.entries if e.via is not None]


@dataclass(frozen=True)
class PurgeReceipt:
    """What a purge removed: ids, scopes and counts, never content."""
    tenant: str
    mode: str
    entries: tuple[Reached, ...]
    versions_removed: int
    missing: tuple[str, ...] = ()
    retired: tuple[Reached, ...] = ()   # derived entries retired (memory) or dropped (tasks), kept
    outside_store: str = OUTSIDE_STORE

    @property
    def ids(self) -> list[str]:
        return [e.id for e in self.entries]

    @property
    def cascaded(self) -> list[Reached]:
        return [e for e in self.entries if e.via is not None]


@dataclass(frozen=True)
class SearchResult:
    text: str
    ids: list[str] = field(default_factory=list)


def state_of(record: Record) -> str:
    return record.status.state if isinstance(record, MemoryRecord) else record.status


def derived_ids(record: Record) -> list[str]:
    """The entry ids in `derived_from` (episode spans are not entries)."""
    from ..records import is_ulid
    return sorted({d for d in record.derived_from if is_ulid(d)})


def record_type_of(record: Record) -> RecordType:
    if isinstance(record, MemoryRecord):
        return "memory"
    if isinstance(record, TaskRecord):
        return "task"
    raise RecordError(f"not a record: {type(record).__name__}")
