"""Models for Ghost API representations.

Ghost Core: Introspection Abstraction Layer.

Re-exports Tier-0 Ghost Protocol models from `ml_switcheroo_types` and provides
total `Result`-returning JSON guards decoupling framework analysis from live environments.
"""

from __future__ import annotations

import typing

import pydantic
import typing_extensions
from ml_switcheroo_types.ghost import (
    SCHEMA_VERSION as SCHEMA_VERSION,
)
from ml_switcheroo_types.ghost import (
    CanonicalAttrSpec as CanonicalAttrSpec,
)
from ml_switcheroo_types.ghost import (
    CanonicalOpSpec as CanonicalOpSpec,
)
from ml_switcheroo_types.ghost import (
    ExtendedGhostParam as ExtendedGhostParam,
)
from ml_switcheroo_types.ghost import (
    ExtendedGhostRef as ExtendedGhostRef,
)
from ml_switcheroo_types.ghost import (
    GhostInstructionRef as GhostInstructionRef,
)
from ml_switcheroo_types.ghost import (
    GhostIsaRef as GhostIsaRef,
)
from ml_switcheroo_types.ghost import (
    GhostMlirRef as GhostMlirRef,
)
from ml_switcheroo_types.ghost import (
    GhostOperationRef as GhostOperationRef,
)
from ml_switcheroo_types.ghost import (
    GhostOverload as GhostOverload,
)
from ml_switcheroo_types.ghost import (
    GhostParam as GhostParam,
)
from ml_switcheroo_types.ghost import (
    GhostPythonRef as GhostPythonRef,
)
from ml_switcheroo_types.ghost import (
    GhostRef as GhostRef,
)
from ml_switcheroo_types.ghost import (
    GhostResult as GhostResult,
)
from ml_switcheroo_types.ghost import (
    IRParameterRole as IRParameterRole,
)
from ml_switcheroo_types.ghost import (
    IsaInstructionRecordModel as IsaInstructionRecordModel,
)
from ml_switcheroo_types.ghost import (
    OperandDirection as OperandDirection,
)
from ml_switcheroo_types.ghost import (
    ParameterKind as ParameterKind,
)
from ml_switcheroo_types.ghost import (
    RawParamSpec as RawParamSpec,
)
from ml_switcheroo_types.ghost import (
    SnapshotEnvelope as SnapshotEnvelope,
)
from ml_switcheroo_types.ghost import (
    SnapshotSymbolModel as SnapshotSymbolModel,
)
from ml_switcheroo_types.ghost import (
    SymbolKind as SymbolKind,
)
from ml_switcheroo_types.ghost import (
    TableGenRecordModel as TableGenRecordModel,
)
from ml_switcheroo_types.protocols import (
    WireSerializableProtocol as WireSerializableProtocol,
)
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result, value_or
from ml_switcheroo_types.types import JsonScalar as ScalarValue

from ml_ecosystem_snapshots.errors import SnapshotEnvelopeFault

JsonValue: typing_extensions.TypeAlias = pydantic.JsonValue


def ensure_json_dict(
    value: JsonValue,
    context: str = "JSON object",
) -> Result[SnapshotEnvelopeFault, dict[str, JsonValue]]:
    """Validate totally at runtime that `value` is a JSON dictionary.

    Args:
        value: Parsed JSON value to validate.
        context: Human-readable context included in error diagnostics.

    Returns:
        `Ok(dict)` if `value` is a `dict`, else `Err(SnapshotEnvelopeFault)`.
    """
    if not isinstance(value, dict):
        return Err(SnapshotEnvelopeFault(reason=f"Expected {context} to be a dict, got {value!r}."))
    return Ok(value)


def ensure_json_list(
    value: JsonValue,
    context: str = "JSON array",
) -> Result[SnapshotEnvelopeFault, tuple[JsonValue, ...]]:
    """Validate totally at runtime that `value` is a JSON array, returning an immutable `tuple`.

    Args:
        value: Parsed JSON value to validate.
        context: Human-readable context included in error diagnostics.

    Returns:
        `Ok(tuple)` if `value` is a `list`, else `Err(SnapshotEnvelopeFault)`.
    """
    if not isinstance(value, list):
        return Err(SnapshotEnvelopeFault(reason=f"Expected {context} to be a list, got {value!r}."))
    return Ok(tuple(value))


_PresentT = typing.TypeVar("_PresentT")


def ensure_present(
    value: _PresentT | None,
    context: str = "required value",
) -> Result[SnapshotEnvelopeFault, _PresentT]:
    """Validate totally at runtime that `value` is not `None`.

    Args:
        value: Optional value expected to be populated.
        context: Human-readable context included in error diagnostics.

    Returns:
        `Ok(value)` if non-`None`, else `Err(SnapshotEnvelopeFault)`.
    """
    if value is None:
        return Err(SnapshotEnvelopeFault(reason=f"Expected {context} to be non-None."))
    return Ok(value)


def json_dict_or_empty(value: JsonValue) -> dict[str, JsonValue]:
    """Fold `ensure_json_dict(value)` to a dictionary or `{}` when `value` is non-dict.

    Args:
        value: Candidate JSON value.

    Returns:
        Shallow copy of `value` when a `dict`, otherwise an empty dictionary `{}`.
    """
    res = ensure_json_dict(value)
    return dict(value_or(res, {}))


def json_tuple_or_empty(value: JsonValue) -> tuple[JsonValue, ...]:
    """Fold `ensure_json_list(value)` to an immutable `tuple` or `()` when `value` is non-list.

    Args:
        value: Candidate JSON value.

    Returns:
        Immutable tuple of `JsonValue` items when `value` is a `list`, otherwise `()`.
    """
    return value_or(ensure_json_list(value), ())


__all__ = [
    "CanonicalAttrSpec",
    "CanonicalOpSpec",
    "ExtendedGhostParam",
    "ExtendedGhostRef",
    "GhostInstructionRef",
    "GhostIsaRef",
    "GhostMlirRef",
    "GhostOperationRef",
    "GhostOverload",
    "GhostParam",
    "GhostPythonRef",
    "GhostRef",
    "GhostResult",
    "IRParameterRole",
    "IsaInstructionRecordModel",
    "JsonValue",
    "OperandDirection",
    "ParameterKind",
    "RawParamSpec",
    "SCHEMA_VERSION",
    "ScalarValue",
    "SnapshotEnvelope",
    "SnapshotSymbolModel",
    "SymbolKind",
    "TableGenRecordModel",
    "WireSerializableProtocol",
    "ensure_json_dict",
    "ensure_json_list",
    "ensure_present",
    "json_dict_or_empty",
    "json_tuple_or_empty",
]
