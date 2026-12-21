"""Domain `NewType` identifiers, total smart constructors, and algebraic witnesses.

Re-exports canonical Tier-0 `NewType` identifiers and `{EQ, ORD, HASH}` witnesses from
`ml_switcheroo_types.identifiers`, adapting smart-constructor failures into
`Result[IdentifierValidationFault, T]` within the Tier-1 `SnapshotDomainError` ADT.
"""

from __future__ import annotations

from ml_switcheroo_types.identifiers import (
    API_PATH_EQ as API_PATH_EQ,
)
from ml_switcheroo_types.identifiers import (
    API_PATH_HASH as API_PATH_HASH,
)
from ml_switcheroo_types.identifiers import (
    API_PATH_LEN_LEX_ORD as API_PATH_LEN_LEX_ORD,
)
from ml_switcheroo_types.identifiers import (
    API_PATH_ORD as API_PATH_ORD,
)
from ml_switcheroo_types.identifiers import (
    CATEGORY_NAME_EQ as CATEGORY_NAME_EQ,
)
from ml_switcheroo_types.identifiers import (
    CATEGORY_NAME_HASH as CATEGORY_NAME_HASH,
)
from ml_switcheroo_types.identifiers import (
    CATEGORY_NAME_ORD as CATEGORY_NAME_ORD,
)
from ml_switcheroo_types.identifiers import (
    DIALECT_DOMAIN_EQ as DIALECT_DOMAIN_EQ,
)
from ml_switcheroo_types.identifiers import (
    DIALECT_DOMAIN_HASH as DIALECT_DOMAIN_HASH,
)
from ml_switcheroo_types.identifiers import (
    DIALECT_DOMAIN_ORD as DIALECT_DOMAIN_ORD,
)
from ml_switcheroo_types.identifiers import (
    FRAMEWORK_ID_EQ as FRAMEWORK_ID_EQ,
)
from ml_switcheroo_types.identifiers import (
    FRAMEWORK_ID_HASH as FRAMEWORK_ID_HASH,
)
from ml_switcheroo_types.identifiers import (
    FRAMEWORK_ID_ORD as FRAMEWORK_ID_ORD,
)
from ml_switcheroo_types.identifiers import (
    NON_NEGATIVE_INT_EQ as NON_NEGATIVE_INT_EQ,
)
from ml_switcheroo_types.identifiers import (
    NON_NEGATIVE_INT_HASH as NON_NEGATIVE_INT_HASH,
)
from ml_switcheroo_types.identifiers import (
    NON_NEGATIVE_INT_ORD as NON_NEGATIVE_INT_ORD,
)
from ml_switcheroo_types.identifiers import (
    OP_NAME_EQ as OP_NAME_EQ,
)
from ml_switcheroo_types.identifiers import (
    OP_NAME_HASH as OP_NAME_HASH,
)
from ml_switcheroo_types.identifiers import (
    OP_NAME_ORD as OP_NAME_ORD,
)
from ml_switcheroo_types.identifiers import (
    POSITIVE_INT_EQ as POSITIVE_INT_EQ,
)
from ml_switcheroo_types.identifiers import (
    POSITIVE_INT_HASH as POSITIVE_INT_HASH,
)
from ml_switcheroo_types.identifiers import (
    POSITIVE_INT_ORD as POSITIVE_INT_ORD,
)
from ml_switcheroo_types.identifiers import (
    SHA256_HEX_EQ as SHA256_HEX_EQ,
)
from ml_switcheroo_types.identifiers import (
    SHA256_HEX_HASH as SHA256_HEX_HASH,
)
from ml_switcheroo_types.identifiers import (
    SHA256_HEX_ORD as SHA256_HEX_ORD,
)
from ml_switcheroo_types.identifiers import (
    SNAPSHOT_VERSION_EQ as SNAPSHOT_VERSION_EQ,
)
from ml_switcheroo_types.identifiers import (
    SNAPSHOT_VERSION_HASH as SNAPSHOT_VERSION_HASH,
)
from ml_switcheroo_types.identifiers import (
    SNAPSHOT_VERSION_ORD as SNAPSHOT_VERSION_ORD,
)
from ml_switcheroo_types.identifiers import (
    SYMBOL_PATH_EQ as SYMBOL_PATH_EQ,
)
from ml_switcheroo_types.identifiers import (
    SYMBOL_PATH_HASH as SYMBOL_PATH_HASH,
)
from ml_switcheroo_types.identifiers import (
    SYMBOL_PATH_ORD as SYMBOL_PATH_ORD,
)
from ml_switcheroo_types.identifiers import (
    ApiPath as ApiPath,
)
from ml_switcheroo_types.identifiers import (
    CategoryName as CategoryName,
)
from ml_switcheroo_types.identifiers import (
    DialectDomain as DialectDomain,
)
from ml_switcheroo_types.identifiers import (
    FrameworkId as FrameworkId,
)
from ml_switcheroo_types.identifiers import (
    IdentifierKind as IdentifierKind,
)
from ml_switcheroo_types.identifiers import (
    IdentifierParseError as IdentifierParseError,
)
from ml_switcheroo_types.identifiers import (
    NonBoolInt as NonBoolInt,
)
from ml_switcheroo_types.identifiers import (
    NonNegativeInt as NonNegativeInt,
)
from ml_switcheroo_types.identifiers import (
    OpName as OpName,
)
from ml_switcheroo_types.identifiers import (
    PositiveInt as PositiveInt,
)
from ml_switcheroo_types.identifiers import (
    Sha256Hex as Sha256Hex,
)
from ml_switcheroo_types.identifiers import (
    SnapshotVersion as SnapshotVersion,
)
from ml_switcheroo_types.identifiers import (
    SymbolPath as SymbolPath,
)
from ml_switcheroo_types.identifiers import (
    compute_sha256_hex as compute_sha256_hex,
)
from ml_switcheroo_types.identifiers import (
    is_non_bool_int as is_non_bool_int,
)
from ml_switcheroo_types.identifiers import (
    parse_api_path as _tier0_parse_api_path,
)
from ml_switcheroo_types.identifiers import (
    parse_category_name as _tier0_parse_category_name,
)
from ml_switcheroo_types.identifiers import (
    parse_dialect_domain as parse_dialect_domain,
)
from ml_switcheroo_types.identifiers import (
    parse_framework_id as _tier0_parse_framework_id,
)
from ml_switcheroo_types.identifiers import (
    parse_non_negative_int as parse_non_negative_int,
)
from ml_switcheroo_types.identifiers import (
    parse_op_name as parse_op_name,
)
from ml_switcheroo_types.identifiers import (
    parse_positive_int as parse_positive_int,
)
from ml_switcheroo_types.identifiers import (
    parse_sha256_hex as _tier0_parse_sha256_hex,
)
from ml_switcheroo_types.identifiers import (
    parse_snapshot_version as _tier0_parse_snapshot_version,
)
from ml_switcheroo_types.identifiers import (
    parse_symbol_path as _tier0_parse_symbol_path,
)
from ml_switcheroo_types.typeclasses.outcome import Result, map_err

from ml_ecosystem_snapshots.errors import IdentifierValidationFault


def _wrap_id_fault(field: str, raw: str, err: IdentifierParseError) -> IdentifierValidationFault:
    """Adapt a Tier-0 `IdentifierParseError` into a Tier-1 `IdentifierValidationFault`.

    Args:
        field: Canonical field label for diagnostics.
        raw: Original raw input string.
        err: Tier-0 identifier parse error.

    Returns:
        `IdentifierValidationFault` preserving `field`, `raw_value`, and `reason`.
    """
    return IdentifierValidationFault(field=field, raw_value=raw, reason=err.reason)


def parse_framework_id(raw: str) -> Result[IdentifierValidationFault, FrameworkId]:
    """Validate and normalize a raw framework name into a canonical `FrameworkId`.

    Args:
        raw: Candidate framework name string (e.g. `'torch'`, `'ml-switcheroo-ir'`).

    Returns:
        `Ok(FrameworkId)` if non-empty and matching `^[a-z0-9_]+$`, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_framework_id(raw), lambda e: _wrap_id_fault("FrameworkId", raw, e))


def parse_snapshot_version(raw: str) -> Result[IdentifierValidationFault, SnapshotVersion]:
    """Validate and trim a raw version string into a `SnapshotVersion`.

    Args:
        raw: Candidate version tag (e.g. `'2.4.0'`, `'0.0.11'`, `'latest'`).

    Returns:
        `Ok(SnapshotVersion)` if non-empty and free of path separators, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_snapshot_version(raw), lambda e: _wrap_id_fault("SnapshotVersion", raw, e))


def parse_api_path(raw: str) -> Result[IdentifierValidationFault, ApiPath]:
    """Validate and trim a dotted or qualified symbol path into an `ApiPath`.

    Args:
        raw: Candidate API path (e.g. `'torch.nn.Linear'`, `'arith.addi'`, `'FADD'`).

    Returns:
        `Ok(ApiPath)` if non-empty and free of whitespace, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_api_path(raw), lambda e: _wrap_id_fault("ApiPath", raw, e))


def parse_symbol_path(raw: str) -> Result[IdentifierValidationFault, SymbolPath]:
    """Validate and trim a dotted Python/IR identifier path into a `SymbolPath`.

    Args:
        raw: Candidate dotted Python or dialect symbol path (e.g. `'torch.nn.Linear'`).

    Returns:
        `Ok(SymbolPath)` if every segment is a valid identifier, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_symbol_path(raw), lambda e: _wrap_id_fault("SymbolPath", raw, e))


def parse_category_name(raw: str) -> Result[IdentifierValidationFault, CategoryName]:
    """Validate a snapshot category key into a `CategoryName`.

    Args:
        raw: Candidate category key (e.g. `'neural'`, `'array'`, `'operations'`).

    Returns:
        `Ok(CategoryName)` if non-empty and valid, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_category_name(raw), lambda e: _wrap_id_fault("CategoryName", raw, e))


def parse_sha256_hex(raw: str) -> Result[IdentifierValidationFault, Sha256Hex]:
    """Validate and normalize a 64-character SHA-256 hex digest into `Sha256Hex`.

    Args:
        raw: Candidate 64-character hex string.

    Returns:
        `Ok(Sha256Hex)` if valid 64-char hex, else `Err(IdentifierValidationFault)`.
    """
    return map_err(_tier0_parse_sha256_hex(raw), lambda e: _wrap_id_fault("Sha256Hex", raw, e))


__all__ = [
    "API_PATH_EQ",
    "API_PATH_HASH",
    "API_PATH_LEN_LEX_ORD",
    "API_PATH_ORD",
    "ApiPath",
    "CATEGORY_NAME_EQ",
    "CATEGORY_NAME_HASH",
    "CATEGORY_NAME_ORD",
    "CategoryName",
    "DIALECT_DOMAIN_EQ",
    "DIALECT_DOMAIN_HASH",
    "DIALECT_DOMAIN_ORD",
    "DialectDomain",
    "FRAMEWORK_ID_EQ",
    "FRAMEWORK_ID_HASH",
    "FRAMEWORK_ID_ORD",
    "FrameworkId",
    "IdentifierKind",
    "IdentifierParseError",
    "NON_NEGATIVE_INT_EQ",
    "NON_NEGATIVE_INT_HASH",
    "NON_NEGATIVE_INT_ORD",
    "NonBoolInt",
    "NonNegativeInt",
    "OP_NAME_EQ",
    "OP_NAME_HASH",
    "OP_NAME_ORD",
    "OpName",
    "POSITIVE_INT_EQ",
    "POSITIVE_INT_HASH",
    "POSITIVE_INT_ORD",
    "PositiveInt",
    "SHA256_HEX_EQ",
    "SHA256_HEX_HASH",
    "SHA256_HEX_ORD",
    "SNAPSHOT_VERSION_EQ",
    "SNAPSHOT_VERSION_HASH",
    "SNAPSHOT_VERSION_ORD",
    "SYMBOL_PATH_EQ",
    "SYMBOL_PATH_HASH",
    "SYMBOL_PATH_ORD",
    "Sha256Hex",
    "SnapshotVersion",
    "SymbolPath",
    "compute_sha256_hex",
    "is_non_bool_int",
    "parse_api_path",
    "parse_category_name",
    "parse_dialect_domain",
    "parse_framework_id",
    "parse_non_negative_int",
    "parse_op_name",
    "parse_positive_int",
    "parse_sha256_hex",
    "parse_snapshot_version",
    "parse_symbol_path",
]
