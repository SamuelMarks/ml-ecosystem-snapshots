"""Centralized Tier-1 `OpSchema` JSON catalog directory and typed cached loaders.

Provides pure-Result, `functools.lru_cache`-backed accessors for all 21 `*_ops.json`
operator catalogs (`array_api`, `aten`, `chex`, `collective`, `custom`, `grain`,
`metal`, `mlir`, `odl`, `onnx`, `optax`, `orbax`, `ptx`, `quantization`, `rdna`,
`sass`, `stablehlo`, `state`, `wasm`, `webgl`, and `wgsl`).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from ml_switcheroo_types.op_schema import (
    AttributeType,
    OpSchema,
    parse_op_schema_catalog_dict,
    parse_op_schema_entry,
)
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result

from ml_ecosystem_snapshots._seed_hydration import ensure_seeded_package_jsons
from ml_ecosystem_snapshots.errors import (
    SnapshotDomainError,
    SnapshotEnvelopeFault,
    SnapshotNotFoundFault,
)
from ml_ecosystem_snapshots.models import JsonValue, ensure_json_dict

_CATALOGS_DIR: Path = Path(__file__).resolve().parent
ensure_seeded_package_jsons()


def _normalize_catalog_stem(dialect: str) -> str:
    """Normalize a dialect identifier or `*_ops.json` filename to its canonical stem.

    Args:
        dialect: Dialect name (e.g. `'wgsl'`, `'custom_ops'`, `'onnx_ops.json'`).

    Returns:
        Normalized lowercase stem without `_ops` or `.json` suffixes.
    """
    cleaned = dialect.strip().lower().replace("-", "_")
    if cleaned.endswith(".json"):
        cleaned = cleaned[:-5]
    if cleaned.endswith("_ops"):
        cleaned = cleaned[:-4]
    return cleaned


def list_available_op_catalogs() -> tuple[str, ...]:
    """List all bundled `*_ops.json` operator catalog dialect stems in sorted order.

    Returns:
        Sorted tuple of dialect stems (e.g. `('array_api', 'aten', ..., 'wgsl')`).
    """
    stems = [p.name[:-9] for p in _CATALOGS_DIR.glob("*_ops.json") if p.is_file()]
    return tuple(sorted(stems))


def get_op_catalog_path(dialect: str) -> Result[SnapshotDomainError, Path]:
    """Resolve the bundled `*_ops.json` filesystem `Path` for `dialect`.

    Args:
        dialect: Dialect stem or catalog filename (e.g. `'wgsl'` or `'wgsl_ops.json'`).

    Returns:
        `Ok(Path)` if the catalog exists on disk, else `Err(SnapshotNotFoundFault)`.
    """
    stem = _normalize_catalog_stem(dialect)
    if not stem or "/" in stem or "\\" in stem or ".." in stem:
        return Err(
            SnapshotNotFoundFault(
                target=dialect,
                version=None,
                searched_paths=(str(_CATALOGS_DIR),),
            )
        )
    candidate = _CATALOGS_DIR / f"{stem}_ops.json"
    if not candidate.is_file():
        return Err(
            SnapshotNotFoundFault(
                target=stem,
                version=None,
                searched_paths=(str(candidate),),
            )
        )
    return Ok(candidate)


@functools.lru_cache(maxsize=64)
def _load_cached_catalog_json(stem: str) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Read and parse `<stem>_ops.json` from `_CATALOGS_DIR` with memoization.

    Args:
        stem: Normalized catalog stem.

    Returns:
        `Ok(dict)` of raw JSON data or `Err(SnapshotDomainError)`.
    """
    path_res = get_op_catalog_path(stem)
    if isinstance(path_res, Err):
        return path_res
    try:
        raw_text = path_res.value.read_text(encoding="utf-8")
        parsed_json: JsonValue = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Failed to read op catalog '{stem}_ops.json': {exc}"))
    dict_res = ensure_json_dict(parsed_json, context=f"op catalog '{stem}_ops.json'")
    if isinstance(dict_res, Err):
        return dict_res
    return Ok(dict_res.value)


def load_raw_op_catalog_json(dialect: str) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load the raw JSON dictionary for `dialect`, preserving extra hardware/lowering fields.

    Args:
        dialect: Dialect stem or `*_ops.json` filename.

    Returns:
        `Ok(dict[str, JsonValue])` shallow copy of the raw catalog JSON, or `Err(SnapshotDomainError)`.
    """
    stem = _normalize_catalog_stem(dialect)
    cached_res = _load_cached_catalog_json(stem)
    if isinstance(cached_res, Err):
        return cached_res
    return Ok(dict(cached_res.value))


@functools.lru_cache(maxsize=64)
def _load_cached_op_schemas(stem: str) -> Result[SnapshotDomainError, dict[str, OpSchema]]:
    """Parse `<stem>_ops.json` into validated `OpSchema` objects with memoization.

    Args:
        stem: Normalized catalog stem.

    Returns:
        `Ok(dict[str, OpSchema])` or `Err(SnapshotDomainError)`.
    """
    raw_res = _load_cached_catalog_json(stem)
    if isinstance(raw_res, Err):
        return raw_res
    raw_dict = raw_res.value
    try:
        if "ops" in raw_dict and isinstance(raw_dict["ops"], list):
            parsed = parse_op_schema_catalog_dict(
                raw_dict,
                domain_default=stem,
                attr_type_default=AttributeType.ANY,
                on_entry=None,
            )
        else:
            parsed = {
                op_name: parse_op_schema_entry(
                    {**entry, "name": op_name},
                    domain_default=stem,
                    attr_type_default=AttributeType.ANY,
                )
                for op_name, entry in raw_dict.items()
                if isinstance(entry, dict)
            }
    except (TypeError, ValueError) as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Invalid OpSchema entry in '{stem}_ops.json': {exc}"))
    return Ok(parsed)


def load_op_schema_catalog(dialect: str) -> Result[SnapshotDomainError, dict[str, OpSchema]]:
    """Load and validate all `OpSchema` definitions for `dialect`.

    Args:
        dialect: Dialect stem or `*_ops.json` filename.

    Returns:
        `Ok(dict[str, OpSchema])` keyed by operator name, or `Err(SnapshotDomainError)`.
    """
    stem = _normalize_catalog_stem(dialect)
    cached = _load_cached_op_schemas(stem)
    if isinstance(cached, Err):
        return cached
    return Ok(dict(cached.value))


__all__ = [
    "get_op_catalog_path",
    "list_available_op_catalogs",
    "load_op_schema_catalog",
    "load_raw_op_catalog_json",
]
