"""Centralized compiler & backend JSON manifests and memoized strongly-typed loaders.

Provides total `Result[SnapshotDomainError, ...]` loaders over the 16 canonical
`.json` bundles in `ml_ecosystem_snapshots/compiler_manifests/`, validated against
Tier-0 `ml_switcheroo_types` models (`OperationDefinitionModel`, `BackendMappingSchema`).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pydantic
from ml_switcheroo_types.odl_schema import (
    BackendMappingSchema,
    OperationDefinitionModel,
)
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result

from ml_ecosystem_snapshots._seed_hydration import ensure_seeded_package_jsons
from ml_ecosystem_snapshots.errors import (
    IdentifierValidationFault,
    SnapshotDomainError,
    SnapshotEnvelopeFault,
    SnapshotNotFoundFault,
)
from ml_ecosystem_snapshots.models import JsonValue, ensure_json_dict

_MANIFESTS_DIR: Path = Path(__file__).resolve().parent
ensure_seeded_package_jsons()


def list_available_compiler_manifests() -> tuple[str, ...]:
    """List sorted stem identifiers for all bundled `.json` compiler manifests.

    Returns:
        Sorted immutable tuple of manifest stem names (e.g. `'autodiff_rules'`, `'ops_definitions'`).
    """
    stems = sorted(p.stem for p in _MANIFESTS_DIR.glob("*.json") if p.is_file())
    return tuple(stems)


def _normalize_manifest_name(name: str) -> Result[SnapshotDomainError, str]:
    """Normalize and validate a compiler manifest identifier stem.

    Args:
        name: Manifest name (with optional `.json` suffix).

    Returns:
        `Ok(stem)` or `Err(IdentifierValidationFault)`.
    """
    cleaned = name.strip()
    if cleaned.endswith(".json"):
        cleaned = cleaned[:-5]
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return Err(
            IdentifierValidationFault(
                field="manifest_name",
                raw_value=name,
                reason="Compiler manifest name must be a non-empty path-traversal-free stem.",
            )
        )
    return Ok(cleaned)


def get_compiler_manifest_path(name: str) -> Result[SnapshotDomainError, Path]:
    """Resolve the filesystem `Path` to a bundled compiler manifest JSON file.

    Args:
        name: Manifest identifier stem (e.g. `'ops_definitions'`, `'backend_mappings'`).

    Returns:
        `Ok(Path)` if the manifest exists, else `Err(SnapshotDomainError)`.
    """
    stem_res = _normalize_manifest_name(name)
    if isinstance(stem_res, Err):
        return stem_res
    candidate = _MANIFESTS_DIR / f"{stem_res.value}.json"
    if not candidate.is_file():
        return Err(
            SnapshotNotFoundFault(
                target=stem_res.value,
                version=None,
                searched_paths=(str(candidate),),
            )
        )
    return Ok(candidate)


@functools.lru_cache(maxsize=32)
def _load_cached_manifest_dict(stem: str) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Read, parse, and memoize `<stem>.json` from `_MANIFESTS_DIR`.

    Args:
        stem: Validated manifest stem.

    Returns:
        `Ok(dict[str, JsonValue])` or `Err(SnapshotDomainError)`.
    """
    path_res = get_compiler_manifest_path(stem)
    if isinstance(path_res, Err):
        return path_res
    try:
        parsed: JsonValue = json.loads(path_res.value.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Failed to read compiler manifest '{stem}.json': {exc}"))
    return ensure_json_dict(parsed, context=f"compiler_manifests/{stem}.json")


def load_compiler_manifest(name: str) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load a bundled compiler JSON manifest by name as a shallow-copied dictionary.

    Args:
        name: Manifest identifier stem (e.g. `'shape_signatures'`, `'type_promotion_rules'`).

    Returns:
        `Ok(dict[str, JsonValue])` or `Err(SnapshotDomainError)`.
    """
    stem_res = _normalize_manifest_name(name)
    if isinstance(stem_res, Err):
        return stem_res
    res = _load_cached_manifest_dict(stem_res.value)
    if isinstance(res, Err):
        return res
    return Ok(dict(res.value))


@functools.lru_cache(maxsize=1)
def _load_cached_ops_definitions() -> Result[SnapshotDomainError, dict[str, OperationDefinitionModel]]:
    """Load, validate, and memoize `compiler_manifests/ops_definitions.json`.

    Returns:
        `Ok(dict[str, OperationDefinitionModel])` or `Err(SnapshotDomainError)`.
    """
    raw_res = _load_cached_manifest_dict("ops_definitions")
    if isinstance(raw_res, Err):
        return raw_res
    validated: dict[str, OperationDefinitionModel] = {}
    for op_key, raw_entry in raw_res.value.items():
        entry_dict_res = ensure_json_dict(raw_entry, context=f"ops_definitions[{op_key!r}]")
        if isinstance(entry_dict_res, Err):
            return entry_dict_res
        try:
            validated[op_key] = OperationDefinitionModel.model_validate(entry_dict_res.value)
        except pydantic.ValidationError as exc:
            return Err(SnapshotEnvelopeFault(reason=f"Invalid OperationDefinitionModel for {op_key!r}: {exc}"))
    return Ok(validated)


def load_compiler_ops_definitions() -> Result[SnapshotDomainError, dict[str, OperationDefinitionModel]]:
    """Load all compiler operation definitions validated against `OperationDefinitionModel`.

    Returns:
        `Ok(dict[str, OperationDefinitionModel])` or `Err(SnapshotDomainError)`.
    """
    res = _load_cached_ops_definitions()
    if isinstance(res, Err):
        return res
    return Ok(dict(res.value))


@functools.lru_cache(maxsize=32)
def load_compiler_backend_mappings(backend: str) -> Result[SnapshotDomainError, BackendMappingSchema]:
    """Load and validate a compiler backend mapping catalog against `BackendMappingSchema`.

    Args:
        backend: Canonical backend key (e.g. `'jax'`, `'pytorch'`, `'mlx'`, `'numpy'`, `'keras'`).

    Returns:
        `Ok(BackendMappingSchema)` or `Err(SnapshotDomainError)`.
    """
    clean_backend = backend.strip().lower()
    if not clean_backend or clean_backend.startswith("_"):
        return Err(
            IdentifierValidationFault(
                field="backend",
                raw_value=backend,
                reason="Backend identifier must be a non-empty public backend name.",
            )
        )
    raw_res = _load_cached_manifest_dict("backend_mappings")
    if isinstance(raw_res, Err):
        return raw_res
    if clean_backend not in raw_res.value:
        return Err(
            SnapshotNotFoundFault(
                target=f"backend_mappings:{clean_backend}",
                version=None,
                searched_paths=(str(_MANIFESTS_DIR / "backend_mappings.json"),),
            )
        )
    entry_res = ensure_json_dict(raw_res.value[clean_backend], context=f"backend_mappings[{clean_backend!r}]")
    if isinstance(entry_res, Err):
        return entry_res
    try:
        return Ok(BackendMappingSchema.model_validate(entry_res.value))
    except pydantic.ValidationError as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Invalid BackendMappingSchema for backend {clean_backend!r}: {exc}"))


def load_compiler_autodiff_rules() -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load the consolidated symbolic forward/reverse autodiff rules manifest.

    Returns:
        `Ok(dict[str, JsonValue])` containing `'autodiff_rules'`, `'domain_files'`, and `'rules'`.
    """
    return load_compiler_manifest("autodiff_rules")


def load_compiler_wasm_templates() -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load the consolidated WebAssembly SIMD operation templates manifest.

    Returns:
        `Ok(dict[str, JsonValue])` keyed by WebAssembly template operation stem.
    """
    return load_compiler_manifest("wasm_templates")


__all__ = [
    "BackendMappingSchema",
    "OperationDefinitionModel",
    "get_compiler_manifest_path",
    "list_available_compiler_manifests",
    "load_compiler_autodiff_rules",
    "load_compiler_backend_mappings",
    "load_compiler_manifest",
    "load_compiler_ops_definitions",
    "load_compiler_wasm_templates",
]
