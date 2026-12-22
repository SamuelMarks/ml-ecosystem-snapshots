"""Centralized ODL (Operation Definition Language) YAML repository and typed pure-Python loaders.

Keeps ODL specifications exclusively in YAML (`odl/operations/*.yaml`,
`odl/pending_standards.yaml`, `odl/quarantine.yaml`, and `odl/schema.yaml`),
validated against Tier-0 `ml_switcheroo_types.odl_schema` models without adding
any third-party YAML runtime dependency.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pydantic
from ml_switcheroo_types.odl_schema import (
    FrameworkTraits,
    OperationDataModel,
    SemanticsFile,
)
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result

from ml_ecosystem_snapshots.errors import (
    IdentifierValidationFault,
    SnapshotDomainError,
    SnapshotEnvelopeFault,
    SnapshotNotFoundFault,
)
from ml_ecosystem_snapshots.models import JsonValue, ensure_json_dict
from ml_ecosystem_snapshots.odl._yaml_codec import (
    dump_odl_yaml_str,
    parse_odl_yaml_str,
)

_ODL_ROOT_DIR: Path = Path(__file__).resolve().parent
_ODL_OPERATIONS_DIR: Path = _ODL_ROOT_DIR / "operations"

_VARIANT_KEY_ALIASES: tuple[tuple[str, str], ...] = (
    ("dispatch_rules", "rule"),
    ("required_imports", "imports"),
    ("replace_with_graph", "replace_With_graph"),
    ("output_select_index", "output_select"),
)
_VARIANT_EXTRA_META_KEYS: frozenset[str] = frozenset({"description", "inject_defaults", "missing_message"})
_TOP_KNOWN_KEYS: frozenset[str] = frozenset(
    {
        "operation",
        "description",
        "op_type",
        "std_args",
        "variants",
        "return_type",
        "is_inplace",
        "output_shape_calc",
        "sharding_supported",
        "tensor_rank_Supported",
        "doc_url",
        "scaffold_plugins",
        "extras",
        "_is_internal",
        "is_internal",
    }
)


def get_odl_root_dir() -> Path:
    """Return the absolute directory `Path` of bundled ODL YAML specifications.

    Returns:
        Filesystem `Path` to `src/ml_ecosystem_snapshots/odl`.
    """
    return _ODL_ROOT_DIR


def get_odl_operations_dir() -> Path:
    """Return the absolute directory `Path` containing atomic `odl/operations/*.yaml` specs.

    Returns:
        Filesystem `Path` to `src/ml_ecosystem_snapshots/odl/operations`.
    """
    return _ODL_OPERATIONS_DIR


def _partition_variant_arg_values(norm: dict[str, JsonValue]) -> None:
    """Partition `norm['arg_values']` into nested value tables vs scalar `inject_args`.

    Args:
        norm: Mutable normalized variant dictionary to update in place.
    """
    raw_arg_values = norm.get("arg_values")
    if not isinstance(raw_arg_values, dict):
        return
    nested_vals: dict[str, JsonValue] = {}
    scalar_injects: dict[str, JsonValue] = {}
    for av_k, av_v in raw_arg_values.items():
        if isinstance(av_v, dict):
            nested_vals[str(av_k)] = av_v
        else:
            scalar_injects[str(av_k)] = av_v
    norm["arg_values"] = nested_vals
    if scalar_injects:
        existing_inject = norm.get("inject_args")
        merged_inject: dict[str, JsonValue] = dict(existing_inject) if isinstance(existing_inject, dict) else {}
        for inj_k, inj_v in scalar_injects.items():
            merged_inject.setdefault(inj_k, inj_v)
        norm["inject_args"] = merged_inject


def _normalize_variant_dict(raw_var: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Normalize legacy ODL YAML variant keys into strict `VariantMappingModel` fields.

    Args:
        raw_var: Raw variant mapping parsed from an ODL YAML file.

    Returns:
        Normalized variant dictionary compatible with `VariantMappingModel`.
    """
    norm: dict[str, JsonValue] = {k: v for k, v in raw_var.items() if k not in _VARIANT_EXTRA_META_KEYS}
    for src_key, dst_key in _VARIANT_KEY_ALIASES:
        if src_key in norm:
            val = norm.pop(src_key)
            if dst_key not in norm:
                norm[dst_key] = val
    raw_args = norm.get("args")
    if isinstance(raw_args, dict):
        norm["args"] = {str(ak): (None if av is None else str(av)) for ak, av in raw_args.items()}
    _partition_variant_arg_values(norm)
    return norm


def _normalize_operation_payload(op_name: str, raw: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Normalize top-level and variant fields of an atomic ODL YAML entry for `OperationDataModel`.

    Args:
        op_name: Fallback operation name derived from the YAML filename stem.
        raw: Parsed YAML dictionary.

    Returns:
        Normalized dictionary ready for `OperationDataModel.model_validate`.
    """
    out: dict[str, JsonValue] = {}
    extras: dict[str, JsonValue] = {}
    existing_extras = raw.get("extras")
    if isinstance(existing_extras, dict):
        extras.update(existing_extras)

    for k, v in raw.items():
        if k == "type":
            if "op_type" not in raw and isinstance(v, str):
                out["op_type"] = v
        elif k in _TOP_KNOWN_KEYS:
            out[k] = v
        else:
            extras[k] = v

    if "operation" not in out or not out["operation"]:
        out["operation"] = op_name

    raw_variants = out.get("variants")
    if isinstance(raw_variants, dict):
        out["variants"] = {
            fw: (_normalize_variant_dict(v) if isinstance(v, dict) else None) for fw, v in raw_variants.items()
        }
    if extras:
        out["extras"] = extras
    return out


def _validate_op_stem(op_name: str) -> Result[SnapshotDomainError, str]:
    """Validate that `op_name` is a safe single-segment operation stem.

    Args:
        op_name: Candidate operation name (with optional `.yaml` suffix).

    Returns:
        `Ok(stem)` or `Err(IdentifierValidationFault)`.
    """
    cleaned = op_name.strip()
    if cleaned.endswith(".yaml"):
        cleaned = cleaned[:-5]
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return Err(
            IdentifierValidationFault(
                field="op_name",
                raw_value=op_name,
                reason="ODL operation name must be a non-empty path-traversal-free stem.",
            )
        )
    return Ok(cleaned)


def _read_yaml_dict(path: Path, label: str) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Read `path` from disk and parse its YAML document into a `dict[str, JsonValue]`.

    Args:
        path: Source `.yaml` file path.
        label: Diagnostic context label.

    Returns:
        `Ok(dict[str, JsonValue])` or `Err(SnapshotDomainError)`.
    """
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Failed to read {label} at '{path}': {exc}"))
    parsed_res = parse_odl_yaml_str(raw_text)
    if isinstance(parsed_res, Err):
        return parsed_res
    dict_res = ensure_json_dict(parsed_res.value, context=label)
    if isinstance(dict_res, Err):
        return dict_res
    return Ok(dict_res.value)


@functools.lru_cache(maxsize=8)
def _casefold_operations_index(ops_dir: Path) -> dict[str, Path]:
    """Build a memoized lowercase-stem to `Path` index for cross-platform ODL YAML resolution.

    Args:
        ops_dir: Directory containing atomic `*.yaml` operation specifications.

    Returns:
        Mapping from lowercase operation filename stem to its exact `Path`.
    """
    return {p.stem.lower(): p for p in sorted(ops_dir.glob("*.yaml"))}


@functools.lru_cache(maxsize=4096)
def _load_cached_odl_operation(stem: str) -> Result[SnapshotDomainError, OperationDataModel]:
    """Load and validate `<stem>.yaml` from `_ODL_OPERATIONS_DIR` with memoization.

    Args:
        stem: Validated operation filename stem.

    Returns:
        `Ok(OperationDataModel)` or `Err(SnapshotDomainError)`.
    """
    direct = _ODL_OPERATIONS_DIR / f"{stem}.yaml"
    target_path = direct if direct.is_file() else _casefold_operations_index(_ODL_OPERATIONS_DIR).get(stem.lower())
    if target_path is None:
        return Err(
            SnapshotNotFoundFault(
                target=stem,
                version=None,
                searched_paths=(str(_ODL_OPERATIONS_DIR / f"{stem}.yaml"),),
            )
        )
    dict_res = _read_yaml_dict(target_path, label=f"ODL operation '{stem}.yaml'")
    if isinstance(dict_res, Err):
        return dict_res
    normalized = _normalize_operation_payload(stem, dict_res.value)
    try:
        return Ok(OperationDataModel.model_validate(normalized))
    except pydantic.ValidationError as exc:
        return Err(SnapshotEnvelopeFault(reason=f"ODL schema validation failed for '{stem}.yaml': {exc}"))


def load_odl_operation(op_name: str) -> Result[SnapshotDomainError, OperationDataModel]:
    """Load and validate a single atomic ODL operation specification by name.

    Args:
        op_name: Operation name or `<name>.yaml` filename (e.g. `'Add'`, `'Conv2d'`).

    Returns:
        `Ok(OperationDataModel)` or `Err(SnapshotDomainError)`.
    """
    stem_res = _validate_op_stem(op_name)
    if isinstance(stem_res, Err):
        return stem_res
    return _load_cached_odl_operation(stem_res.value)


@functools.lru_cache(maxsize=1)
def _load_all_cached_odl_operations() -> Result[SnapshotDomainError, dict[str, OperationDataModel]]:
    """Load and validate every atomic ODL YAML specification under `odl/operations/`.

    Returns:
        `Ok(dict[str, OperationDataModel])` keyed by canonical operation name, or `Err(SnapshotDomainError)`.
    """
    catalog: dict[str, OperationDataModel] = {}
    for yaml_path in sorted(_ODL_OPERATIONS_DIR.glob("*.yaml")):
        op_res = _load_cached_odl_operation(yaml_path.stem)
        if isinstance(op_res, Err):
            return op_res
        key = op_res.value.operation or yaml_path.stem
        catalog[key] = op_res.value
    return Ok(catalog)


def load_all_odl_operations() -> Result[SnapshotDomainError, dict[str, OperationDataModel]]:
    """Load all bundled ODL operation specifications as a shallow-copied dictionary.

    Returns:
        `Ok(dict[str, OperationDataModel])` or `Err(SnapshotDomainError)`.
    """
    res = _load_all_cached_odl_operations()
    if isinstance(res, Err):
        return res
    return Ok(dict(res.value))


@functools.lru_cache(maxsize=1)
def load_odl_pending_standards() -> Result[SnapshotDomainError, SemanticsFile]:
    """Load and validate `odl/pending_standards.yaml` into a `SemanticsFile`.

    Returns:
        `Ok(SemanticsFile)` or `Err(SnapshotDomainError)`.
    """
    path = _ODL_ROOT_DIR / "pending_standards.yaml"
    dict_res = _read_yaml_dict(path, label="odl/pending_standards.yaml")
    if isinstance(dict_res, Err):
        return dict_res
    try:
        return Ok(SemanticsFile.model_validate(dict_res.value))
    except pydantic.ValidationError as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Invalid pending_standards.yaml: {exc}"))


@functools.lru_cache(maxsize=1)
def _load_cached_quarantine() -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load and memoize `odl/quarantine.yaml`.

    Returns:
        `Ok(dict[str, JsonValue])` or `Err(SnapshotDomainError)`.
    """
    return _read_yaml_dict(_ODL_ROOT_DIR / "quarantine.yaml", label="odl/quarantine.yaml")


def load_odl_quarantine() -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Load `odl/quarantine.yaml` as a shallow-copied dictionary.

    Returns:
        `Ok(dict[str, JsonValue])` or `Err(SnapshotDomainError)`.
    """
    res = _load_cached_quarantine()
    if isinstance(res, Err):
        return res
    return Ok(dict(res.value))


def write_odl_operation_yaml(
    op_name: str,
    spec: OperationDataModel,
    operations_dir: Path | None = None,
) -> Result[SnapshotDomainError, Path]:
    """Serialize an `OperationDataModel` deterministically to `<operations_dir>/<op_name>.yaml`.

    Args:
        op_name: Target operation filename stem.
        spec: Validated `OperationDataModel` specification to persist.
        operations_dir: Optional directory override (defaults to `get_odl_operations_dir()`).

    Returns:
        `Ok(Path)` of the written YAML file, or `Err(SnapshotDomainError)`.
    """
    stem_res = _validate_op_stem(op_name)
    if isinstance(stem_res, Err):
        return stem_res
    dest_dir = _ODL_OPERATIONS_DIR if operations_dir is None else operations_dir
    dest_path = dest_dir / f"{stem_res.value}.yaml"
    payload: JsonValue = spec.model_dump(mode="json", by_alias=True, exclude_none=True)
    yaml_text = dump_odl_yaml_str(payload)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(yaml_text, encoding="utf-8")
    except OSError as exc:
        return Err(SnapshotEnvelopeFault(reason=f"Failed to write ODL YAML '{dest_path}': {exc}"))
    _casefold_operations_index.cache_clear()
    if operations_dir is None:
        _load_cached_odl_operation.cache_clear()
        _load_all_cached_odl_operations.cache_clear()
    return Ok(dest_path)


__all__ = [
    "FrameworkTraits",
    "OperationDataModel",
    "SemanticsFile",
    "dump_odl_yaml_str",
    "get_odl_operations_dir",
    "get_odl_root_dir",
    "load_all_odl_operations",
    "load_odl_operation",
    "load_odl_pending_standards",
    "load_odl_quarantine",
    "parse_odl_yaml_str",
    "write_odl_operation_yaml",
]
