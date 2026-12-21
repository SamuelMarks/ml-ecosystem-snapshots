"""Tier-0 `ml-switcheroo-types` API Snapshot Extractor.

Introspects all public exports of `ml_switcheroo_types` (`v0.0.2`) into canonical
`GhostRef` records without reflection builtins outside `introspection/runtime_boundary.py`.
"""

from __future__ import annotations

import ml_switcheroo_types as sw_types
from ml_switcheroo_types.ghost import GhostRef, SemanticTier

from ml_ecosystem_snapshots.frameworks.ir import (
    extract_ir_summary_doc,
    inspect_ir_symbol,
)
from ml_ecosystem_snapshots.introspection.runtime_boundary import (
    LivePythonTarget,
    get_member_dict,
)


def _public_switcheroo_types_members() -> dict[str, LivePythonTarget]:
    """Return sorted public symbol mapping exported by `ml_switcheroo_types`.

    Returns:
        Dictionary mapping public symbol names in `ml_switcheroo_types` to runtime targets.
    """
    raw_members = get_member_dict(sw_types)
    return {
        name: target
        for name, target in sorted(raw_members.items())
        if not name.startswith("_") and not isinstance(target, type(sw_types))
    }


def _inspect_tier0_symbol(sym_name: str, target: LivePythonTarget) -> GhostRef:
    """Inspect a single `ml_switcheroo_types` export with total fallback for builtin/opaque types.

    Args:
        sym_name: Public symbol name in `ml_switcheroo_types`.
        target: Runtime symbol object.

    Returns:
        Canonical `GhostRef` under `ml_switcheroo_types.<sym_name>`.
    """
    try:
        ir_ref = inspect_ir_symbol(sym_name, target)
        return ir_ref.model_copy(update={"api_path": f"ml_switcheroo_types.{sym_name}"})
    except (TypeError, ValueError):
        return GhostRef(
            name=sym_name,
            kind="class",
            api_path=f"ml_switcheroo_types.{sym_name}",
            docstring=extract_ir_summary_doc(sym_name, target, "Tier-0 type"),
            params=[],
            returns_type=None,
        )


def collect_api(category: SemanticTier, include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect `ml_switcheroo_types` public API symbols for supported semantic tiers.

    Args:
        category: Target `SemanticTier` category.
        include_nonpublic: Whether to include non-public symbols (unused for public Tier-0 exports).

    Returns:
        Ordered list of `GhostRef` definitions under `ml_switcheroo_types.<symbol>`.
    """
    del include_nonpublic
    if category not in (SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.UTIL):
        return []
    members = _public_switcheroo_types_members()
    return [_inspect_tier0_symbol(sym_name, target) for sym_name, target in members.items()]


__all__ = [
    "collect_api",
]
