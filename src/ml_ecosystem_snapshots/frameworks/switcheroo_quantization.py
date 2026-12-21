"""Switcheroo Quantization Dialect (`quantization`) Snapshot Extractor."""

from __future__ import annotations

from ml_switcheroo_types.ghost import GhostRef, SemanticTier

from ml_ecosystem_snapshots.frameworks._switcheroo_dialect_helper import (
    collect_switcheroo_dialect_for_tier,
    collect_switcheroo_dialect_ops,
)


def collect_domain(include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect all `quantization` operations from `catalogs/quantization_ops.json`.

    Args:
        include_nonpublic: Unused flag preserved for `DomainCollectFn` compatibility.

    Returns:
        Ordered list of `GhostOperationRef` records.
    """
    del include_nonpublic
    return collect_switcheroo_dialect_ops("quantization", "quantization", "quantization")


def collect_api(category: SemanticTier, include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect `quantization` operations for `category`.

    Args:
        category: Requested `SemanticTier`.
        include_nonpublic: Unused flag preserved for `CollectorFn` compatibility.

    Returns:
        Ordered list of `GhostOperationRef` records for supported tiers.
    """
    del include_nonpublic
    return collect_switcheroo_dialect_for_tier(category, "quantization", "quantization", "quantization")
