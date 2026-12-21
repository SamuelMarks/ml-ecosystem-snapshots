"""Switcheroo ODL Dialect (`odl`) Snapshot Extractor."""

from __future__ import annotations

from ml_switcheroo_types.ghost import GhostRef, SemanticTier

from ml_ecosystem_snapshots.frameworks._switcheroo_dialect_helper import (
    collect_switcheroo_dialect_for_tier,
    collect_switcheroo_dialect_ops,
)


def collect_domain(include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect all `odl` operations from `catalogs/odl_ops.json`.

    Args:
        include_nonpublic: Unused flag preserved for `DomainCollectFn` compatibility.

    Returns:
        Ordered list of `GhostOperationRef` records.
    """
    del include_nonpublic
    return collect_switcheroo_dialect_ops("odl", "odl", "odl")


def collect_api(category: SemanticTier, include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect `odl` operations for `category`.

    Args:
        category: Requested `SemanticTier`.
        include_nonpublic: Unused flag preserved for `CollectorFn` compatibility.

    Returns:
        Ordered list of `GhostOperationRef` records for supported tiers.
    """
    del include_nonpublic
    return collect_switcheroo_dialect_for_tier(category, "odl", "odl", "odl")
