"""Shared catalog-backed `GhostOperationRef` builder for Switcheroo IR dialect snapshots."""

from __future__ import annotations

from ml_switcheroo_types.ghost import GhostRef, OperandDirection, SemanticTier
from ml_switcheroo_types.typeclasses.outcome import Ok

from ml_ecosystem_snapshots.catalogs import load_op_schema_catalog
from ml_ecosystem_snapshots.frameworks._base import (
    CanonicalSsaAttrSpec,
    CanonicalSsaOpSpec,
    build_ssa_operation_refs,
)


def collect_switcheroo_dialect_ops(
    catalog_stem: str,
    api_prefix: str,
    domain_name: str,
    upstream_version: str = "0.0.11",
) -> list[GhostRef]:
    """Build `GhostOperationRef` records for a Switcheroo IR dialect catalog.

    Args:
        catalog_stem: Catalog stem inside `ml_ecosystem_snapshots/catalogs/` (e.g. `'custom'`).
        api_prefix: Qualified API prefix emitted on `GhostRef.api_path`.
        domain_name: Canonical IR dialect domain namespace (e.g. `'ml.switcheroo.custom'`).
        upstream_version: Semantic version recorded in provenance metadata.

    Returns:
        Ordered list of `GhostOperationRef` entries derived from `<catalog_stem>_ops.json`.
    """
    cat_res = load_op_schema_catalog(catalog_stem)
    if not isinstance(cat_res, Ok):
        return []
    specs: list[CanonicalSsaOpSpec] = []
    for op_name in sorted(cat_res.value):
        schema = cat_res.value[op_name]
        attr_specs: list[CanonicalSsaAttrSpec] = [
            CanonicalSsaAttrSpec(
                name=attr.name,
                type=attr.type.value,
                required=attr.required,
                default=(str(attr.default) if attr.default is not None else None),
            )
            for attr in schema.attributes.values()
        ]
        specs.append(
            CanonicalSsaOpSpec(
                name=schema.name,
                domain=schema.domain or domain_name,
                inputs=list(schema.inputs),
                outputs=list(schema.outputs),
                attributes=attr_specs,
                description="",
            )
        )
    return build_ssa_operation_refs(
        ops=specs,
        api_prefix=api_prefix,
        name_key="name",
        operand_annotation_fn=lambda _op, _inp: "Tensor",
        operand_description_fn=lambda _op, inp: f"Operand {inp}",
        operand_direction_fn=lambda _op, _inp: OperandDirection.READ,
        attr_description_prefix="Dialect attribute",
        result_type="Tensor",
        empty_return_type="None",
        default_doc_fn=lambda op_name: f"Switcheroo {domain_name} dialect operation '{op_name}'.",
        environment_tags=["ir"],
        provenance_fn=lambda _op: {
            "source_type": "switcheroo_dialect_catalog",
            "upstream_version": upstream_version,
        },
    )


def collect_switcheroo_dialect_for_tier(
    category: SemanticTier,
    catalog_stem: str,
    api_prefix: str,
    domain_name: str,
) -> list[GhostRef]:
    """Collect Switcheroo dialect operations when `category` is an active IR tier.

    Args:
        category: Requested `SemanticTier`.
        catalog_stem: Catalog stem inside `ml_ecosystem_snapshots/catalogs/`.
        api_prefix: Qualified API prefix emitted on `GhostRef.api_path`.
        domain_name: Canonical IR dialect domain namespace.

    Returns:
        List of `GhostOperationRef` entries for active tiers, else `[]`.
    """
    if category not in (SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.UTIL):
        return []
    return collect_switcheroo_dialect_ops(
        catalog_stem=catalog_stem,
        api_prefix=api_prefix,
        domain_name=domain_name,
    )
