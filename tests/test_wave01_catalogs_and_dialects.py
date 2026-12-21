"""Unit tests for Wave 01 centralized OpSchema catalogs, Switcheroo dialects, and Tier-0 snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_switcheroo_types.ghost import SemanticTier
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Valid

from ml_ecosystem_snapshots import catalogs
from ml_ecosystem_snapshots.catalogs import (
    get_op_catalog_path,
    list_available_op_catalogs,
    load_op_schema_catalog,
    load_raw_op_catalog_json,
)
from ml_ecosystem_snapshots.frameworks import (
    switcheroo_collective,
    switcheroo_custom,
    switcheroo_odl,
    switcheroo_quantization,
    switcheroo_state,
    switcheroo_types,
)
from ml_ecosystem_snapshots.frameworks._switcheroo_dialect_helper import collect_switcheroo_dialect_ops
from ml_ecosystem_snapshots.proofs import (
    prove_compliance_verified,
    prove_envelope_valid,
    upgrade_to_deterministic,
    upgrade_to_hydrated,
)


def test_list_and_load_all_21_op_catalogs() -> None:
    """Verify all 21 bundled `*_ops.json` catalogs load cleanly in raw and `OpSchema` forms."""
    available = list_available_op_catalogs()
    assert len(available) == 21
    assert "wgsl" in available
    assert "onnx" in available
    assert "stablehlo" in available
    assert "custom" in available

    for stem in available:
        p_res = get_op_catalog_path(stem)
        assert isinstance(p_res, Ok)
        assert p_res.value.is_file()

        raw_res = load_raw_op_catalog_json(f"{stem}_ops.json")
        assert isinstance(raw_res, Ok)
        assert len(raw_res.value) > 0

        schema_res = load_op_schema_catalog(f"{stem}_ops")
        assert isinstance(schema_res, Ok)
        assert len(schema_res.value) > 0


def test_op_catalog_error_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify error paths across `get_op_catalog_path`, `load_raw_op_catalog_json`, and `load_op_schema_catalog`.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory fixture.
    """
    assert isinstance(get_op_catalog_path(""), Err)
    assert isinstance(get_op_catalog_path("../outside"), Err)
    assert isinstance(get_op_catalog_path("nested/path"), Err)
    assert isinstance(get_op_catalog_path("nested\\path"), Err)
    assert isinstance(get_op_catalog_path("missing_dialect_xyz"), Err)
    assert isinstance(load_raw_op_catalog_json("missing_dialect_xyz"), Err)
    assert isinstance(load_op_schema_catalog("missing_dialect_xyz"), Err)

    catalogs._load_cached_catalog_json.cache_clear()
    catalogs._load_cached_op_schemas.cache_clear()
    monkeypatch.setattr(catalogs, "_CATALOGS_DIR", tmp_path)

    (tmp_path / "corrupt_ops.json").write_text("{not-json", encoding="utf-8")
    assert isinstance(load_raw_op_catalog_json("corrupt"), Err)

    (tmp_path / "listroot_ops.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert isinstance(load_raw_op_catalog_json("listroot"), Err)

    (tmp_path / "badschema_ops.json").write_text(
        json.dumps({"ops": [{"name": "op1", "unknown_extra_field": 123}]}),
        encoding="utf-8",
    )
    assert isinstance(load_op_schema_catalog("badschema"), Err)

    catalogs._load_cached_catalog_json.cache_clear()
    catalogs._load_cached_op_schemas.cache_clear()


def test_switcheroo_types_collector_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `switcheroo_types` collector across supported tiers, unsupported tiers, and fallback branch.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert switcheroo_types.collect_api(SemanticTier.LAYER) == []
    refs = switcheroo_types.collect_api(SemanticTier.ARRAY_API)
    assert len(refs) > 50
    paths = {r.api_path for r in refs}
    assert "ml_switcheroo_types.OpSchema" in paths
    assert "ml_switcheroo_types.OperationDataModel" in paths

    def _raise_type_error(sym_name: str, _target: int) -> None:
        """Simulate `inspect_ir_symbol` raising `TypeError` for an opaque symbol.

        Args:
            sym_name: Symbol name.
            _target: Dummy target integer.

        Raises:
            TypeError: Always raised to test fallback construction.
        """
        raise TypeError(f"opaque {sym_name}")

    monkeypatch.setattr(switcheroo_types, "inspect_ir_symbol", _raise_type_error)
    fallback_ref = switcheroo_types._inspect_tier0_symbol("OpaqueBuiltin", 7)
    assert fallback_ref.api_path == "ml_switcheroo_types.OpaqueBuiltin"
    assert fallback_ref.kind == "class"


def test_switcheroo_five_dialect_collectors() -> None:
    """Verify all 5 Switcheroo IR dialect collectors and error fallback in `collect_switcheroo_dialect_ops`."""
    assert collect_switcheroo_dialect_ops("nonexistent_xyz", "x", "x") == []

    dialect_modules = (
        (switcheroo_custom, "ml.switcheroo.custom", 29),
        (switcheroo_collective, "collective", 4),
        (switcheroo_quantization, "quantization", 2),
        (switcheroo_state, "ml.switcheroo.state", 7),
        (switcheroo_odl, "odl", 13),
    )
    for mod, prefix, expected_count in dialect_modules:
        assert mod.collect_api(SemanticTier.LAYER) == []
        dom_refs = mod.collect_domain()
        api_refs = mod.collect_api(SemanticTier.UTIL)
        assert len(dom_refs) == expected_count
        assert len(api_refs) == expected_count
        assert all(r.api_path.startswith(f"{prefix}.") for r in dom_refs)


def test_certify_new_switcheroo_snapshots() -> None:
    """Certify `switcheroo_types` and all 5 Switcheroo dialect bundled snapshots to `FullyCertifiedSnapshotPhase`."""
    snap_dir = Path(__file__).resolve().parents[1] / "src" / "ml_ecosystem_snapshots" / "snapshots"
    filenames = (
        "switcheroo_types_v0.0.2.json",
        "switcheroo_custom_v0.0.11.json",
        "switcheroo_collective_v0.0.11.json",
        "switcheroo_quantization_v0.0.11.json",
        "switcheroo_state_v0.0.11.json",
        "switcheroo_odl_v0.0.11.json",
    )
    for fname in filenames:
        raw = json.loads((snap_dir / fname).read_text(encoding="utf-8"))
        env_v = prove_envelope_valid(raw)
        assert isinstance(env_v, Valid)
        hyd_v = upgrade_to_hydrated(env_v.value)
        assert isinstance(hyd_v, Valid)
        det_v = upgrade_to_deterministic(hyd_v.value)
        assert isinstance(det_v, Valid)
        cert_v = prove_compliance_verified(det_v.value, det_v.value.all_refs(), min_score=100.0)
        assert isinstance(cert_v, Valid)
