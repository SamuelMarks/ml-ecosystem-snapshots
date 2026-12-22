"""Unit tests for Wave 01 compiler manifests, aliases/priority loaders, and format/DAG boundaries."""

from __future__ import annotations

import json
import types
import zipfile
from pathlib import Path

import pytest
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Valid

from ml_ecosystem_snapshots import compiler_manifests
from ml_ecosystem_snapshots._seed_hydration import ensure_seeded_package_jsons
from ml_ecosystem_snapshots.api import load_framework_aliases, load_priority_scores
from ml_ecosystem_snapshots.compiler_manifests import (
    get_compiler_manifest_path,
    list_available_compiler_manifests,
    load_compiler_autodiff_rules,
    load_compiler_backend_mappings,
    load_compiler_manifest,
    load_compiler_ops_definitions,
    load_compiler_wasm_templates,
)
from ml_ecosystem_snapshots.frameworks import jax as jax_fw
from ml_ecosystem_snapshots.models import JsonValue
from ml_ecosystem_snapshots.proofs import (
    prove_compliance_verified,
    prove_envelope_valid,
    upgrade_to_deterministic,
    upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.stubs import render_stub_modules


def test_all_16_compiler_manifests_and_typed_loaders() -> None:
    """Verify all 16 bundled compiler JSON manifests and schema-validated loaders."""
    manifests = list_available_compiler_manifests()
    assert len(manifests) == 16
    for name in manifests:
        path_res = get_compiler_manifest_path(f"{name}.json")
        assert isinstance(path_res, Ok)
        assert path_res.value.is_file()
        loaded = load_compiler_manifest(name)
        assert isinstance(loaded, Ok)
        assert len(loaded.value) > 0

    ops_res = load_compiler_ops_definitions()
    assert isinstance(ops_res, Ok)
    assert len(ops_res.value) == 3957
    assert "Add" in ops_res.value

    for backend in ("cupy", "dask", "jax", "keras", "mlx", "numba", "numpy", "pytorch", "sparse", "tensorflow"):
        bm_res = load_compiler_backend_mappings(backend)
        assert isinstance(bm_res, Ok)
        assert bm_res.value.backend_name == backend
        assert len(bm_res.value.operations) > 0

    ad_res = load_compiler_autodiff_rules()
    assert isinstance(ad_res, Ok)
    assert "rules" in ad_res.value

    wasm_res = load_compiler_wasm_templates()
    assert isinstance(wasm_res, Ok)
    assert len(wasm_res.value) == 4892


def test_compiler_manifests_error_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify error branches across all `compiler_manifests` functions.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory fixture.
    """
    assert isinstance(get_compiler_manifest_path(""), Err)
    assert isinstance(get_compiler_manifest_path("../bad"), Err)
    assert isinstance(get_compiler_manifest_path("missing_manifest_xyz"), Err)
    assert isinstance(load_compiler_manifest("../bad"), Err)
    assert isinstance(load_compiler_manifest("missing_manifest_xyz"), Err)
    assert isinstance(load_compiler_backend_mappings(""), Err)
    assert isinstance(load_compiler_backend_mappings("_auxiliary"), Err)
    assert isinstance(load_compiler_backend_mappings("unknown_backend_xyz"), Err)

    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests._load_cached_ops_definitions.cache_clear()
    compiler_manifests.load_compiler_backend_mappings.cache_clear()
    monkeypatch.setattr(compiler_manifests, "_MANIFESTS_DIR", tmp_path)

    # Missing ops_definitions and backend_mappings -> propagate Err
    assert isinstance(load_compiler_ops_definitions(), Err)
    assert isinstance(load_compiler_backend_mappings("jax"), Err)

    # Corrupt JSON
    (tmp_path / "corrupt.json").write_text("{bad", encoding="utf-8")
    assert isinstance(load_compiler_manifest("corrupt"), Err)

    # Non-dict JSON entry in ops_definitions
    (tmp_path / "ops_definitions.json").write_text('{"Add": "not_a_dict"}', encoding="utf-8")
    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests._load_cached_ops_definitions.cache_clear()
    assert isinstance(load_compiler_ops_definitions(), Err)

    # Schema validation failure in ops_definitions
    (tmp_path / "ops_definitions.json").write_text('{"Add": {"input_tensors": "not_a_list"}}', encoding="utf-8")
    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests._load_cached_ops_definitions.cache_clear()
    assert isinstance(load_compiler_ops_definitions(), Err)

    # Non-dict backend entry & schema validation failure in backend_mappings
    (tmp_path / "backend_mappings.json").write_text('{"jax": "not_a_dict"}', encoding="utf-8")
    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests.load_compiler_backend_mappings.cache_clear()
    assert isinstance(load_compiler_backend_mappings("jax"), Err)

    (tmp_path / "backend_mappings.json").write_text('{"jax": {"unexpected_extra": 1}}', encoding="utf-8")
    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests.load_compiler_backend_mappings.cache_clear()
    assert isinstance(load_compiler_backend_mappings("jax"), Err)

    compiler_manifests._load_cached_manifest_dict.cache_clear()
    compiler_manifests._load_cached_ops_definitions.cache_clear()
    compiler_manifests.load_compiler_backend_mappings.cache_clear()


def test_aliases_and_priority_scores_loaders(tmp_path: Path) -> None:
    """Verify `load_framework_aliases` and `load_priority_scores` default and error paths.

    Args:
        tmp_path: Temporary directory fixture.
    """
    aliases_res = load_framework_aliases()
    assert isinstance(aliases_res, Ok)
    assert aliases_res.value["jnp"] == "jax.numpy"
    assert aliases_res.value["nn"] == "torch.nn"
    assert aliases_res.value["F"] == "torch.nn.functional"

    prio_res = load_priority_scores()
    assert isinstance(prio_res, Ok)
    assert prio_res.value["cat"] == 1000

    # Missing path
    missing = tmp_path / "missing.json"
    assert isinstance(load_framework_aliases(missing), Err)
    assert isinstance(load_priority_scores(missing), Err)

    # Invalid JSON
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{bad", encoding="utf-8")
    assert isinstance(load_framework_aliases(corrupt), Err)
    assert isinstance(load_priority_scores(corrupt), Err)

    # Invalid value types
    bad_alias = tmp_path / "bad_alias.json"
    bad_alias.write_text('{"jnp": ""}', encoding="utf-8")
    assert isinstance(load_framework_aliases(bad_alias), Err)

    bad_prio = tmp_path / "bad_prio.json"
    bad_prio.write_text('{"cat": true}', encoding="utf-8")
    assert isinstance(load_priority_scores(bad_prio), Err)


def test_stubs_keyword_and_nonpython_sanitization_and_jax_classes() -> None:
    """Verify `.pyi` stub sanitization of keywords, digits, non-Python types, and `jax` class scanning."""
    raw_snap: dict[str, JsonValue] = {
        "categories": {
            "ops": [
                {
                    "name": "for",
                    "api_path": "scf.for",
                    "kind": "operation",
                    "params": [
                        {"name": "1bad", "annotation": "Variadic<Index>", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "", "annotation": "Index", "kind": "KEYWORD_ONLY", "default": "0"},
                        {"name": "args", "kind": "VAR_POSITIONAL"},
                    ],
                    "returns_type": "Variadic<AnyType>",
                }
            ]
        }
    }
    stub_res = render_stub_modules(raw_snap, include_nonpublic=True)
    assert isinstance(stub_res, Ok)

    fake_mod = types.ModuleType("jax.lax")

    class SampleDimNumbers:
        """Sample JAX dimension numbers class."""

        def __init__(self, lhs: int) -> None:
            """Initialize dimension numbers.

            Args:
                lhs: Left-hand dimension spec.
            """
            self.lhs = lhs

    pytest.MonkeyPatch().setattr(fake_mod, "SampleDimNumbers", SampleDimNumbers, raising=False)
    refs_without_cls = jax_fw._collect_jax_namespace(fake_mod, "jax.lax", False, attach_static_args=True)
    assert refs_without_cls == []
    refs_with_cls = jax_fw._collect_jax_namespace(
        fake_mod,
        "jax.lax",
        False,
        attach_static_args=True,
        include_classes=True,
    )
    assert len(refs_with_cls) == 1
    assert refs_with_cls[0].api_path == "jax.lax.SampleDimNumbers"


def test_format_boundary_dag_and_updated_snapshot_certification() -> None:
    """Verify format boundary (YAML only in `odl/`), 0 `ml_switcheroo_ir` coupling, and certified snapshots."""
    pkg_root = Path(__file__).resolve().parents[1] / "src" / "ml_ecosystem_snapshots"

    non_odl_yamls = [
        p
        for p in pkg_root.rglob("*")
        if p.is_file() and p.suffix in (".yaml", ".yml") and "odl" not in p.relative_to(pkg_root).parts
    ]
    assert non_odl_yamls == []

    forbidden_imports: list[str] = []
    for py_file in pkg_root.rglob("*.py"):
        if py_file.name == "ir.py":
            continue
        txt = py_file.read_text(encoding="utf-8")
        if "from ml_switcheroo_ir" in txt or "import ml_switcheroo_ir" in txt:
            forbidden_imports.append(str(py_file))
    assert forbidden_imports == []

    snap_dir = pkg_root / "snapshots"
    for fname in (
        "chex_v0.1.92.json",
        "optax_v0.2.9.json",
        "jax_v0.12.1.json",
        "onnx_v1.24.0.json",
        "mlir_v23.1.8.json",
        "nvidia_sass_v13.5.1.json",
        "amd_rdna_v23.1.8.json",
    ):
        raw = json.loads((snap_dir / fname).read_text(encoding="utf-8"))
        env_v = prove_envelope_valid(raw)
        assert isinstance(env_v, Valid)
        hyd_v = upgrade_to_hydrated(env_v.value)
        assert isinstance(hyd_v, Valid)
        det_v = upgrade_to_deterministic(hyd_v.value)
        assert isinstance(det_v, Valid)
        cert_v = prove_compliance_verified(det_v.value, det_v.value.all_refs(), min_score=100.0)
        assert isinstance(cert_v, Valid)


def test_ensure_seeded_package_jsons_hydration_and_no_overwrite(tmp_path: Path) -> None:
    """Verify `ensure_seeded_package_jsons` hydrates missing JSONs, skips missing zips, and preserves existing files.

    Args:
        tmp_path: Temporary directory fixture.
    """
    # Empty directory without seed zips -> 0 written
    empty_root = tmp_path / "empty_pkg"
    empty_root.mkdir()
    assert ensure_seeded_package_jsons(empty_root) == 0

    # Directory with one seed zip -> materializes missing JSON, then returns 0 on idempotent re-run
    seeded_root = tmp_path / "seeded_pkg"
    (seeded_root / "compiler_manifests").mkdir(parents=True)
    seed_zip = seeded_root / "compiler_manifests" / "_seed_manifests.zip"
    with zipfile.ZipFile(seed_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("compiler_manifests/demo.json", '{"seeded": true}')
    assert ensure_seeded_package_jsons(seeded_root) == 1
    demo_json = seeded_root / "compiler_manifests" / "demo.json"
    assert json.loads(demo_json.read_text(encoding="utf-8")) == {"seeded": True}

    # Existing file on disk is preserved and never overwritten
    demo_json.write_text('{"seeded": false}', encoding="utf-8")
    assert ensure_seeded_package_jsons(seeded_root) == 0
    assert json.loads(demo_json.read_text(encoding="utf-8")) == {"seeded": False}

    # Default pkg_root (already hydrated) -> 0 newly written
    assert ensure_seeded_package_jsons() == 0
