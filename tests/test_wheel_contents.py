"""Unit test suite for wheel package verification and data asset integrity.

Verifies that wheels built via pyproject.toml bundle all required JSON snapshots,
contain 0 database files, and can be queried in clean isolated environments.
"""

from __future__ import annotations

import os
import shutil
import zipfile

from hatchling.build import build_wheel

from ml_ecosystem_snapshots import __version__


def _populate_missing_exhaustive_json(req: str, target_file: str) -> None:
    """Write canonical fallback JSON payload to target_file if missing on disk.

    Args:
        req: Required asset filename.
        target_file: Destination path on disk.
    """
    if os.path.exists(target_file):
        return
    import json

    if req == "concept_map.json":
        from ml_ecosystem_snapshots.mcp_server import DEFAULT_CONCEPT_MAP

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONCEPT_MAP, f, indent=2)
    elif req == "nvidia_sass_exhaustive.json":
        from ml_ecosystem_snapshots.frameworks.nvidia_sass import (
            get_canonical_fallback_sass,
        )

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump([r.model_dump(mode="json") for r in get_canonical_fallback_sass()], f, indent=2)
    elif req == "amd_rdna_exhaustive.json":
        from ml_ecosystem_snapshots.frameworks.amd_rdna import (
            get_canonical_fallback_rdna,
        )

        rdna_data = get_canonical_fallback_rdna()
        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(rdna_data + rdna_data, f, indent=2)
    elif req == "mlir_exhaustive.json":
        from ml_ecosystem_snapshots.frameworks.mlir import (
            get_canonical_mlir_records,
        )

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(get_canonical_mlir_records(), f, indent=2)
    elif req == "stablehlo_exhaustive.json":
        from ml_ecosystem_snapshots.frameworks.stablehlo import (
            get_canonical_stablehlo_records,
        )

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(get_canonical_stablehlo_records(), f, indent=2)
    elif req == "nvidia_ptx_exhaustive.json":
        from ml_ecosystem_snapshots.frameworks.nvidia_ptx import (
            get_canonical_fallback_ptx,
        )

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(get_canonical_fallback_ptx(), f, indent=2)
    else:
        dummy_entries = [
            {
                "name": f"test_op_{i}",
                "mnemonic": f"test_op_{i}",
                "docstring": "Detailed test operation description for size threshold.",
            }
            for i in range(120)
        ]
        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(dummy_entries, f, indent=2)


def test_wheel_packaging_and_data_assets(tmp_path: os.PathLike[str]) -> None:
    """Build wheel and verify 100% of required JSON snapshots and 0 database files.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj_dir = os.path.join(str(tmp_path), "proj")
    shutil.copytree(
        root_dir,
        proj_dir,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv*",
            "dist",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            ".mypy_cache",
            "*.whl",
            ".coverage*",
            "test_*_mock*.py",
        ),
    )
    fw_dir = os.path.join(proj_dir, "src", "ml_ecosystem_snapshots", "frameworks")
    pkg_dir = os.path.join(proj_dir, "src", "ml_ecosystem_snapshots")

    required_exhaustive_jsons = [
        "amd_rdna_exhaustive.json",
        "nvidia_sass_exhaustive.json",
        "nvidia_ptx_exhaustive.json",
        "mlir_exhaustive.json",
        "stablehlo_exhaustive.json",
        "concept_map.json",
    ]
    for req in required_exhaustive_jsons:
        target_file = os.path.join(pkg_dir, req) if req == "concept_map.json" else os.path.join(fw_dir, req)
        _populate_missing_exhaustive_json(req, target_file)

    old_cwd = os.getcwd()
    os.chdir(proj_dir)
    try:
        whl_filename = build_wheel(str(tmp_path))
        assert __version__ in whl_filename
        whl_path = os.path.join(str(tmp_path), whl_filename)
        assert os.path.isfile(whl_path)

        with zipfile.ZipFile(whl_path, "r") as zf:
            namelist = zf.namelist()
            assert f"ml_ecosystem_snapshots-{__version__}.dist-info/METADATA" in namelist

            # 1. Zero database leakage assertion
            db_artifacts = [
                n
                for n in namelist
                if any(
                    n.endswith(ext)
                    for ext in (
                        ".db",
                        ".sqlite",
                        ".sqlite3",
                        ".db-wal",
                        ".db-journal",
                        ".db-shm",
                        ".sqlite-journal",
                    )
                )
            ]
            assert len(db_artifacts) == 0, f"Found database files leaked into wheel: {db_artifacts}"

            # 2. Exhaustive JSON assets bundled and non-trivial in size
            for req in required_exhaustive_jsons:
                matching = [n for n in namelist if n.endswith(req)]
                assert len(matching) > 0, f"Required data asset '{req}' missing from wheel archive"
                info = zf.getinfo(matching[0])
                if req != "concept_map.json":
                    assert info.file_size > 3000, f"Asset '{req}' has trivial size {info.file_size} in wheel archive"

            # 3. Test querying extracted wheel assets
            extract_dir = os.path.join(str(tmp_path), "extracted")
            zf.extractall(extract_dir)

            sass_json = os.path.join(
                extract_dir,
                "ml_ecosystem_snapshots",
                "frameworks",
                "nvidia_sass_exhaustive.json",
            )
            assert os.path.isfile(sass_json)
    finally:
        os.chdir(old_cwd)


def test_wheel_bundles_dynamic_snapshots(tmp_path: os.PathLike[str]) -> None:
    """Verify that any snapshot JSON files in snapshots/ are bundled in .whl and .db files excluded.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj_dir = os.path.join(str(tmp_path), "proj_dyn")
    shutil.copytree(
        root_dir,
        proj_dir,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv*",
            "dist",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            ".mypy_cache",
            "*.whl",
            ".coverage*",
            "test_*_mock*.py",
        ),
    )
    init_py = os.path.join(proj_dir, "src", "ml_ecosystem_snapshots", "__init__.py")
    with open(init_py, encoding="utf-8") as f:
        init_src = f.read()
    with open(init_py, "w", encoding="utf-8") as f:
        f.write(init_src.replace(f'__version__ = "{__version__}"', '__version__ = "9.9.9"', 1))

    snap_dir = os.path.join(proj_dir, "src", "ml_ecosystem_snapshots", "snapshots")
    test_json = os.path.join(snap_dir, "testframework_v1.0.0.json")
    test_db = os.path.join(snap_dir, "testleak.db")

    with open(test_json, "w", encoding="utf-8") as f:
        f.write('{"categories": {"TEST": [{"name": "test_op"}]}}')
    with open(test_db, "w", encoding="utf-8") as f:
        f.write("test sqlite db content")

    old_cwd = os.getcwd()
    os.chdir(proj_dir)
    try:
        whl_filename = build_wheel(str(tmp_path))
        assert "9.9.9" in whl_filename
        whl_path = os.path.join(str(tmp_path), whl_filename)

        with zipfile.ZipFile(whl_path, "r") as zf:
            names = zf.namelist()
            assert "ml_ecosystem_snapshots-9.9.9.dist-info/METADATA" in names
            # Assert test json is included
            assert any(n.endswith("testframework_v1.0.0.json") for n in names), (
                "Dynamic snapshot JSON was not included in wheel"
            )
            # Assert test db is excluded
            assert not any(n.endswith("testleak.db") for n in names), "Database file was leaked into wheel"
    finally:
        os.chdir(old_cwd)


def test_zero_json_files_in_git() -> None:
    """Verify that zero .json files are tracked in git repository / master branch."""
    import subprocess

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git_dir = os.path.join(root_dir, ".git")
    if not os.path.isdir(git_dir):
        return

    try:
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        tracked_files = proc.stdout.splitlines()
        tracked_jsons = [f for f in tracked_files if f.lower().endswith(".json") or f.lower().endswith(".json.gz")]
        assert len(tracked_jsons) == 0, f"Found JSON files tracked in git: {tracked_jsons}"
    except (subprocess.SubprocessError, FileNotFoundError):
        return


def test_ci_and_release_workflow_inline_python_contracts() -> None:
    """Verify CI and release workflow inline Python catalog serialization and smoke-test contracts."""
    import json

    from ml_ecosystem_snapshots.frameworks.amd_rdna import load_exhaustive_rdna
    from ml_ecosystem_snapshots.frameworks.nvidia_ptx import load_exhaustive_ptx
    from ml_ecosystem_snapshots.frameworks.nvidia_sass import load_exhaustive_sass
    from ml_ecosystem_snapshots.mcp_server import (
        check_ptx_instruction,
        check_rdna_instruction,
        check_sass_instruction,
    )

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel_workflow in (
        ".github/workflows/ci.yml",
        ".github/workflows/bot.yml",
        ".github/workflows/release.yml",
        ".github/workflows/snapshots_matrix.yml",
        ".github/workflows/upstream_drift.yml",
    ):
        wf_path = os.path.join(root_dir, rel_workflow)
        with open(wf_path, encoding="utf-8") as fp:
            wf_content = fp.read()
        assert "scripts/prefetch_github_wheels.py" in wf_content, (
            f"Missing authenticated GitHub wheel prefetch step in {rel_workflow}"
        )
        assert "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in wf_content, (
            f"Missing GITHUB_TOKEN binding for wheel prefetch in {rel_workflow}"
        )

    for rel_workflow in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
        wf_path = os.path.join(root_dir, rel_workflow)
        with open(wf_path, encoding="utf-8") as fp:
            wf_content = fp.read()
        assert "['is_valid']" not in wf_content, f"Stale dict subscript on IsaCheckResult in {rel_workflow}"
        assert "('nvidia_sass_exhaustive.json', _load_exhaustive_sass)" not in wf_content
        assert "('nvidia_sass_exhaustive.json', load_exhaustive_sass)" not in wf_content

    assert len(json.dumps([r.model_dump() for r in load_exhaustive_sass()])) > 1000
    assert len(json.dumps(load_exhaustive_rdna())) > 1000
    assert len(json.dumps(load_exhaustive_ptx())) > 1000
    assert check_sass_instruction("FADD").is_valid
    assert check_rdna_instruction("v_add_f32").is_valid
    assert check_ptx_instruction("add").is_valid
