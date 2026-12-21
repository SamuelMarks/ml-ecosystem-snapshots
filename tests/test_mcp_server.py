"""Unit tests for Model Context Protocol (MCP) server capabilities.

Tests version-aware MCP queries, SQLite FTS5 index lookups,
batch code block verification (check_code_block), and expanded semantic concept maps.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
import pytest_mock
from ml_switcheroo_types.typeclasses.outcome import Err, Ok

from ml_ecosystem_snapshots.exceptions import raise_snapshot_boundary as raise_on_err
from ml_ecosystem_snapshots.index import IndexedSymbolRecord
from ml_ecosystem_snapshots.mcp_server import (
    CONCEPT_ALIAS_MAP,
    check_code_block,
    check_hallucination,
    check_mlir_op,
    get_api_signature,
    get_framework_snapshot,
    handle_mcp_message,
    search_apis,
)
from ml_ecosystem_snapshots.models import JsonValue, ensure_present


def test_version_aware_mcp_queries(mocker: pytest_mock.MockerFixture) -> None:
    """Test version-aware queries across get_api_signature, search_apis, and check_hallucination.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_snap_v24: dict[str, JsonValue] = {
        "categories": {
            "math": [
                {
                    "name": "op_v24",
                    "api_path": "torch.op_v24",
                    "params": [{"name": "x", "kind": "POSITIONAL_OR_KEYWORD"}],
                }
            ]
        }
    }
    mock_snap_v23: dict[str, JsonValue] = {
        "categories": {
            "math": [
                {
                    "name": "op_v23",
                    "api_path": "torch.op_v23",
                    "params": [{"name": "y", "kind": "POSITIONAL_OR_KEYWORD"}],
                }
            ]
        }
    }

    def mock_get_snap(framework: str, version: str | None = None) -> dict[str, JsonValue]:
        """Mock framework snapshot getter returning version-specific mock snapshot.

        Args:
            framework: Framework identifier string.
            version: Optional version string.

        Returns:
            Dictionary containing mocked categories for version.
        """
        if version and version.startswith("2.4"):
            return mock_snap_v24
        return mock_snap_v23

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        side_effect=mock_get_snap,
    )
    # Also bypass SQLite lookup so it queries snapshot
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        return_value=None,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.search_index",
        return_value=[],
    )

    # 1. get_api_signature with version
    sig_v24 = get_api_signature("torch", "torch.op_v24", version="2.4.0")
    assert sig_v24 is not None
    assert sig_v24["name"] == "op_v24"

    sig_v23 = get_api_signature("torch", "torch.op_v23", version="2.3.0")
    assert sig_v23 is not None
    assert sig_v23["name"] == "op_v23"

    # 2. search_apis with version
    search_v24 = search_apis("torch", "op_v24", version="2.4.0")
    assert "torch.op_v24" in search_v24

    search_v23 = search_apis("torch", "op_v23", version="2.3.0")
    assert "torch.op_v23" in search_v23

    # 3. check_hallucination with version
    res_v24 = check_hallucination("torch", "torch.op_v24", version="2.4.0")
    assert res_v24.is_hallucinated is False

    res_v23_fail = check_hallucination("torch", "torch.op_v24", version="2.3.0")
    assert res_v23_fail.is_hallucinated is True


def test_sqlite_fts5_index_integration_in_mcp(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test get_api_signature and search_apis delegating to local SQLite FTS5 index.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.index import IndexedSymbolRecord

    mock_symbol: dict[str, JsonValue] = {
        "name": "fast_op",
        "api_path": "torch.fast_op",
        "kind": "function",
        "params": [{"name": "input", "kind": "POSITIONAL_OR_KEYWORD"}],
    }
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        return_value=mock_symbol,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.search_index",
        return_value=[IndexedSymbolRecord.from_raw_dict(mock_symbol, framework="torch")],
    )

    # get_api_signature returns fast SQLite result without loading snapshot
    sig = get_api_signature("torch", "torch.fast_op")
    assert sig is not None
    assert sig["api_path"] == "torch.fast_op"

    # search_apis returns fast SQLite results
    matches = search_apis("torch", "fast_op", limit=1)
    assert "torch.fast_op" in matches


def test_expanded_semantic_concept_maps() -> None:
    """Test expanded CONCEPT_ALIAS_MAP covering normalization, attention, activations, quantization, and collectives."""
    required_concepts = [
        "normalization",
        "layer_norm",
        "rms_norm",
        "batch_norm",
        "group_norm",
        "attention",
        "scaled_dot_product_attention",
        "flash_attention",
        "paged_attention",
        "sliding_window_attention",
        "wgmma_mma_async",
        "activations",
        "gelu",
        "silu",
        "swiglu",
        "relu",
        "quick_gelu",
        "quantization",
        "quantize",
        "dequantize",
        "fp8_e4m3",
        "fp8_e5m2",
        "scaled_fp8_quant",
        "mx_fp4",
        "mxfp8",
        "collective",
        "all_reduce",
        "all_gather",
        "reduce_scatter",
        "memcpy",
        "gather",
        "scatter",
    ]

    for concept in required_concepts:
        assert concept in CONCEPT_ALIAS_MAP, f"Concept '{concept}' missing from CONCEPT_ALIAS_MAP"
        aliases = CONCEPT_ALIAS_MAP[concept]
        assert isinstance(aliases, dict)
        assert "torch" in aliases
        torch_aliases = aliases["torch"]
        assert isinstance(torch_aliases, list)
        assert len(torch_aliases) > 0

    # Test searching for concepts via search_apis
    with mock.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value={"categories": {}},
    ):
        assert any("layer_norm" in a for a in search_apis("torch", "normalization"))
        assert any("scaled_dot_product_attention" in a for a in search_apis("torch", "attention"))
        assert any("gelu" in a for a in search_apis("torch", "activations"))
        assert any("all_reduce" in a for a in search_apis("torch", "collective"))
        assert any("gather" in a for a in search_apis("torch", "gather"))
        assert any("scatter" in a for a in search_apis("torch", "scatter"))

        # Test load_concept_map and custom ontology
        from ml_ecosystem_snapshots.mcp_server import load_concept_map

        custom_map: dict[str, JsonValue] = {"custom_op": {"torch": ["torch.my_custom_op"]}}
        with mock.patch.dict(CONCEPT_ALIAS_MAP, custom_map, clear=False):
            res_custom = search_apis("torch", "custom_op")
            assert "torch.my_custom_op" in res_custom

        assert load_concept_map("/nonexistent_path_to_ontology.json") == {}

        # Test load_concept_map with non-dict JSON (e.g. list)
        with mock.patch("builtins.open", mock.mock_open(read_data="[1, 2, 3]")):
            with mock.patch("os.path.exists", return_value=True):
                assert load_concept_map("/custom_list.json") == {}

        # Test load_concept_map with invalid JSON (raises Exception)
        with mock.patch("builtins.open", mock.mock_open(read_data="{invalid_json")):
            with mock.patch("os.path.exists", return_value=True):
                assert load_concept_map("/bad.json") == {}

        # Test search_apis with custom concept map loaded from file path string
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(custom_map))):
            with mock.patch("os.path.exists", return_value=True):
                loaded_map = load_concept_map("/custom.json")
                with mock.patch.dict(CONCEPT_ALIAS_MAP, loaded_map, clear=False):
                    res_str = search_apis("torch", "custom_op")
                    assert "torch.my_custom_op" in res_str

    # Test load_concept_map with ML_SNAPSHOTS_CONCEPT_MAP
    import os

    from ml_ecosystem_snapshots.mcp_server import DEFAULT_CONCEPT_MAP

    with mock.patch.dict(os.environ, {"ML_SNAPSHOTS_CONCEPT_MAP": "/env_map.json"}):
        with mock.patch("os.path.exists", return_value=True):
            with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(custom_map))):
                assert load_concept_map() == custom_map
            with mock.patch("builtins.open", mock.mock_open(read_data="[1, 2, 3]")):
                assert load_concept_map() == DEFAULT_CONCEPT_MAP
            with mock.patch("builtins.open", mock.mock_open(read_data="{bad_json")):
                assert load_concept_map() == DEFAULT_CONCEPT_MAP
        with mock.patch("os.path.exists", return_value=False):
            assert load_concept_map() == DEFAULT_CONCEPT_MAP


def test_check_code_block_python(mocker: pytest_mock.MockerFixture) -> None:
    """Test check_code_block batch verifying Python code with valid and hallucinated calls.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_torch: dict[str, JsonValue] = {
        "categories": {
            "math": [
                {
                    "name": "sum",
                    "api_path": "torch.sum",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "dim", "kind": "KEYWORD_ONLY"},
                        {"name": "keepdim", "kind": "KEYWORD_ONLY"},
                    ],
                },
                {
                    "name": "add",
                    "api_path": "torch.add",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
            ]
        }
    }

    def mock_get_snap(framework: str, version: str | None = None) -> dict[str, JsonValue]:
        """Mock framework snapshot getter returning mock torch snapshot.

        Args:
            framework: Framework identifier string.
            version: Optional version string.

        Returns:
            Dictionary containing mocked categories for torch framework.
        """
        if framework == "torch":
            return mock_torch
        return {"categories": {}}

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        side_effect=mock_get_snap,
    )
    mocker.patch("ml_ecosystem_snapshots.index.lookup_symbol", return_value=None)
    mocker.patch("ml_ecosystem_snapshots.index.search_index", return_value=[])

    code_snippet = """
import torch

def my_func(x):
    y = torch.add(x, 2)
    # Hallucinated kwarg 'axis' instead of 'dim'
    z = torch.sum(y, axis=0)
    # Nonexistent API
    w = torch.non_existent_fake_op(z)
    return w
"""
    res = check_code_block(code_snippet, framework="torch")
    assert res.total_analyzed == 3
    assert res.hallucinations_detected == 2
    assert res.is_valid is False

    targets = [f.target for f in res.findings]
    assert "torch.sum" in targets
    assert "torch.non_existent_fake_op" in targets

    # Valid snippet
    valid_code = """
import torch

y = torch.add(x, 2)
z = torch.sum(y, dim=0)
"""
    res_valid = check_code_block(valid_code, framework="torch")
    assert res_valid.is_valid is True
    assert res_valid.hallucinations_detected == 0


def test_check_code_block_assembly_and_ir() -> None:
    """Test check_code_block batch verifying SASS, RDNA, and MLIR assembly blocks."""
    # 1. MLIR block
    mlir_code = """
// MLIR dialect code
%0 = arith.muli %a, %b : i32
%1 = completely.non_existent_op %0
"""
    res_mlir = check_code_block(mlir_code, framework="mlir")
    assert res_mlir.total_analyzed == 2
    assert res_mlir.hallucinations_detected == 1
    assert res_mlir.findings[0].target == "completely.non_existent_op"

    # 2. NVIDIA SASS block
    sass_code = """
// SASS instructions
FFMA R0, R1, R2, R3;
NON_EXISTENT_SASS_OP R0, R1;
"""
    res_sass = check_code_block(sass_code, framework="nvidia_sass")
    assert res_sass.total_analyzed == 2
    assert res_sass.hallucinations_detected == 1
    assert res_sass.findings[0].target == "NON_EXISTENT_SASS_OP"

    # 3. AMD RDNA block
    rdna_code = """
// RDNA instructions
v_fma_f32 v0, v1, v2, v3
v_non_existent_rdna_op v0, v1
"""
    res_rdna = check_code_block(rdna_code, framework="amd_rdna")
    assert res_rdna.total_analyzed == 2
    assert res_rdna.hallucinations_detected == 1
    assert res_rdna.findings[0].target == "v_non_existent_rdna_op"


def test_handle_mcp_message_check_code_block() -> None:
    """Test handle_mcp_message dispatching check_code_block."""
    msg: dict[str, JsonValue] = {
        "jsonrpc": "2.0",
        "id": 100,
        "method": "tools/call",
        "params": {
            "name": "check_code_block",
            "arguments": {
                "code": "v_non_existent_rdna_op v0, v1",
                "framework": "amd_rdna",
            },
        },
    }
    resp = handle_mcp_message(msg)
    assert resp.result is not None
    assert (
        '"hallucinations_detected": 1'
        in raise_on_err(ensure_present(raise_on_err(ensure_present(resp.result)).content))[0].text
    )
    assert (
        '"is_valid": false' in raise_on_err(ensure_present(raise_on_err(ensure_present(resp.result)).content))[0].text
    )


def test_mcp_server_disk_and_index_fallbacks(mocker: pytest_mock.MockerFixture, tmp_path: Path) -> None:
    """Test get_framework_snapshot and get_api_signature edge cases and fallbacks.

    Args:
        mocker: Pytest mocker fixture.
        tmp_path: Pytest temporary directory fixture.
    """
    # 1. Candidate dir with file that does not start with clean_fw (branch 58->68)
    fake_snapshots_dir = tmp_path / "snapshots"
    fake_snapshots_dir.mkdir()
    (fake_snapshots_dir / "unrelated_file.json").write_text("{}", encoding="utf-8")
    (fake_snapshots_dir / "not_json.txt").write_text("text", encoding="utf-8")

    mocker.patch(
        "ml_ecosystem_snapshots.index.get_cache_dir",
        return_value=str(tmp_path),
    )
    # Clear cache for custom_fw
    from ml_ecosystem_snapshots.mcp_server import DEFAULT_SNAPSHOT_REPOSITORY

    DEFAULT_SNAPSHOT_REPOSITORY.pop("custom_fw", None)
    DEFAULT_SNAPSHOT_REPOSITORY.pop("custom_fw_none", None)
    snap = get_framework_snapshot("custom_fw", version=None)
    assert snap == {"categories": {}}

    # When version IS provided but file in dir does not match (branch 58->68)
    DEFAULT_SNAPSHOT_REPOSITORY.pop("custom_fw@99.0.0", None)
    DEFAULT_SNAPSHOT_REPOSITORY.pop("custom_fw_99.0.0", None)
    snap_v = get_framework_snapshot("custom_fw", version="99.0.0")
    assert snap_v == {"categories": {}}

    # 2. get_api_signature when lookup_symbol raises exception (lines 115-116)
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        side_effect=RuntimeError("Index lookup error"),
    )
    mock_data = {"categories": {"all": [{"api_path": "custom_fw.fn", "name": "fn", "kind": "function"}]}}
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_data,
    )
    sig = get_api_signature("custom_fw", "custom_fw.fn")
    assert sig is not None
    assert sig["api_path"] == "custom_fw.fn"


def test_search_apis_edge_cases(mocker: pytest_mock.MockerFixture) -> None:
    """Test search_apis branch coverage for aliases, FTS5 results, and snapshot scanning.

    Args:
        mocker: Pytest mocker fixture.
    """
    # 1. CONCEPT_ALIAS_MAP has key but no matching entries for framework (branch 428->432)
    mocker.patch.dict(
        CONCEPT_ALIAS_MAP,
        {"some_query": {"other_fw": ["other.op"]}},
        clear=False,
    )
    # 2. search_index raises an Exception (lines 449-450)
    mocker.patch(
        "ml_ecosystem_snapshots.index.search_index",
        side_effect=RuntimeError("search failed"),
    )
    mock_snap = {
        "categories": {
            "all": [
                {"api_path": "torch.some_query_op", "name": "some_query_op"},
                {
                    "api_path": "torch.some_query_op",
                    "name": "some_query_op",
                },  # duplicate
                {
                    "api_path": "",
                    "name": "",
                    "mnemonic": "",
                },  # empty path covers 464->466
                {"api_path": "torch.other_op", "name": "other_op"},
            ]
        }
    }
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_snap,
    )
    # limit=10 ensures len(matches) < limit (branch 467->469)
    res = search_apis("torch", "some_query", limit=10)
    assert "torch.some_query_op" in res

    # 3. search_index returns results with empty path, valid item (< limit), and duplicate (branches 60->58, 62->58)
    from ml_ecosystem_snapshots.index import IndexedSymbolRecord

    mocker.patch(
        "ml_ecosystem_snapshots.index.search_index",
        return_value=[
            IndexedSymbolRecord(
                api_path="",
                framework="torch",
                kind="function",
                category="all",
                data={"api_path": None, "name": None, "mnemonic": None},
            ),
            IndexedSymbolRecord(
                api_path="torch.indexed_query_op",
                framework="torch",
                kind="function",
                category="all",
                data={"api_path": "torch.indexed_query_op", "name": "indexed_query_op"},
            ),
            IndexedSymbolRecord(
                api_path="torch.indexed_query_op",
                framework="torch",
                kind="function",
                category="all",
                data={"api_path": "torch.indexed_query_op", "name": "indexed_query_op"},
            ),
        ],
    )
    res2 = search_apis("torch", "some_query", limit=10)
    assert "torch.indexed_query_op" in res2
    assert "torch.some_query_op" in res2


def test_check_hallucination_dtypes_and_ranks_edge_cases(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test check_hallucination handling dict dtypes/ranks, length mismatches, and rank comparisons.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_snap = {
        "categories": {
            "all": [
                {
                    "api_path": "torch.test_op",
                    "name": "test_op",
                    "params": [
                        {"name": "x", "dtypes": ["float32"], "rank": 2},
                        {"name": "y", "dtypes": ["float32"], "rank": ">=2"},
                        {"name": "z", "dtypes": None, "rank": "unknown_rank_format"},
                        {"name": "unconstrained", "dtypes": None, "rank": None},
                    ],
                },
                {
                    "api_path": "torch.linalg.inv",
                    "name": "inv",
                    "params": [
                        {"name": "a", "dtypes": None, "rank": ">=2"},
                    ],
                },
            ]
        }
    }
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_snap,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        return_value=None,
    )

    # 1. Dict arg_dtypes (line 611), list arg_dtypes exceeding params (branch 615->614)
    # kwarg_ranks (line 620), dict arg_ranks (line 622), list arg_ranks exceeding params (branch 626->625)
    # kwarg_values containing dtype keyword when already passed (branch 639->630) and not passed (line 640)
    # exact rank match (branch 686->663), min rank match (branch 688->663)
    # non-int non->= rank (branch 686->663)
    # unconstrained param without allowed dtypes (branch 673->679)
    res_valid = check_hallucination(
        framework="torch",
        api_path="torch.test_op",
        kwargs=["x", "y", "z", "unconstrained"],
        kwarg_dtypes={"unconstrained": "float32", "dtype": "float32"},
        arg_dtypes=[
            "float32",
            "float32",
            "float32",
            "extra_ignored_dtype",
            "fifth_excess_dtype",
        ],
        kwarg_ranks={"z": 2, "unconstrained": 1},
        arg_ranks=[2, 3, 1, 99, 100],
        kwarg_values={"dtype": "float32", "unpassed_kw": "float32"},
    )
    assert not res_valid.is_hallucinated

    # Test check_rdna_instruction with modifiers (lines 979-980)
    from ml_ecosystem_snapshots.mcp_server import check_rdna_instruction

    res_rdna_mods = check_rdna_instruction("v_add_f32", modifiers=["dpp"])
    assert res_rdna_mods is not None

    # 2. Test dict arg_dtypes and dict arg_ranks directly
    res_dict_args = check_hallucination(
        framework="torch",
        api_path="torch.test_op",
        kwargs=["x", "y"],
        arg_dtypes={"x": "float32", "y": "float32"},
        arg_ranks={"x": 2, "y": 2},
    )
    assert not res_dict_args.is_hallucinated

    # 3. is_float_complex_api fallback allowed dtypes (line 672) when parameter 'a' is validated
    res_inv_valid = check_hallucination(
        framework="torch",
        api_path="torch.linalg.inv",
        kwargs=["a"],
        kwarg_dtypes={"a": "float32"},
    )
    assert not res_inv_valid.is_hallucinated

    # 4. is_float_complex_api with unexpected int dtype passed (line 697)
    res_inv_int = check_hallucination(
        framework="torch",
        api_path="torch.linalg.inv",
        kwargs=["a"],
        kwarg_dtypes={"other": "int64"},
    )
    assert res_inv_int.is_hallucinated
    assert "Floating-point or complex dtype required" in (res_inv_int.reason or "")


def test_check_mlir_op_and_stablehlo_additional_branches(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test check_mlir_op and check_stablehlo_op for traits, broadcast_in_dim, and regions.

    Args:
        mocker: Pytest mocker fixture.
    """
    # 1. Existing SameOperandsAndResultType and Elementwise traits (branches 1126->1128, 1128->1143)
    mock_mlir_snap = {
        "categories": {
            "all": [
                {
                    "api_path": "arith.muli",
                    "name": "muli",
                    "operands": [
                        {"name": "lhs", "type": "i32"},
                        {"name": "rhs", "type": "i32"},
                    ],
                    "attributes": [],
                    "traits": ["SameOperandsAndResultType", "Elementwise"],
                },
                {
                    "api_path": "stablehlo.add",
                    "name": "add",
                    "operands": [
                        {"name": "lhs", "type": "tensor<4xf32>"},
                        {"name": "rhs", "type": "tensor<4xf32>"},
                    ],
                    "attributes": [],
                    "traits": [],
                },
                {
                    "api_path": "stablehlo.subtract",
                    "name": "subtract",
                    "operands": [
                        {"name": "lhs", "type": "tensor<4xf32>"},
                        {"name": "rhs", "type": "tensor<4xf32>"},
                    ],
                    "attributes": [],
                    "traits": ["SameOperandsAndResultType", "Elementwise"],
                },
                {
                    "api_path": "stablehlo.broadcast_in_dim",
                    "name": "broadcast_in_dim",
                    "operands": [{"name": "operand", "type": "tensor<4xf32>"}],
                    "attributes": [{"name": "broadcast_dimensions", "type": "array"}],
                    "traits": [],
                },
                {
                    "api_path": "stablehlo.reduce",
                    "name": "reduce",
                    "operands": [
                        {"name": "inputs", "type": "tensor<4xf32>"},
                        {"name": "init_values", "type": "tensor<f32>"},
                    ],
                    "attributes": [{"name": "dimensions", "type": "array"}],
                    "traits": [],
                },
            ]
        }
    }
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_mlir_snap,
    )
    res_existing_traits = check_mlir_op(
        op_name="arith.muli",
        operands_count=2,
        operand_types=["i32", "i32"],
        result_types=["i32"],
    )
    assert res_existing_traits.is_valid

    # 2. stablehlo.add sets traits (lines 1137-1140)
    res_shlo_add = check_mlir_op(
        op_name="stablehlo.add",
        operands_count=2,
        operand_types=["tensor<4xf32>", "tensor<4xf32>"],
        result_types=["tensor<4xf32>"],
    )
    assert res_shlo_add.is_valid

    # stablehlo.subtract already has traits (branches 1137->1139, 1139->1143)
    res_shlo_sub = check_mlir_op(
        op_name="stablehlo.subtract",
        operands_count=2,
        operand_types=["tensor<4xf32>", "tensor<4xf32>"],
        result_types=["tensor<4xf32>"],
    )
    assert res_shlo_sub.is_valid

    # 3. broadcast_dimensions validation (lines 1294-1298) and non-list / missing shape fallbacks (1294->1200, 1297->1200)
    res_bcast = check_mlir_op(
        op_name="stablehlo.broadcast_in_dim",
        structured_attributes={
            "broadcast_dimensions": [0],
            "operand_shape": [4],
            "result_shape": [4, 8],
        },
    )
    assert res_bcast.is_valid

    # Non-list broadcast_dimensions (branch 1294->1200)
    res_bcast_str = check_mlir_op(
        op_name="stablehlo.broadcast_in_dim",
        structured_attributes={"broadcast_dimensions": "not_a_list"},
    )
    assert res_bcast_str.is_valid

    # Missing operand_shape (branch 1297->1200)
    res_bcast_noshape = check_mlir_op(
        op_name="stablehlo.broadcast_in_dim",
        structured_attributes={"broadcast_dimensions": [0], "operand_shape": None},
    )
    assert res_bcast_noshape.is_valid

    # 4. region validation (lines 1304-1312) and non-dict region spec fallback (branch 1305->1304)
    res_region = check_mlir_op(
        op_name="stablehlo.reduce",
        regions={
            "body": {
                "block_arguments": ["tensor<f32>", "tensor<f32>"],
                "yield_types": ["tensor<f32>"],
            },
            "invalid_spec": "not_a_dict",  # branch 1305->1304
        },
    )
    assert res_region.is_valid


def test_validate_source_code_and_jsonrpc_additional_branches(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test check_code_block framework inference, AST edge cases, and JSON-RPC tool calls.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.mcp.models import (
        HallucinationCheckResult,
        IrCheckResult,
        IsaCheckResult,
    )

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.check_hallucination",
        return_value=HallucinationCheckResult(is_hallucinated=False),
    )
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.check_mlir_op",
        return_value=IrCheckResult(is_valid=True),
    )
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.check_sass_instruction",
        return_value=IsaCheckResult(is_valid=True),
    )
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.check_rdna_instruction",
        return_value=IsaCheckResult(is_valid=True),
    )
    mocker.patch(
        "ml_ecosystem_snapshots.mcp_server.check_stablehlo_op",
        return_value=IrCheckResult(is_valid=True),
    )

    # 1. Framework auto-inference in check_code_block (lines 1424-1438)
    # and AST edge cases: non-Name call target (1402->1404), call without parts (1404->1414),
    # non-constant kwarg and **kwargs (1409->1408), unknown framework (1438)
    py_code = """
x = 1 + 2
val = 10
extra_kwargs = {}
torch.abs(x, alpha=1, **extra_kwargs)
jax.numpy.abs(x)
tf.math.abs(x)
np.abs(x)
nn.Linear(10, 20)
F.relu(x)
stablehlo.constant()
custom_unknown_module.some_fn(x)
(lambda: None)()
"""
    res_py = check_code_block(py_code, framework=None)
    assert res_py.total_analyzed >= 6

    # Explicit framework (branch 1423->1440)
    res_explicit_fw = check_code_block("torch.abs(x)", framework="torch")
    assert res_explicit_fw.total_analyzed == 1

    # Unrecognized library call alone (line 1438)
    res_unrec = check_code_block("unrecognized_lib.call()", framework=None)
    assert res_unrec.total_analyzed == 0

    # 2. Code block with no function calls (branch 1419->1463)
    res_no_calls = check_code_block("x = 10\ny = 20\n", framework=None)
    assert res_no_calls.total_analyzed == 0

    # 3. Line-by-line validation covering valid branches and non-matching lines:
    # 1497->1506 (valid MLIR op), 1522->1531 (valid SASS), 1535->1465 (skipped line/label), 1541->1550 (valid RDNA)
    mixed_code = """
// Just a comment line
my_label:
%0 = arith.muli %a, %b : i32
FADD R0, R1, R2;
v_add_f32 v0, v1, v2
"""
    res_mixed = check_code_block(mixed_code, framework="mixed")
    assert res_mixed.total_analyzed >= 3
    assert res_mixed.is_valid

    # 4. JSON-RPC check_stablehlo_op dispatch (lines 1964-1973)
    req: dict[str, JsonValue] = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "tools/call",
        "params": {
            "name": "check_stablehlo_op",
            "arguments": {
                "op_name": "stablehlo.add",
                "operands_count": 2,
                "operand_types": ["tensor<2xf32>", "tensor<2xf32>"],
                "result_types": ["tensor<2xf32>"],
            },
        },
    }
    resp = handle_mcp_message(req)
    assert resp.id == 42
    assert '"is_valid": true' in raise_on_err(ensure_present(raise_on_err(ensure_present(resp.result)).content))[0].text


def test_shape_and_dtype_grounding(mocker: pytest_mock.MockerFixture) -> None:
    """Test shape broadcasting, matmul contracting dimensions, and specialized dtype validations.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_snap: dict[str, JsonValue] = {
        "categories": {
            "math": [
                {
                    "name": "add",
                    "api_path": "torch.add",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
                {
                    "name": "mm",
                    "api_path": "torch.mm",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD", "rank": 2},
                        {"name": "mat2", "kind": "POSITIONAL_OR_KEYWORD", "rank": 2},
                    ],
                },
                {
                    "name": "matmul",
                    "api_path": "torch.matmul",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
                {
                    "name": "bitwise_and",
                    "api_path": "torch.bitwise_and",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
                {
                    "name": "quantize_per_tensor",
                    "api_path": "torch.quantize_per_tensor",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "scale", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "zero_point", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "dtype", "kind": "KEYWORD_ONLY"},
                    ],
                },
            ]
        }
    }
    from ml_ecosystem_snapshots.index import lookup_symbol

    orig_get_framework_snapshot = get_framework_snapshot
    orig_lookup_symbol = lookup_symbol

    def mock_get_snap(framework: str, version: str | None = None) -> dict[str, JsonValue]:
        """Return mock snapshot for torch, otherwise delegate to original getter.

        Args:
            framework: Target framework identifier.
            version: Optional version string.

        Returns:
            Framework snapshot dictionary.
        """
        if framework == "torch":
            return mock_snap
        return orig_get_framework_snapshot(framework, version)

    def mock_lookup(framework: str, api_path: str, version: str | None = None) -> IndexedSymbolRecord | None:
        """Mock lookup_symbol returning None for torch.

        Args:
            framework: Target framework identifier.
            api_path: Target API path.
            version: Optional version string.

        Returns:
            Optional symbol dictionary.
        """
        if framework == "torch":
            return None
        return orig_lookup_symbol(framework, api_path, version=version)

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        side_effect=mock_get_snap,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        side_effect=mock_lookup,
    )

    # 1. Elementwise broadcasting
    res_add_valid = check_hallucination("torch", "torch.add", arg_shapes=[[2, 3], [1, 3]])
    assert res_add_valid.is_hallucinated is False

    res_add_invalid = check_hallucination("torch", "torch.add", arg_shapes=[[2, 3], [3, 2]])
    assert res_add_invalid.is_hallucinated is True
    assert "Broadcasting error" in res_add_invalid.reason

    # 2. Matmul strict 2D and dimension mismatch
    res_mm_valid = check_hallucination("torch", "torch.mm", arg_shapes=[[2, 3], [3, 4]])
    assert res_mm_valid.is_hallucinated is False

    res_mm_3d = check_hallucination("torch", "torch.mm", arg_shapes=[[2, 3, 4], [2, 4, 5]])
    assert res_mm_3d.is_hallucinated is True
    assert "Strict 2D" in res_mm_3d.reason

    res_matmul_k_err = check_hallucination("torch", "torch.matmul", arg_shapes=[[2, 3], [4, 5]])
    assert res_matmul_k_err.is_hallucinated is True
    assert "contracting dimension mismatch" in res_matmul_k_err.reason

    # 3. Logical/bitwise float dtype rejection
    res_bitwise = check_hallucination("torch", "torch.bitwise_and", arg_dtypes=["float32", "float32"])
    assert res_bitwise.is_hallucinated is True
    assert "require integer or boolean" in res_bitwise.reason

    # 4. Quantization low-precision constraint
    res_quant = check_hallucination("torch", "torch.quantize_per_tensor", kwarg_values={"dtype": "float32"})
    assert res_quant.is_hallucinated is True
    assert "not a valid quantization dtype" in res_quant.reason


def test_stablehlo_rank_and_conv_validation() -> None:
    """Test check_mlir_op with inferred operand ranks for DotDimensionNumbersAttr and ConvDimensionNumbersAttr."""
    # DotDimensionNumbersAttr with contracting dim exceeding rank
    dot_attrs: dict[str, JsonValue] = {
        "dot_dimension_numbers": {
            "lhs_batch_dimensions": [],
            "rhs_batch_dimensions": [],
            "lhs_contracting_dimensions": [5],
            "rhs_contracting_dimensions": [0],
        }
    }
    res_dot = check_mlir_op(
        "stablehlo.dot_general",
        operand_types=["tensor<2x3xf32>", "tensor<3x4xf32>"],
        structured_attributes=dot_attrs,
    )
    assert res_dot.is_valid is False
    assert any("is out of bounds for rank 2" in err for err in res_dot.errors)

    # ConvDimensionNumbersAttr with spatial dimension mismatch
    conv_attrs: dict[str, JsonValue] = {
        "dimension_numbers": {
            "input_batch_dimension": 0,
            "input_feature_dimension": 1,
            "input_spatial_dimensions": [2, 3],
            "kernel_input_feature_dimension": 1,
            "kernel_output_feature_dimension": 0,
            "kernel_spatial_dimensions": [2, 3, 4],
            "output_batch_dimension": 0,
            "output_feature_dimension": 1,
            "output_spatial_dimensions": [2, 3],
        }
    }
    res_conv = check_mlir_op(
        "stablehlo.convolution",
        operand_types=["tensor<1x3x224x224xf32>", "tensor<64x3x7x7x7xf32>"],
        structured_attributes=conv_attrs,
    )
    assert res_conv.is_valid is False
    assert any("Spatial dimensions count mismatch" in err for err in res_conv.errors)


def test_explain_anti_pattern_tool(mocker: pytest_mock.MockerFixture) -> None:
    """Test explain_anti_pattern tool with known cross-framework patterns and unknown fallbacks.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.mcp_server import explain_anti_pattern

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.get_api_signature",
        return_value={"params": [{"name": "input"}, {"name": "dim"}]},
    )

    # 1. PyTorch axis -> dim
    res_axis = explain_anti_pattern("torch", "torch.sum", "axis")
    assert res_axis.is_known_anti_pattern is True
    assert res_axis.canonical_argument == "dim"
    assert "dim" in res_axis.explanation

    # 2. PyTorch keepdims -> keepdim
    res_keepdims = explain_anti_pattern("torch", "torch.sum", "keepdims")
    assert res_keepdims.is_known_anti_pattern is True
    assert res_keepdims.canonical_argument == "keepdim"

    # 3. JAX dim -> axis
    res_jax = explain_anti_pattern("jax", "jax.numpy.sum", "dim")
    assert res_jax.is_known_anti_pattern is True
    assert res_jax.canonical_argument == "axis"

    # 4. TensorFlow keepdim -> keepdims
    res_tf = explain_anti_pattern("tensorflow", "tf.reduce_sum", "keepdim")
    assert res_tf.is_known_anti_pattern is True
    assert res_tf.canonical_argument == "keepdims"

    # PyTorch inplace migration
    res_inp = explain_anti_pattern("torch", "torch.relu", "inplace")
    assert res_inp.is_known_anti_pattern is True
    assert "underscore" in res_inp.explanation

    # JAX PRNG key and rng migration
    res_key = explain_anti_pattern("jax", "jax.random.normal", "key")
    assert res_key.is_known_anti_pattern is True
    assert "PRNGKey" in res_key.explanation

    res_rng = explain_anti_pattern("jax", "jax.random.normal", "rng")
    assert res_rng.is_known_anti_pattern is True
    assert res_rng.canonical_argument == "key"

    # 5. Unknown argument fallback
    res_unknown = explain_anti_pattern("torch", "torch.sum", "unrecognized_kwarg")
    assert res_unknown.is_known_anti_pattern is False
    assert res_unknown.canonical_argument is None
    assert "not recognized" in res_unknown.explanation

    # 6. MCP message dispatch
    msg: dict[str, JsonValue] = {
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": {
            "name": "explain_anti_pattern",
            "arguments": {
                "framework": "torch",
                "api_path": "torch.sum",
                "hallucinated_argument": "axis",
            },
        },
    }
    resp = handle_mcp_message(msg)
    assert resp.id == 101
    assert resp.result is not None
    assert (
        '"canonical_argument": "dim"'
        in raise_on_err(ensure_present(raise_on_err(ensure_present(resp.result)).content))[0].text
    )


def test_mcp_edge_error_handling(mocker: pytest_mock.MockerFixture) -> None:
    """Test MCP server edge branches for hallucination checks, anti-patterns, and MLIR ops.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_snap: dict[str, JsonValue] = {
        "categories": {
            "math": [
                {
                    "name": "add",
                    "api_path": "torch.add",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
                {
                    "name": "bitwise_and",
                    "api_path": "torch.bitwise_and",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
                {
                    "name": "quantize_per_tensor",
                    "api_path": "torch.quantize_per_tensor",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "scale", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "zero_point", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "dtype", "kind": "KEYWORD_ONLY"},
                    ],
                },
            ]
        }
    }
    from ml_ecosystem_snapshots.index import lookup_symbol

    orig_get_framework_snapshot = get_framework_snapshot
    orig_lookup_symbol = lookup_symbol

    def mock_get_snap(framework: str, version: str | None = None) -> dict[str, JsonValue]:
        """Return mock snapshot for torch, otherwise delegate to original getter.

        Args:
            framework: Target framework identifier.
            version: Optional version string.

        Returns:
            Framework snapshot dictionary.
        """
        if framework == "torch":
            return mock_snap
        return orig_get_framework_snapshot(framework, version)

    def mock_lookup(framework: str, api_path: str, version: str | None = None) -> IndexedSymbolRecord | None:
        """Mock lookup_symbol returning None for torch.

        Args:
            framework: Target framework identifier.
            api_path: Target API path.
            version: Optional version string.

        Returns:
            Optional symbol dictionary.
        """
        if framework == "torch":
            return None
        return orig_lookup_symbol(framework, api_path, version=version)

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        side_effect=mock_get_snap,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        side_effect=mock_lookup,
    )
    from ml_ecosystem_snapshots.mcp_server import explain_anti_pattern

    # 1. explain_anti_pattern with unknown framework and API (sig is None)
    res_none_sig = explain_anti_pattern("nonexistent_fw", "nonexistent.op", "bad_arg")
    assert res_none_sig.is_known_anti_pattern is False
    assert res_none_sig.canonical_params == ()

    # 2. check_hallucination: logical/bitwise op with non-float dtype followed by float dtype (714->713)
    res_dup_dtype = check_hallucination(
        framework="torch",
        api_path="torch.bitwise_and",
        kwarg_dtypes={"input": "int32", "other": "float32"},
    )
    assert res_dup_dtype.is_hallucinated is True
    assert "Dtype 'float32' is not supported" in res_dup_dtype.reason

    # 3. check_hallucination: quantization op without "dtype" and with valid "dtype" (735->741)
    res_quant_no_dt = check_hallucination(
        framework="torch",
        api_path="torch.quantize_per_tensor",
        kwarg_dtypes={"scale": "float32"},
    )
    assert res_quant_no_dt.api_exists is True
    res_quant_valid_dt = check_hallucination(
        framework="torch",
        api_path="torch.quantize_per_tensor",
        kwarg_dtypes={"dtype": "torch.qint8"},
    )
    assert res_quant_valid_dt.is_hallucinated is False

    # 4. check_hallucination: kwarg_shapes and extra arg_shapes
    res_shapes = check_hallucination(
        framework="torch",
        api_path="torch.add",
        kwarg_shapes={"input": [2, 2]},
        arg_shapes=[[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
    )
    assert res_shapes.is_hallucinated is False

    # 5. check_mlir_op: dot with non-tensor operand types
    res_dot_nontensor = check_mlir_op(
        op_name="stablehlo.dot_general",
        structured_attributes={
            "dot_dimension_numbers": {
                "lhs_batch_dimensions": [0],
                "rhs_batch_dimensions": [0],
                "lhs_contracting_dimensions": [1],
                "rhs_contracting_dimensions": [1],
            }
        },
        operand_types=["i32", "i32"],
    )
    assert res_dot_nontensor.is_valid is True

    # 6. check_mlir_op: conv with non-tensor operand types and valid result_types
    conv_attr: dict[str, JsonValue] = {
        "input_batch_dimension": 0,
        "input_feature_dimension": 1,
        "input_spatial_dimensions": [2, 3],
        "kernel_input_feature_dimension": 1,
        "kernel_output_feature_dimension": 0,
        "kernel_spatial_dimensions": [2, 3],
        "output_batch_dimension": 0,
        "output_feature_dimension": 1,
        "output_spatial_dimensions": [2, 3],
    }
    res_conv_tensor_res = check_mlir_op(
        op_name="stablehlo.convolution",
        structured_attributes={"dimension_numbers": conv_attr},
        operand_types=["i32", "i32"],
        result_types=["tensor<1x16x32x32xf32>"],
    )
    assert res_conv_tensor_res.is_valid is True

    # 7. check_mlir_op: conv with non-tensor result_types
    res_conv_nontensor_res = check_mlir_op(
        op_name="stablehlo.convolution",
        structured_attributes={"dimension_numbers": conv_attr},
        operand_types=["tensor<1x16x32x32xf32>", "tensor<16x16x3x3xf32>"],
        result_types=["i32"],
    )
    assert res_conv_nontensor_res.is_valid is True


def test_get_framework_snapshot_extraction_exception(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test get_framework_snapshot fallback to empty dict when runtime extraction raises exception.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.mcp_server import (
        DEFAULT_SNAPSHOT_REPOSITORY,
        get_framework_snapshot,
    )

    DEFAULT_SNAPSHOT_REPOSITORY.clear()
    mock_extract = mocker.MagicMock(side_effect=RuntimeError("extraction failure"))
    mocker.patch("ml_ecosystem_snapshots.mcp.cache.extract_snapshot", mock_extract)
    mocker.patch("ml_ecosystem_snapshots.mcp.cache.is_offline_mode", return_value=False)

    res = get_framework_snapshot("torch")
    assert res == {"categories": {}}


def test_check_sass_fp4_microscopic_scaling_architecture_gating() -> None:
    """Test check_sass_instruction architecture gating for FP4/FP6/microscopic scaling mnemonics."""
    from ml_ecosystem_snapshots.mcp_server import check_sass_instruction

    # sm_90 target architecture should fail for FP4 instruction
    res_sm90 = check_sass_instruction("MMA_SCALE_FP4", sm_arch="sm_90")
    assert res_sm90.is_valid is False
    assert any("Microscopic scaling and FP4/FP6 instructions" in err for err in res_sm90.errors)

    # sm_100 target architecture should succeed
    res_sm100 = check_sass_instruction("MMA_SCALE_FP4", sm_arch="sm_100")
    assert res_sm100.is_valid is True


def test_translate_concept_arguments_direct_schema_key() -> None:
    """Test translate_concept_arguments when concept name directly matches a parameter translation schema key."""
    from ml_ecosystem_snapshots.mcp_server import translate_concept_arguments

    res = translate_concept_arguments("matmul", "torch", "numpy", {"dim": 0})
    assert res.concept == "matmul"
    assert res.source_framework == "torch"
    assert res.target_framework == "numpy"

    res_dot = translate_concept_arguments("dot", "torch", "numpy", {"dim": 0})
    assert res_dot.concept == "dot"
    assert res_dot.source_framework == "torch"
    assert res_dot.target_framework == "numpy"


def test_check_code_block_import_tracking(mocker: pytest_mock.MockerFixture) -> None:
    """Test check_code_block tracks import and from...import statements to resolve canonical API paths.

    Args:
        mocker: Pytest mocker fixture.
    """
    mock_torch = {
        "categories": {
            "math": [
                {
                    "name": "add",
                    "api_path": "torch.add",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "other", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "alpha", "kind": "KEYWORD_ONLY"},
                    ],
                },
                {
                    "name": "cross_entropy",
                    "api_path": "torch.nn.functional.cross_entropy",
                    "params": [
                        {"name": "input", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "target", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "reduction", "kind": "KEYWORD_ONLY"},
                    ],
                },
            ]
        }
    }
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_torch,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.index.lookup_symbol",
        return_value=None,
    )

    code = """
from torch import add
from torch.nn import functional as F
import torch as th

# 1. Direct call from import: valid
res1 = add(x, y, alpha=1)

# 2. Direct call from import: hallucinated kwarg 'axis' instead of dim
res2 = add(x, y, axis=0)

# 3. Aliased module call: valid
res3 = F.cross_entropy(logits, targets, reduction='mean')

# 4. Aliased module call: hallucinated kwarg 'axis'
res4 = F.cross_entropy(logits, targets, axis=1)

# 5. Aliased package call
res5 = th.add(x, y, invalid_kw=123)
"""
    rep = check_code_block(code)
    assert rep.total_analyzed == 5
    assert rep.hallucinations_detected == 3
    assert rep.is_valid is False
    hallucinated_lines = [f.line for f in rep.findings]
    assert len(hallucinated_lines) == 3


def test_check_hallucination_known_enums_without_allowed_values(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test check_hallucination flags invalid values using known_enums when parameter lacks allowed_values (line 777).

    Args:
        mocker: Pytest mocker fixture.

    Returns:
        None.
    """
    from ml_ecosystem_snapshots.mcp_server import check_hallucination

    mocker.patch(
        "ml_ecosystem_snapshots.mcp.tools.hallucination.get_api_signature",
        return_value={
            "name": "custom_op",
            "api_path": "custom.custom_op",
            "params": [{"name": "reduction", "kind": "KEYWORD_ONLY"}],
        },
    )
    mocker.patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value={"categories": {"ops": []}},
    )

    res = check_hallucination(
        "custom",
        "custom.custom_op",
        kwarg_values={"reduction": "invalid_reduction_mode"},
    )
    assert res.is_hallucinated is True
    assert "Invalid enum value 'invalid_reduction_mode' for parameter 'reduction'" in res.reason


def test_run_mcp_server_parse_error() -> None:
    """Test run_mcp_server handles malformed JSON input and returns JSON-RPC parse error."""
    import io

    from ml_ecosystem_snapshots.mcp_server import run_mcp_server

    in_stream = io.StringIO("not-valid-json\n")
    out_stream = io.StringIO()

    run_mcp_server(input_stream=in_stream, output_stream=out_stream)
    output = out_stream.getvalue().strip()
    assert output
    resp = json.loads(output)
    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] is None
    assert resp["error"]["code"] == -32700
    assert "Parse error" in resp["error"]["message"]


def test_get_framework_snapshot_corrupt_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test get_framework_snapshot logs a diagnostic and returns clean empty categories on corrupt JSON.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
        caplog: Pytest log capture fixture.
    """
    import logging

    from ml_ecosystem_snapshots.mcp_server import (
        DEFAULT_SNAPSHOT_REPOSITORY,
        get_framework_snapshot,
    )

    DEFAULT_SNAPSHOT_REPOSITORY.clear()
    custom_dir = tmp_path / "custom_snaps"
    custom_dir.mkdir()
    corrupt_file = custom_dir / "corruptfw_v1.0.json"
    corrupt_file.write_text("{corrupted json content", encoding="utf-8")

    monkeypatch.setenv("ML_SNAPSHOTS_PATH", str(custom_dir))
    with caplog.at_level(logging.DEBUG, logger="ml_ecosystem_snapshots.mcp.cache"):
        snap = get_framework_snapshot("corruptfw", version="1.0")
    assert snap == {"categories": {}}
    assert snap.get("_snapshot_source") != "custom_path"
    assert any("corruptfw_v1.0.json" in rec.message for rec in caplog.records)


def test_get_framework_snapshot_list_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test get_framework_snapshot loading a list format JSON file.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    import json

    from ml_ecosystem_snapshots.mcp_server import (
        DEFAULT_SNAPSHOT_REPOSITORY,
        get_framework_snapshot,
    )

    DEFAULT_SNAPSHOT_REPOSITORY.clear()
    custom_dir = tmp_path / "list_snaps"
    custom_dir.mkdir()
    list_file = custom_dir / "customlist_v1.0.json"
    with open(list_file, "w", encoding="utf-8") as f:
        json.dump([{"name": "list_op", "api_path": "customlist.list_op"}], f)

    monkeypatch.setenv("ML_SNAPSHOTS_PATH", str(custom_dir))
    snap = get_framework_snapshot("customlist", version="1.0")
    assert "categories" in snap
    cats = snap["categories"]
    assert isinstance(cats, dict)
    assert "UTIL" in cats
    util_list = cats["UTIL"]
    assert isinstance(util_list, list)
    first_item = util_list[0]
    assert isinstance(first_item, dict)
    assert first_item["name"] == "list_op"

    DEFAULT_SNAPSHOT_REPOSITORY.clear()
    ops_file = custom_dir / "customops_v1.0.json"
    with open(ops_file, "w", encoding="utf-8") as f:
        json.dump({"operations": [{"name": "op1", "api_path": "customops.op1"}]}, f)

    snap_ops = get_framework_snapshot("customops", version="1.0")
    assert "categories" in snap_ops
    cats_ops = snap_ops["categories"]
    assert isinstance(cats_ops, dict)
    assert "UTIL" in cats_ops
    util_ops = cats_ops["UTIL"]
    assert isinstance(util_ops, list)
    first_op = util_ops[0]
    assert isinstance(first_op, dict)
    assert first_op["name"] == "op1"


def test_mcp_server_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test fallback when importing api in mcp_server raises ImportError.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    import importlib
    import sys

    import ml_ecosystem_snapshots.mcp_server as mcp_mod

    monkeypatch.setitem(sys.modules, "ml_ecosystem_snapshots.api", None)
    try:
        importlib.reload(mcp_mod)
        assert mcp_mod.FRAMEWORK_COLLECTORS == {}
        assert mcp_mod.extract_snapshot is None
        assert len(mcp_mod.DEFAULT_CONCEPT_MAP) > 0
    finally:
        monkeypatch.undo()
        importlib.reload(mcp_mod)
        assert mcp_mod.extract_snapshot is not None


def test_extended_dtypes_normalization() -> None:
    """Test normalization of newly introduced quantized, sub-byte, and generic dtypes."""
    from ml_ecosystem_snapshots.compliance import (
        estimate_tensor_memory_bytes,
        get_dtype_bitwidth,
        validate_dtype_for_op,
    )
    from ml_ecosystem_snapshots.mcp_server import normalize_dtype_name

    # Quantized types
    assert normalize_dtype_name("torch.qint8") == "qint8"
    assert normalize_dtype_name("torch.quint8") == "quint8"
    assert normalize_dtype_name("torch.qint4x2") == "qint4"

    # FP8 and sub-byte
    assert normalize_dtype_name("torch.float8_e4m3fn") == "float8_e4m3fn"
    assert normalize_dtype_name("float8_e4m3b11fnuz") == "float8_e4m3b11fnuz"
    assert normalize_dtype_name("int4") == "int4"
    assert normalize_dtype_name("int2") == "int2"

    # Generic types
    assert normalize_dtype_name("np.str_") == "string"
    assert normalize_dtype_name("np.object_") == "object"
    assert normalize_dtype_name("str") == "string"

    # Bitwidths
    assert get_dtype_bitwidth("qint8") == Ok(8)
    assert get_dtype_bitwidth("qint4") == Ok(4)
    assert get_dtype_bitwidth("int2") == Ok(2)
    assert get_dtype_bitwidth("float8_e4m3b11fnuz") == Ok(8)
    assert get_dtype_bitwidth("float32") == Ok(32)

    # Memory estimation
    assert estimate_tensor_memory_bytes([2, 4], "int4") == Ok(4.0)
    assert estimate_tensor_memory_bytes([10], "int2") == Ok(2.5)
    assert estimate_tensor_memory_bytes([10], "float32") == Ok(40.0)

    # Operator dtype validation
    res_sin = validate_dtype_for_op("sin", "float32")
    assert isinstance(res_sin, Ok)

    res_q = validate_dtype_for_op("sin", "qint8")
    assert isinstance(res_q, Err)
    assert "not supported for transcendental" in res_q.error

    res_c = validate_dtype_for_op("cholesky", "int32")
    assert isinstance(res_c, Err)
    assert "not supported for transcendental" in res_c.error

    res_b = validate_dtype_for_op("bitwise_and", "int32")
    assert isinstance(res_b, Ok)


def testmatches_rank_constraint_variants() -> None:
    """Test matches_rank_constraint for int, ==, >=, D suffix, digits, and unknown strings."""
    from ml_ecosystem_snapshots.mcp_server import matches_rank_constraint

    assert matches_rank_constraint(2, 2) is True
    assert matches_rank_constraint(3, 2) is False

    assert matches_rank_constraint(2, "==2") is True
    assert matches_rank_constraint(3, "==2") is False

    assert matches_rank_constraint(3, ">=2") is True
    assert matches_rank_constraint(1, ">=2") is False

    assert matches_rank_constraint(2, "2D") is True
    assert matches_rank_constraint(1, "2D") is False

    assert matches_rank_constraint(2, "2") is True
    assert matches_rank_constraint(1, "2") is False

    assert matches_rank_constraint(2, "unknown_constraint") is True


def test_check_hallucination_non_int_rank() -> None:
    """Test check_hallucination handles non-integer passed rank gracefully."""
    from unittest.mock import patch

    from ml_ecosystem_snapshots.mcp_server import check_hallucination

    mock_snap = {
        "categories": {
            "all": [
                {
                    "api_path": "torch.mm",
                    "params": [{"name": "input", "kind": "POSITIONAL_OR_KEYWORD", "rank": 2}],
                }
            ]
        }
    }
    with patch(
        "ml_ecosystem_snapshots.mcp.cache.get_framework_snapshot",
        return_value=mock_snap,
    ):
        res = check_hallucination("torch", "torch.mm", kwarg_ranks={"input": "non_int_val"})
        assert res.api_exists is True
        assert res.is_hallucinated is False


def test_all_14_mcp_tools_dispatch() -> None:
    """Test JSON-RPC 2.0 tools/call dispatch for all 14 newly registered check tools."""
    from ml_ecosystem_snapshots.mcp_server import handle_mcp_message

    # Ensure all 29 tools are in tools/list
    tools_list_msg: dict[str, JsonValue] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    resp_list = handle_mcp_message(tools_list_msg)
    tool_names = {t["name"] for t in raise_on_err(ensure_present(raise_on_err(ensure_present(resp_list.result)).tools))}
    assert len(tool_names) == 29

    # Test tools/call dispatch for all domain check tools
    test_calls: list[tuple[str, dict[str, JsonValue]]] = [
        ("check_wgsl_op", {"op_name": "workgroupBarrier"}),
        ("check_onnx_op", {"op_name": "MatMul"}),
        ("check_metal_op", {"op_name": "threadgroup_barrier"}),
        ("check_wasm_instruction", {"mnemonic": "f32x4.add"}),
        ("check_webgl_op", {"op_name": "texture"}),
        ("check_cpp_op", {"op_name": "clamp"}),
        ("check_array_api_op", {"op_name": "matmul"}),
        ("check_scipy_op", {"op_name": "erf"}),
        ("check_torchvision_op", {"op_name": "nms"}),
        ("check_torchaudio_op", {"op_name": "spectrogram"}),
        ("check_safetensors_op", {"op_name": "load_file"}),
        ("check_aten_op", {"op_name": "add"}),
        ("check_nccl_op", {"op_name": "all_reduce"}),
        ("check_flash_attention_op", {"op_name": "flash_attn_func"}),
        ("check_chex_op", {"op_name": "assert_shape"}),
        ("check_grain_op", {"op_name": "DataLoader"}),
        ("check_orbax_op", {"op_name": "CheckpointManager"}),
        ("check_optax_op", {"op_name": "adam"}),
    ]

    for tool_name, args in test_calls:
        msg: dict[str, JsonValue] = {
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": args,
            },
        }
        resp = handle_mcp_message(msg)
        assert resp.jsonrpc == "2.0"
        assert resp.result is not None and resp.result.content is not None, f"Failed on tool: {tool_name}"
        content = resp.result.content
        assert len(content) > 0
        parsed_res = json.loads(content[0].text)
        assert "is_valid" in parsed_res or "op_exists" in parsed_res


def test_injectable_snapshot_repository_across_mcp_tools(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Verify explicit SnapshotRepository injection across MCP tool functions and resolve_snapshot.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.mcp.cache import SnapshotRepository, resolve_snapshot

    mocker.patch("ml_ecosystem_snapshots.index.lookup_symbol", return_value=None)
    repo = SnapshotRepository(backing_store={})
    repo.preload(
        "custom_injected_fw",
        {
            "categories": {
                "ops": [
                    {
                        "name": "injected_op",
                        "api_path": "custom_injected_fw.injected_op",
                        "params": [{"name": "alpha", "kind": "POSITIONAL_OR_KEYWORD"}],
                    }
                ]
            }
        },
    )

    sig = get_api_signature(
        "custom_injected_fw",
        "custom_injected_fw.injected_op",
        repository=repo,
    )
    assert sig is not None
    assert sig["name"] == "injected_op"

    res = check_hallucination(
        "custom_injected_fw",
        "custom_injected_fw.injected_op",
        kwargs=["alpha"],
        repository=repo,
    )
    assert res.is_hallucinated is False

    snap_bundled = resolve_snapshot("amd_rdna", prefer_bundled=True)
    assert "categories" in snap_bundled
    snap_ver = resolve_snapshot("amd_rdna", version="3.5")
    assert "categories" in snap_ver

    from ml_ecosystem_snapshots.mcp.registry import dispatch_tool_call

    constrained_repo = SnapshotRepository(
        backing_store={
            "torch": {
                "categories": {
                    "math": [
                        {
                            "name": "matmul",
                            "api_path": "torch.matmul",
                            "kind": "function",
                            "params": [
                                {
                                    "name": "input",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                    "allowed_dtypes": ["float32"],
                                    "rank_constraint": "2",
                                    "shape_spec": "[M, K]",
                                },
                                {
                                    "name": "other",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                    "allowed_dtypes": ["float32"],
                                    "rank_constraint": "2",
                                    "shape_spec": "[K, N]",
                                },
                            ],
                        }
                    ]
                }
            }
        }
    )
    tool_res = dispatch_tool_call(
        1,
        "check_hallucination",
        {
            "framework": "torch",
            "api_path": "torch.matmul",
            "args_count": 2,
            "arg_dtypes": {"input": "float32"},
            "kwarg_dtypes": ["float32", "float32"],
            "arg_ranks": [2, "2"],
            "kwarg_ranks": {"input": 2, "other": "2"},
            "arg_shapes": [[4, 8], [8, "N"], "ignored"],
            "kwarg_shapes": {"input": [4, 8], "other": [8, "N"], "ignored": "scalar"},
        },
        repository=constrained_repo,
    )
    assert tool_res.error is None

    tool_res_rank_dict = dispatch_tool_call(
        2,
        "check_hallucination",
        {
            "framework": "torch",
            "api_path": "torch.matmul",
            "args_count": 2,
            "arg_ranks": {"input": 2, "other": "2"},
        },
        repository=constrained_repo,
    )
    assert tool_res_rank_dict.error is None


def test_mcp_server_main_entrypoint(mocker: pytest_mock.MockerFixture) -> None:
    """Test executing `ml_ecosystem_snapshots.mcp_server` as `__main__` starts the stdio loop.

    Args:
        mocker: Pytest mocker fixture.
    """
    import importlib.util
    import runpy

    spec = importlib.util.find_spec("ml_ecosystem_snapshots.mcp_server")
    assert spec is not None and spec.origin is not None
    mock_loop = mocker.patch("ml_ecosystem_snapshots.mcp.protocol.run_stdio_loop")
    ns = runpy.run_path(spec.origin, run_name="__main__")
    assert "run_mcp_server" in ns
    mock_loop.assert_called_once()
