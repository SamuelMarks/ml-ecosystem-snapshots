"""Unit tests for Wave 01 ODL YAML repository and zero-dependency pure-Python YAML codec."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from ml_switcheroo_types.odl_schema import OperationDataModel
from ml_switcheroo_types.typeclasses.outcome import Err, Ok

from ml_ecosystem_snapshots import odl
from ml_ecosystem_snapshots.models import JsonValue
from ml_ecosystem_snapshots.odl import (
    dump_odl_yaml_str,
    get_odl_operations_dir,
    get_odl_root_dir,
    load_all_odl_operations,
    load_odl_operation,
    load_odl_pending_standards,
    load_odl_quarantine,
    parse_odl_yaml_str,
    write_odl_operation_yaml,
)
from ml_ecosystem_snapshots.odl._yaml_codec import split_yaml_key_value, unquote_yaml_key


def test_yaml_codec_scalars_and_quoting() -> None:
    """Verify `_yaml_codec` scalar parsing, single/double quoted keys, floats, and error branches."""
    assert parse_odl_yaml_str("") == Ok({})
    assert parse_odl_yaml_str("# comment only\n---\n...\n") == Ok({})
    assert parse_odl_yaml_str("42") == Ok(42)
    assert parse_odl_yaml_str("'single ''quoted'''") == Ok("single 'quoted'")
    assert parse_odl_yaml_str('"double \\"quoted\\""') == Ok('double "quoted"')
    assert isinstance(parse_odl_yaml_str("\tleading_tab: 1"), Err)
    assert isinstance(parse_odl_yaml_str('"unterminated\\uZZZZ"'), Err)

    scalars_doc = "\n".join(
        [
            "empty_list: []",
            "empty_dict: {}",
            "n1: null",
            "n2: ~",
            "b_true: true",
            "b_false: false",
            "pos_inf: .inf",
            "neg_inf: -.inf",
            "nan_val: .nan",
            "flt: 1.25e-3",
            "yaml11_str: 1e-8",
            "dotted_str: 1.2.3",
            "'sq''key': 1",
            '"dq\\"key": 2',
        ]
    )
    res = parse_odl_yaml_str(scalars_doc)
    assert isinstance(res, Ok)
    val = res.value
    assert isinstance(val, dict)
    assert val["empty_list"] == []
    assert val["empty_dict"] == {}
    assert val["n1"] is None
    assert val["n2"] is None
    assert val["b_true"] is True
    assert val["b_false"] is False
    assert val["pos_inf"] == float("inf")
    assert val["neg_inf"] == float("-inf")
    assert isinstance(val["nan_val"], float) and math.isnan(val["nan_val"])
    assert val["flt"] == 0.00125
    assert val["yaml11_str"] == "1e-8"
    assert val["dotted_str"] == "1.2.3"
    assert val["sq'key"] == 1
    assert val['dq"key'] == 2


def test_yaml_codec_key_split_and_unquote_edge_cases() -> None:
    """Verify `split_yaml_key_value` and `unquote_yaml_key` malformed quote branches."""
    assert split_yaml_key_value("'unterminated") == ("", "", False)
    assert split_yaml_key_value("'no_colon' extra") == ("", "", False)
    assert split_yaml_key_value('"unterminated') == ("", "", False)
    assert split_yaml_key_value('"no_colon" extra') == ("", "", False)
    assert isinstance(unquote_yaml_key('"\\uZZZZ"', 1), Err)


def test_yaml_codec_sequences_mappings_and_errors() -> None:
    """Verify nested block sequences, inline mapping sequence items, and syntax error branches."""
    complex_doc = "\n".join(
        [
            "items:",
            "-",
            "-",
            "  nested_k: 10",
            "- plain_scalar",
            "- inline_k: inline_v",
            "  sibling_k: 20",
            "- subblock_k:",
            "    deep_k: true",
            "- subseq_k:",
            "    - a",
            "    - b",
            "- empty_k:",
            "root_empty_key:",
            "compact_seq:",
            "- 1",
            "- 2",
            "trailing_null_item:",
            "-",
        ]
    )
    res = parse_odl_yaml_str(complex_doc)
    assert isinstance(res, Ok)
    assert isinstance(res.value, dict)
    items = res.value["items"]
    assert isinstance(items, list)
    assert items[0] is None
    assert items[1] == {"nested_k": 10}
    assert items[2] == "plain_scalar"
    assert items[3] == {"inline_k": "inline_v", "sibling_k": 20}
    assert items[4] == {"subblock_k": {"deep_k": True}}
    assert items[5] == {"subseq_k": ["a", "b"]}
    assert items[6] == {"empty_k": None}
    assert res.value["root_empty_key"] is None
    assert res.value["compact_seq"] == [1, 2]
    assert res.value["trailing_null_item"] == [None]

    # Sequence item where nested sequence sits at base_indent + 2
    same_indent_seq = "\n".join(
        [
            "- list_key:",
            "  - x",
        ]
    )
    seq_res = parse_odl_yaml_str(same_indent_seq)
    assert seq_res == Ok([{"list_key": ["x"]}])

    # Error branches
    assert isinstance(parse_odl_yaml_str("a: 1\n  bad_indent: 2"), Err)
    assert isinstance(parse_odl_yaml_str("a: 1\nnot_a_mapping"), Err)
    assert isinstance(parse_odl_yaml_str("  a: 1\nb: 2"), Err)
    assert isinstance(parse_odl_yaml_str("- 1\n  extra: 2"), Err)
    assert isinstance(parse_odl_yaml_str('- "\\uZZZZ"'), Err)
    assert isinstance(parse_odl_yaml_str('- "\\uZZZZ": 1'), Err)
    assert isinstance(parse_odl_yaml_str('- k: "\\uZZZZ"'), Err)
    assert isinstance(parse_odl_yaml_str("- k:\n    bad_line"), Err)
    assert isinstance(parse_odl_yaml_str('- k:\n  - "\\uZZZZ"'), Err)
    assert isinstance(parse_odl_yaml_str("- k: 1\n  bad_tail"), Err)
    assert isinstance(parse_odl_yaml_str('"\\uZZZZ": 1'), Err)
    assert isinstance(parse_odl_yaml_str('k: "\\uZZZZ"'), Err)
    assert isinstance(parse_odl_yaml_str("k:\n  bad_sub"), Err)
    assert isinstance(parse_odl_yaml_str('k:\n- "\\uZZZZ"'), Err)
    assert isinstance(parse_odl_yaml_str('- "\\uZZZZ"\n- 2'), Err)
    assert isinstance(parse_odl_yaml_str("a: 1\n- stray_item"), Err)


def test_yaml_codec_emitter_roundtrip() -> None:
    """Verify `dump_odl_yaml_str` across empty/non-empty dicts, lists, reserved words, and scalars."""
    payload: JsonValue = {
        "bare_key": "safe_token",
        "yes": "no",
        "empty_map": {},
        "non_empty_map": {"nested_k": "nested_v"},
        "empty_seq": [],
        "num": 3.5,
        "flag": False,
        "nothing": None,
        "nested_list": [
            {},
            [],
            {"inner": 1},
            "on",
        ],
    }
    dumped = dump_odl_yaml_str(payload)
    assert parse_odl_yaml_str(dumped) == Ok(payload)
    assert dump_odl_yaml_str({}) == "{}\n"
    assert dump_odl_yaml_str([]) == "[]\n"
    assert dump_odl_yaml_str("hello world") == '"hello world"\n'


def test_odl_loaders_and_writer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify `odl` directory accessors, single/all operation loaders, pending/quarantine, and writer.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory fixture.
    """
    assert get_odl_root_dir().is_dir()
    assert get_odl_operations_dir().is_dir()

    add_res = load_odl_operation("Add.yaml")
    assert isinstance(add_res, Ok)
    assert add_res.value.operation.lower() == "add"

    dt_res = load_odl_operation("DoubleTensor")
    assert isinstance(dt_res, Ok)
    assert dt_res.value.variants["paxml"] is not None
    assert dt_res.value.variants["paxml"].inject_args == {"dtype": "jnp.float64"}

    all_ops_res = load_all_odl_operations()
    assert isinstance(all_ops_res, Ok)
    assert len(all_ops_res.value) == 3290

    pend_res = load_odl_pending_standards()
    assert isinstance(pend_res, Ok)
    assert len(pend_res.value.model_extra or {}) == 94

    quar_res = load_odl_quarantine()
    assert isinstance(quar_res, Ok)
    assert len(quar_res.value) == 2634

    # Invalid stems and missing operations
    assert isinstance(load_odl_operation(""), Err)
    assert isinstance(load_odl_operation("../escape"), Err)
    assert isinstance(load_odl_operation("NonExistentOpXyz999"), Err)
    assert isinstance(write_odl_operation_yaml("../escape", add_res.value, operations_dir=tmp_path), Err)

    # Write to custom operations_dir and reload via monkeypatched _ODL_OPERATIONS_DIR
    custom_spec = OperationDataModel(operation="CustomWave01Op", description="Test op", std_args=["x"])
    written = write_odl_operation_yaml("CustomWave01Op.yaml", custom_spec, operations_dir=tmp_path)
    assert isinstance(written, Ok)
    assert written.value.is_file()

    monkeypatch.setattr(odl, "_ODL_OPERATIONS_DIR", tmp_path)
    odl._load_cached_odl_operation.cache_clear()
    odl._load_all_cached_odl_operations.cache_clear()

    # Also write via default operations_dir=None branch to cover cache clearing
    default_spec = OperationDataModel(operation="CustomDefaultDirOp", description="Default dir op")
    written_default = write_odl_operation_yaml("CustomDefaultDirOp", default_spec)
    assert isinstance(written_default, Ok)

    loaded_custom = load_all_odl_operations()
    assert isinstance(loaded_custom, Ok)
    assert "CustomWave01Op" in loaded_custom.value
    assert "CustomDefaultDirOp" in loaded_custom.value


def test_odl_error_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify ODL loader error branches on corrupt YAML, non-dict payloads, schema faults, and I/O errors.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory fixture.
    """
    ops_dir = tmp_path / "operations"
    ops_dir.mkdir()
    monkeypatch.setattr(odl, "_ODL_ROOT_DIR", tmp_path)
    monkeypatch.setattr(odl, "_ODL_OPERATIONS_DIR", ops_dir)
    odl._load_cached_odl_operation.cache_clear()
    odl._load_all_cached_odl_operations.cache_clear()
    odl.load_odl_pending_standards.cache_clear()
    odl._load_cached_quarantine.cache_clear()

    # Missing pending_standards.yaml and quarantine.yaml -> OSError Err
    assert isinstance(load_odl_pending_standards(), Err)
    assert isinstance(load_odl_quarantine(), Err)

    # Corrupt YAML in pending_standards
    (tmp_path / "pending_standards.yaml").write_text("\tbad_tab: 1\n", encoding="utf-8")
    odl.load_odl_pending_standards.cache_clear()
    assert isinstance(load_odl_pending_standards(), Err)

    # Non-dict YAML in pending_standards
    (tmp_path / "pending_standards.yaml").write_text("- item1\n", encoding="utf-8")
    odl.load_odl_pending_standards.cache_clear()
    assert isinstance(load_odl_pending_standards(), Err)

    # Schema validation failure in pending_standards (__patterns__ invalid)
    (tmp_path / "pending_standards.yaml").write_text("__patterns__:\n- invalid_pattern: 1\n", encoding="utf-8")
    odl.load_odl_pending_standards.cache_clear()
    assert isinstance(load_odl_pending_standards(), Err)

    # Operation schema validation failure (std_args invalid type) + normalization branches
    (ops_dir / "BrokenOp.yaml").write_text(
        "extras:\n  k: 1\nop_type: function\ntype: class\ncustom_extra: 2\nvariants:\n  jax: null\n  torch:\n    description: meta\n    api: torch.add\n    inject_args:\n      preset: 1\n    arg_values:\n      mode:\n        fast: 1\n      dtype: torch.float32\n    rule:\n    - if_arg: x\n      use_api: torch.add\n    dispatch_rules: []\nstd_args: 123\n",
        encoding="utf-8",
    )
    assert isinstance(load_odl_operation("BrokenOp"), Err)
    odl._load_all_cached_odl_operations.cache_clear()
    assert isinstance(load_all_odl_operations(), Err)

    # Corrupt YAML in operation file
    (ops_dir / "TabOp.yaml").write_text("\tbad: 1\n", encoding="utf-8")
    assert isinstance(load_odl_operation("TabOp"), Err)

    # Write failure when destination is an existing directory /dev/null child
    spec = OperationDataModel(operation="FailWrite")
    bad_dir = tmp_path / "file_not_dir"
    bad_dir.write_text("occupied", encoding="utf-8")
    assert isinstance(write_odl_operation_yaml("FailWrite", spec, operations_dir=bad_dir), Err)

    odl._load_cached_odl_operation.cache_clear()
    odl._load_all_cached_odl_operations.cache_clear()
    odl.load_odl_pending_standards.cache_clear()
    odl._load_cached_quarantine.cache_clear()
