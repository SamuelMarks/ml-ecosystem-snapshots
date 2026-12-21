"""Tests for the MLIR TableGen ODS scraper."""

from __future__ import annotations

import json
from unittest import mock

import pytest_mock

from ml_ecosystem_snapshots.tools import scrape_mlir


def test_main_live_inspection(mocker: pytest_mock.MockerFixture) -> None:
    """Test the main entrypoint when live inspection discovers operations.

    Args:
        mocker: Pytest mocker fixture.
    """
    from ml_ecosystem_snapshots.models import TableGenRecordModel

    mocker.patch(
        "ml_ecosystem_snapshots.tools.scrape_mlir.fetch_url",
        return_value=None,
    )
    mocker.patch(
        "ml_ecosystem_snapshots.tools.scrape_mlir.inspect_mlir_python_module",
        return_value=[TableGenRecordModel(api_path="arith.addf")],
    )
    mocker.patch(
        "ml_ecosystem_snapshots.tools.scrape_mlir.extract_ops",
        side_effect=RuntimeError("Offline"),
    )
    mock_open = mocker.patch("builtins.open", mocker.mock_open())
    scrape_mlir.main()
    mock_open.assert_called_once()


def test_parse_mlir_tablegen() -> None:
    """Test parsing MLIR TableGen ODS definitions into structured operations."""
    sample_tablegen = """
def Arith_AddFOp : Arith_Op<"addf", [Commutative, Pure]> {
  let summary = "Floating point add";
  let arguments = (ins
    FloatType:$lhs,
    FloatType:$rhs,
    FastMathFlagsAttr:$fastmath
  );
  let results = (outs
    FloatType:$result
  );
}

def Linalg_GenericOp : Linalg_Op<"generic", []> {
  let summary = "Generic structured operation";
  let arguments = (ins
    Variadic<AnyShaped>:$inputs,
    Variadic<AnyShaped>:$outputs
  );
  let results = (outs
    Variadic<AnyRankedTensor>:$results
  );
  let regions = (region
    SizedRegion<1>:$region
  );
}

def Empty_Op : Op<"empty"> {
  let summary = "Empty op";
}

def TrailingOp : Op<"trailing"> {
  let arguments = (ins FloatType:no_dollar, FloatType, );
  let results = (outs FloatType, );
  let regions = (region single_reg, );
}
"""
    ops = scrape_mlir.parse_mlir_tablegen(sample_tablegen, "arith")
    assert len(ops) == 4

    addf = next(o for o in ops if o.class_name == "AddFOp")
    assert addf.api_path == "arith.addf"
    assert len(addf.operands) == 2
    assert len(addf.attributes) == 1
    assert addf.attributes[0]["name"] == "fastmath"
    assert len(addf.results) == 1
    assert "Commutative" in addf.traits

    generic = next(o for o in ops if o.class_name == "GenericOp")
    assert generic.api_path == "arith.generic"
    assert "region" in generic.regions
    assert len(generic.operands) == 2

    empty = next(o for o in ops if o.class_name == "Op")
    assert len(empty.operands) == 0
    assert len(empty.results) == 0

    trailing = next(o for o in ops if o.class_name == "TrailingOp")
    assert len(trailing.operands) == 2
    assert len(trailing.results) == 1
    assert len(trailing.regions) == 1


def test_inspect_mlir_python_module(mocker: pytest_mock.MockerFixture) -> None:
    """Test inspect_mlir_python_module with mocked modules.

    Args:
        mocker: Pytest mocker fixture.
    """

    class MockAddFOp:
        """AddF op docstring."""

        OPERATION_NAME = "arith.addf"

    class MockDialectModule:
        """Mock dialect module with dir method."""

        AddFOp = MockAddFOp
        _internal = 1

        def __dir__(self) -> list[str]:
            """Return attributes of the mock dialect module.

            Returns:
                List of member attribute names.
            """
            return ["AddFOp", "_internal"]

    mock_mod = MockDialectModule()

    def mock_import(name: str) -> MockDialectModule:
        """Mock import_module for MLIR dialects.

        Args:
            name: The module name.

        Returns:
            Mocked dialect module or raises ImportError.

        Raises:
            ImportError: If the module is not mocked.
        """
        if name == "mlir.dialects.arith":
            return mock_mod
        raise ImportError(f"No module named {name}")

    mocker.patch("importlib.import_module", side_effect=mock_import)

    ops = scrape_mlir.inspect_mlir_python_module(dialects=["arith", "math"])
    assert len(ops) == 1
    assert ops[0].class_name == "AddFOp"
    assert ops[0].api_path == "arith.addf"


def test_tablegen_helpers() -> None:
    """Test TableGen utility functions for stripping comments and parsing arguments."""
    src = "/* comment */ let x = 1; // line comment\nlet y = 2;"
    clean = scrape_mlir.strip_tablegen_comments(src)
    assert "/*" not in clean
    assert "//" not in clean
    assert "let y = 2;" in clean

    operands, attributes = scrape_mlir.parse_tablegen_args(
        "FloatLike:$lhs, FloatLike:$rhs, FastMathFlagsAttr:$fastmath, I64Attr:$dim, anonymous"
    )
    assert len(operands) == 3
    assert operands[0]["name"] == "lhs"
    assert len(attributes) == 2
    assert attributes[0]["name"] == "fastmath"

    empty_ops, empty_attrs = scrape_mlir.parse_tablegen_args(None)
    assert empty_ops == []
    assert empty_attrs == []

    results = scrape_mlir.parse_tablegen_results("FloatLike:$res1, FloatLike, :$res3")
    assert len(results) == 3
    assert results[0]["name"] == "res1"

    assert scrape_mlir.parse_tablegen_results(None) == []

    regions = scrape_mlir.parse_tablegen_regions("Region:$body, anonymous_reg, :$loop")
    assert len(regions) == 3
    assert regions[0] == "body"

    assert scrape_mlir.parse_tablegen_regions(None) == []


def test_tablegen_inheritance_resolution() -> None:
    """Test that defs inherit arguments and results from superclasses defined with Arguments/Results."""
    td_source = """
    class BaseMathOp<string mnem> :
        Op<mnem>,
        Arguments<(ins FloatType:$lhs, FloatType:$rhs)>,
        Results<(outs FloatType:$result)>;

    def DerivedAddOp : BaseMathOp<"derived_add"> {
      let summary = "Derived add operation";
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(td_source, "math")
    assert len(ops) == 1
    derived = ops[0]
    assert derived.api_path == "math.derived_add"
    assert len(derived.operands) == 2
    assert derived.operands[0]["name"] == "lhs"
    assert len(derived.results) == 1
    assert derived.results[0]["name"] == "result"


def test_tablegen_parsing_missing_branches() -> None:
    """Test parse_tablegen_args, results, and regions edge-case formatting branches."""
    # Empty token in args and empty arg name after colon (lines 162, 174)
    ops, attrs = scrape_mlir.parse_tablegen_args("FloatType:$lhs, , FloatType:, FastMathAttr:$")
    assert len(ops) == 2
    assert len(attrs) == 1

    # Empty token and single colon without dollar in results (lines 231, 235-236)
    res = scrape_mlir.parse_tablegen_results("FloatType:$res1, , FloatType:res2")
    assert len(res) == 2
    assert res[1]["name"] == "res2"

    # Single colon without dollar in regions (line 264)
    regions = scrape_mlir.parse_tablegen_regions("Region:body_reg")
    assert regions == ["body_reg"]


def test_parse_mlir_tablegen_mnemonic_traits_and_unary() -> None:
    """Test parse_mlir_tablegen with let mnemonic, body traits, and Unary base fallback."""
    td_source = """
    def Arith_ExplicitMnemonicOp : Op<"ignored_first_arg"> {
      let mnemonic = "explicit_add";
      let traits = [Pure, Commutative];
      let arguments = (ins FloatType:$in);
      let results = (outs FloatType:$out);
    }

    def Arith_UnaryFallbackOp : Unary<"unary_op"> {
      let summary = "Unary fallback test";
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(td_source, "arith")
    assert len(ops) == 2

    explicit_op = next(o for o in ops if o.class_name == "ExplicitMnemonicOp")
    assert explicit_op.api_path == "arith.explicit_add"
    assert "Pure" in explicit_op.traits
    assert "Commutative" in explicit_op.traits

    unary_op = next(o for o in ops if o.class_name == "UnaryFallbackOp")
    assert len(unary_op.operands) == 1
    assert unary_op.operands[0]["name"] == "in"


def test_main_tablegen_empty_and_duplicate_ops(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test main() with empty TableGen responses, JSON dump, duplicate ops, live ops, and stablehlo ops.

    Args:
        mocker: Pytest mocker fixture.
    """
    td_with_dups = """
    def Dialect_OpA : Op<"op_a"> { let summary = "Op A"; }
    def Dialect_OpADup : Op<"op_a"> { let summary = "Op A duplicate"; }
    """
    json_dump = json.dumps(
        {
            "!instanceof": {"Op": ["Arith_SubFOp"]},
            "Arith_SubFOp": {
                "!name": "Arith_SubFOp",
                "!superclasses": ["Op"],
                "mnemonic": "subf",
                "arguments": [],
                "results": [],
                "traits": [],
            },
        }
    )

    call_count = [0]

    def mock_fetch(url: str) -> str:
        """Mock fetching TableGen URL returning empty, JSON, then TableGen with duplicates.

        Args:
            url: Requested URL.

        Returns:
            TableGen string content.
        """
        call_count[0] += 1
        if call_count[0] == 1:
            return ""
        if call_count[0] == 2:
            return json_dump
        return td_with_dups

    mocker.patch("ml_ecosystem_snapshots.tools.scrape_mlir.fetch_url", side_effect=mock_fetch)

    from ml_ecosystem_snapshots.models import TableGenRecordModel

    mocker.patch(
        "ml_ecosystem_snapshots.tools.scrape_mlir.inspect_mlir_python_module",
        return_value=[
            TableGenRecordModel(api_path="arith.live_unique_op", name="live_unique_op"),
            TableGenRecordModel(api_path="arith.live_unique_op", name="live_unique_op"),
        ],
    )

    mocker.patch(
        "ml_ecosystem_snapshots.tools.scrape_mlir.extract_ops",
        return_value=[
            TableGenRecordModel(api_path="arith.live_unique_op", name="live_unique_op"),
            TableGenRecordModel(api_path="stablehlo.abs", name="abs"),
        ],
    )

    mock_open = mocker.patch("builtins.open", mocker.mock_open())
    scrape_mlir.main()
    mock_open.assert_called()


def test_parse_mlir_tablegen_sized_segments() -> None:
    """Test TableGen extraction of AttrSizedOperandSegments and AttrSizedResultSegments traits and attributes."""
    content = """
    class Op<string mnem, list<string> traits = []>;

    def SizedSegmentsOp : Op<"sized_op", ["AttrSizedOperandSegments", "AttrSizedResultSegments"]> {
      let arguments = (ins AnyType:$arg0);
      let results = (outs AnyType:$res0);
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(content, "test")
    assert len(ops) == 1
    attr_names = [a["name"] for a in ops[0].attributes]
    assert "operand_segment_sizes" in attr_names
    assert "result_segment_sizes" in attr_names
    assert "AttrSizedOperandSegments" in ops[0].traits
    assert "AttrSizedResultSegments" in ops[0].traits


def test_parse_mlir_tablegen_existing_sized_segments_attributes() -> None:
    """Test TableGen extraction when operand_segment_sizes and result_segment_sizes already exist."""
    content = """
    class Op<string mnem, list<string> traits = []>;

    def ExistingSegmentsOp : Op<"existing_op", [AttrSizedOperandSegments, AttrSizedResultSegments]> {
      let arguments = (ins DenseI32ArrayAttr:$operand_segment_sizes, DenseI32ArrayAttr:$result_segment_sizes);
      let results = (outs AnyType:$res0);
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(content, "test")
    assert len(ops) == 1
    attr_names = [a["name"] for a in ops[0].attributes]
    assert attr_names.count("operand_segment_sizes") == 1
    assert attr_names.count("result_segment_sizes") == 1
    assert "AttrSizedOperandSegments" in ops[0].traits
    assert "AttrSizedResultSegments" in ops[0].traits


def test_tablegen_ast_parser() -> None:
    """Test TableGenASTParser handling multiclass, defm, foreach, and string concatenations."""
    tblgen_code = """
    // Multiclass template
    multiclass BinaryOps<string suffix> {
      def NAME # "_" # suffix : Op<NAME # "_" # suffix>;
    }

    // Foreach unrolling
    foreach dt = ["f32", "f64"] in {
      defm Add # "_" # dt : BinaryOps<dt>;
    }

    // Unknown multiclass fallback
    defm Custom : UnknownMulticlass;
    """
    parser = scrape_mlir.TableGenASTParser(tblgen_code)
    expanded = parser.expand()
    assert "Add_f32_f32 : Op<Add_f32_f32>" in expanded
    assert "Add_f64_f64 : Op<Add_f64_f64>" in expanded
    assert "defm Custom : UnknownMulticlass" in expanded

    # Test standalone concatenation
    assert parser._resolve_concatenations('"foo" # "bar"') == '"foobar"'
    assert parser._resolve_concatenations('Ident # "bar"') == "Identbar"
    assert parser._resolve_concatenations('"foo" # Ident') == "fooIdent"
    assert parser._resolve_concatenations("Id1 # Id2") == "Id1Id2"

    # Test nested braces inside multiclass body
    nested_mc = """
    multiclass NestedMC {
      def NestedOp {
        let nested = { 1, 2 };
      }
    }
    """
    nested_parser = scrape_mlir.TableGenASTParser(nested_mc)
    nested_parser.expand()
    assert "NestedMC" in nested_parser.multiclasses


def test_parse_llvm_tblgen_json() -> None:
    """Test parse_llvm_tblgen_json parsing DAG and list records from llvm-tblgen."""
    from ml_ecosystem_snapshots.models import JsonValue

    mock_json: dict[str, JsonValue] = {
        "!instanceof": {"Op": ["Arith_AddFOp", "Arith_SubFOp"]},
        "Arith_AddFOp": {
            "!name": "Arith_AddFOp",
            "!superclasses": ["Arith_Op", "Op"],
            "mnemonic": "addf",
            "summary": "Floating point addition",
            "description": "Performs element-wise float addition.",
            "arguments": {
                "kind": "dag",
                "args": [
                    [{"def": "FloatType"}, "lhs"],
                    [{"def": "FloatType"}, "rhs"],
                    [{"def": "FastMathFlagsAttr"}, "fastmath"],
                    ["custom_tensor", "extra_arg"],
                ],
            },
            "results": {
                "kind": "dag",
                "args": [
                    [{"def": "FloatType"}, "result"],
                    ["raw_type", "extra_res"],
                ],
            },
            "regions": {
                "kind": "dag",
                "args": [[{"def": "Region"}, "body"]],
            },
            "traits": [{"def": "Commutative"}],
        },
        "Arith_ListOp": {
            "!name": "Arith_ListOp",
            "!superclasses": ["Op"],
            "arguments": [
                {"name": "in", "type": "AnyType"},
                {"name": "attr_flag", "type": "BoolAttr"},
                "bare_string_arg",
            ],
            "results": [
                {"name": "out", "type": "AnyType"},
                "bare_string_res",
            ],
            "regions": ["region0"],
            "traits": ["Elementwise"],
        },
        "Arith_RawCustom": {
            "!name": "Arith_RawCustom",
            "!superclasses": ["_Op"],
            "arguments": [],
            "results": [],
            "summary": "Summary without description",
        },
        "NonOpRecord": {
            "!name": "NonOpRecord",
            "!superclasses": ["Dialect"],
        },
    }

    # Test dict input
    ops = scrape_mlir.parse_llvm_tblgen_json(mock_json, "arith")
    assert len(ops) == 3

    addf = next(o for o in ops if o.class_name == "AddFOp")
    assert addf.api_path == "arith.addf"
    assert len(addf.operands) == 3
    assert len(addf.attributes) == 1
    assert addf.attributes[0]["name"] == "fastmath"
    assert len(addf.results) == 2
    assert addf.results[0]["name"] == "result"
    assert addf.regions == ("body",)
    assert "Commutative" in addf.traits

    list_op = next(o for o in ops if o.class_name == "ListOp")
    assert list_op.api_path == "arith.list"
    assert len(list_op.operands) == 2
    assert len(list_op.attributes) == 1
    assert list_op.regions == ("region0",)
    assert "Elementwise" in list_op.traits

    raw_custom = next(o for o in ops if o.class_name == "RawCustomOp")
    assert raw_custom.api_path == "arith.rawcustom"
    assert raw_custom.description == "Summary without description"

    # Test string input
    import json

    ops_str = scrape_mlir.parse_llvm_tblgen_json(json.dumps(mock_json), "arith")
    assert len(ops_str) == 3


def test_parse_llvm_tblgen_json_edge_branches() -> None:
    """Test parse_llvm_tblgen_json with malformed dag entries, empty traits, non-dict records, and None values."""
    from ml_ecosystem_snapshots.models import JsonValue

    mock_json: dict[str, JsonValue] = {
        "non_dict_entry": "just_a_string",
        "NonOpRecord": {
            "!name": "NonOpRecord",
            "!superclasses": ["Dialect"],
        },
        "Arith_MalformedOp": {
            "!name": "Arith_MalformedOp",
            "!superclasses": ["Arith_Op", "Op"],
            "mnemonic": "malformed",
            "arguments": {
                "kind": "dag",
                "args": [
                    ["only_one"],
                    "not_a_list",
                ],
            },
            "results": {
                "kind": "dag",
                "args": [
                    ["only_one"],
                    "not_a_list",
                ],
            },
            "regions": {
                "kind": "dag",
                "args": [
                    ["only_one"],
                    123,
                ],
            },
            "traits": ["", {"def": ""}],
        },
        "Arith_NoneOp": {
            "!name": "Arith_NoneOp",
            "!superclasses": ["Arith_Op", "Op"],
            "mnemonic": "none_op",
            "arguments": None,
            "results": None,
            "regions": None,
            "traits": None,
        },
    }

    ops = scrape_mlir.parse_llvm_tblgen_json(mock_json, "arith")
    assert len(ops) == 2
    malformed = next(o for o in ops if o.class_name == "MalformedOp")
    assert len(malformed.operands) == 0
    assert len(malformed.results) == 0
    assert len(malformed.traits) == 0
    none_op = next(o for o in ops if o.class_name == "NoneOp")
    assert len(none_op.operands) == 0
    assert len(none_op.results) == 0


def test_validate_dialect_ops_ods() -> None:
    """Test validate_dialect_ops_ods validating compliant and invalid operations."""
    from ml_ecosystem_snapshots.models import JsonValue

    valid_ops: list[dict[str, JsonValue]] = [
        {
            "api_path": "arith.addf",
            "class_name": "AddFOp",
            "operands": [{"name": "lhs", "type": "FloatType"}],
            "attributes": [],
            "results": [{"name": "res", "type": "FloatType"}],
        }
    ]
    assert scrape_mlir.validate_dialect_ops_ods(valid_ops, "arith") == []

    invalid_ops = [
        {
            "api_path": "math.sin",
            "operands": "not_a_list",
            "attributes": "not_a_list",
            "results": "not_a_list",
        }
    ]
    errs = scrape_mlir.validate_dialect_ops_ods(invalid_ops, "arith")
    assert any("does not match dialect prefix" in e for e in errs)
    assert any("missing class_name" in e for e in errs)
    assert any("missing valid operands list" in e for e in errs)
    assert any("missing valid attributes list" in e for e in errs)
    assert any("missing valid results list" in e for e in errs)


def test_dump_ast_via_llvm_tooling() -> None:
    """Test dump_ast_via_llvm_tooling with mocked llvm-tblgen executions."""
    # 1. Binary not found
    with mock.patch("shutil.which", return_value=None):
        res_none = scrape_mlir.dump_ast_via_llvm_tooling("test.td", "arith")
        assert res_none is None

    mock_json_stdout = json.dumps(
        {
            "!instanceof": {"Op": ["Arith_AddFOp"]},
            "Arith_AddFOp": {
                "!name": "Arith_AddFOp",
                "!superclasses": ["Arith_Op", "Op"],
                "mnemonic": "addf",
                "summary": "Floating point addition",
                "arguments": {"kind": "dag", "args": []},
                "results": {"kind": "dag", "args": []},
            },
        }
    )

    # 2. Binary found and succeeds
    mock_proc_success = mock.MagicMock()
    mock_proc_success.returncode = 0
    mock_proc_success.stdout = mock_json_stdout
    with mock.patch("subprocess.run", return_value=mock_proc_success):
        res_succ = scrape_mlir.dump_ast_via_llvm_tooling("test.td", "arith", tool_binary="/usr/bin/llvm-tblgen")
        assert res_succ is not None
        assert len(res_succ) == 1
        assert res_succ[0].api_path == "arith.addf"

    # 3. Binary fails with returncode != 0
    mock_proc_fail = mock.MagicMock()
    mock_proc_fail.returncode = 1
    mock_proc_fail.stdout = ""
    with mock.patch("subprocess.run", return_value=mock_proc_fail):
        res_fail = scrape_mlir.dump_ast_via_llvm_tooling("test.td", "arith", tool_binary="/usr/bin/llvm-tblgen")
        assert res_fail is None

    # 4. Binary raises exception
    with mock.patch("subprocess.run", side_effect=OSError("Exec format error")):
        res_err = scrape_mlir.dump_ast_via_llvm_tooling("test.td", "arith", tool_binary="/usr/bin/llvm-tblgen")
        assert res_err is None


def test_scrape_mlir_sys_path_insert() -> None:
    """Test module reload when _src_dir is not in sys.path to cover sys.path insertion.

    Returns:
        None.
    """
    import importlib
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.find_spec("ml_ecosystem_snapshots.tools.scrape_mlir")
    assert spec is not None and spec.origin is not None
    _src_dir = str(Path(spec.origin).resolve().parent.parent.parent)
    orig_path = list(sys.path)
    try:
        sys.path = [p for p in sys.path if p != _src_dir]
        importlib.reload(scrape_mlir)
        assert _src_dir in sys.path
    finally:
        sys.path = orig_path


def test_expand_foreach_nested_braces() -> None:
    """Test TableGenASTParser._expand_foreach with nested braces.

    Returns:
        None.
    """
    parser = scrape_mlir.TableGenASTParser("")
    text = 'foreach var = ["a", "b"] in { def Op_ # var { let inner = { 1 }; } }'
    expanded = parser._expand_foreach(text)
    assert "def Op_ # a" in expanded
    assert "def Op_ # b" in expanded
    assert "let inner = { 1 };" in expanded


def test_scrape_mlir_main_entrypoint(mocker: pytest_mock.MockerFixture) -> None:
    """Test running scrape_mlir as __main__ writes output snapshot.

    Args:
        mocker: Pytest mocker fixture.
    """
    import importlib.util
    import runpy

    from ml_switcheroo_types.typeclasses.outcome import Ok

    spec = importlib.util.find_spec("ml_ecosystem_snapshots.tools.scrape_mlir")
    assert spec is not None and spec.origin is not None
    mock_open = mocker.patch("builtins.open", mocker.mock_open())
    mocker.patch(
        "ml_ecosystem_snapshots.network_env.fetch_url",
        return_value=Ok("<html></html>"),
    )
    res = runpy.run_path(spec.origin, run_name="__main__")
    assert "main" in res
    assert mock_open.called


def test_parse_mlir_tablegen_class_blocks_and_cast() -> None:
    """Test parse_mlir_tablegen with class brace blocks, multi-level inheritance, semicolon defs, trait-first targs, and Cast fallback."""
    td_content = """
    class GrandParent<string mnem> : Op<mnem> {
      let arguments = (ins FloatType:$x, { nested });
      let results = (outs FloatType:$y);
      let regions = (region SizedRegion<1>:$reg);
    }
    class Parent<string mnem> : GrandParent<mnem>;
    def SemiOp : Parent<"semi_op">;
    def TraitFirstOp : Op<[Pure]>;
    def CastFallbackOp : Cast<"cast_op"> {
      let extraClassDeclaration = [{ nested_brace }];
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(td_content, "arith")
    paths = {op.api_path for op in ops}
    assert "arith.semi_op" in paths
    assert "arith.traitfirstop" in paths
    assert "arith.cast_op" in paths


def test_parse_mlir_tablegen_unary_fallback() -> None:
    """Test parse_mlir_tablegen falling back to Type:$in for Unary and $lhs/$rhs for Binary operations."""
    content = """
    def Test_NegFOp : Arith_UnaryOp<"negf", []> {
      let summary = "negate operation";
    }
    """
    ops = scrape_mlir.parse_mlir_tablegen(content, "arith")
    assert len(ops) == 1
    assert any(op["name"] == "in" for op in ops[0].operands)

    content_bin = """
    def Test_AddFOp : Arith_BinaryOp<"addf", []> {
      let summary = "add operation";
    }
    """
    ops_bin = scrape_mlir.parse_mlir_tablegen(content_bin, "arith")
    assert len(ops_bin) == 1
    assert any(op["name"] == "lhs" for op in ops_bin[0].operands)
    assert any(op["name"] == "rhs" for op in ops_bin[0].operands)
