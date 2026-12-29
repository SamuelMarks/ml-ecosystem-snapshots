"""Tests for the AMD RDNA framework extractor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from ml_switcheroo_types.ghost import GhostParam, GhostRef, SemanticTier

from ml_ecosystem_snapshots.frameworks import amd_rdna


def test_amd_rdna_collect_api_layer() -> None:
    """Test that collect_api returns an empty list for non-UTIL categories."""
    assert amd_rdna.collect_api(SemanticTier.LAYER) == []


def test_amd_rdna_collect_api_util(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that collect_api returns valid GhostRef objects for RDNA instructions.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    # Mock data to test all branches:
    # 1. No modifiers
    # 2. Multiple signatures where one is shorter
    # 3. Condition code (VCC/SCC) and execution mask (EXEC)
    monkeypatch.setattr(
        amd_rdna,
        "_load_exhaustive_rdna",
        lambda: [
            {
                "mnemonic": "v_nop",
                "modifiers": [],
                "operands": [["vGPR"], ["vGPR", "vGPR"]],  # Longer, will update max_sig
                "description": "No op",
            },
            {
                "mnemonic": "v_add_f32",
                "modifiers": ["_e32", "_e64"],
                "operands": [
                    ["vGPR", "vGPR", "vGPR"],
                    ["vGPR", "vGPR"],  # Shorter, tests branch
                ],
            },
            {
                "mnemonic": "v_cmp_eq_f32",
                "modifiers": ["_e32"],
                "operands": [
                    ["VCC", "VGPR", "VGPR"],
                    ["SCC", "SGPR", "SGPR"],
                    ["EXEC", "simm16"],
                ],
                "description": "Comparison instruction.",
                "encoding": "VOPC",
                "architecture": "GFX11/RDNA3",
            },
            {
                "mnemonic": "s_cbranch_execz",
                "modifiers": [],
                "operands": [["EXEC", "simm16"]],
                "description": "Branch if exec zero.",
                "encoding": "SOPP",
                "architecture": "GFX10+",
            },
        ],
    )

    refs = amd_rdna.collect_api(SemanticTier.UTIL)

    assert len(refs) == 4, "Expected to find 4 RDNA instructions."

    # Check structure of the refs
    for ref in refs:
        assert isinstance(ref, GhostRef)
        assert ref.kind == "instruction"
        assert ref.api_path.startswith("amd_rdna.inst.")
        assert ref.name in ref.api_path

        # Docstring should be present
        assert isinstance(ref.docstring, str)
        assert len(ref.docstring) > 0

        # Params should be structural positional_only with semantic operand role names
        for param in ref.params:
            assert isinstance(param, GhostParam)
            assert param.kind == "POSITIONAL_ONLY"
            assert param.name in ("dst", "condition", "exec_mask") or param.name.startswith(
                ("src", "condition_", "exec_mask_")
            )
            assert param.annotation is not None

    nop = next(r for r in refs if r.name == "v_nop")
    assert len(nop.params) == 2  # max_sig length

    add = next(r for r in refs if r.name == "v_add_f32")
    assert len(add.params) == 3

    cmp_inst = next(r for r in refs if r.name == "v_cmp_eq_f32")
    assert cmp_inst.params[0].standardized_name == "condition"
    assert "rocm" in (cmp_inst.environment_tags or [])
    assert "GFX11/RDNA3" in (cmp_inst.environment_tags or [])


def test_amd_rdna_specific_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test a specific instruction to verify it was extracted.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(
        amd_rdna,
        "_load_exhaustive_rdna",
        lambda: [
            {
                "mnemonic": "v_add_f32",
                "modifiers": ["_e32"],
                "operands": [["vGPR", "vGPR", "vGPR"]],
                "description": "AMD RDNA v_add_f32 instruction.",
            }
        ],
    )
    refs = amd_rdna.collect_api(SemanticTier.UTIL)

    add_refs = [r for r in refs if "v_add" in r.name]
    assert len(add_refs) > 0, "Expected to find at least one v_add instruction."
    add_inst = add_refs[0]

    assert "AMD RDNA v_add" in (add_inst.docstring or "")
    assert len(add_inst.params) == 3
    assert add_inst.params[0].standardized_name == "dst"
    assert add_inst.overloads is not None
    assert len(add_inst.overloads) == 1


def test_amd_rdna_load_exhaustive() -> None:
    """Test that the exhaustive JSON dump can be loaded."""
    data = amd_rdna._load_exhaustive_rdna()
    assert isinstance(data, list)
    assert len(data) > 0
    assert "mnemonic" in data[0]


def test_resolve_gfx_architectures() -> None:
    """Test resolving GFX architecture specifications to target lists."""
    assert amd_rdna.resolve_gfx_architectures(None) == [
        "GFX10/RDNA1",
        "GFX10.3/RDNA2",
        "GFX11/RDNA3",
        "GFX11.5",
        "GFX12/RDNA4",
    ]
    assert amd_rdna.resolve_gfx_architectures("GFX9/CDNA") == ["GFX9/CDNA"]
    assert amd_rdna.resolve_gfx_architectures("GFX10/RDNA1") == ["GFX10/RDNA1"]
    assert amd_rdna.resolve_gfx_architectures("GFX10.3/RDNA2") == ["GFX10.3/RDNA2"]
    assert amd_rdna.resolve_gfx_architectures("GFX11/RDNA3") == ["GFX11/RDNA3"]
    assert amd_rdna.resolve_gfx_architectures("GFX11.5") == ["GFX11.5"]
    assert amd_rdna.resolve_gfx_architectures("GFX12/RDNA4") == ["GFX12/RDNA4"]
    assert amd_rdna.resolve_gfx_architectures("GFX11_TARGETS") == [
        "GFX11/RDNA3",
        "GFX11.5",
        "GFX12/RDNA4",
    ]
    assert amd_rdna.resolve_gfx_architectures("GFX12_TARGETS") == ["GFX12/RDNA4"]
    assert amd_rdna.resolve_gfx_architectures("GFX10+") == [
        "GFX10/RDNA1",
        "GFX10.3/RDNA2",
        "GFX11/RDNA3",
        "GFX11.5",
        "GFX12/RDNA4",
    ]


def test_validate_rdna_register() -> None:
    """Test register alignment, bounds, and CDNA accumulator rules."""
    # 1. 64-bit pair even starting alignment
    assert amd_rdna.validate_rdna_register("v[0:1]") == []
    assert amd_rdna.validate_rdna_register("s[2:3]") == []
    err_pair_odd = amd_rdna.validate_rdna_register("v[1:2]")
    assert any("must start on an even register index" in e for e in err_pair_odd)

    err_s_pair_odd = amd_rdna.validate_rdna_register("s[3:4]")
    assert any("must start on an even register index" in e for e in err_s_pair_odd)

    # 2. 128-bit quad modulo-4 starting alignment
    assert amd_rdna.validate_rdna_register("v[0:3]") == []
    assert amd_rdna.validate_rdna_register("s[4:7]") == []
    assert amd_rdna.validate_rdna_register("a[0:3]", gfx_arch="GFX9/CDNA") == []
    err_quad_mod = amd_rdna.validate_rdna_register("v[2:5]")
    assert any("must start on a modulo-4 register index" in e for e in err_quad_mod)

    # 3. Out of range register indices
    err_v_oor = amd_rdna.validate_rdna_register("v256")
    assert any("out of range" in e for e in err_v_oor)
    err_s_oor = amd_rdna.validate_rdna_register("s106")
    assert any("out of range" in e for e in err_s_oor)
    err_a_oor = amd_rdna.validate_rdna_register("a256", gfx_arch="GFX9/CDNA")
    assert any("out of range" in e for e in err_a_oor)
    err_slice_oor = amd_rdna.validate_rdna_register("v[256:257]")
    assert any("out of range" in e for e in err_slice_oor)
    err_span = amd_rdna.validate_rdna_register("v[0:2]")
    assert any("Invalid register span" in e for e in err_span)

    # 4. CDNA matrix accumulators on non-CDNA architectures
    assert amd_rdna.validate_rdna_register("a0", gfx_arch="GFX9/CDNA") == []
    err_a_rdna = amd_rdna.validate_rdna_register("a0", gfx_arch="GFX11/RDNA3")
    assert any("only supported on GFX9/CDNA" in e for e in err_a_rdna)

    # 5. Memory wrappers
    assert amd_rdna.validate_rdna_register("[v0, s[0:1]]") == []

    # 6. Valid individual 32-bit registers
    assert amd_rdna.validate_rdna_register("v0") == []
    assert amd_rdna.validate_rdna_register("s0") == []
    assert amd_rdna.validate_rdna_register("imm32") == []


def test_validate_rdna_constant_bus() -> None:
    """Test constant bus limitation on pre-RDNA architectures."""
    # Pre-RDNA (GFX9/CDNA) vector instructions cannot read > 1 SGPR/literal
    err_cbus = amd_rdna.validate_rdna_constant_bus(["v0", "s0", "s1"], encoding="VOP2", gfx_arch="GFX9/CDNA")
    assert any("Constant bus limitation violation" in e for e in err_cbus)

    err_cbus_imm = amd_rdna.validate_rdna_constant_bus(["v0", "s0", "42"], encoding="VOP2", gfx_arch="GFX9/CDNA")
    assert any("Constant bus limitation violation" in e for e in err_cbus_imm)

    # Valid: 1 SGPR + 1 VGPR
    assert amd_rdna.validate_rdna_constant_bus(["v0", "s0", "v1"], encoding="VOP2", gfx_arch="GFX9/CDNA") == []

    # VOPC test (starts from index 2)
    err_vopc = amd_rdna.validate_rdna_constant_bus(["vcc", "v0", "s0", "s1"], encoding="VOPC", gfx_arch="GFX9/CDNA")
    assert any("Constant bus limitation violation" in e for e in err_vopc)

    # On RDNA3 (GFX11/RDNA3), constant bus limitation does not apply
    assert amd_rdna.validate_rdna_constant_bus(["v0", "s0", "s1"], encoding="VOP2", gfx_arch="GFX11/RDNA3") == []

    # Empty or single operand
    assert amd_rdna.validate_rdna_constant_bus([]) == []
    assert amd_rdna.validate_rdna_constant_bus(["v0"]) == []


def test_validate_rdna_modifiers() -> None:
    """Test source and output modifier legality checks."""
    # Valid source modifiers on VOP3/VOP3P
    assert amd_rdna.validate_rdna_modifiers(["-src", "clamp"], encoding="VOP3") == []
    assert amd_rdna.validate_rdna_modifiers(["op_sel", "neg_lo"], encoding="VOP3P") == []

    # Invalid source modifier on SOP1
    err_sop = amd_rdna.validate_rdna_modifiers(["clamp"], encoding="SOP1")
    assert any("Source modifier 'clamp' is only valid on VOP3/VOP3P" in e for e in err_sop)

    # Valid output modifier on VOP3
    assert amd_rdna.validate_rdna_modifiers(["omod:2"], encoding="VOP3") == []

    # Invalid output modifier on VOP2
    err_vop2 = amd_rdna.validate_rdna_modifiers(["omod:4"], encoding="VOP2")
    assert any("Output modifier 'omod:4' is only valid on VOP3" in e for e in err_vop2)


def test_validate_rdna_microarchitecture() -> None:
    """Test microarchitecture and wave-size execution constraints."""
    # Dual-issue on GFX11/GFX12
    assert amd_rdna.validate_rdna_microarchitecture("v_dual_fma_f32", gfx_arch="GFX11/RDNA3") == []
    err_dual_gfx9 = amd_rdna.validate_rdna_microarchitecture("v_dual_fma_f32", gfx_arch="GFX9/CDNA")
    assert any("Dual-issue instruction 'v_dual_fma_f32' is strictly supported on GFX11+" in e for e in err_dual_gfx9)

    err_dual_wave64 = amd_rdna.validate_rdna_microarchitecture("v_dual_fma_f32", gfx_arch="GFX11/RDNA3", wave_size=64)
    assert any("strictly requires Wave32 execution mode" in e for e in err_dual_wave64)

    # Matrix accumulator on CDNA vs RDNA
    assert amd_rdna.validate_rdna_microarchitecture("v_mfma_f32_16x16x16f16", gfx_arch="GFX9/CDNA") == []
    err_mfma = amd_rdna.validate_rdna_microarchitecture("v_mfma_f32_16x16x16f16", gfx_arch="GFX11/RDNA3")
    assert any("strictly supported on GFX9/CDNA" in e for e in err_mfma)

    # CDNA wave-size check: CDNA is Wave64
    err_cdna_w32 = amd_rdna.validate_rdna_microarchitecture("v_add_f32", gfx_arch="GFX9/CDNA", wave_size=32)
    assert any("executes in Wave64 mode and does not support Wave32" in e for e in err_cdna_w32)


def test_check_rdna_instruction_extended() -> None:
    """Test check_rdna_instruction with modifiers, wave_size, and constant bus validation."""
    from ml_ecosystem_snapshots.mcp_server import check_rdna_instruction

    # 1. Valid instruction
    res_valid = check_rdna_instruction(
        "v_add_f32",
        operands=["v0", "v1", "v2"],
        encoding="VOP2",
        gfx_arch="GFX11/RDNA3",
        wave_size=32,
    )
    assert res_valid.is_valid is True

    # 2. Constant bus error on CDNA
    res_cbus = check_rdna_instruction(
        "v_add_f32",
        operands=["v0", "s0", "s1"],
        encoding="VOP2",
        gfx_arch="GFX9/CDNA",
    )
    assert res_cbus.is_valid is False
    assert any("Constant bus limitation violation" in e for e in res_cbus.errors)

    # 3. Modifier error on VOP2
    res_mod = check_rdna_instruction(
        "v_add_f32",
        modifiers=["omod:2"],
        encoding="VOP2",
        gfx_arch="GFX11/RDNA3",
    )
    assert res_mod.is_valid is False
    assert any("Output modifier 'omod:2' is only valid on VOP3" in e for e in res_mod.errors)


def test_cli_check_rdna(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Test CLI check-rdna subcommand with file, mnemonic, and errors.

    Args:
        capsys: Pytest stdout/stderr capture fixture.
        tmp_path: Temporary directory path fixture.
    """
    import argparse

    import pytest

    from ml_ecosystem_snapshots.cli import cmd_check_rdna

    # 1. Valid mnemonic
    args_valid = argparse.Namespace(
        mnemonic="v_add_f32",
        operands="v0,v1,v2",
        encoding="VOP2",
        gfx_arch="GFX11/RDNA3",
        modifiers=None,
        wave_size=32,
        file=None,
    )
    cmd_check_rdna(args_valid)
    out_valid = capsys.readouterr().out
    assert "RDNA Instruction 'v_add_f32' is valid." in out_valid

    # 2. Invalid mnemonic
    args_invalid = argparse.Namespace(
        mnemonic="invalid_op_rdna",
        operands=None,
        encoding=None,
        gfx_arch=None,
        modifiers=None,
        wave_size=None,
        file=None,
    )
    with pytest.raises(SystemExit) as exc_info:
        cmd_check_rdna(args_invalid)
    assert exc_info.value.code == 1

    # 3. Missing arguments
    args_empty = argparse.Namespace(
        mnemonic=None,
        operands=None,
        encoding=None,
        gfx_arch=None,
        modifiers=None,
        wave_size=None,
        file=None,
    )
    with pytest.raises(SystemExit):
        cmd_check_rdna(args_empty)

    # 4. Valid file
    valid_file = tmp_path / "test_valid.s"
    valid_file.write_text("v_add_f32 v0, v1, v2\n", encoding="utf-8")
    args_file_valid = argparse.Namespace(
        file=str(valid_file),
        mnemonic=None,
        operands=None,
        encoding=None,
        gfx_arch="GFX11/RDNA3",
        modifiers=None,
        wave_size=None,
    )
    cmd_check_rdna(args_file_valid)
    out_file = capsys.readouterr().out
    assert "RDNA snippet verified compliant" in out_file

    # 5. Non-existent file
    args_file_missing = argparse.Namespace(
        file=str(tmp_path / "nonexistent.s"),
        mnemonic=None,
        operands=None,
        encoding=None,
        gfx_arch=None,
        modifiers=None,
        wave_size=None,
    )
    with pytest.raises(SystemExit):
        cmd_check_rdna(args_file_missing)

    # 6. Invalid file (contains error)
    invalid_file = tmp_path / "test_invalid.s"
    invalid_file.write_text("v_dual_fma_f32 v0, v1, v2, v3\n", encoding="utf-8")
    args_file_invalid = argparse.Namespace(
        file=str(invalid_file),
        mnemonic=None,
        operands=None,
        encoding=None,
        gfx_arch="GFX9/CDNA",
        modifiers=None,
        wave_size=None,
    )
    with pytest.raises(SystemExit):
        cmd_check_rdna(args_file_invalid)


def test_validate_rdna_register_extended_alignment() -> None:
    """Test 256-bit and 512-bit register alignment rules for CDNA matrix accumulators."""
    # Modulo-8 (256-bit oct)
    assert amd_rdna.validate_rdna_register("a[0:7]", gfx_arch="GFX9/CDNA") == []
    assert amd_rdna.validate_rdna_register("a[8:15]", gfx_arch="GFX9/CDNA") == []
    err_mod8 = amd_rdna.validate_rdna_register("a[2:9]", gfx_arch="GFX9/CDNA")
    assert any("modulo-8" in e for e in err_mod8)

    # Modulo-16 (512-bit hex)
    assert amd_rdna.validate_rdna_register("a[0:15]", gfx_arch="GFX9/CDNA") == []
    assert amd_rdna.validate_rdna_register("a[16:31]", gfx_arch="GFX9/CDNA") == []
    err_mod16 = amd_rdna.validate_rdna_register("a[4:19]", gfx_arch="GFX9/CDNA")
    assert any("modulo-16" in e for e in err_mod16)


def test_validate_vopd_pairing() -> None:
    """Test VOPD dual-issue instruction pairing rules and restrictions."""
    opx_valid = {"mnemonic": "v_dual_fmac_f32", "dst": "v0"}
    opy_valid = {"mnemonic": "v_dual_fma_f32", "dst": "v1"}

    # Valid pairing on GFX11
    assert amd_rdna.validate_vopd_pairing(opx_valid, opy_valid, gfx_arch="GFX11/RDNA3") == []

    # Invalid architecture
    err_arch = amd_rdna.validate_vopd_pairing(opx_valid, opy_valid, gfx_arch="GFX9/CDNA")
    assert any("only supported on GFX11/RDNA3" in e for e in err_arch)

    # Invalid opcodes
    err_op = amd_rdna.validate_vopd_pairing(
        {"mnemonic": "v_add_f32"}, {"mnemonic": "v_mul_f32"}, gfx_arch="GFX11/RDNA3"
    )
    assert any("not a valid VOPD OpX opcode" in e for e in err_op)
    assert any("not a valid VOPD OpY opcode" in e for e in err_op)

    # Same destination register conflict
    opx_conflict = {"mnemonic": "v_dual_fmac_f32", "dst": "v5"}
    opy_conflict = {"mnemonic": "v_dual_add_f32", "dst": "v5"}
    err_dst = amd_rdna.validate_vopd_pairing(opx_conflict, opy_conflict, gfx_arch="GFX11/RDNA3")
    assert any("destination conflict" in e for e in err_dst)


def test_load_exhaustive_rdna_variants() -> None:
    """Test loading AMD RDNA instructions from envelope, dict, and list sources."""
    mock_envelope = {
        "schema_version": "1.0.0",
        "target": "amd_rdna",
        "categories": {
            "UTIL": [{"mnemonic": "v_test_env"}],
            "non_list": "invalid",
        },
    }
    with mock.patch("os.path.exists", return_value=True):
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(mock_envelope))):
            ops = amd_rdna._load_exhaustive_rdna()
            assert len(ops) == 1
            assert ops[0]["mnemonic"] == "v_test_env"

        mock_inst_dict = {
            "instructions": [{"mnemonic": "v_test_dict"}],
        }
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(mock_inst_dict))):
            ops = amd_rdna._load_exhaustive_rdna()
            assert len(ops) == 1
            assert ops[0]["mnemonic"] == "v_test_dict"

        mock_raw_list = [{"mnemonic": "v_test_list"}]
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(mock_raw_list))):
            ops = amd_rdna._load_exhaustive_rdna()
            assert len(ops) == 1
            assert ops[0]["mnemonic"] == "v_test_list"


def test_tokenize_rdna_line_and_code_block() -> None:
    """Test tokenize_rdna_line and check_code_block with RDNA encoding suffixes."""
    from ml_ecosystem_snapshots.mcp_server import (
        check_code_block,
        check_rdna_instruction,
    )

    # Empty line
    assert amd_rdna.tokenize_rdna_line("   ") == ("", [], None, [])

    # Suffixes and trailing modifiers
    base, ops, suf, mods = amd_rdna.tokenize_rdna_line("v_add_f32_e32 v0, v1, v2 clamp")
    assert base == "v_add_f32"
    assert ops == ["v0", "v1", "v2"]
    assert suf == "_e32"
    assert "clamp" in mods
    assert "_e32" in mods

    # Extra edge cases: early modifier, trailing non-modifier, empty comma slot
    b_edge, ops_edge, _suf_edge, mods_edge = amd_rdna.tokenize_rdna_line("v_fma_f32 v0, clamp,  , v1, v2 v3")
    assert b_edge == "v_fma_f32"
    assert "clamp" in mods_edge
    assert "v3" in ops_edge

    # Direct check_rdna_instruction with suffix
    res_direct = check_rdna_instruction("v_add_f32_e32", operands=["v0", "v1", "v2"])
    assert res_direct.is_valid is True
    assert res_direct.mnemonic_exists is True

    # check_code_block with RDNA
    rdna_code = """
    // Vector add in RDNA
    v_add_f32_e32 v0, v1, v2
    v_fma_f32 v0, v1, v2, v3 clamp
    """
    block_res = check_code_block(rdna_code, framework="amd_rdna")
    assert block_res.is_valid is True
    assert block_res.hallucinations_detected == 0
    assert block_res.total_analyzed == 2

    # Hallucinated instruction in code block
    bad_code = "v_fake_rdna_instruction_e32 v0, v1"
    bad_res = check_code_block(bad_code, framework="amd_rdna")
    assert bad_res.is_valid is False
    assert bad_res.hallucinations_detected == 1


def test_rdna_tier3_gfx11_gfx12_verifiers_and_vopd_compliance() -> None:
    """Verify GFX11/GFX12 WMMA, split-barrier, VOPD parity/bank/literal, DPP, and memory compliance."""
    from ml_ecosystem_snapshots.compliance import check_rdna_assembly_compliance
    from ml_ecosystem_snapshots.mcp_server import check_code_block, check_rdna_instruction

    # 1. VOP3 wrapper stripping, negative literals, and special registers
    assert amd_rdna._strip_rdna_vop3_operand_wrappers("-1") == "-1"
    assert amd_rdna._strip_rdna_vop3_operand_wrappers("-|v2|") == "v2"
    assert amd_rdna._strip_rdna_vop3_operand_wrappers("|-v2|") == "v2"
    assert amd_rdna.validate_rdna_register("") == []
    assert amd_rdna.validate_rdna_register("-1") == []
    assert amd_rdna.validate_rdna_register("vcc_lo") == []
    assert amd_rdna.validate_rdna_register("-|v0|") == []
    assert amd_rdna.validate_rdna_register("-v256") != []

    # 2. GFX tag normalization and comma-separated / range resolution
    assert amd_rdna.normalize_gfx_arch_tag(None) is None
    assert amd_rdna.normalize_gfx_arch_tag("amdgcn-amd-amdhsa--gfx1100") == "GFX11/RDNA3"
    assert amd_rdna.normalize_gfx_arch_tag("gfx12/rdna4") == "GFX12/RDNA4"
    assert amd_rdna.normalize_gfx_arch_tag("CUSTOM_GFX") == "CUSTOM_GFX"
    assert amd_rdna.resolve_gfx_architectures("gfx1100,gfx1200") == ["GFX11/RDNA3", "GFX12/RDNA4"]
    assert len(amd_rdna.resolve_gfx_architectures("unknown_a,unknown_b")) == 5
    assert amd_rdna.resolve_gfx_architectures("GFX10-GFX11.5") == [
        "GFX10/RDNA1",
        "GFX10.3/RDNA2",
        "GFX11/RDNA3",
        "GFX11.5",
    ]
    assert amd_rdna.resolve_gfx_architectures("GFX10.3+") == [
        "GFX10.3/RDNA2",
        "GFX11/RDNA3",
        "GFX11.5",
        "GFX12/RDNA4",
    ]

    # 3. VOPD GFX12 legality, X/Y slot placement, destination parity, single literal, and 4-bank conflicts
    assert (
        amd_rdna.validate_vopd_pairing(
            {"mnemonic": "v_dual_fmac_f32", "dst": "v0", "src0": "s0", "src1": "v2"},
            {"mnemonic": "v_dual_dot2acc_f32_f16", "dst": "v1", "src0": "0x3f800000", "src1": "v2"},
            gfx_arch="GFX12/RDNA4",
        )
        == []
    )
    assert amd_rdna._check_vopd_dst_conflict("s0", "v1") == []
    err_slot_xy = amd_rdna.validate_vopd_pairing(
        {"mnemonic": "v_dual_dot2acc_f32_f16", "dst": "v0"},
        {"mnemonic": "v_dual_cndmask_b32", "dst": "v1"},
        gfx_arch="GFX11/RDNA3",
    )
    assert any("not a valid VOPD OpX opcode" in e for e in err_slot_xy)
    assert any("not a valid VOPD OpY opcode" in e for e in err_slot_xy)

    err_parity_lit_bank = amd_rdna.validate_vopd_pairing(
        {"mnemonic": "v_dual_add_f32", "dst": "v0", "src0": "0x3f800000", "src1": "v2"},
        {"mnemonic": "v_dual_mul_f32", "dst": "v4", "src0": "0x40000000", "src1": "v6"},
        gfx_arch="GFX11/RDNA3",
    )
    assert any("parity conflict" in e for e in err_parity_lit_bank)
    assert any("single-literal violation" in e for e in err_parity_lit_bank)
    assert any("bank conflict" in e for e in err_parity_lit_bank)

    # 4. DPP modifiers and GFX11/GFX12 microarchitecture gates
    assert amd_rdna.validate_rdna_modifiers(["row_shr:1", "bound_ctrl:1"], encoding="DPP") == []
    assert amd_rdna.validate_rdna_modifiers(["row_shr:1"], encoding="SOP1") != []

    assert amd_rdna.validate_rdna_microarchitecture("v_wmma_f32_16x16x16_f16", gfx_arch="gfx1030") != []
    assert amd_rdna.validate_rdna_microarchitecture("v_wmma_f32_16x16x16_f16", gfx_arch="gfx1100", wave_size=64) != []
    assert amd_rdna.validate_rdna_microarchitecture("v_wmma_f32_16x16x16_f16", gfx_arch="gfx1200", wave_size=32) == []
    assert amd_rdna.validate_rdna_microarchitecture("s_delay_alu", gfx_arch="gfx1030") != []
    assert amd_rdna.validate_rdna_microarchitecture("s_delay_alu", gfx_arch="gfx1100") == []
    assert amd_rdna.validate_rdna_microarchitecture("s_barrier", gfx_arch="gfx1200") != []
    assert amd_rdna.validate_rdna_microarchitecture("s_barrier_signal", gfx_arch="gfx1100") != []
    assert amd_rdna.validate_rdna_microarchitecture("s_barrier_signal", gfx_arch="gfx1200") == []

    # 5. Lowercase gfx1200 target in check_rdna_instruction + VOPD / memory in code_block & assembly_verifier
    wmma_ok = check_rdna_instruction(
        "v_wmma_f32_16x16x16_f16",
        operands=["v[0:7]", "v[8:11]", "v[12:15]", "v[0:7]"],
        gfx_arch="gfx1200",
        wave_size=32,
    )
    assert wmma_ok.is_valid is True

    assert amd_rdna.split_rdna_vopd_line("// pure comment") == []
    cb_valid = check_code_block(
        "global_load_b32 v0, v[2:3], off\nv_dual_fmac_f32 v0, v2, v3 :: v_dual_add_f32 v1, v4, v5",
        framework="amd_rdna",
        gfx_arch="gfx1100",
    )
    assert cb_valid.is_valid is True and cb_valid.total_analyzed == 3

    cb_bad_vopd = check_code_block(
        "v_dual_fmac_f32 v0, v2, v3 :: v_abs_f32 v1, v4",
        framework="amd_rdna",
        gfx_arch="gfx1100",
    )
    assert cb_bad_vopd.is_valid is False

    comp_ok = check_rdna_assembly_compliance(
        ".amdhsa_kernel kern\nL_entry:\n@skip\nv_dual_fmac_f32 v0, v2, v3 :: v_dual_add_f32 v1, v4, v5\ns_endpgm\n",
        gfx_arch="gfx1100",
    )
    assert comp_ok.is_compliant is True and comp_ok.verified_instructions == 3
