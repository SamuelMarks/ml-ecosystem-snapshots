"""NVIDIA SASS (Assembly) Extractor.

Provides a static snapshot of NVIDIA SASS instructions with accurate operand modeling,
predicate guards, instruction modifiers, and multi-architecture targeting.
"""

from __future__ import annotations

import json
import os
import re
import typing
from enum import Enum

from ml_switcheroo_types.ghost import (
    SASS_ENCODING_FORMS,
    SM_ARCH_PROFILES,
    GhostParam,
    GhostRef,
    IsaControlCodesSpec,
    IsaStructuredOperandSpec,
    ParameterKind,
    SassBitfieldSlice,
    SassEncodingFormSpec,
    SassEncodingSliceKind,
    SassPipeClass,
    SemanticTier,
    SmArchProfileSpec,
    get_sass_encoding_forms,
    resolve_sm_arch_profile,
)

from ml_ecosystem_snapshots.frameworks._base import CollectorDomain, DomainCollectorAdapter

from ..models import (
    ExtendedGhostParam,
    ExtendedGhostRef,
    GhostIsaRef,
    IRParameterRole,
    IsaInstructionRecordModel,
    JsonValue,
    OperandDirection,
)

ALL_SM_ARCHITECTURES: list[str] = [
    "sm_70",
    "sm_75",
    "sm_80",
    "sm_86",
    "sm_89",
    "sm_90",
    "sm_100",
]

DEFAULT_SASS_CONTROL_CODE_SCHEMA: dict[str, JsonValue] = {
    "latency_ticks": {
        "type": "integer",
        "description": "Cycles before destination register is ready for subsequent dependent instructions.",
        "default": 4,
    },
    "yield_flag": {
        "type": "boolean",
        "description": "Yield warp execution to warp scheduler on current cycle (Y flag).",
        "default": False,
    },
    "stall_count": {
        "type": "integer",
        "description": "Number of scheduler cycles to stall instruction issuing after this instruction (0-15).",
        "default": 1,
    },
    "read_barrier_mask": {
        "type": "integer",
        "description": "Read barrier mask (0-5 dependency barriers to wait on for register read completion).",
        "default": 0,
    },
    "write_barrier_mask": {
        "type": "integer",
        "description": "Write barrier mask (0-5 dependency barriers to set for register write completion).",
        "default": 0,
    },
    "register_reuse_flags": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Register reuse cache flags (e.g. ['R0.reuse', 'R1.reuse']).",
        "default": [],
    },
}


class SASSInstructionFamily(str, Enum):
    """Instruction families in NVIDIA SASS architecture."""

    ARITHMETIC = "arithmetic"
    MEMORY = "memory"
    TENSOR = "tensor"
    CONTROL = "control"
    BARRIER = "barrier"
    SPECIAL = "special"


class SASSModifier(str, Enum):
    """Structured enum of standard NVIDIA SASS instruction modifiers."""

    SAT = ".SAT"
    RN = ".RN"
    RZ = ".RZ"
    RM = ".RM"
    RP = ".RP"
    FTZ = ".FTZ"
    STRONG = ".STRONG"
    CG = ".CG"
    CS = ".CS"
    LU = ".LU"
    CV = ".CV"


ROUNDING_MODIFIERS: set[str] = {".RN", ".RZ", ".RM", ".RP"}
CACHE_MODIFIERS: set[str] = {".CG", ".CS", ".LU", ".CV"}
DATA_WIDTH_MODIFIERS: set[str] = {".U8", ".S8", ".U16", ".S16", ".64", ".128"}
VALID_SASS_SPECIAL_REGISTERS: frozenset[str] = frozenset(
    {
        "SR_TID.X",
        "SR_TID.Y",
        "SR_TID.Z",
        "SR_NTID.X",
        "SR_NTID.Y",
        "SR_NTID.Z",
        "SR_CTAID.X",
        "SR_CTAID.Y",
        "SR_CTAID.Z",
        "SR_NCTAID.X",
        "SR_NCTAID.Y",
        "SR_NCTAID.Z",
        "SR_LANEID",
        "SR_WARPID",
        "SR_SMID",
        "SR_CLOCKLO",
        "SR_CLOCKHI",
        "SR_GLOBALTIMERLO",
        "SR_GLOBALTIMERHI",
    }
)
_BARRIER_FAMILY_PREFIXES: tuple[str, ...] = (
    "BAR",
    "DEPBAR",
    "SYNC",
    "FENCE",
    "MEMBAR",
    "MBARRIER",
    "WARPGROUP",
    "UTMACMDFLUSH",
    "BSSY",
    "BSYNC",
)
_CONTROL_FAMILY_PREFIXES: tuple[str, ...] = (
    "BRA",
    "RET",
    "EXIT",
    "WARPSYNC",
    "JMP",
    "CALL",
    "BR",
    "YIELD",
    "NANOSLEEP",
)
_TENSOR_FAMILY_PREFIXES: tuple[str, ...] = ("HMMA", "IMMA", "BMMA", "DMMA", "WGMMA", "UTCMMA")
_MEMORY_FAMILY_PREFIXES: tuple[str, ...] = (
    "LD",
    "LDG",
    "LDS",
    "LDL",
    "LDC",
    "LDTM",
    "ULDC",
    "ST",
    "STG",
    "STS",
    "STL",
    "STTM",
    "ATOM",
    "ATOMG",
    "ATOMS",
    "RED",
    "TMA",
    "UTMALDG",
    "UTMASTG",
    "LDGSTS",
    "LDSM",
)
_SPECIAL_FAMILY_PREFIXES: tuple[str, ...] = (
    "MUFU",
    "COS",
    "SIN",
    "EX2",
    "LG2",
    "RCP",
    "RSQ",
    "S2R",
    "S2UR",
    "R2UR",
    "SHFL",
    "VOTE",
)


def get_sass_instruction_family(mnemonic: str) -> str:
    """Determine the SASS instruction family based on mnemonic pattern.

    Args:
        mnemonic: The instruction mnemonic (e.g. 'FADD', 'LDG', 'HMMA.16816.F32', 'UTCMMA').

    Returns:
        The instruction family string.
    """
    m = mnemonic.upper().strip()
    if m.startswith(_BARRIER_FAMILY_PREFIXES):
        return SASSInstructionFamily.BARRIER.value
    if m.startswith(_CONTROL_FAMILY_PREFIXES):
        return SASSInstructionFamily.CONTROL.value
    if m.startswith(_TENSOR_FAMILY_PREFIXES):
        return SASSInstructionFamily.TENSOR.value
    if m.startswith(_MEMORY_FAMILY_PREFIXES):
        return SASSInstructionFamily.MEMORY.value
    if m.startswith(_SPECIAL_FAMILY_PREFIXES):
        return SASSInstructionFamily.SPECIAL.value
    return SASSInstructionFamily.ARITHMETIC.value


def get_sass_latency_range(family: str, sm_arch: str | None = None) -> tuple[int, int]:
    """Retrieve the legal cycle latency bounds for an instruction family on target architecture.

    Args:
        family: Instruction family name ('arithmetic', 'memory', 'tensor', 'special', 'control', 'barrier').
        sm_arch: Target SM architecture string (e.g. 'sm_80', 'sm_90').

    Returns:
        Tuple of (min_latency_cycles, max_latency_cycles).
    """
    arch = sm_arch.lower().strip() if sm_arch else "sm_80"
    is_modern = arch in ("sm_90", "sm_100")

    if family == SASSInstructionFamily.ARITHMETIC.value:
        return (3, 5) if is_modern else (4, 6)
    if family == SASSInstructionFamily.MEMORY.value:
        return (16, 256) if is_modern else (19, 256)
    if family == SASSInstructionFamily.TENSOR.value:
        return (16, 32) if is_modern else (8, 16)
    if family == SASSInstructionFamily.SPECIAL.value:
        return (14, 16)
    if family in (
        SASSInstructionFamily.CONTROL.value,
        SASSInstructionFamily.BARRIER.value,
    ):
        return (1, 4)
    return (1, 16)


def _validate_sass_register_pair_or_quad(operand: str, start_idx: int, end_idx: int) -> list[str]:
    """Validate 64-bit register pair or 128-bit register quad alignment and index bounds.

    Args:
        operand: Original register operand string for diagnostic messages.
        start_idx: Starting register index in the range.
        end_idx: Ending register index in the range.

    Returns:
        List of alignment or range validation error messages.
    """
    if start_idx > 255 or end_idx > 255:
        return [f"Register index out of range in '{operand}': max register index is R255."]
    span = end_idx - start_idx
    if span == 1:
        if start_idx % 2 != 0:
            return [f"64-bit register pair '{operand}' must start on an even register index (got R{start_idx})."]
        return []
    if span == 3:
        if start_idx % 4 != 0:
            return [f"128-bit register quad '{operand}' must start on a modulo-4 register index (got R{start_idx})."]
        return []
    return [f"Invalid register span in '{operand}': expected pair (span 1) or quad (span 3), got span {span}."]


def _validate_sass_uniform_register_pair(
    operand: str,
    start_idx: int,
    end_idx: int,
    sm_arch: str | None,
) -> list[str]:
    """Validate uniform register pair architecture support, index bounds, and alignment.

    Args:
        operand: Original uniform register pair operand string.
        start_idx: Starting uniform register index.
        end_idx: Ending uniform register index.
        sm_arch: Target SM architecture identifier.

    Returns:
        List of uniform register pair validation error messages.
    """
    errors: list[str] = []
    if sm_arch == "sm_70":
        errors.append(
            f"Uniform registers (UR) are only supported on sm_75+ architectures, but target architecture is '{sm_arch}'."
        )
    if start_idx > 63 or end_idx > 63:
        errors.append(f"Uniform register index out of range in '{operand}': max is UR63.")
    elif end_idx - start_idx != 1:
        errors.append(f"Invalid uniform register pair span in '{operand}': expected span 1, got {end_idx - start_idx}.")
    elif start_idx % 2 != 0:
        errors.append(f"Uniform register pair '{operand}' must start on an even register index (got UR{start_idx}).")
    return errors


def _validate_sass_scalar_register(cleaned: str, sm_arch: str | None) -> list[str]:
    """Validate a single non-pair SASS scalar, uniform, predicate, or barrier register token.

    Args:
        cleaned: Cleaned register token stripped of reuse flags and predicate prefixes.
        sm_arch: Target SM architecture identifier.

    Returns:
        List of register bounds or architecture compatibility error messages.
    """
    errors: list[str] = []
    r_match = re.match(r"^R(\d+)$", cleaned, re.IGNORECASE)
    if r_match and int(r_match.group(1)) > 255:
        errors.append(f"32-bit vector register index R{int(r_match.group(1))} out of range (R0-R255).")

    ur_match = re.match(r"^UR(\d+)$", cleaned, re.IGNORECASE)
    if cleaned.upper() == "URZ" or ur_match:
        if sm_arch == "sm_70":
            errors.append(
                f"Uniform registers (UR) are only supported on sm_75+ architectures, but target architecture is '{sm_arch}'."
            )
        if ur_match and int(ur_match.group(1)) > 63:
            errors.append(f"Uniform register index UR{int(ur_match.group(1))} out of range (UR0-UR63).")

    p_match = re.match(r"^!?P(\d+)$", cleaned, re.IGNORECASE)
    if p_match and int(p_match.group(1)) > 7:
        errors.append(f"Predicate register index P{int(p_match.group(1))} out of range (P0-P7).")

    up_match = re.match(r"^!?UP(\d+)$", cleaned, re.IGNORECASE)
    if cleaned.upper() in ("UPT", "!UPT") or up_match:
        if sm_arch == "sm_70":
            errors.append(
                f"Uniform predicate registers (UP) are only supported on sm_75+ architectures, but target architecture is '{sm_arch}'."
            )
        if up_match and int(up_match.group(1)) > 7:
            errors.append(f"Uniform predicate register index UP{int(up_match.group(1))} out of range (UP0-UP7).")

    b_match = re.match(r"^B(\d+)$", cleaned, re.IGNORECASE)
    if b_match and int(b_match.group(1)) > 15:
        errors.append(f"Barrier register index B{int(b_match.group(1))} out of range (B0-B15).")

    return errors


def _validate_sass_64bit_reg_suffix(cleaned: str, sm_arch: str | None) -> list[str]:
    """Validate `.64` 64-bit register-pair alignment and bounds on `R<n>.64` and `UR<n>.64`.

    Args:
        cleaned: Cleaned register token stripped of brackets, reuse flags, and predicate prefixes.
        sm_arch: Target SM architecture identifier.

    Returns:
        List of 64-bit register-pair alignment or range error messages.
    """
    r64_match = re.match(r"^R(\d+)\.64$", cleaned, re.IGNORECASE)
    if r64_match:
        idx = int(r64_match.group(1))
        if idx > 254 or idx % 2 != 0:
            return [f"64-bit register pair '{cleaned}' must start on an even register index in R0..R254 (got R{idx})."]
        return []

    ur64_match = re.match(r"^UR(\d+)\.64$", cleaned, re.IGNORECASE)
    if ur64_match:
        errors: list[str] = []
        if sm_arch == "sm_70":
            errors.append(
                f"Uniform registers (UR) are only supported on sm_75+ architectures, but target architecture is '{sm_arch}'."
            )
        u_idx = int(ur64_match.group(1))
        if u_idx > 62 or u_idx % 2 != 0:
            errors.append(
                f"Uniform 64-bit register pair '{cleaned}' must start on an even register index in UR0..UR62 (got UR{u_idx})."
            )
        return errors
    return []


def _validate_sass_tmem_or_special_reg(cleaned: str, role: str, sm_arch: str | None) -> list[str]:
    """Validate Blackwell `TMEM0..TMEM7` tensor memory registers and `SR_*` hardware special registers.

    Args:
        cleaned: Cleaned register token stripped of brackets, reuse flags, and predicate prefixes.
        role: Operand role (`'dst'`, `'src0'`, etc.).
        sm_arch: Target SM architecture identifier.

    Returns:
        List of `TMEM` or `SR_*` validation error messages.
    """
    tmem_match = re.match(r"^TMEM(\d+)(?:\.(?:X4|X8|X16))?$", cleaned, re.IGNORECASE)
    if tmem_match:
        errors: list[str] = []
        if sm_arch and sm_arch != "sm_100":
            errors.append(
                f"Tensor Memory registers (TMEM) are strictly supported on Blackwell (sm_100+), got '{sm_arch}'."
            )
        t_idx = int(tmem_match.group(1))
        if t_idx > 7:
            errors.append(f"Tensor Memory register index TMEM{t_idx} out of range (TMEM0-TMEM7).")
        return errors

    upper_tok = cleaned.upper()
    if upper_tok.startswith("SR_"):
        sr_errors: list[str] = []
        if role == "dst":
            sr_errors.append(f"Special register '{cleaned}' is read-only and cannot be used as a destination operand.")
        if upper_tok not in VALID_SASS_SPECIAL_REGISTERS:
            sr_errors.append(f"Unrecognized NVIDIA SASS special register '{cleaned}'.")
        return sr_errors
    return []


def validate_sass_register(operand: str, role: str = "src", sm_arch: str | None = None) -> list[str]:
    """Validate a single SASS register specification against hardware alignment and indexing rules.

    Validates:
        - 32-bit registers (R0-R255, RZ)
        - 64-bit aligned register pairs (R0:R1, R2.64 requiring even starting index and 0 <= n <= 254)
        - 128-bit aligned register quads (R0:R3, R4:R7 requiring modulo-4 starting index and 0 <= n <= 252)
        - Uniform registers (UR0-UR63, URZ) and pairs (UR0:UR1, UR2.64 requiring even starting index) on sm_75+
        - Predicate registers (P0-P7, PT) and Uniform Predicate registers (UP0-UP7, UPT) on sm_75+
        - Barrier register IDs (B0-B15), Blackwell Tensor Memory (TMEM0-TMEM7 on sm_100), and Special Registers (SR_*)
        - Legality of register reuse flags (R*.reuse) exclusively on source operand slots

    Args:
        operand: Raw operand string (e.g. 'R0', '[R2.64]', 'R0:R1', 'UR0', 'TMEM0', 'SR_TID.X', 'R0.reuse').
        role: Operand role ('dst', 'src0', 'src1', etc.).
        sm_arch: Target SM architecture (e.g. 'sm_70', 'sm_80', 'sm_90', 'sm_100').

    Returns:
        List of error strings identified during register validation.
    """
    errors: list[str] = []
    cleaned = operand.strip()

    # Check for register reuse flag
    if ".reuse" in cleaned.lower():
        if role == "dst":
            errors.append(f"Register reuse flag '.reuse' is not permitted on destination operand '{operand}'.")
        cleaned = re.sub(r"\.reuse", "", cleaned, flags=re.IGNORECASE).strip()

    # Strip predicate guard prefix '@'
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()

    # Check for memory operand wrapper like [R1], [R2.64+0x4], or [TMEM0]
    if cleaned.startswith("[") and cleaned.endswith("]"):
        inner = cleaned[1:-1].strip()
        reg_part = re.split(r"[+\-\*]", inner)[0].strip()
        if reg_part:
            return validate_sass_register(reg_part, role=role, sm_arch=sm_arch)
        return []

    # Check 64-bit / 128-bit vector register range: R<start>:R<end> or R[<start>:<end>]
    quad_pair_match = re.match(r"^R(\d+):R(\d+)$", cleaned, re.IGNORECASE) or re.match(
        r"^R\[(\d+):(\d+)\]$", cleaned, re.IGNORECASE
    )
    if quad_pair_match:
        errors.extend(
            _validate_sass_register_pair_or_quad(operand, int(quad_pair_match.group(1)), int(quad_pair_match.group(2)))
        )
        return errors

    # Check uniform register pair: UR<start>:UR<end> or UR[<start>:<end>]
    ur_pair_match = re.match(r"^UR(\d+):UR(\d+)$", cleaned, re.IGNORECASE) or re.match(
        r"^UR\[(\d+):(\d+)\]$", cleaned, re.IGNORECASE
    )
    if ur_pair_match:
        errors.extend(
            _validate_sass_uniform_register_pair(
                operand,
                int(ur_pair_match.group(1)),
                int(ur_pair_match.group(2)),
                sm_arch,
            )
        )
        return errors

    errors.extend(_validate_sass_64bit_reg_suffix(cleaned, sm_arch))
    errors.extend(_validate_sass_tmem_or_special_reg(cleaned, role, sm_arch))
    errors.extend(_validate_sass_scalar_register(cleaned, sm_arch))
    return errors


_NON_SCALAR_DEST_PREFIXES: tuple[str, ...] = (
    "ST",
    "UTMASTG",
    "UTMALDG",
    "LDGSTS",
    "UTCMMA",
    "RED",
)


def _has_register_dest_operand(mnemonic: str) -> bool:
    """Return True when operand 0 of `mnemonic` is a written destination register or predicate.

    Args:
        mnemonic: Raw or dotted SASS instruction mnemonic.

    Returns:
        False for stores, TMA/async copy/TMEM MMA, `NOP`, control flow, and barriers; True otherwise.
    """
    base = mnemonic.upper().strip().split(".", 1)[0]
    if base == "NOP" or base.startswith(_NON_SCALAR_DEST_PREFIXES):
        return False
    family = get_sass_instruction_family(base)
    return family not in (SASSInstructionFamily.CONTROL.value, SASSInstructionFamily.BARRIER.value)


def validate_sass_operand_directionality(operands: list[str], mnemonic: str) -> list[str]:
    """Validate operand directionality to ensure read-only elements are not assigned to write slots.

    Args:
        operands: List of operand strings passed to instruction.
        mnemonic: The instruction mnemonic.

    Returns:
        List of directionality error messages.
    """
    errors: list[str] = []
    if not operands:
        return errors

    if _has_register_dest_operand(mnemonic):
        dst = operands[0].strip()
        # Immediate constants cannot be destination
        if re.match(r"^-?(0x[0-9a-fA-F]+|\d+(\.\d+)?)$", dst) or dst in ("I", "FI"):
            errors.append(f"Operand 0 is a destination (write) slot and cannot be an immediate: '{dst}'.")
        elif "c[" in dst.lower() or "cx[" in dst.lower() or dst in ("c[bank][offset]", "cx[bank][offset]"):
            errors.append(f"Operand 0 is a destination (write) slot and cannot be constant bank memory: '{dst}'.")

    c_bank_count = sum(
        1
        for op in operands
        if "c[" in op.lower() or "cx[" in op.lower() or op in ("c[bank][offset]", "cx[bank][offset]")
    )
    if c_bank_count > 1:
        errors.append(
            f"Hardware resource conflict in '{mnemonic}': SASS instructions permit at most 1 constant bank reference per cycle due to shared read ports (found {c_bank_count})."
        )

    return errors


def validate_sass_modifiers(mnemonic: str, modifiers: list[str]) -> list[str]:
    """Validate instruction modifier combinations for illegal conflicts.

    Checks:
        - Conflicting IEEE-754 rounding mode modifiers (.RN, .RZ, .RM, .RP)
        - Conflicting cache policy modifiers (.CG, .CS, .LU, .CV)
        - Conflicting memory data-width modifiers (.U8, .S8, .U16, .S16, .64, .128)
        - Saturation modifier (.SAT) legality per instruction family

    Args:
        mnemonic: The instruction mnemonic.
        modifiers: List of modifiers to validate.

    Returns:
        List of modifier conflict errors.
    """
    errors: list[str] = []
    norm_mods = [m if m.startswith(".") else f".{m}" for m in modifiers]

    # Check rounding mode conflicts
    rounding_present = [m for m in norm_mods if m in ROUNDING_MODIFIERS]
    if len(rounding_present) > 1:
        errors.append(f"Conflicting rounding mode modifiers in '{mnemonic}': {sorted(rounding_present)}.")

    # Check cache policy conflicts
    cache_present = [m for m in norm_mods if m in CACHE_MODIFIERS]
    if len(cache_present) > 1:
        errors.append(f"Conflicting cache policy modifiers in '{mnemonic}': {sorted(cache_present)}.")

    # Check data-width conflicts
    width_present = [m for m in norm_mods if m in DATA_WIDTH_MODIFIERS]
    if len(width_present) > 1:
        errors.append(f"Conflicting data-width modifiers in '{mnemonic}': {sorted(width_present)}.")

    # Check .SAT validity
    if ".SAT" in norm_mods:
        family = get_sass_instruction_family(mnemonic)
        if family in (
            SASSInstructionFamily.MEMORY.value,
            SASSInstructionFamily.BARRIER.value,
            SASSInstructionFamily.CONTROL.value,
        ):
            errors.append(
                f"Saturation modifier '.SAT' is not supported on instruction family '{family}' for '{mnemonic}'."
            )

    return errors


def _validate_sass_control_timing(
    family: str,
    control_codes: typing.Mapping[str, JsonValue],
    sm_arch: str | None,
) -> list[str]:
    """Validate stall counts, dependency barrier scoreboard masks, and cycle latency bounds.

    Args:
        family: Resolved SASS instruction family name.
        control_codes: Mapping of control code field names to values.
        sm_arch: Optional target SM architecture string.

    Returns:
        List of timing or scoreboard validation error messages.
    """
    errors: list[str] = []

    if "stall_count" in control_codes:
        stall = control_codes["stall_count"]
        if not isinstance(stall, int) or stall < 0 or stall > 15:
            errors.append(f"Stall count cycle {stall} is out of valid range (0-15).")

    max_barrier = 7 if sm_arch in ("sm_90", "sm_100") else 5
    for b_field in ("read_barrier_mask", "write_barrier_mask"):
        if b_field in control_codes:
            mask = control_codes[b_field]
            if not isinstance(mask, int) or mask < 0 or mask > max_barrier:
                name = "Read" if "read" in b_field else "Write"
                errors.append(f"{name} dependency barrier scoreboard {mask} is out of valid range (0-{max_barrier}).")

    if "latency_ticks" in control_codes and sm_arch:
        latency = control_codes["latency_ticks"]
        min_ticks, max_ticks = get_sass_latency_range(family, sm_arch)
        if not isinstance(latency, int) or latency < min_ticks or latency > max_ticks:
            errors.append(
                f"Latency ticks {latency} out of bounds for {family} on {sm_arch}: expected between {min_ticks} and {max_ticks} cycles."
            )

    return errors


def _validate_sass_arch_opcode_gate(mnemonic: str, sm_arch: str | None) -> list[str]:
    """Validate SM architecture gating for Hopper (`sm_90+`) and Blackwell (`sm_100+`) instructions.

    Args:
        mnemonic: Uppercase or mixed-case SASS mnemonic.
        sm_arch: Optional target SM architecture identifier.

    Returns:
        List of architecture compatibility errors.
    """
    if not sm_arch:
        return []
    m = mnemonic.upper().strip()
    if m.startswith(("UTCMMA", "LDTM", "STTM")) and sm_arch != "sm_100":
        return [f"Instruction '{mnemonic}' requires Blackwell architecture (sm_100+), got '{sm_arch}'."]
    if (
        m.startswith(("WGMMA", "UTMALDG", "UTMASTG", "UTMACMDFLUSH", "WARPGROUP", "FENCE")) or "TMA" in m
    ) and sm_arch not in (
        "sm_90",
        "sm_100",
    ):
        return [f"Instruction '{mnemonic}' requires Hopper or Blackwell architecture (sm_90+), got '{sm_arch}'."]
    return []


def validate_sass_control_code(
    mnemonic: str,
    control_codes: typing.Mapping[str, JsonValue],
    sm_arch: str | None = None,
) -> list[str]:
    """Validate control code attributes according to microarchitecture hardware constraints.

    Args:
        mnemonic: Instruction mnemonic.
        control_codes: Dictionary containing control code specifications.
        sm_arch: Target SM architecture string.

    Returns:
        List of control code error messages.
    """
    family = get_sass_instruction_family(mnemonic)
    errors = _validate_sass_control_timing(family, control_codes, sm_arch)

    # Register reuse cache flags (.reuse) validation
    if "register_reuse_flags" in control_codes:
        reuse_flags = control_codes["register_reuse_flags"]
        if isinstance(reuse_flags, list):
            for rf in reuse_flags:
                rf_str = str(rf)
                if not rf_str.endswith(".reuse"):
                    errors.append(f"Malformed register reuse flag '{rf_str}': expected 'R*.reuse'.")
                reg_clean = rf_str.replace(".reuse", "")
                reg_errs = validate_sass_register(reg_clean, sm_arch=sm_arch)
                errors.extend(reg_errs)

    # Dual-issue restrictions
    if control_codes.get("dual_issue") and family in (
        SASSInstructionFamily.TENSOR.value,
        SASSInstructionFamily.BARRIER.value,
    ):
        errors.append(f"Instruction '{mnemonic}' in family '{family}' does not support dual-issue execution.")

    errors.extend(_validate_sass_arch_opcode_gate(mnemonic, sm_arch))
    return errors


_SASS_CTRL_PREFIX_RE: re.Pattern[str] = re.compile(r"^(?:\[[^\]]+\]|\{[^}]+\})\s*")


def _strip_sass_comments_and_ctrl(line: str) -> str:
    """Strip inline `/*...*/` comments, trailing `//` comments, semicolons, and leading control-code brackets.

    Args:
        line: Raw SASS assembly line.

    Returns:
        Cleaned instruction text ready for predicate and opcode extraction.
    """
    no_block = re.sub(r"/\*.*?\*/", "", line)
    no_line_comment = no_block.split("//", 1)[0].strip().rstrip(";").strip()
    return _SASS_CTRL_PREFIX_RE.sub("", no_line_comment).strip()


def tokenize_sass_line(
    line: str,
) -> tuple[str | None, str, list[str], list[str]]:
    """Tokenize a SASS assembly line into predicate, mnemonic, modifiers, and operands.

    Supports raw `nvdisasm` `/*0010*/` PC comments, `[B------:R-:W-:Y:S04]` or `{!4}`
    control-code prefixes, `@P0`/`@!UP0`/`@PT` predicate guards, and trailing `//` comments.

    Args:
        line: A single SASS assembly instruction line (e.g. '@P0 FADD.FTZ.RN R0, R1, R2;').

    Returns:
        A tuple of (predicate, base_mnemonic, modifiers, operands).
    """
    clean = _strip_sass_comments_and_ctrl(line)
    if not clean:
        return None, "", [], []

    predicate = None
    pred_match = re.match(r"^(@!?U?P\d+|@!?PT|@!?UPT)\s+(.*)$", clean)
    if pred_match:
        predicate = pred_match.group(1)
        clean = _SASS_CTRL_PREFIX_RE.sub("", pred_match.group(2).strip()).strip()

    tokens = clean.split(None, 1)
    inst_token = tokens[0]
    operands_part = tokens[1] if len(tokens) > 1 else ""

    subtokens = inst_token.split(".")
    base_mnemonic = subtokens[0].upper()
    modifiers = [f".{m}" for m in subtokens[1:] if m]

    operands = [op.strip() for op in operands_part.split(",") if op.strip()]
    return predicate, base_mnemonic, modifiers, operands


def resolve_sm_architectures(
    arch_spec: str | typing.Sequence[str] | JsonValue,
) -> list[str]:
    """Resolve an SM architecture specification into discrete targeted SM architectures.

    Args:
        arch_spec: Architecture specification string (e.g. 'sm_80+', 'sm_70+') or list of discrete SM archs.

    Returns:
        List of discrete SM architectures targeted (sm_70 through sm_100).
    """
    if not arch_spec:
        return list(ALL_SM_ARCHITECTURES)
    if isinstance(arch_spec, list):
        return [str(a) for a in arch_spec if str(a) in ALL_SM_ARCHITECTURES]
    clean = str(arch_spec).lower().strip()
    if clean.endswith("+"):
        base = clean[:-1]
        if base in ALL_SM_ARCHITECTURES:
            idx = ALL_SM_ARCHITECTURES.index(base)
            return ALL_SM_ARCHITECTURES[idx:]
    if clean in ALL_SM_ARCHITECTURES:
        return [clean]
    return list(ALL_SM_ARCHITECTURES)


_SASS_OPERAND_TYPE_MAP: dict[str, str] = {
    "R": "R",
    "RegOperand": "R",
    "UR": "UR",
    "UniformRegOperand": "UR",
    "P": "P",
    "PredicateOperand": "P",
    "UP": "UP",
    "B": "B",
    "TMEM": "TMEM",
    "SR": "SR",
    "I": "I",
    "IntIMMOperand": "I",
    "FI": "FI",
    "FloatIMMOperand": "FI",
    "ADDR": "ADDR",
    "AddressOperand": "ADDR",
}


def normalize_sass_operand_type(raw_op: str) -> str:
    """Normalize raw operand names into canonical SASS operand categories.

    Maps:
        'R' -> 32-bit vector register
        'UR' -> Uniform register
        'P' -> Predicate register
        'I' -> Integer immediate
        'FI' -> Float immediate
        'ADDR' -> Memory address
        'c[x][y]' -> Constant bank memory c[bank][offset]

    Args:
        raw_op: Raw operand string from ISA metadata.

    Returns:
        Canonical operand category string.
    """
    cleaned = raw_op.strip()
    if cleaned in _SASS_OPERAND_TYPE_MAP:
        return _SASS_OPERAND_TYPE_MAP[cleaned]
    if "cx[" in cleaned:
        return "cx[bank][offset]"
    if "c[" in cleaned:
        return "c[bank][offset]"
    return cleaned


def _classify_sass_operand_reg_classes(op: str) -> list[str]:
    """Classify the register and constant-bank classes referenced by a SASS operand token.

    Args:
        op: Raw SASS operand token string.

    Returns:
        List of canonical register class identifiers ('TMEM', 'SR', 'UR', 'R', 'P', 'UP', 'B', 'CBANK').
    """
    reg_classes: list[str] = []
    op_u = op.upper().strip("[]")
    if "TMEM" in op_u:
        reg_classes.append("TMEM")
        return reg_classes
    if op_u.startswith("SR_") or op_u == "SR":
        reg_classes.append("SR")
        return reg_classes
    if "UR" in op_u:
        reg_classes.append("UR")
    if "R" in op_u and "UR" not in op_u and "BAR" not in op_u:
        reg_classes.append("R")
    if "P" in op_u and "UP" not in op_u and "DEPBAR" not in op_u:
        reg_classes.append("P")
    if "UP" in op_u:
        reg_classes.append("UP")
    if "B" in op_u:
        reg_classes.append("B")
    if "C[" in op_u or "CX[" in op_u:
        reg_classes.append("CBANK")
    return reg_classes


def build_structured_sass_operands(operands: list[str], mnemonic: str) -> list[dict[str, JsonValue]]:
    """Build structured operand records detailing roles, register classes, and immediate constraints.

    Args:
        operands: Raw list of operand tokens (e.g. ['R0', 'R1', 'c[0x0][0x10]']).
        mnemonic: Instruction mnemonic (e.g. 'FADD', 'STG', 'BRA').

    Returns:
        List of structured operand dictionaries detailing index, role, register_classes, and imm limits.
    """
    structured: list[dict[str, JsonValue]] = []
    is_store = mnemonic.startswith("ST")
    is_branch = mnemonic in ("BRA", "BRX", "JMP", "JMX", "CALL", "RET")
    is_barrier = mnemonic in ("DEPBAR", "BAR", "SYNC", "WARPSYNC")

    for idx, op in enumerate(operands):
        role = "dest" if idx == 0 and not (is_store or is_branch or is_barrier) else f"src{idx - 1 if idx > 0 else 0}"
        if is_store and idx == 0:
            role = "address"
        elif is_branch:
            role = "target"
        elif is_barrier:
            role = "barrier"

        reg_classes = _classify_sass_operand_reg_classes(op)

        imm_type: str | None = None
        if re.match(r"^-?\d+\.\d+", op):
            imm_type = "float32"
        elif re.match(r"^-?(0x[0-9a-fA-F]+|\d+)$", op):
            imm_type = "int32"

        rec: dict[str, JsonValue] = {
            "index": idx,
            "raw_token": op,
            "role": role,
            "register_classes": list(reg_classes),
        }
        if imm_type:
            rec["immediate_type"] = imm_type
        structured.append(rec)
    return structured


def parse_sass_modifiers(modifiers: list[str]) -> list[str]:
    """Parse and normalize instruction modifiers into validated structured representations.

    Args:
        modifiers: List of raw modifier strings (e.g. ['SAT', 'RN'] or ['.SAT', '.RN']).

    Returns:
        List of normalized modifier strings.
    """
    normalized: list[str] = []
    for mod in modifiers:
        prefix = mod if str(mod).startswith(".") else f".{mod}"
        if prefix not in normalized:
            normalized.append(prefix)
    return sorted(normalized)


def _get_canonical_fallback_sass() -> list[IsaInstructionRecordModel]:
    """Generate canonical baseline SASS instructions for offline operation when unbuilt.

    Returns:
        List of SASS instruction records covering sm_70 through sm_100.
    """
    from ..tools.scrape_nvidia_sass import build_expanded_sass_catalog

    all_sm: list[JsonValue] = ["sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"]
    sm75_plus: list[JsonValue] = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"]
    sm80_plus: list[JsonValue] = ["sm_80", "sm_86", "sm_89", "sm_90", "sm_100"]
    sm90_plus: list[JsonValue] = ["sm_90", "sm_100"]
    sm100_only: list[JsonValue] = ["sm_100"]
    fp_mods: list[JsonValue] = [".FTZ", ".SAT", ".RN", ".RZ", ".RM", ".RP", ".F16", ".F32", ".BF16"]
    cmp_mods: list[JsonValue] = [
        ".LT",
        ".LE",
        ".EQ",
        ".NE",
        ".GT",
        ".GE",
        ".LTU",
        ".LEU",
        ".GTU",
        ".GEU",
        ".NUM",
        ".NAN",
        ".AND",
        ".OR",
        ".XOR",
        ".FTZ",
        ".U32",
        ".S32",
        ".EX",
    ]
    mem_mods: list[JsonValue] = [
        ".E",
        ".U8",
        ".S8",
        ".U16",
        ".S16",
        ".32",
        ".64",
        ".128",
        ".STRONG",
        ".SYS",
        ".CTA",
        ".GPU",
        ".CONSTANT",
        ".EF",
        ".LU",
        ".CG",
        ".CS",
        ".CV",
        ".BYPASS",
        ".LTC128B",
    ]

    base: list[dict[str, JsonValue]] = [
        {
            "mnemonic": "MOV",
            "modifiers": [".32", ".64"],
            "operands": [["R", "R"], ["R", "CBANK"], ["R", "IMM"], ["R", "c[bank][offset]"]],
            "architecture": all_sm,
            "description": "Move register, constant, or immediate.",
        },
        {
            "mnemonic": "MOV32I",
            "modifiers": [],
            "operands": [["R", "I"]],
            "architecture": all_sm,
            "description": "Move 32-bit immediate constant to register.",
        },
        {
            "mnemonic": "POPC",
            "modifiers": [],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Population count (count set 1-bits).",
        },
        {
            "mnemonic": "FLO",
            "modifiers": [".U32", ".S32", ".SH"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Find leading one bit.",
        },
        {
            "mnemonic": "BREV",
            "modifiers": [],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Bitwise reverse 32-bit word.",
        },
        {
            "mnemonic": "SGXT",
            "modifiers": [".S32", ".U32"],
            "operands": [["R", "R", "I"], ["R", "R", "R"]],
            "architecture": all_sm,
            "description": "Sign-extend arbitrary bit width.",
        },
        {
            "mnemonic": "BMSK",
            "modifiers": [".C", ".W"],
            "operands": [["R", "R", "R"], ["R", "I", "I"]],
            "architecture": all_sm,
            "description": "Bitmask generation from position and width.",
        },
        {
            "mnemonic": "FADD",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R"], ["R", "R", "FI"], ["R", "R", "c[bank][offset]"]],
            "architecture": all_sm,
            "description": "Floating point addition.",
        },
        {
            "mnemonic": "FSUB",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R"]],
            "architecture": all_sm,
            "description": "Floating point subtraction alias (canonicalized to FADD -Rb).",
        },
        {
            "mnemonic": "FMUL",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R"], ["R", "R", "FI"], ["R", "R", "c[bank][offset]"]],
            "architecture": all_sm,
            "description": "Floating point multiplication.",
        },
        {
            "mnemonic": "FFMA",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R", "R"], ["R", "R", "FI", "R"], ["R", "R", "c[bank][offset]", "R"]],
            "architecture": all_sm,
            "description": "Floating point fused multiply-add.",
        },
        {
            "mnemonic": "FMNMX",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R", "P"]],
            "architecture": all_sm,
            "description": "Floating point minimum/maximum selected by predicate.",
        },
        {
            "mnemonic": "FSEL",
            "modifiers": fp_mods,
            "operands": [["R", "R", "R", "P"]],
            "architecture": all_sm,
            "description": "Floating point predicated select.",
        },
        {
            "mnemonic": "FSETP",
            "modifiers": cmp_mods,
            "operands": [["P", "P", "R", "R", "P"], ["P", "P", "R", "FI", "P"]],
            "architecture": all_sm,
            "description": "Floating point compare and set predicate.",
        },
        {
            "mnemonic": "ISETP",
            "modifiers": cmp_mods,
            "operands": [["P", "P", "R", "R", "P"], ["P", "P", "R", "I", "P"]],
            "architecture": all_sm,
            "description": "Integer compare and set predicate.",
        },
        {
            "mnemonic": "IADD",
            "modifiers": [".X", ".PO"],
            "operands": [["R", "R", "R"]],
            "architecture": all_sm,
            "description": "Integer addition.",
        },
        {
            "mnemonic": "IADD3",
            "modifiers": [".X"],
            "operands": [["R", "R", "R", "R"], ["R", "P", "R", "R", "R"], ["R", "P", "P", "R", "R", "R"]],
            "architecture": all_sm,
            "description": "3-input integer addition with optional carry predicates.",
        },
        {
            "mnemonic": "IMAD",
            "modifiers": [".MOV", ".WIDE", ".HI", ".U32", ".S32", ".X"],
            "operands": [["R", "R", "R", "R"], ["R", "R", "R", "R", "P"]],
            "architecture": all_sm,
            "description": "Integer multiply-add (32-bit and 64-bit .WIDE).",
        },
        {
            "mnemonic": "LEA",
            "modifiers": [".HI", ".X", ".SX32"],
            "operands": [["R", "R", "R", "I"], ["R", "P", "R", "R", "I"]],
            "architecture": all_sm,
            "description": "Load effective address (shifted integer addition).",
        },
        {
            "mnemonic": "LOP3",
            "modifiers": [".LUT", ".P"],
            "operands": [["R", "R", "R", "R", "I", "P"]],
            "architecture": all_sm,
            "description": "3-input arbitrary bitwise truth-table lookup operation.",
        },
        {
            "mnemonic": "PLOP3",
            "modifiers": [".LUT"],
            "operands": [["P", "P", "P", "P", "P", "I", "I"]],
            "architecture": all_sm,
            "description": "3-input predicate truth-table lookup operation.",
        },
        {
            "mnemonic": "SHF",
            "modifiers": [".L", ".R", ".W", ".U32", ".S32", ".U64", ".S64", ".HI"],
            "operands": [["R", "R", "R", "R"], ["R", "R", "I", "R"]],
            "architecture": all_sm,
            "description": "Funnel shift left or right.",
        },
        {
            "mnemonic": "PRMT",
            "modifiers": [".F4E", ".B4E", ".RC8", ".ECL", ".ECR", ".RC16"],
            "operands": [["R", "R", "R", "R"], ["R", "R", "I", "R"]],
            "architecture": all_sm,
            "description": "Byte permute across register pair.",
        },
        {
            "mnemonic": "SEL",
            "modifiers": [],
            "operands": [["R", "R", "R", "P"]],
            "architecture": all_sm,
            "description": "Predicated register select.",
        },
        {
            "mnemonic": "MUFU",
            "modifiers": [".COS", ".SIN", ".EX2", ".LG2", ".RCP", ".RSQ", ".RCP64H", ".RSQ64H", ".SQRT", ".TANH"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Multi-function special transcendental math unit instruction.",
        },
        {
            "mnemonic": "F2F",
            "modifiers": [".F16", ".F32", ".F64", ".BF16", ".RN", ".RZ"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Floating-point to floating-point precision conversion.",
        },
        {
            "mnemonic": "F2I",
            "modifiers": [".S32", ".U32", ".S64", ".U64", ".F32", ".TRUNC", ".RN"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Floating-point to integer conversion.",
        },
        {
            "mnemonic": "I2F",
            "modifiers": [".F32", ".F64", ".S32", ".U32", ".RN"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Integer to floating-point conversion.",
        },
        {
            "mnemonic": "I2I",
            "modifiers": [".S32", ".U32", ".S16", ".U16", ".S8", ".U8", ".SAT"],
            "operands": [["R", "R"]],
            "architecture": all_sm,
            "description": "Integer to integer width conversion.",
        },
        {
            "mnemonic": "ULDC",
            "modifiers": [".U8", ".S8", ".U16", ".S16", ".32", ".64"],
            "operands": [["UR", "c[bank][offset]"]],
            "architecture": sm75_plus,
            "description": "Uniform load from constant bank into uniform register.",
        },
        {
            "mnemonic": "UMOV",
            "modifiers": [".32", ".64"],
            "operands": [["UR", "UR"], ["UR", "I"]],
            "architecture": sm75_plus,
            "description": "Uniform register or immediate move.",
        },
        {
            "mnemonic": "UIADD3",
            "modifiers": [".64", ".X"],
            "operands": [["UR", "UR", "UR", "UR"], ["UR", "UP", "UR", "UR", "UR"]],
            "architecture": sm75_plus,
            "description": "Uniform 3-input integer addition.",
        },
        {
            "mnemonic": "UIMAD",
            "modifiers": [".U32", ".S32", ".WIDE"],
            "operands": [["UR", "UR", "UR", "UR"]],
            "architecture": sm75_plus,
            "description": "Uniform integer multiply-add.",
        },
        {
            "mnemonic": "ULEA",
            "modifiers": [".HI", ".X", ".64"],
            "operands": [["UR", "UR", "UR", "I"]],
            "architecture": sm75_plus,
            "description": "Uniform load effective address.",
        },
        {
            "mnemonic": "ULOP3",
            "modifiers": [".LUT"],
            "operands": [["UR", "UR", "UR", "UR", "I", "UP"]],
            "architecture": sm75_plus,
            "description": "Uniform 3-input bitwise lookup table operation.",
        },
        {
            "mnemonic": "USETP",
            "modifiers": cmp_mods,
            "operands": [["UP", "UP", "UR", "UR", "UP"]],
            "architecture": sm75_plus,
            "description": "Uniform integer compare and set uniform predicate.",
        },
        {
            "mnemonic": "USHF",
            "modifiers": [".L", ".R", ".W", ".U32", ".S32", ".U64", ".S64", ".HI"],
            "operands": [["UR", "UR", "UR", "UR"], ["UR", "UR", "I", "UR"]],
            "architecture": sm75_plus,
            "description": "Uniform funnel shift.",
        },
        {
            "mnemonic": "S2UR",
            "modifiers": [],
            "operands": [["UR", "SR"]],
            "architecture": sm75_plus,
            "description": "Move special register (e.g. SR_CTAID.X) to uniform register.",
        },
        {
            "mnemonic": "R2UR",
            "modifiers": [],
            "operands": [["UR", "R"]],
            "architecture": sm80_plus,
            "description": "Broadcast warp-uniform thread register to uniform register.",
        },
        {
            "mnemonic": "S2R",
            "modifiers": [],
            "operands": [["R", "SR"]],
            "architecture": all_sm,
            "description": "Special register to general register.",
        },
        {
            "mnemonic": "LDG",
            "modifiers": mem_mods,
            "operands": [["R", "ADDR"]],
            "architecture": all_sm,
            "description": "Load from global memory.",
        },
        {
            "mnemonic": "LDS",
            "modifiers": [".U8", ".S8", ".U16", ".S16", ".16", ".32", ".64", ".128", *mem_mods],
            "operands": [["R", "ADDR"]],
            "architecture": all_sm,
            "description": "Load from shared memory.",
        },
        {
            "mnemonic": "LDC",
            "modifiers": mem_mods,
            "operands": [["R", "c[bank][offset]"]],
            "architecture": all_sm,
            "description": "Load from constant memory bank.",
        },
        {
            "mnemonic": "LDL",
            "modifiers": mem_mods,
            "operands": [["R", "ADDR"]],
            "architecture": all_sm,
            "description": "Load from thread-local memory.",
        },
        {
            "mnemonic": "STG",
            "modifiers": mem_mods,
            "operands": [["ADDR", "R"]],
            "architecture": all_sm,
            "description": "Store to global memory.",
        },
        {
            "mnemonic": "STS",
            "modifiers": [".U8", ".S8", ".U16", ".S16", ".16", ".32", ".64", ".128", *mem_mods],
            "operands": [["ADDR", "R"]],
            "architecture": all_sm,
            "description": "Store to shared memory.",
        },
        {
            "mnemonic": "STL",
            "modifiers": mem_mods,
            "operands": [["ADDR", "R"]],
            "architecture": all_sm,
            "description": "Store to thread-local memory.",
        },
        {
            "mnemonic": "SHFL",
            "modifiers": [".SYNC", ".IDX", ".BFLY", ".UP", ".DOWN"],
            "operands": [["R", "P", "R", "R", "R"], ["R", "P", "R", "I", "I"]],
            "architecture": all_sm,
            "description": "Warp-synchronous register shuffle.",
        },
        {
            "mnemonic": "VOTE",
            "modifiers": [".ANY", ".ALL", ".UNI", ".BALLOT"],
            "operands": [["R", "P", "P"]],
            "architecture": all_sm,
            "description": "Warp-wide predicate ballot and reduction vote.",
        },
        {
            "mnemonic": "BRA",
            "modifiers": [".U", ".CONV", ".DIV"],
            "operands": [["ADDR"], ["P", "ADDR"]],
            "architecture": all_sm,
            "description": "Branch relative.",
        },
        {
            "mnemonic": "BRX",
            "modifiers": [],
            "operands": [["R", "ADDR"]],
            "architecture": all_sm,
            "description": "Indirect indexed relative branch.",
        },
        {
            "mnemonic": "CALL",
            "modifiers": [".ABS", ".REL", ".NOINC"],
            "operands": [["ADDR"]],
            "architecture": all_sm,
            "description": "Call device subroutine.",
        },
        {
            "mnemonic": "BSSY",
            "modifiers": [],
            "operands": [["B", "ADDR"]],
            "architecture": all_sm,
            "description": "Set warp convergence barrier target.",
        },
        {
            "mnemonic": "BSYNC",
            "modifiers": [],
            "operands": [["B"]],
            "architecture": all_sm,
            "description": "Synchronize diverging warp threads on convergence barrier.",
        },
        {
            "mnemonic": "WARPSYNC",
            "modifiers": [],
            "operands": [["I"], ["R"]],
            "architecture": all_sm,
            "description": "Synchronize threads within a warp.",
        },
        {
            "mnemonic": "BAR",
            "modifiers": [".SYNC", ".ARRIVE", ".RED", ".DEFER_BLOCKING"],
            "operands": [["I"], ["I", "I"]],
            "architecture": all_sm,
            "description": "CTA threadblock barrier synchronization.",
        },
        {
            "mnemonic": "MEMBAR",
            "modifiers": [".CTA", ".GPU", ".SYS", ".ALL"],
            "operands": [[], ["I"]],
            "architecture": all_sm,
            "description": "Memory fence across CTA, GPU, or system scope.",
        },
        {
            "mnemonic": "FENCE",
            "modifiers": [".VIEW", ".ASYNC", ".S", ".T", ".CTA", ".GPU"],
            "operands": [[], ["I"]],
            "architecture": sm90_plus,
            "description": "Asynchronous proxy and Tensor Memory view fence.",
        },
        {
            "mnemonic": "MBARRIER",
            "modifiers": [".INIT", ".ARRIVE", ".ARRIVE_DROP", ".TEST_WAIT", ".TRY_WAIT", ".64"],
            "operands": [["ADDR"], ["ADDR", "R"], ["P", "ADDR", "R"]],
            "architecture": sm80_plus,
            "description": "Hardware shared-memory transaction barrier operation.",
        },
        {
            "mnemonic": "WARPGROUP",
            "modifiers": [".ARRIVE", ".WAIT", ".DEPBAR", ".LE"],
            "operands": [[], ["I"]],
            "architecture": sm90_plus,
            "description": "Hopper warpgroup MMA synchronization primitive.",
        },
        {
            "mnemonic": "EXIT",
            "modifiers": [],
            "operands": [[]],
            "architecture": all_sm,
            "description": "Thread execution exit.",
        },
        {
            "mnemonic": "RET",
            "modifiers": [".REL", ".NODEC"],
            "operands": [[], ["R"]],
            "architecture": all_sm,
            "description": "Return from device subroutine.",
        },
        {
            "mnemonic": "NOP",
            "modifiers": [],
            "operands": [[]],
            "architecture": all_sm,
            "description": "Architectural no-operation.",
        },
        {
            "mnemonic": "WGMMA",
            "modifiers": [
                ".MMA_ASYNC",
                ".SYNC",
                ".ALIGN",
                ".M64N64K16",
                ".M64N128K16",
                ".M64N256K16",
                ".F32",
                ".F16",
                ".BF16",
                ".TF32",
                ".E4M3",
                ".E5M2",
            ],
            "operands": [["R", "R", "R", "R"], ["R", "DESC", "DESC", "P"]],
            "architecture": sm90_plus,
            "description": "Hopper Asynchronous Warpgroup MMA.",
        },
        {
            "mnemonic": "UTMALDG",
            "modifiers": [".1D", ".2D", ".3D", ".4D", ".5D", ".MULTICAST"],
            "operands": [["ADDR", "DESC", "ADDR"], ["ADDR", "DESC", "ADDR", "R", "R"]],
            "architecture": sm90_plus,
            "description": "Tensor Memory Accelerator asynchronous bulk tensor load to shared memory.",
        },
        {
            "mnemonic": "UTMASTG",
            "modifiers": [".1D", ".2D", ".3D", ".4D", ".5D"],
            "operands": [["DESC", "ADDR", "R"], ["DESC", "ADDR", "R", "R"]],
            "architecture": sm90_plus,
            "description": "Tensor Memory Accelerator asynchronous bulk tensor store to global memory.",
        },
        {
            "mnemonic": "UTMACMDFLUSH",
            "modifiers": [],
            "operands": [[]],
            "architecture": sm90_plus,
            "description": "Flush pending Tensor Memory Accelerator asynchronous commands.",
        },
        {
            "mnemonic": "UTCMMA",
            "modifiers": [".16816", ".M64N128K16", ".M128N128K16", ".2SM", ".F32", ".F16", ".BF16", ".E4M3", ".FP4"],
            "operands": [["TMEM", "DESC", "DESC", "UR"], ["TMEM", "DESC", "DESC", "UR", "UP"]],
            "architecture": sm100_only,
            "description": "Blackwell 5th-generation Tensor Core MMA writing to Tensor Memory (TMEM).",
        },
        {
            "mnemonic": "LDTM",
            "modifiers": [".16DP256BIT", ".32DP32BIT", ".X4", ".X8"],
            "operands": [["R", "TMEM"]],
            "architecture": sm100_only,
            "description": "Blackwell Load from Tensor Memory (TMEM) into GPRs.",
        },
        {
            "mnemonic": "STTM",
            "modifiers": [".16DP256BIT", ".32DP32BIT", ".X4", ".X8"],
            "operands": [["TMEM", "R"]],
            "architecture": sm100_only,
            "description": "Blackwell Store from GPRs into Tensor Memory (TMEM).",
        },
        {
            "mnemonic": "BMMA",
            "modifiers": [".XOR", ".POPC", ".88128", ".168256", ".F16", ".BF16"],
            "operands": [["R", "R", "R", "R"]],
            "architecture": sm75_plus,
            "description": "Bit Matrix Multiply and Accumulate.",
        },
        {
            "mnemonic": "HMMA",
            "modifiers": [".884", ".1688", ".16816", ".F16", ".F32", ".BF16", ".TF32"],
            "operands": [["R", "R", "R", "R"]],
            "architecture": all_sm,
            "description": "Half/BF16/TF32 Matrix Multiply and Accumulate.",
        },
        {
            "mnemonic": "IMMA",
            "modifiers": [".8816", ".16816", ".16832", ".S8", ".U8", ".S32"],
            "operands": [["R", "R", "R", "R"]],
            "architecture": sm75_plus,
            "description": "Integer Matrix Multiply and Accumulate.",
        },
    ]
    return build_expanded_sass_catalog(base)


def _load_exhaustive_sass() -> list[IsaInstructionRecordModel]:
    """Loads the exhaustive NVIDIA SASS json dump or falls back to canonical offline catalog.

    Returns:
        The loaded JSON list of SASS instruction dictionaries.
    """
    json_path = os.path.join(os.path.dirname(__file__), "nvidia_sass_exhaustive.json")
    if not os.path.exists(json_path):
        return _get_canonical_fallback_sass()
    with open(json_path, encoding="utf-8") as f:
        data: JsonValue = json.load(f)
        if isinstance(data, dict):
            if "categories" in data and isinstance(data["categories"], dict):
                all_ops: list[IsaInstructionRecordModel] = []
                for cat_ops in data["categories"].values():
                    if isinstance(cat_ops, list):
                        all_ops.extend(
                            IsaInstructionRecordModel.model_validate(item) for item in cat_ops if isinstance(item, dict)
                        )
                return all_ops
            raw_cand = data.get("instructions") or data.get("operations") or data.get("items") or []
            return [
                IsaInstructionRecordModel.model_validate(item)
                for item in (raw_cand if isinstance(raw_cand, list) else [])
                if isinstance(item, dict)
            ]
        return [
            IsaInstructionRecordModel.model_validate(item)
            for item in (data if isinstance(data, list) else [])
            if isinstance(item, dict)
        ]


_FAMILY_TIMING_DEFAULTS: dict[str, tuple[int, int, bool, int | None, float]] = {
    SASSInstructionFamily.ARITHMETIC.value: (4, 4, True, None, 1.0),
    SASSInstructionFamily.MEMORY.value: (16, 2, True, 0, 0.5),
    SASSInstructionFamily.TENSOR.value: (16, 2, True, 0, 0.25),
    SASSInstructionFamily.SPECIAL.value: (8, 2, True, 0, 0.25),
    SASSInstructionFamily.CONTROL.value: (5, 5, True, None, 1.0),
    SASSInstructionFamily.BARRIER.value: (4, 4, True, None, 0.5),
}


def _default_sass_scheduling_profile(mnemonic: str) -> tuple[IsaControlCodesSpec, float]:
    """Compute realistic default `IsaControlCodesSpec` and `issue_rate` for a SASS mnemonic.

    Args:
        mnemonic: Uppercase or dotted SASS instruction mnemonic.

    Returns:
        Pair of `(IsaControlCodesSpec, issue_rate)`.
    """
    base = mnemonic.upper().strip().split(".", 1)[0]
    family = get_sass_instruction_family(base)
    latency, stall, yield_flag, write_sb, issue_rate = _FAMILY_TIMING_DEFAULTS[family]
    if base.startswith(("WGMMA", "UTCMMA")):
        latency, issue_rate = 32, 0.125
    elif base == "NOP":
        latency, stall, yield_flag = 1, 1, False
    has_dest = _has_register_dest_operand(base)
    read_sb = 0 if not has_dest and family in ("memory", "tensor") else None
    spec = IsaControlCodesSpec(
        latency=latency,
        stall_count=stall,
        yield_flag=yield_flag,
        read_barrier=read_sb,
        write_barrier=write_sb if has_dest else None,
        wait_barrier_mask=0,
        reuse_mask=0,
    )
    return spec, issue_rate


def _build_sass_ghost_params(sig: list[str], has_dest: bool) -> list[GhostParam]:
    """Convert an operand category signature list into positional `ExtendedGhostParam` specs.

    Args:
        sig: Ordered operand category tokens (e.g. `['R', 'R', 'FI']`).
        has_dest: Whether operand 0 is a written destination (`'dst'`).

    Returns:
        Ordered list of `GhostParam` instances.
    """
    params: list[GhostParam] = []
    for i, raw_op in enumerate(sig):
        op_type = normalize_sass_operand_type(raw_op)
        is_write = i == 0 and has_dest
        role = "dst" if is_write else f"src{i - 1 if has_dest else i}"
        direction = OperandDirection.WRITE if is_write else OperandDirection.READ
        params.append(
            ExtendedGhostParam(
                name=role,
                kind=ParameterKind.POSITIONAL_ONLY,
                annotation=op_type,
                standardized_name=role,
                description=f"Operand {i} ({role}) of type {op_type}",
                direction=direction,
                role=IRParameterRole.OPERAND,
            )
        )
    return params


def _build_sass_ghost_isa_ref(inst_data: IsaInstructionRecordModel) -> GhostIsaRef:
    """Hydrate a single `IsaInstructionRecordModel` into a canonical `GhostIsaRef`.

    Args:
        inst_data: Parsed SASS instruction record.

    Returns:
        Validated `GhostIsaRef` with per-family scheduling profile and structured operands.
    """
    mnemonic = inst_data.mnemonic
    base_desc = inst_data.description or f"NVIDIA SASS {mnemonic} instruction."
    parsed_modifiers = parse_sass_modifiers([str(m) for m in inst_data.modifiers])
    arch: JsonValue = (
        list(inst_data.architecture) if isinstance(inst_data.architecture, tuple) else inst_data.architecture
    )
    valid_archs = resolve_sm_architectures(arch)
    env_tags = ["cuda", *valid_archs]
    docstring = (
        f"NVIDIA SASS {mnemonic} instruction.\nDescription: {base_desc}\n"
        f"Modifiers: {', '.join(parsed_modifiers) if parsed_modifiers else 'None'}\n"
        f"Target Architectures: {', '.join(valid_archs)}\nPredicate Guard: Supported (@P0, @!P1)"
    )
    operands_list: list[list[str]] = [
        [str(op) for op in sig] for sig in inst_data.operands if isinstance(sig, (list, tuple))
    ]
    max_sig = max(operands_list, key=len, default=[])
    has_dest = _has_register_dest_operand(mnemonic)
    params = _build_sass_ghost_params(max_sig, has_dest)
    arch_json: JsonValue = (
        [str(a) for a in arch] if isinstance(arch, list) else (str(arch) if arch is not None else None)
    )
    control_spec, issue_rate = _default_sass_scheduling_profile(mnemonic)
    domain_metadata: dict[str, JsonValue] = {
        "category": inst_data.category or get_sass_instruction_family(mnemonic),
        "architecture": arch_json,
        "valid_architectures": list(valid_archs),
        "modifiers": list(parsed_modifiers),
        "predicate_supported": True,
        "operand_signatures": [list(s) for s in operands_list],
        "control_code_schema": DEFAULT_SASS_CONTROL_CODE_SCHEMA,
    }
    overloads: list[dict[str, JsonValue] | GhostRef] = [
        ExtendedGhostRef(
            name=mnemonic,
            api_path=f"nvidia_sass.inst.{mnemonic}",
            kind="instruction",
            params=_build_sass_ghost_params(sig, has_dest),
            docstring=f"Overload {sig_idx} for {mnemonic}: {', '.join(sig)}",
            environment_tags=env_tags,
            domain_metadata=domain_metadata,
        )
        for sig_idx, sig in enumerate(operands_list)
    ]
    raw_struct_ops = build_structured_sass_operands(max_sig, mnemonic)
    return GhostIsaRef.model_validate(
        {
            "name": mnemonic,
            "api_path": f"nvidia_sass.inst.{mnemonic}",
            "kind": "instruction",
            "params": params,
            "docstring": docstring,
            "environment_tags": env_tags,
            "overloads": overloads,
            "domain_metadata": domain_metadata,
            "predicate_guards": ["@P0", "@!P0", "@P1", "@!P1", "@PT", "@UP0", "@!UP0", "@UPT"],
            "instruction_modifiers": parsed_modifiers,
            "supported_architectures": valid_archs,
            "operand_signatures": operands_list,
            "issue_rate": issue_rate,
            "control_codes": control_spec,
            "structured_operands": [IsaStructuredOperandSpec.model_validate(op) for op in raw_struct_ops],
        }
    )


def collect_api(category: SemanticTier, include_nonpublic: bool = False) -> list[GhostRef]:
    """Entrypoint to collect the NVIDIA SASS API signature.

    Args:
        category: The category of API to collect.
        include_nonpublic: Whether to include non-public APIs.

    Returns:
        A list of GhostRef items discovered.
    """
    del include_nonpublic
    if category != SemanticTier.UTIL:
        return []
    return [_build_sass_ghost_isa_ref(inst_data) for inst_data in _load_exhaustive_sass()]


__all__ = [
    "ALL_SM_ARCHITECTURES",
    "CACHE_MODIFIERS",
    "DATA_WIDTH_MODIFIERS",
    "DEFAULT_SASS_CONTROL_CODE_SCHEMA",
    "DOMAIN_COLLECTOR",
    "ROUNDING_MODIFIERS",
    "SASSInstructionFamily",
    "SASSModifier",
    "SASS_ENCODING_FORMS",
    "SM_ARCH_PROFILES",
    "SassBitfieldSlice",
    "SassEncodingFormSpec",
    "SassEncodingSliceKind",
    "SassPipeClass",
    "SmArchProfileSpec",
    "VALID_SASS_SPECIAL_REGISTERS",
    "build_structured_sass_operands",
    "collect_api",
    "collect_domain",
    "get_canonical_fallback_sass",
    "get_sass_encoding_forms",
    "get_sass_instruction_family",
    "get_sass_latency_range",
    "get_sm_arch_profile",
    "load_exhaustive_sass",
    "normalize_sass_operand_type",
    "parse_sass_modifiers",
    "resolve_sm_arch_profile",
    "resolve_sm_architectures",
    "tokenize_sass_line",
    "validate_sass_control_code",
    "validate_sass_modifiers",
    "validate_sass_operand_directionality",
    "validate_sass_register",
]


def collect_domain(include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect NVIDIA SASS hardware instruction schemas without `SemanticTier` shoehorning.

    Args:
        include_nonpublic: Whether to include non-public instructions.

    Returns:
        List of `GhostIsaRef` items.
    """
    return collect_api(SemanticTier.UTIL, include_nonpublic)


DOMAIN_COLLECTOR = DomainCollectorAdapter(CollectorDomain.HARDWARE_ISA, "instructions", collect_domain)
get_canonical_fallback_sass = _get_canonical_fallback_sass
get_sm_arch_profile = resolve_sm_arch_profile
load_exhaustive_sass = _load_exhaustive_sass
