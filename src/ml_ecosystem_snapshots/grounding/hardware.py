"""Hardware instruction grounding verifiers for NVIDIA SASS and AMD RDNA/CDNA."""

from __future__ import annotations

import re
import typing

import pydantic

from ml_ecosystem_snapshots.grounding.engine import GroundingEngine
from ml_ecosystem_snapshots.grounding.hardware_isa import (
    verify_ptx_instruction,
    verify_rdna_instruction,
    verify_sass_instruction,
)
from ml_ecosystem_snapshots.grounding.models import (
    DiagnosticSeverity,
    GroundingReport,
)
from ml_ecosystem_snapshots.models import ExtendedGhostRef, JsonValue


def _resolve_sass_symbol_and_mods(
    eng: GroundingEngine,
    clean_mnemonic: str,
    modifiers: list[str] | None,
) -> tuple[str, list[str], ExtendedGhostRef | None]:
    """Resolve an exact or dot-qualified SASS mnemonic and merge extracted dot-modifiers.

    Args:
        eng: Active `GroundingEngine` instance.
        clean_mnemonic: Uppercase stripped mnemonic (e.g. `'LDG.E.64'` or `'FFMA'`).
        modifiers: Caller-supplied modifier list.

    Returns:
        Tuple of `(resolved_symbol_name, merged_modifiers, matched_ghost_ref)`.
    """
    mods = list(modifiers or [])
    direct = eng.get_symbol("nvidia_sass", clean_mnemonic)
    if direct is not None or "." not in clean_mnemonic:
        return clean_mnemonic, mods, direct
    parts = [p for p in clean_mnemonic.split(".") if p]
    base_name = parts[0]
    for dot_tok in parts[1:]:
        prefixed = f".{dot_tok}"
        if prefixed not in mods:
            mods.append(prefixed)
    return base_name, mods, eng.get_symbol("nvidia_sass", base_name)


class SassControlCodeSpec(pydantic.BaseModel):
    """Typed specification for NVIDIA SASS instruction scoreboard control codes."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    stall_count: int = 0
    yield_flag: bool = False
    write_barrier: int | None = None
    read_barrier: int | None = None
    wait_barrier_mask: int | str = 0


def _check_sass_operands(
    clean_mnemonic: str,
    clean_arch: str,
    operands: list[str],
    domain_meta: typing.Mapping[str, JsonValue],
    report: GroundingReport,
) -> None:
    """Validate SASS operand counts, register syntax, and operand directionality.

    Args:
        clean_mnemonic: Uppercase stripped SASS instruction mnemonic.
        clean_arch: Lowercase stripped SM architecture string.
        operands: List of operand strings passed to the instruction.
        domain_meta: Domain metadata dictionary from the instruction reference.
        report: Mutable `GroundingReport` to record diagnostics on.
    """
    from ml_ecosystem_snapshots.frameworks.nvidia_sass import (
        validate_sass_operand_directionality,
        validate_sass_register,
    )

    raw_allowed_sigs = domain_meta.get("operand_signatures")
    allowed_sigs = (
        [sig for sig in raw_allowed_sigs if isinstance(sig, list)] if isinstance(raw_allowed_sigs, list) else []
    )
    if allowed_sigs:
        matching_count_sig = [sig for sig in allowed_sigs if len(sig) == len(operands)]
        if not matching_count_sig:
            allowed_counts = sorted(list({len(sig) for sig in allowed_sigs}))
            report.add_diagnostic(
                field="operands",
                message=(
                    f"Instruction '{clean_mnemonic}' expects {allowed_counts} operands, but received {len(operands)}: {operands}."
                ),
                severity=DiagnosticSeverity.ERROR,
            )

    for i, op in enumerate(operands):
        role = "dst" if i == 0 else f"src{i - 1}"
        for reg_err in validate_sass_register(op, role=role, sm_arch=clean_arch if clean_arch else None):
            report.add_diagnostic(
                field=f"operands[{i}]",
                message=reg_err,
                severity=DiagnosticSeverity.ERROR,
            )

    for dir_err in validate_sass_operand_directionality(operands, clean_mnemonic):
        report.add_diagnostic(
            field="operands",
            message=dir_err,
            severity=DiagnosticSeverity.ERROR,
        )


def validate_sass_instruction(
    mnemonic: str,
    architecture: str,
    operands: list[str],
    modifiers: list[str] | None = None,
    engine: GroundingEngine | None = None,
    control_codes: (SassControlCodeSpec | typing.Mapping[str, int | bool | str] | None) = None,
) -> GroundingReport:
    """Verify an NVIDIA SASS instruction against the ground-truth offline ISA catalog.

    Delegates register legality, operand directionality, modifier conflict checks,
    and control code verification to the canonical NVIDIA SASS ISA validators.

    Args:
        mnemonic: The instruction mnemonic (e.g., 'FFMA', 'HMMA', 'WGMMA', 'LDG').
        architecture: Target SM architecture (e.g., 'sm_70', 'sm_80', 'sm_90', 'sm_100').
        operands: List of operand expressions (e.g., ['R1', 'R2', 'R3', 'R4']).
        modifiers: Optional instruction modifier flags (e.g., ['.F16', '.FTZ']).
        engine: Optional GroundingEngine instance. If omitted, a singleton is used.
        control_codes: Optional control code specification (e.g., {'stall_count': 1}).

    Returns:
        GroundingReport containing diagnostic results and grounding status.
    """
    from ml_ecosystem_snapshots.frameworks.nvidia_sass import (
        validate_sass_control_code,
        validate_sass_modifiers,
    )

    eng = engine or GroundingEngine()
    clean_mnemonic = mnemonic.upper().strip()
    clean_arch = architecture.lower().strip()
    resolved_mnemonic, mods, ref = _resolve_sass_symbol_and_mods(eng, clean_mnemonic, modifiers)

    report = GroundingReport(
        is_grounded=True,
        target="nvidia_sass",
        symbol=clean_mnemonic,
    )

    if not ref:
        suggested = eng.suggest_closest_symbol("nvidia_sass", resolved_mnemonic)
        report.add_diagnostic(
            field="mnemonic",
            message=f"Unrecognized SASS instruction mnemonic '{clean_mnemonic}'.",
            severity=DiagnosticSeverity.ERROR,
            suggested_fix=suggested,
        )
        return report

    report.matched_ref = ref

    valid_archs = ref.environment_tags or []
    if clean_arch not in valid_archs and valid_archs:
        report.add_diagnostic(
            field="architecture",
            message=(
                f"Instruction '{clean_mnemonic}' is not supported on target architecture '{clean_arch}'. Supported architectures: {', '.join(valid_archs)}"
            ),
            severity=DiagnosticSeverity.ERROR,
            suggested_fix=valid_archs[-1] if valid_archs else None,
        )

    domain_meta = ref.domain_metadata or {}
    raw_allowed_mods = domain_meta.get("modifiers")
    allowed_modifiers = [str(m) for m in raw_allowed_mods] if isinstance(raw_allowed_mods, list) else []
    for mod in mods:
        if allowed_modifiers and mod not in allowed_modifiers:
            report.add_diagnostic(
                field="modifiers",
                message=f"Modifier '{mod}' is not recognized for '{clean_mnemonic}'.",
                severity=DiagnosticSeverity.WARNING,
            )
    if mods:
        for mod_err in validate_sass_modifiers(clean_mnemonic, mods):
            report.add_diagnostic(
                field="modifiers",
                message=mod_err,
                severity=DiagnosticSeverity.ERROR,
            )

    _check_sass_operands(clean_mnemonic, clean_arch, operands, domain_meta, report)

    if control_codes is not None:
        cc_dict: dict[str, int | bool | str | None] = (
            control_codes.model_dump() if isinstance(control_codes, SassControlCodeSpec) else dict(control_codes)
        )
        for cc_err in validate_sass_control_code(
            clean_mnemonic,
            cc_dict,
            sm_arch=clean_arch if clean_arch else None,
        ):
            report.add_diagnostic(
                field="control_codes",
                message=cc_err,
                severity=DiagnosticSeverity.ERROR,
            )

    return report


def _check_rdna_operands(
    clean_mnemonic: str,
    gfx_arch: str,
    operands: list[str],
    actual_encoding: str | None,
    domain_meta: typing.Mapping[str, JsonValue],
    report: GroundingReport,
) -> None:
    """Validate AMD RDNA operand counts, register alignment/legality, and constant bus usage.

    Args:
        clean_mnemonic: Uppercase stripped RDNA instruction mnemonic.
        gfx_arch: Target GFX architecture string.
        operands: List of operand strings passed to the instruction.
        actual_encoding: Resolved instruction encoding string (e.g., 'VOP2', 'VOP3').
        domain_meta: Domain metadata dictionary from the instruction reference.
        report: Mutable `GroundingReport` to record diagnostics on.
    """
    from ml_ecosystem_snapshots.frameworks.amd_rdna import (
        validate_rdna_constant_bus,
        validate_rdna_register,
    )

    raw_op_sigs = domain_meta.get("operand_signatures")
    op_sigs = [s for s in raw_op_sigs if isinstance(s, list)] if isinstance(raw_op_sigs, list) else []
    if op_sigs and not any(":" in op for op in operands):
        matching_len = [sig for sig in op_sigs if len(sig) == len(operands)]
        if not matching_len:
            report.add_diagnostic(
                field="operands",
                message=(
                    f"Operand count mismatch for '{clean_mnemonic}': got {len(operands)}, expected {[len(s) for s in op_sigs]}"
                ),
                severity=DiagnosticSeverity.ERROR,
            )

    even_reg_pattern = re.compile(r"^[vs]\[(\d+):(\d+)\]$", re.IGNORECASE)
    for idx, op in enumerate(operands):
        match = even_reg_pattern.match(op.strip())
        if match:
            start_reg = int(match.group(1))
            end_reg = int(match.group(2))
            if end_reg - start_reg == 1 and (start_reg % 2 != 0):
                report.add_diagnostic(
                    field=f"operands[{idx}]",
                    message=(f"64-bit register pair '{op}' must be even-aligned. Register index {start_reg} is odd."),
                    severity=DiagnosticSeverity.ERROR,
                    suggested_fix=f"v[{start_reg - 1}:{start_reg}]",
                )
                continue
        for reg_err in validate_rdna_register(op, gfx_arch=gfx_arch):
            report.add_diagnostic(
                field=f"operands[{idx}]",
                message=reg_err,
                severity=DiagnosticSeverity.ERROR,
            )

    for cbus_err in validate_rdna_constant_bus(operands, encoding=actual_encoding, gfx_arch=gfx_arch):
        report.add_diagnostic(
            field="operands",
            message=cbus_err,
            severity=DiagnosticSeverity.ERROR,
        )


def validate_rdna_instruction(
    mnemonic: str,
    gfx_arch: str,
    operands: list[str],
    modifiers: list[str] | None = None,
    engine: GroundingEngine | None = None,
    encoding: str | None = None,
    wave_size: int | None = None,
) -> GroundingReport:
    """Verify an AMD RDNA / CDNA instruction against the ground-truth offline ISA catalog.

    Delegates architecture resolution, microarchitecture/wavefront rules, modifier
    validation, register legality, and constant-bus limits to the canonical AMD RDNA
    validators.

    Args:
        mnemonic: The instruction mnemonic (e.g., 'V_ADD_F32', 'V_DUAL_FMAC_F32').
        gfx_arch: Target GFX generation (e.g., 'GFX9', 'GFX10', 'GFX11', 'GFX12').
        operands: List of operand expressions (e.g., ['v0', 'v1', 's0']).
        modifiers: Optional modifier flags (e.g., ['clamp', 'omod']).
        engine: Optional GroundingEngine instance.
        encoding: Optional instruction encoding format (e.g., 'VOP2', 'VOP3').
        wave_size: Optional wavefront execution size (32 or 64).

    Returns:
        GroundingReport containing diagnostic results and grounding status.
    """
    from ml_ecosystem_snapshots.frameworks.amd_rdna import (
        resolve_gfx_architectures,
        validate_rdna_microarchitecture,
        validate_rdna_modifiers,
    )

    eng = engine or GroundingEngine()
    clean_mnemonic = mnemonic.upper().strip()

    report = GroundingReport(
        is_grounded=True,
        target="amd_rdna",
        symbol=clean_mnemonic,
    )

    ref = eng.get_symbol("amd_rdna", clean_mnemonic)
    if not ref:
        suggested = eng.suggest_closest_symbol("amd_rdna", clean_mnemonic)
        report.add_diagnostic(
            field="mnemonic",
            message=f"Unrecognized AMD RDNA instruction mnemonic '{clean_mnemonic}'.",
            severity=DiagnosticSeverity.ERROR,
            suggested_fix=suggested,
        )
        return report

    report.matched_ref = ref
    domain_meta = ref.domain_metadata or {}
    extra_meta = ref.model_extra or {}
    raw_enc = extra_meta.get("encoding") or domain_meta.get("encoding")
    actual_encoding = str(raw_enc) if raw_enc is not None else None
    raw_arch = extra_meta.get("architecture") or domain_meta.get("architecture")
    arch_str = str(raw_arch) if raw_arch is not None else None
    raw_supp = domain_meta.get("valid_architectures")
    supported_archs: list[str] = (
        [str(a) for a in raw_supp]
        if isinstance(raw_supp, list)
        else list(ref.environment_tags or resolve_gfx_architectures(arch_str))
    )

    if gfx_arch and supported_archs:
        norm_gfx = gfx_arch.strip()
        if not any(norm_gfx.upper() == a.upper() or a.upper().startswith(norm_gfx.upper()) for a in supported_archs):
            report.add_diagnostic(
                field="gfx_arch",
                message=(
                    f"Instruction '{clean_mnemonic}' is not supported on '{gfx_arch}'. Supported: {', '.join(supported_archs)}"
                ),
                severity=DiagnosticSeverity.ERROR,
            )

    for uarch_err in validate_rdna_microarchitecture(clean_mnemonic.lower(), gfx_arch=gfx_arch, wave_size=wave_size):
        report.add_diagnostic(
            field="gfx_arch",
            message=uarch_err,
            severity=DiagnosticSeverity.ERROR,
        )

    if encoding and actual_encoding and encoding.upper() != str(actual_encoding).upper():
        report.add_diagnostic(
            field="encoding",
            message=(f"Encoding mismatch for '{clean_mnemonic}': specified '{encoding}', actual '{actual_encoding}'"),
            severity=DiagnosticSeverity.ERROR,
        )

    if modifiers:
        for mod_err in validate_rdna_modifiers(modifiers, encoding=actual_encoding):
            report.add_diagnostic(
                field="modifiers",
                message=mod_err,
                severity=DiagnosticSeverity.ERROR,
            )

    _check_rdna_operands(clean_mnemonic, gfx_arch, operands, actual_encoding, domain_meta, report)

    return report


def validate_ptx_instruction(
    mnemonic: str,
    sm_arch: str | None = None,
    types: list[str] | None = None,
    operands: list[str] | None = None,
    state_space: str | None = None,
    scope: str | None = None,
    vector_width: str | None = None,
    engine: GroundingEngine | None = None,
) -> GroundingReport:
    """Verify an NVIDIA PTX instruction against the ground-truth offline ISA catalog.

    Args:
        mnemonic: The PTX instruction mnemonic (e.g., 'add', 'wgmma.mma_async').
        sm_arch: Optional target SM architecture (e.g., 'sm_70', 'sm_80', 'sm_90').
        types: Optional list of PTX type qualifiers (e.g. ['.f32', '.f16']).
        operands: Optional list of register/memory operands.
        state_space: Optional memory state space (e.g. '.global', '.shared').
        scope: Optional memory visibility scope (e.g. '.cta', '.gpu').
        vector_width: Optional vector width (e.g. '.v2', '.v4').
        engine: Optional GroundingEngine instance.

    Returns:
        GroundingReport containing diagnostic results and grounding status.
    """
    from ml_ecosystem_snapshots.frameworks.nvidia_ptx import (
        _load_exhaustive_ptx,
    )
    from ml_ecosystem_snapshots.frameworks.nvidia_ptx import (
        validate_ptx_instruction as raw_validate_ptx,
    )

    eng = engine or GroundingEngine()
    clean_mnemonic = mnemonic.lower().strip()

    report = GroundingReport(
        is_grounded=True,
        target="nvidia_ptx",
        symbol=clean_mnemonic,
    )

    ptx_db = {str(inst["mnemonic"]): inst for inst in _load_exhaustive_ptx()}
    if clean_mnemonic not in ptx_db:
        suggested = eng.suggest_closest_symbol("nvidia_ptx", clean_mnemonic)
        report.add_diagnostic(
            field="mnemonic",
            message=f"Unrecognized NVIDIA PTX instruction mnemonic '{clean_mnemonic}'.",
            severity=DiagnosticSeverity.ERROR,
            suggested_fix=suggested,
        )
        return report

    ref = eng.get_symbol("nvidia_ptx", clean_mnemonic)
    if ref:
        report.matched_ref = ref

    errors = raw_validate_ptx(
        clean_mnemonic,
        types=types,
        operands=operands,
        state_space=state_space,
        scope=scope,
        vector_width=vector_width,
        sm_arch=sm_arch,
    )
    for err in errors:
        report.add_diagnostic(
            field="instruction",
            message=err,
            severity=DiagnosticSeverity.ERROR,
        )

    return report


__all__ = [
    "SassControlCodeSpec",
    "validate_ptx_instruction",
    "validate_rdna_instruction",
    "validate_sass_instruction",
    "verify_ptx_instruction",
    "verify_rdna_instruction",
    "verify_sass_instruction",
]
