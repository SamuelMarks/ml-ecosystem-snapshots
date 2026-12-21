#!/usr/bin/env python3
"""Build StableHLO Ground Truth Snapshot.

Parses the official openxla/stablehlo TableGen ODS definitions (StableHloOps.td)
or specification spec.md to extract operations, SSA operands, attributes, regions,
traits, and return types, outputting a standard GhostRef JSON snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import typing
from pathlib import Path

from ml_ecosystem_snapshots.models import JsonValue, TableGenRecordModel, json_dict_or_empty
from ml_ecosystem_snapshots.tools.stablehlo_tablegen import (
    TableGenASTParser,
    build_verification_and_region_metadata,
    is_attribute,
    parse_stablehlo_llvm_tblgen_json,
    parse_stablehlo_tablegen,
    strip_tablegen_comments,
)
from ml_ecosystem_snapshots.utils import extract_tablegen_traits

_src_dir = str(Path(__file__).resolve().parent.parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

SPEC_URL = "https://raw.githubusercontent.com/openxla/stablehlo/v1.20.0/docs/spec.md"
TABLEGEN_URL = "https://raw.githubusercontent.com/openxla/stablehlo/v1.20.0/stablehlo/dialect/StablehloOps.td"


def _resolve_stablehlo_content(
    source_content: str | typing.Mapping[str, JsonValue] | None,
) -> str | typing.Mapping[str, JsonValue]:
    """Resolve StableHLO source content from argument or upstream network URLs.

    Args:
        source_content: Optional raw string content or parsed JSON mapping.

    Returns:
        Non-empty StableHLO source string or JSON mapping.

    Raises:
        RuntimeError: If fetching from both upstream TableGen and markdown URLs fails.
    """
    if source_content is not None:
        return source_content

    from ml_switcheroo_types.typeclasses.outcome import Ok

    from ml_ecosystem_snapshots.errors import OfflineNetworkFault
    from ml_ecosystem_snapshots.exceptions import SnapshotError
    from ml_ecosystem_snapshots.network_env import fetch_url

    td_res = fetch_url(TABLEGEN_URL, timeout=10)
    if isinstance(td_res, Ok):
        return td_res.value
    if isinstance(td_res.error, OfflineNetworkFault) and td_res.error.operation == "offline_blocked":
        raise SnapshotError(td_res.error)

    spec_res = fetch_url(SPEC_URL)
    if isinstance(spec_res, Ok):
        return spec_res.value
    if isinstance(spec_res.error, OfflineNetworkFault) and spec_res.error.operation == "offline_blocked":
        raise SnapshotError(spec_res.error)
    raise RuntimeError("Failed to fetch StableHLO sources")


def _parse_spec_table_row(
    line: str,
    current_section: str,
    op_inputs: list[tuple[str, str]],
    op_outputs: list[tuple[str, str]],
) -> None:
    """Parse a markdown table row from the StableHLO specification into input or output tuples.

    Args:
        line: Raw markdown table row line starting with `|`.
        current_section: Active section name (`"inputs"` or `"outputs"`).
        op_inputs: Mutable list of `(name, type_str)` pairs for operation inputs.
        op_outputs: Mutable list of `(name, type_str)` pairs for operation outputs.
    """
    parts = [p.strip() for p in line.split("|")[1:-1]]
    if len(parts) < 2 or "---" in parts[0] or "Label" in parts[0] or "Name" in parts[0]:
        return

    if current_section == "inputs":
        if len(parts) >= 3 and parts[0].startswith("("):
            name, type_str = parts[1], parts[2]
        else:
            name, type_str = parts[0], parts[1]
    else:
        name = parts[0]
        type_str = parts[1] if len(parts) > 1 else ""

    clean_name = name.replace("`", "")
    if clean_name:
        if current_section == "inputs":
            op_inputs.append((clean_name, type_str))
        else:
            op_outputs.append((clean_name, type_str))


def _parse_spec_markdown_sections(
    content: str,
) -> tuple[
    dict[str, list[tuple[str, str]]],
    dict[str, list[tuple[str, str]]],
    dict[str, list[str]],
]:
    """Parse StableHLO markdown specification text into per-op inputs, outputs, and semantics.

    Args:
        content: Raw markdown specification text.

    Returns:
        Three-element tuple of `(ops_inputs, ops_outputs, ops_semantics)` dictionaries.
    """
    nl = chr(10)
    ops_inputs: dict[str, list[tuple[str, str]]] = {}
    ops_outputs: dict[str, list[tuple[str, str]]] = {}
    ops_semantics: dict[str, list[str]] = {}
    current_op: str | None = None
    current_section: str | None = None

    for line in content.split(nl):
        if line.startswith("### "):
            op_name = line.strip()[4:]
            if op_name.replace("_", "").isalnum():
                current_op = op_name
                ops_inputs[current_op] = []
                ops_outputs[current_op] = []
                ops_semantics[current_op] = []
                current_section = None
        elif line.startswith("#### "):
            section_name = line.strip()[5:].lower()
            current_section = section_name if section_name in ("inputs", "outputs", "semantics") else None
        elif current_op and current_section == "semantics":
            if line.strip() and not line.startswith("####"):
                ops_semantics[current_op].append(line)
        elif line.startswith("|") and current_section in ("inputs", "outputs") and current_op:
            _parse_spec_table_row(
                line,
                current_section,
                ops_inputs[current_op],
                ops_outputs[current_op],
            )

    return ops_inputs, ops_outputs, ops_semantics


def _build_spec_op_record(
    op_name: str,
    in_list: list[tuple[str, str]],
    out_list: list[tuple[str, str]],
    sem_list: list[str],
) -> TableGenRecordModel:
    """Build a structured `TableGenRecordModel` from parsed markdown specification sections.

    Args:
        op_name: Unqualified StableHLO operation name.
        in_list: List of `(name, type_str)` pairs for operation inputs.
        out_list: List of `(name, type_str)` pairs for operation outputs.
        sem_list: List of markdown lines describing operation semantics.

    Returns:
        Structured `TableGenRecordModel` representing the StableHLO operation.
    """
    nl = chr(10)
    params: list[JsonValue] = []
    for name, type_str in in_list:
        kind = "KEYWORD_ONLY" if is_attribute(type_str) else "POSITIONAL_OR_KEYWORD"
        params.append(
            {
                "name": name,
                "annotation": type_str,
                "default": None,
                "kind": kind,
                "description": None,
                "standardized_name": None,
            }
        )

    returns_type: str | None = None
    if out_list:
        returns_type = ", ".join(t for _, t in out_list if t)
        if len(out_list) > 1:
            returns_type = f"tuple[{returns_type}]"

    docstring = nl.join(sem_list).strip()

    return TableGenRecordModel(
        api_path=f"stablehlo.{op_name}",
        name=op_name,
        kind="function",
        is_public=True,
        has_varargs=False,
        environment_tags=(),
        aliases=(),
        overloads=(),
        params=tuple(json_dict_or_empty(p) for p in params),
        returns_type=returns_type,
        returns_description=None,
        raises=(),
        docstring=docstring if docstring else None,
    )


def extract_ops(
    source_content: str | typing.Mapping[str, JsonValue] | None = None,
) -> list[TableGenRecordModel]:
    """Download and parse StableHLO TableGen or spec.md to extract ops.

    Args:
        source_content: Optional raw string content (TableGen, JSON, or markdown spec) or parsed dict.

    Returns:
        List of parsed operations as dictionary objects.
    """
    content = _resolve_stablehlo_content(source_content)

    if isinstance(content, typing.Mapping):
        return parse_stablehlo_llvm_tblgen_json(content)

    stripped = content.strip()
    if stripped.startswith("{") and ("!instanceof" in stripped or "StableHLO" in stripped):
        return parse_stablehlo_llvm_tblgen_json(stripped)

    if "StableHLO_" in content:
        return parse_stablehlo_tablegen(content)

    ops_inputs, ops_outputs, ops_semantics = _parse_spec_markdown_sections(content)
    ghost_refs: list[TableGenRecordModel] = []

    for op_name, in_list in ops_inputs.items():
        out_list = ops_outputs[op_name]
        if not in_list and not out_list:
            continue
        ghost_refs.append(_build_spec_op_record(op_name, in_list, out_list, ops_semantics[op_name]))

    return ghost_refs


def main(argv: list[str] | None = None) -> None:
    """Main entrypoint for StableHLO snapshot generation.

    Args:
        argv: Optional list of command-line arguments.
    """
    nl = chr(10)
    parser = argparse.ArgumentParser(description="Build StableHLO Ground Truth Snapshot.")
    parser.add_argument(
        "--tag",
        type=str,
        default="v1.20.0",
        help="Git tag or commit hash for upstream StableHLO.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1.20.0",
        help="SemVer version string for the snapshot.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for versioned snapshot JSON.",
    )
    parser.add_argument(
        "--exhaustive-path",
        type=str,
        default=None,
        help="Output path for exhaustive framework JSON.",
    )
    args, _ = parser.parse_known_args(argv)

    ghost_refs = extract_ops()
    serialized_refs: list[JsonValue] = [r.model_dump(exclude_none=True) for r in ghost_refs]

    snapshot_data: dict[str, JsonValue] = {
        "schema_version": "2.0.0",
        "target": "stablehlo",
        "version": args.version,
        "upstream_commit": args.tag,
        "upstream_version": args.version,
        "source_type": "tablegen",
        "categories": {"stablehlo_op": list(serialized_refs)},
    }

    out_dir = args.out_dir or os.path.join(os.path.dirname(__file__), "..", "snapshots")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.abspath(os.path.join(out_dir, f"stablehlo_v{args.version}.json"))

    with open(out_path, "w", encoding="utf-8", newline=nl) as f:
        json.dump(snapshot_data, f, indent=2, sort_keys=True)
        f.write(nl)

    exhaustive_path = args.exhaustive_path or os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "frameworks",
            "stablehlo_exhaustive.json",
        )
    )
    exhaustive_data: dict[str, JsonValue] = {
        "schema_version": "2.0.0",
        "target": "stablehlo",
        "version": args.version,
        "upstream_commit": args.tag,
        "upstream_version": args.version,
        "source_type": "tablegen",
        "operations": list(serialized_refs),
    }
    with open(exhaustive_path, "w", encoding="utf-8", newline=nl) as f:
        json.dump(exhaustive_data, f, indent=2, sort_keys=True)
        f.write(nl)

    print(f"Wrote {len(ghost_refs)} ops to {out_path} and {exhaustive_path}")


__all__ = [
    "SPEC_URL",
    "TABLEGEN_URL",
    "TableGenASTParser",
    "build_verification_and_region_metadata",
    "extract_ops",
    "extract_tablegen_traits",
    "is_attribute",
    "main",
    "parse_stablehlo_llvm_tblgen_json",
    "parse_stablehlo_tablegen",
    "strip_tablegen_comments",
]

if __name__ == "__main__":
    main()
