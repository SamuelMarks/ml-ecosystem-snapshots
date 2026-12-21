"""Zero-dependency pure-Python YAML subset parser and deterministic emitter for ODL specifications.

Supports block mappings, block sequences (including inline mapping items `- key: val`),
single- and double-quoted scalars, JSON flow literals (`[]`, `{}`), booleans, nulls,
integers, and IEEE-754 floats without adding `PyYAML` as a runtime dependency.
"""

from __future__ import annotations

import json
import re

import pydantic
from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Result

from ml_ecosystem_snapshots.errors import SnapshotDomainError, SnapshotEnvelopeFault
from ml_ecosystem_snapshots.models import JsonValue

_INT_RE: re.Pattern[str] = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE: re.Pattern[str] = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_SAFE_BARE_STR_RE: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_./-]*$")
_YAML_RESERVED_WORDS: frozenset[str] = frozenset({"null", "true", "false", "yes", "no", "on", "off", "y", "n"})
_FIXED_LOWERED_SCALARS: dict[str, JsonValue] = {
    "null": None,
    "~": None,
    "true": True,
    "false": False,
    ".inf": float("inf"),
    "+.inf": float("inf"),
    "-.inf": float("-inf"),
    ".nan": float("nan"),
}


class _YamlLine(pydantic.BaseModel):
    """Pre-tokenized non-empty indentation-annotated YAML source line.

    Attributes:
        lineno: 1-based line number in the YAML document.
        indent: Leading space count.
        content: Stripped line text excluding trailing newline.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    lineno: int
    indent: int
    content: str


def _tokenize_lines(text: str) -> Result[SnapshotDomainError, tuple[_YamlLine, ...]]:
    """Tokenize `text` into non-empty, non-comment `_YamlLine` records.

    Args:
        text: Raw UTF-8 YAML source text.

    Returns:
        `Ok(tuple[_YamlLine, ...])` or `Err(SnapshotEnvelopeFault)` if tab indentation is encountered.
    """
    tokens: list[_YamlLine] = []
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        stripped_end = raw_line.rstrip("\r")
        trimmed = stripped_end.lstrip(" ")
        if trimmed.startswith("\t"):
            return Err(SnapshotEnvelopeFault(reason=f"YAML line {idx}: tab indentation is not permitted."))
        if not trimmed or trimmed.startswith("#") or trimmed in ("---", "..."):
            continue
        indent = len(stripped_end) - len(trimmed)
        tokens.append(_YamlLine(lineno=idx, indent=indent, content=trimmed))
    return Ok(tuple(tokens))


def _split_single_quoted_key(content: str) -> tuple[str, str, bool]:
    """Split a single-quoted YAML mapping line `'key': <value>`.

    Args:
        content: Stripped line content starting with `'`.

    Returns:
        Triple `(raw_key, raw_rest, matched)`.
    """
    pos = 1
    while pos < len(content):
        if content[pos] == "'":
            if pos + 1 < len(content) and content[pos + 1] == "'":
                pos += 2
                continue
            if (
                pos + 1 < len(content)
                and content[pos + 1] == ":"
                and (pos + 2 == len(content) or content[pos + 2] == " ")
            ):
                return content[: pos + 1], content[pos + 2 :].strip(), True
            return "", "", False
        pos += 1
    return "", "", False


def _split_double_quoted_key(content: str) -> tuple[str, str, bool]:
    """Split a double-quoted YAML mapping line `"key": <value>`.

    Args:
        content: Stripped line content starting with `"`.

    Returns:
        Triple `(raw_key, raw_rest, matched)`.
    """
    pos = 1
    escaped = False
    while pos < len(content):
        ch = content[pos]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            if (
                pos + 1 < len(content)
                and content[pos + 1] == ":"
                and (pos + 2 == len(content) or content[pos + 2] == " ")
            ):
                return content[: pos + 1], content[pos + 2 :].strip(), True
            return "", "", False
        pos += 1
    return "", "", False


def _split_key_value(content: str) -> tuple[str, str, bool]:
    """Split a YAML mapping line `<key>: <value>` respecting single and double quotes.

    Args:
        content: Stripped line content.

    Returns:
        Triple `(raw_key, raw_rest, matched)` where `matched` is `True` iff a mapping `:` delimiter was found.
    """
    if content.startswith("'"):
        return _split_single_quoted_key(content)
    if content.startswith('"'):
        return _split_double_quoted_key(content)
    for idx, ch in enumerate(content):
        if ch == ":" and (idx + 1 == len(content) or content[idx + 1] == " "):
            return content[:idx].strip(), content[idx + 1 :].strip(), True
    return "", "", False


def _unquote_key(raw_key: str, lineno: int) -> Result[SnapshotDomainError, str]:
    """Unquote a YAML mapping key into a plain Python `str`.

    Args:
        raw_key: Raw key token before `:`.
        lineno: Source 1-based line number for diagnostics.

    Returns:
        `Ok(str)` key or `Err(SnapshotEnvelopeFault)` on malformed quoting.
    """
    if raw_key.startswith("'") and raw_key.endswith("'") and len(raw_key) >= 2:
        return Ok(raw_key[1:-1].replace("''", "'"))
    if raw_key.startswith('"') and raw_key.endswith('"') and len(raw_key) >= 2:
        try:
            parsed: JsonValue = json.loads(raw_key)
        except ValueError as exc:
            return Err(SnapshotEnvelopeFault(reason=f"YAML line {lineno}: invalid quoted key {raw_key!r}: {exc}"))
        return Ok(str(parsed))
    return Ok(raw_key)


def _parse_numeric_or_bare_scalar(token: str) -> JsonValue:
    """Parse an unquoted numeric, boolean, null, or bare string YAML token.

    Args:
        token: Stripped unquoted scalar token.

    Returns:
        Parsed `JsonValue` (`None`, `bool`, `int`, `float`, or `str`).
    """
    lowered = token.lower()
    if lowered in _FIXED_LOWERED_SCALARS:
        return _FIXED_LOWERED_SCALARS[lowered]
    if _INT_RE.match(token):
        return int(token)
    if _FLOAT_RE.match(token):
        return float(token)
    return token


def _parse_scalar(token: str, lineno: int) -> Result[SnapshotDomainError, JsonValue]:
    """Parse an inline YAML scalar or empty flow container (`[]`, `{}`) into `JsonValue`.

    Args:
        token: Stripped inline scalar expression.
        lineno: Source 1-based line number for diagnostics.

    Returns:
        `Ok(JsonValue)` or `Err(SnapshotEnvelopeFault)` on malformed quoted literal.
    """
    if token == "[]":
        return Ok([])
    if token == "{}":
        return Ok({})
    if token.startswith("'") and token.endswith("'") and len(token) >= 2:
        return Ok(token[1:-1].replace("''", "'"))
    if token.startswith('"') and token.endswith('"') and len(token) >= 2:
        try:
            loaded: JsonValue = json.loads(token)
        except ValueError as exc:
            return Err(SnapshotEnvelopeFault(reason=f"YAML line {lineno}: invalid double-quoted scalar: {exc}"))
        return Ok(loaded)
    return Ok(_parse_numeric_or_bare_scalar(token))


def _is_sequence_line(content: str) -> bool:
    """Return whether `content` begins a YAML block sequence item (`-` or `- ...`).

    Args:
        content: Stripped line text.

    Returns:
        `True` iff `content == '-'` or `content.startswith('- ')`.
    """
    return content == "-" or content.startswith("- ")


def _parse_entry_value(
    lines: tuple[_YamlLine, ...],
    next_idx: int,
    entry_indent: int,
    raw_v: str,
    lineno: int,
) -> Result[SnapshotDomainError, tuple[JsonValue, int]]:
    """Parse the inline or indented child value of a mapping entry at `entry_indent`.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        next_idx: Line index immediately following the mapping key line.
        entry_indent: Indentation column of the mapping key.
        raw_v: Inline value text following `:`, or `""` if empty.
        lineno: 1-based line number of the mapping key line.

    Returns:
        `Ok((value, updated_cursor))` or `Err(SnapshotDomainError)`.
    """
    if raw_v:
        val_res = _parse_scalar(raw_v, lineno)
        if isinstance(val_res, Err):
            return val_res
        return Ok((val_res.value, next_idx))
    if next_idx < len(lines) and lines[next_idx].indent > entry_indent:
        return _parse_block(lines, next_idx, lines[next_idx].indent)
    if next_idx < len(lines) and lines[next_idx].indent == entry_indent and _is_sequence_line(lines[next_idx].content):
        seq_res = _parse_sequence(lines, next_idx, entry_indent)
        if isinstance(seq_res, Err):
            return seq_res
        seq_items, after_seq = seq_res.value
        return Ok((seq_items, after_seq))
    return Ok((None, next_idx))


def _parse_inline_map_sequence_item(
    lines: tuple[_YamlLine, ...],
    cursor: int,
    base_indent: int,
    raw_k: str,
    raw_v: str,
) -> Result[SnapshotDomainError, tuple[JsonValue, int]]:
    """Parse a `- key: value` inline mapping item inside a YAML block sequence.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        cursor: Index of the `- key: ...` line.
        base_indent: Indentation column of the enclosing sequence `-`.
        raw_k: Raw key substring extracted after `- `.
        raw_v: Raw inline value substring following `:`.

    Returns:
        `Ok((entry_dict, next_cursor))` or `Err(SnapshotDomainError)`.
    """
    lineno = lines[cursor].lineno
    key_res = _unquote_key(raw_k, lineno)
    if isinstance(key_res, Err):
        return key_res
    item_indent = base_indent + 2
    val_res = _parse_entry_value(lines, cursor + 1, item_indent, raw_v, lineno)
    if isinstance(val_res, Err):
        return val_res
    first_val, next_idx = val_res.value
    entry_map: dict[str, JsonValue] = {key_res.value: first_val}
    if (
        next_idx < len(lines)
        and lines[next_idx].indent == item_indent
        and not _is_sequence_line(lines[next_idx].content)
    ):
        tail_res = _parse_mapping_into(lines, next_idx, item_indent, entry_map)
        if isinstance(tail_res, Err):
            return tail_res
        next_idx = tail_res.value
    return Ok((entry_map, next_idx))


def _parse_sequence_item(
    lines: tuple[_YamlLine, ...],
    cursor: int,
    base_indent: int,
) -> Result[SnapshotDomainError, tuple[JsonValue, int]]:
    """Parse a single `- ...` sequence element starting at `lines[cursor]`.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        cursor: Index of the `- ...` line.
        base_indent: Indentation column of the enclosing sequence.

    Returns:
        `Ok((item_value, next_cursor))` or `Err(SnapshotDomainError)`.
    """
    line = lines[cursor]
    after_dash = "" if line.content == "-" else line.content[2:].strip()
    if not after_dash:
        if cursor + 1 >= len(lines) or lines[cursor + 1].indent <= base_indent:
            return Ok((None, cursor + 1))
        return _parse_block(lines, cursor + 1, lines[cursor + 1].indent)

    raw_k, raw_v, is_map = _split_key_value(after_dash)
    if not is_map:
        scalar_res = _parse_scalar(after_dash, line.lineno)
        if isinstance(scalar_res, Err):
            return scalar_res
        return Ok((scalar_res.value, cursor + 1))
    return _parse_inline_map_sequence_item(lines, cursor, base_indent, raw_k, raw_v)


def _parse_sequence(
    lines: tuple[_YamlLine, ...],
    start: int,
    base_indent: int,
) -> Result[SnapshotDomainError, tuple[list[JsonValue], int]]:
    """Parse a contiguous block sequence at `base_indent` starting from `start`.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        start: Starting line index.
        base_indent: Indentation column of the sequence `-` markers.

    Returns:
        `Ok((items, next_cursor))` or `Err(SnapshotDomainError)`.
    """
    items: list[JsonValue] = []
    cursor = start
    while cursor < len(lines):
        cur = lines[cursor]
        if cur.indent < base_indent:
            break
        if cur.indent > base_indent or not _is_sequence_line(cur.content):
            break
        item_res = _parse_sequence_item(lines, cursor, base_indent)
        if isinstance(item_res, Err):
            return item_res
        item_val, cursor = item_res.value
        items.append(item_val)
    return Ok((items, cursor))


def _parse_mapping_into(
    lines: tuple[_YamlLine, ...],
    start: int,
    base_indent: int,
    out: dict[str, JsonValue],
) -> Result[SnapshotDomainError, int]:
    """Parse block mapping entries at `base_indent` into `out`.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        start: Starting line index.
        base_indent: Indentation column of the mapping keys.
        out: Target mutable dictionary to populate.

    Returns:
        `Ok(next_cursor)` or `Err(SnapshotDomainError)`.
    """
    cursor = start
    while cursor < len(lines):
        cur = lines[cursor]
        if cur.indent < base_indent:
            break
        if cur.indent > base_indent:
            return Err(
                SnapshotEnvelopeFault(
                    reason=f"YAML line {cur.lineno}: unexpected indentation {cur.indent} (expected {base_indent})."
                )
            )
        if _is_sequence_line(cur.content):
            break
        raw_k, raw_v, is_map = _split_key_value(cur.content)
        if not is_map:
            return Err(SnapshotEnvelopeFault(reason=f"YAML line {cur.lineno}: expected 'key: value' mapping entry."))
        key_res = _unquote_key(raw_k, cur.lineno)
        if isinstance(key_res, Err):
            return key_res
        val_res = _parse_entry_value(lines, cursor + 1, base_indent, raw_v, cur.lineno)
        if isinstance(val_res, Err):
            return val_res
        out[key_res.value], cursor = val_res.value
    return Ok(cursor)


def _parse_block(
    lines: tuple[_YamlLine, ...],
    start: int,
    base_indent: int,
) -> Result[SnapshotDomainError, tuple[JsonValue, int]]:
    """Dispatch block parsing at `lines[start]` to sequence or mapping parser.

    Args:
        lines: Full pre-tokenized YAML line tuple.
        start: Starting line index.
        base_indent: Expected block indentation column.

    Returns:
        `Ok((parsed_value, next_cursor))` or `Err(SnapshotDomainError)`.
    """
    if _is_sequence_line(lines[start].content):
        seq_res = _parse_sequence(lines, start, base_indent)
        if isinstance(seq_res, Err):
            return seq_res
        seq_val, next_idx = seq_res.value
        return Ok((seq_val, next_idx))
    mapping: dict[str, JsonValue] = {}
    map_res = _parse_mapping_into(lines, start, base_indent, mapping)
    if isinstance(map_res, Err):
        return map_res
    return Ok((mapping, map_res.value))


def parse_odl_yaml_str(text: str) -> Result[SnapshotDomainError, JsonValue]:
    """Parse an ODL YAML document string totally into `JsonValue` without third-party dependencies.

    Args:
        text: Raw YAML document string.

    Returns:
        `Ok(JsonValue)` (empty document yields `{}`) or `Err(SnapshotDomainError)`.
    """
    tok_res = _tokenize_lines(text)
    if isinstance(tok_res, Err):
        return tok_res
    lines = tok_res.value
    if not lines:
        return Ok({})
    if len(lines) == 1:
        _, _, is_map = _split_key_value(lines[0].content)
        if not is_map and not _is_sequence_line(lines[0].content):
            return _parse_scalar(lines[0].content, lines[0].lineno)
    parsed_res = _parse_block(lines, 0, lines[0].indent)
    if isinstance(parsed_res, Err):
        return parsed_res
    value, cursor = parsed_res.value
    if cursor != len(lines):
        rem = lines[cursor]
        return Err(SnapshotEnvelopeFault(reason=f"YAML line {rem.lineno}: trailing unparsed content."))
    return Ok(value)


def _format_yaml_scalar(value: str | int | float | bool | None) -> str:
    """Render an atomic scalar value as deterministic single-line YAML.

    Args:
        value: Scalar value (`str`, `int`, `float`, `bool`, or `None`).

    Returns:
        Canonical single-line YAML scalar token.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if value and _SAFE_BARE_STR_RE.match(value) and value.lower() not in _YAML_RESERVED_WORDS:
        return value
    return json.dumps(value, ensure_ascii=False)


def _format_yaml_key(key: str) -> str:
    """Format a dictionary key safely for YAML mapping emission.

    Args:
        key: Mapping key string.

    Returns:
        Bare identifier key if safe, else JSON double-quoted key.
    """
    if key and _SAFE_BARE_STR_RE.match(key) and key.lower() not in _YAML_RESERVED_WORDS:
        return key
    return json.dumps(key, ensure_ascii=False)


def _emit_yaml_dict(mapping: dict[str, JsonValue], indent: int, out: list[str]) -> None:
    """Append formatted block YAML lines for a dictionary `mapping` into `out`.

    Args:
        mapping: Dictionary payload to serialize.
        indent: Current indentation column.
        out: Destination list of lines.
    """
    prefix = " " * indent
    if not mapping:
        out.append(f"{prefix}{{}}")
        return
    for k, v in mapping.items():
        k_txt = _format_yaml_key(k)
        if isinstance(v, (dict, list)) and v:
            out.append(f"{prefix}{k_txt}:")
            _emit_yaml_lines(v, indent + 2, out)
        elif isinstance(v, dict):
            out.append(f"{prefix}{k_txt}: {{}}")
        elif isinstance(v, list):
            out.append(f"{prefix}{k_txt}: []")
        else:
            out.append(f"{prefix}{k_txt}: {_format_yaml_scalar(v)}")


def _emit_yaml_list(items: list[JsonValue], indent: int, out: list[str]) -> None:
    """Append formatted block YAML lines for a list `items` into `out`.

    Args:
        items: Sequence payload to serialize.
        indent: Current indentation column.
        out: Destination list of lines.
    """
    prefix = " " * indent
    if not items:
        out.append(f"{prefix}[]")
        return
    for elem in items:
        if isinstance(elem, (dict, list)) and elem:
            out.append(f"{prefix}-")
            _emit_yaml_lines(elem, indent + 2, out)
        elif isinstance(elem, dict):
            out.append(f"{prefix}- {{}}")
        elif isinstance(elem, list):
            out.append(f"{prefix}- []")
        else:
            out.append(f"{prefix}- {_format_yaml_scalar(elem)}")


def _emit_yaml_lines(value: JsonValue, indent: int, out: list[str]) -> None:
    """Recursively append formatted block YAML lines for `value` into `out`.

    Args:
        value: Nested `JsonValue` to serialize.
        indent: Current indentation column.
        out: Destination list of lines.
    """
    if isinstance(value, dict):
        _emit_yaml_dict(value, indent, out)
        return
    if isinstance(value, list):
        _emit_yaml_list(value, indent, out)
        return
    out.append(f"{' ' * indent}{_format_yaml_scalar(value)}")


def dump_odl_yaml_str(value: JsonValue) -> str:
    r"""Serialize a `JsonValue` deterministically into canonical block YAML with trailing newline.

    Args:
        value: Structured `JsonValue` document.

    Returns:
        UTF-8 YAML document string ending with `\n`.
    """
    lines: list[str] = []
    _emit_yaml_lines(value, 0, lines)
    return "\n".join(lines) + "\n"


split_yaml_key_value = _split_key_value
unquote_yaml_key = _unquote_key
