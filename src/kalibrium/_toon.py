"""Self-contained TOON helpers and optional Click/Typer ``--help`` integration.

Eliminates any hard runtime dependency on the monorepo ``cli_common`` package so
``kalibrium`` installs cleanly from its standalone repository while remaining
compatible with ``cli_common`` when executed inside ``god-tier-cli``.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from typing import Any

__all__ = [
    "encode_primitive",
    "install_toon_help_patch",
    "loads",
    "parse_compact_rows",
    "render_data_as_toon",
    "toon_encode",
]

_BLOCK_RE = re.compile(
    r"^(?P<key>[A-Za-z_][\w.-]*)?\[(?P<size>\d+),?\]"
    r"(?:\{(?P<columns>[^}]*)\})?:\s*(?P<inline>.*)$"
)
_SCALAR_RE = re.compile(r"^(?P<key>[A-Za-z_][\w.-]*)\s*:\s*(?P<value>.*)$")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
_ROOT = "\0root"


class _NotFleet(ValueError):
    """Raised when a text block does not follow the fleet TOON block dialect."""


def toon_encode(payload: Any) -> str:
    """Encode *payload* to TOON using ``python-toon`` when installed, else compact fallback."""
    try:
        from toon import encode  # type: ignore[import-untyped]

        return str(encode(payload))
    except ImportError:
        return json.dumps(payload, default=str, ensure_ascii=False, indent=2)


def encode_primitive(value: Any, delimiter: str = ",") -> str:
    """Encode one scalar as a TOON-safe primitive (quoted and escaped when needed)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return "null"
        if value == 0:
            return "0"
        return str(value)
    if isinstance(value, str):
        escaped = (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        unsafe_chars = (":", delimiter, "[", "]", "{", "}", '"', "\\", "\n", "\r", "\t")
        if not value or value != value.strip() or value in ("null", "true", "false"):
            safe = False
        elif value.startswith("-"):
            safe = False
        else:
            try:
                float(value)
                safe = False
            except ValueError:
                safe = not any(char in value for char in unsafe_chars)
        return value if safe else f'"{escaped}"'
    return encode_primitive(str(value), delimiter)


def render_data_as_toon(
    columns: list[str], rows: list[dict[str, Any]], indent_size: int = 2
) -> str:
    """Render *columns* and *rows* as a compact TOON table block."""
    encoded_cols = [encode_primitive(column) for column in columns]
    lines = [
        f"columns[{len(columns)}]: {','.join(encoded_cols)}",
        f"rows[{len(rows)}]{{{','.join(columns)}}}:",
    ]
    indent = " " * indent_size
    for row in rows:
        vals = [encode_primitive(row.get(col)) for col in columns]
        lines.append(f"{indent}{','.join(vals)}")
    return "\n".join(lines)


def parse_compact_rows(text: str) -> list[dict[str, Any]]:
    """Decode compact ``@tag / rows[N] / {cols}`` TOON tables."""
    lines = text.splitlines()
    if len(lines) < 2 or not lines[1].startswith("rows["):
        raise ValueError("no compact TOON table in the payload")

    columns: list[str] = []
    cursor = 2
    if cursor < len(lines) and lines[cursor].startswith("{"):
        header = lines[cursor]
        columns = [
            part.strip()
            for part in header[1 : header.rindex("}")].split(",")
            if part.strip()
        ]
        cursor += 1

    rows: list[dict[str, Any]] = []
    for line in lines[cursor:]:
        if not line.strip():
            continue
        values = line.split(",")
        if len(values) < len(columns):
            values += [""] * (len(columns) - len(values))
        rows.append(
            dict(
                zip(columns, (_compact_value(value) for value in values), strict=False)
            )
        )
    return rows


def loads(text: str) -> Any:
    """Decode TOON text across canonical, fleet block, and compact dialects."""
    try:
        from toon import decode  # type: ignore[import-untyped]

        return decode(text)
    except Exception:
        pass

    parsed = _parse_fleet_blocks(text)
    if parsed is not None:
        return parsed

    for candidate_text in _compact_candidates(text):
        try:
            rows = parse_compact_rows(candidate_text)
        except ValueError:
            continue
        if isinstance(rows, list) and rows and not any(rows):
            continue
        return rows

    raise ValueError(
        "not a TOON document: no canonical table, fleet block or compact rows"
    )


def install_toon_help_patch(default_name: str = "", default_desc: str = "") -> None:
    """Patch Typer/Click ``--help`` to emit TOON, delegating to ``cli_common`` when present."""
    try:
        mod = importlib.import_module("cli_common.toon_help")
    except ImportError:
        _install_local_typer_help(default_name, default_desc)
        return
    patch = getattr(mod, "install_toon_help_patch", None)
    if callable(patch):
        patch(default_name, default_desc)
    else:
        _install_local_typer_help(default_name, default_desc)


def _install_local_typer_help(default_name: str, default_desc: str) -> None:
    try:
        from toon import encode as _encode  # type: ignore[import-untyped]
    except ImportError:
        return
    try:
        import typer._click as click  # type: ignore[import-untyped]
    except ImportError:
        return

    command_name = default_name or "kalibrium"

    def _first_line(text: Any) -> str:
        return str(text or "").split("\n")[0].strip()

    def _format_help(self: Any, ctx: Any, formatter: Any) -> None:
        info_name = str(
            getattr(ctx, "info_name", "") or getattr(self, "name", "") or ""
        )
        is_sub = bool(info_name) and info_name != command_name
        doc: dict[str, Any] = {
            "name": command_name if not is_sub else f"{command_name} {info_name}",
            "description": _first_line(getattr(self, "help", "")) or default_desc,
        }
        commands = getattr(self, "commands", None)
        if commands:
            doc["commands"] = [
                {"name": str(k), "description": _first_line(getattr(v, "help", ""))}
                for k, v in commands.items()
                if not str(k).startswith("-")
            ]
        else:
            params = []
            for param in getattr(self, "params", []):
                opts = [o for o in (getattr(param, "opts", []) or []) if o]
                name = "/".join(opts) or str(getattr(param, "name", ""))
                params.append(
                    {
                        "name": name,
                        "type": (
                            "boolean"
                            if getattr(param, "is_flag", False)
                            else str(
                                getattr(getattr(param, "type", None), "name", "text")
                            )
                        ),
                        "required": bool(getattr(param, "required", False)),
                        "help": _first_line(getattr(param, "help", "")),
                    }
                )
            if params:
                doc["parameters"] = params
        formatter.write(_encode(doc) + "\n")

    for cls_name in ("Command", "Group"):
        target = getattr(click, cls_name, None)
        if target is not None and hasattr(target, "format_help"):
            target.format_help = _format_help  # type: ignore[method-assign]


def _compact_value(raw: str) -> Any:
    value = raw.strip()
    if value == "~":
        return None
    if value.lstrip("-").isdigit():
        return int(value)
    return value


def _compact_candidates(text: str) -> list[str]:
    candidates = [text]
    lines = text.splitlines()
    start = next(
        (idx for idx, line in enumerate(lines) if line.strip().startswith("rows[")),
        None,
    )
    if start is not None:
        candidates.append("\n".join(["_"] + lines[start:]))
    return candidates


def _first_content(lines: list[str], index: int) -> int:
    while index < len(lines) and (
        not lines[index].strip() or lines[index].lstrip().startswith("#")
    ):
        index += 1
    return index


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_fleet_blocks(text: str) -> Any | None:
    lines = text.splitlines()
    try:
        document, index = _parse_mapping(lines, _first_content(lines, 0), 0)
    except _NotFleet:
        return None
    if _first_content(lines, index) < len(lines):
        return None
    if list(document) == [_ROOT]:
        return document[_ROOT]
    if _ROOT in document:
        document["rows" if "rows" not in document else "_root"] = document.pop(_ROOT)
    return document or None


def _parse_mapping(
    lines: list[str], index: int, indent: int
) -> tuple[dict[str, Any], int]:
    document: dict[str, Any] = {}
    while True:
        index = _first_content(lines, index)
        if index >= len(lines):
            return document, index
        line = lines[index]
        depth = _indent(line)
        if depth < indent:
            return document, index
        if depth > indent:
            raise _NotFleet(f"line {index + 1}: unexpected indentation")
        content = line.strip()
        block = _BLOCK_RE.match(content)
        if block:
            key = block.group("key") or _ROOT
            document[key], index = _parse_block(lines, index, indent, block)
            continue
        scalar = _SCALAR_RE.match(content)
        if not scalar:
            raise _NotFleet(f"line {index + 1}: neither a block nor a key: value")
        key, raw = scalar.group("key"), scalar.group("value").strip()
        if raw:
            document[key] = _cell(raw)
            index += 1
            continue
        child = _first_content(lines, index + 1)
        if child < len(lines) and _indent(lines[child]) > indent:
            document[key], index = _parse_mapping(lines, child, _indent(lines[child]))
            continue
        document[key] = ""
        index += 1


def _parse_block(
    lines: list[str], index: int, indent: int, block: re.Match[str]
) -> tuple[list[Any], int]:
    size = int(block.group("size"))
    columns = [
        c.strip() for c in (block.group("columns") or "").split(",") if c.strip()
    ]
    inline = block.group("inline").strip()
    if inline:
        return [_cell_value(v, q) for v, q in _split_cells(inline)], index + 1
    rows: list[Any] = []
    index += 1
    while len(rows) < size:
        index = _first_content(lines, index)
        if index >= len(lines) or _indent(lines[index]) <= indent:
            break
        depth = _indent(lines[index])
        content = lines[index].strip()
        if content.startswith("- ") or content == "-":
            item, index = _parse_list_item(lines, index, depth)
            rows.append(item)
            continue
        values = [_cell_value(v, q) for v, q in _split_cells(content)]
        if columns:
            values += [None] * (len(columns) - len(values))
            rows.append(dict(zip(columns, values[: len(columns)], strict=False)))
        else:
            rows.append(values[0] if len(values) == 1 else values)
        index += 1
    return rows, index


def _parse_list_item(lines: list[str], index: int, depth: int) -> tuple[Any, int]:
    first = lines[index].strip()[1:].strip()
    end = index + 1
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > depth):
        end += 1
    if first and not _SCALAR_RE.match(first) and not _BLOCK_RE.match(first):
        return _cell(first), end
    sub = ([" " * (depth + 2) + first] if first else []) + lines[index + 1 : end]
    start = _first_content(sub, 0)
    if start >= len(sub):
        return {}, end
    item, consumed = _parse_mapping(sub, start, _indent(sub[start]))
    if _first_content(sub, consumed) < len(sub):
        raise _NotFleet(f"line {index + 1}: list item has misaligned fields")
    return item, end


def _split_cells(text: str) -> list[tuple[str, bool]]:
    cells: list[tuple[str, bool]] = []
    index, length = 0, len(text)
    while True:
        while index < length and text[index] == " ":
            index += 1
        if index < length and text[index] == '"':
            index += 1
            buffer: list[str] = []
            while index < length and text[index] != '"':
                char = text[index]
                if char == "\\" and index + 1 < length:
                    nxt = text[index + 1]
                    buffer.append(_ESCAPES.get(nxt, "\\" + nxt))
                    index += 2
                    continue
                buffer.append(char)
                index += 1
            index += 1
            cells.append(("".join(buffer), True))
            while index < length and text[index] != ",":
                index += 1
        else:
            end = text.find(",", index)
            end = length if end < 0 else end
            cells.append((text[index:end].strip(), False))
            index = end
        if index >= length:
            return cells
        index += 1


def _cell_value(value: str, quoted: bool) -> Any:
    return value if quoted else _scalar(value)


def _cell(raw: str) -> Any:
    cells = _split_cells(raw)
    if len(cells) == 1 and cells[0][1]:
        return cells[0][0]
    return _scalar(raw)


def _scalar(raw: Any) -> Any:
    value = str(raw).strip()
    if value in ("", "~", "null"):
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
