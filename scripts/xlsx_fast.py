"""Sparse-safe .xlsx reader that streams only populated worksheet cells.

Screening flags are for human review, not proof of fabrication.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import iterparse

MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if tag else ""


def _col_index(cell_ref: str) -> int:
    col = 0
    for char in cell_ref:
        if char.isalpha():
            col = col * 26 + (ord(char.upper()) - 64)
        else:
            break
    return max(0, col - 1)


def _row_index(cell_ref: str) -> int:
    digits = "".join(char for char in cell_ref if char.isdigit())
    return int(digits) if digits else 0


def _archive_name(archive: zipfile.ZipFile, wanted: str) -> str | None:
    names = archive.namelist()
    if wanted in names:
        return wanted
    lower = wanted.lower()
    for name in names:
        if name.lower() == lower:
            return name
    return None


def _shared_strings_path(archive: zipfile.ZipFile) -> str | None:
    rels_name = _archive_name(archive, "xl/_rels/workbook.xml.rels")
    if rels_name:
        rels = archive.read(rels_name)
        for _event, elem in iterparse(io.BytesIO(rels), events=("end",)):
            if _local(elem.tag) == "Relationship":
                rel_type = (elem.attrib.get("Type") or "").lower()
                target = elem.attrib.get("Target") or ""
                if "sharedstrings" in rel_type and target:
                    if target.startswith("/"):
                        path = target.lstrip("/")
                    elif target.startswith("xl/"):
                        path = target
                    else:
                        path = f"xl/{target.lstrip('/')}"
                    found = _archive_name(archive, path)
                    if found:
                        return found
            elem.clear()
    return _archive_name(archive, "xl/sharedStrings.xml")


def _load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    path = _shared_strings_path(archive)
    if not path:
        return []
    strings: list[str] = []
    with archive.open(path) as handle:
        for _event, elem in iterparse(handle, events=("end",)):
            if _local(elem.tag) == "si":
                texts = [node.text or "" for node in elem.iter() if _local(node.tag) == "t"]
                strings.append("".join(texts))
                elem.clear()
    return strings


def _resolve_target(target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    if target.startswith("xl/"):
        return target
    if target.startswith("/xl/"):
        return target.lstrip("/")
    return f"xl/{target.lstrip('/')}"


def _sheet_targets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook_name = _archive_name(archive, "xl/workbook.xml")
    rels_name = _archive_name(archive, "xl/_rels/workbook.xml.rels")
    if not workbook_name or not rels_name:
        # Fall back to worksheet XML files in archive order.
        sheets = []
        for name in archive.namelist():
            if name.lower().startswith("xl/worksheets/") and name.lower().endswith(".xml"):
                sheets.append((Path(name).stem, name))
        return sheets
    workbook = archive.read(workbook_name)
    rels = archive.read(rels_name)
    rel_map: dict[str, str] = {}
    for _event, elem in iterparse(io.BytesIO(rels), events=("end",)):
        if _local(elem.tag) == "Relationship":
            rel_id = elem.attrib.get("Id")
            target = elem.attrib.get("Target", "")
            if rel_id and target:
                rel_map[rel_id] = _resolve_target(target)
        elem.clear()
    sheets: list[tuple[str, str]] = []
    for _event, elem in iterparse(io.BytesIO(workbook), events=("end",)):
        if _local(elem.tag) == "sheet":
            name = elem.attrib.get("name") or f"sheet{len(sheets) + 1}"
            rel_id = (
                elem.attrib.get(f"{REL_NS}id")
                or elem.attrib.get("id")
                or elem.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            )
            target = rel_map.get(rel_id or "")
            resolved = _archive_name(archive, target) if target else None
            if resolved:
                sheets.append((name, resolved))
        elem.clear()
    return sheets


def _cell_text(elem: Any, shared: list[str]) -> str:
    cell_type = elem.attrib.get("t")
    if cell_type == "inlineStr":
        texts = [node.text or "" for node in elem.iter() if _local(node.tag) == "t"]
        return "".join(texts).strip()
    value_node = None
    for child in list(elem):
        if _local(child.tag) == "v":
            value_node = child
            break
    if value_node is None:
        # Formula cells without a cached <v> cannot be screened numerically.
        inline = [node.text or "" for node in elem.iter() if _local(node.tag) == "t"]
        return "".join(inline).strip()
    raw = (value_node.text or "").strip()
    if not raw:
        return ""
    if cell_type == "s":
        try:
            return shared[int(raw)].strip()
        except (ValueError, IndexError):
            return raw
    if cell_type == "b":
        return "TRUE" if raw in {"1", "true", "TRUE"} else "FALSE"
    return raw


def read_xlsx_sheets(path: str | Path) -> list[dict[str, Any]]:
    """Return populated cells per sheet without materializing empty columns."""
    path = Path(path)
    sheets: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        shared = _load_shared_strings(archive)
        for name, target in _sheet_targets(archive):
            resolved = _archive_name(archive, target)
            if not resolved:
                continue
            cells: dict[int, dict[int, str]] = {}
            populated = 0
            max_row = 0
            max_col = 0
            current_row = 0
            next_col = 0
            with archive.open(resolved) as handle:
                for event, elem in iterparse(handle, events=("start", "end")):
                    local = _local(elem.tag)
                    if event == "start" and local == "row":
                        row_attr = elem.attrib.get("r")
                        current_row = int(row_attr) if row_attr and row_attr.isdigit() else current_row + 1
                        next_col = 0
                        continue
                    if event != "end":
                        continue
                    if local == "c":
                        ref = elem.attrib.get("r") or ""
                        text = _cell_text(elem, shared)
                        if ref:
                            row = _row_index(ref)
                            col = _col_index(ref)
                            next_col = col + 1
                        else:
                            row = current_row
                            col = next_col
                            next_col += 1
                        if text and row > 0:
                            cells.setdefault(row, {})[col] = text
                            populated += 1
                            max_row = max(max_row, row)
                            max_col = max(max_col, col)
                        elem.clear()
                    elif local in {"row", "sheetData"}:
                        elem.clear()
            sheets.append(
                {
                    "name": name,
                    "cells": cells,
                    "populated_cells": populated,
                    "max_row": max_row,
                    "max_col": max_col + 1 if populated else 0,
                }
            )
    return sheets


def sheet_to_rows(sheet: dict[str, Any]) -> list[list[str]]:
    cells: dict[int, dict[int, str]] = sheet.get("cells") or {}
    if not cells:
        return []
    max_row = int(sheet.get("max_row") or max(cells))
    max_col = int(sheet.get("max_col") or 0)
    if max_col <= 0:
        max_col = max((max(cols) for cols in cells.values() if cols), default=-1) + 1
    rows: list[list[str]] = []
    for row_idx in range(1, max_row + 1):
        row_cells = cells.get(row_idx) or {}
        if not row_cells:
            rows.append([])
            continue
        width = max(max_col, max(row_cells) + 1)
        rows.append([row_cells.get(col, "") for col in range(width)])
    return rows
