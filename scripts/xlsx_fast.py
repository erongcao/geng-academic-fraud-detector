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


def _load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    strings: list[str] = []
    with archive.open("xl/sharedStrings.xml") as handle:
        for _event, elem in iterparse(handle, events=("end",)):
            if elem.tag == f"{MAIN_NS}si":
                texts = [node.text or "" for node in elem.iter(f"{MAIN_NS}t")]
                strings.append("".join(texts))
                elem.clear()
    return strings


def _sheet_targets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook = archive.read("xl/workbook.xml")
    rels = archive.read("xl/_rels/workbook.xml.rels")
    rel_map: dict[str, str] = {}
    for _event, elem in iterparse(io.BytesIO(rels), events=("end",)):
        if elem.tag == f"{PKG_REL_NS}Relationship":
            rel_id = elem.attrib.get("Id")
            target = elem.attrib.get("Target", "")
            if rel_id and target:
                if target.startswith("/"):
                    path = target.lstrip("/")
                elif target.startswith("xl/"):
                    path = target
                else:
                    path = f"xl/{target.lstrip('/')}"
                rel_map[rel_id] = path
        elem.clear()
    sheets: list[tuple[str, str]] = []
    for _event, elem in iterparse(io.BytesIO(workbook), events=("end",)):
        if elem.tag == f"{MAIN_NS}sheet":
            name = elem.attrib.get("name") or f"sheet{len(sheets) + 1}"
            rel_id = elem.attrib.get(f"{REL_NS}id")
            target = rel_map.get(rel_id or "")
            if target:
                sheets.append((name, target))
        elem.clear()
    return sheets


def _cell_text(elem: Any, shared: list[str]) -> str:
    cell_type = elem.attrib.get("t")
    if cell_type == "inlineStr":
        texts = [node.text or "" for node in elem.iter(f"{MAIN_NS}t")]
        return "".join(texts).strip()
    value_node = elem.find(f"{MAIN_NS}v")
    if value_node is None or value_node.text is None:
        return ""
    raw = value_node.text.strip()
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
            if target not in archive.namelist():
                continue
            cells: dict[int, dict[int, str]] = {}
            populated = 0
            max_row = 0
            max_col = 0
            with archive.open(target) as handle:
                for _event, elem in iterparse(handle, events=("end",)):
                    if elem.tag == f"{MAIN_NS}c":
                        ref = elem.attrib.get("r") or ""
                        text = _cell_text(elem, shared)
                        if text:
                            row = _row_index(ref)
                            col = _col_index(ref)
                            if row > 0:
                                cells.setdefault(row, {})[col] = text
                                populated += 1
                                max_row = max(max_row, row)
                                max_col = max(max_col, col)
                        elem.clear()
                    elif elem.tag in {f"{MAIN_NS}row", f"{MAIN_NS}sheetData"}:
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
