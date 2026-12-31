"""Shared helpers for the screening toolkit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DISCLAIMER = (
    "Screening flags are computational signals for human review. "
    "They are not definitive proof of academic misconduct, image manipulation, "
    "or data fabrication. False positives and false negatives are possible."
)

DISCLAIMER_ZH = (
    "筛查标记仅为供人工复核的计算信号，不能作为学术不端、图片操纵或数据造假的定论。"
    "结果可能存在误报与漏报。"
)

TOOL_NAME = "geng-academic-fraud-detector"
TOOL_VERSION = "1.2.0"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finding(
    *,
    finding_id: str,
    dimension: int,
    finding_type: str,
    severity: str,
    summary: str,
    evidence: dict[str, Any] | None = None,
    artifacts: list[str] | None = None,
    location: str | None = None,
) -> dict[str, Any]:
    return {
        "id": finding_id,
        "dimension": dimension,
        "type": finding_type,
        "severity": severity,
        "summary": summary,
        "location": location,
        "evidence": evidence or {},
        "artifacts": artifacts or [],
        "screening_flag": True,
        "note": "Screening flag for human review; not definitive proof.",
    }


def module_result(
    module: str,
    *,
    findings: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    artifacts: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "module": module,
        "tool": TOOL_NAME,
        "version": TOOL_VERSION,
        "generated_at": utc_now_iso(),
        "screening_only": True,
        "disclaimer": DISCLAIMER,
        "findings": findings or [],
        "metrics": metrics or {},
        "warnings": warnings or [],
        "artifacts": artifacts or [],
    }
    if extra:
        payload.update(extra)
    return payload
