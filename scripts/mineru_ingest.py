"""Optional MinerU ingestion for already-parsed directories or a local HTTP API.

MinerU is never required. If it is not configured or unreachable, callers fall back
to the existing PDF parser.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
TEXT_SUFFIXES = {".md", ".markdown", ".html", ".htm", ".txt"}


def mineru_url_from_env(explicit: str | None = None) -> str | None:
    value = (explicit or os.environ.get("MINERU_API_URL") or "").strip()
    return value or None


def collect_mineru_dir(mineru_dir: str | Path) -> dict[str, Any]:
    root = Path(mineru_dir)
    if not root.exists() or not root.is_dir():
        return {
            "ok": False,
            "text": "",
            "images": [],
            "tables_found": 0,
            "warning": f"MinerU directory not found: {root}",
        }
    texts: list[str] = []
    images: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            try:
                texts.append(path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
        elif suffix in IMAGE_SUFFIXES:
            images.append(path)
        elif suffix == ".json" and path.name.endswith("content_list.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            texts.append(json.dumps(payload, ensure_ascii=False))
    text = "\n\n".join(texts)
    return {
        "ok": bool(text or images),
        "text": text,
        "images": images,
        "tables_found": text.count("|") + text.lower().count("<table"),
        "warning": None if (text or images) else f"No Markdown/HTML/images found in {root}",
        "source": str(root),
    }


def _candidate_endpoints(base_url: str) -> list[str]:
    base = base_url.rstrip("/") + "/"
    return [
        urljoin(base, "file_parse"),
        urljoin(base, "v1/file_parse"),
        urljoin(base, "api/v1/file_parse"),
    ]


def _write_response_payload(payload: bytes, content_type: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if "zip" in content_type or payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(dest)
        return
    if "json" in content_type:
        data = json.loads(payload.decode("utf-8"))
        (dest / "mineru_response.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown = data.get("md") or data.get("markdown") or data.get("text") or ""
        if markdown:
            (dest / "mineru.md").write_text(str(markdown), encoding="utf-8")
        html = data.get("html") or ""
        if html:
            (dest / "mineru.html").write_text(str(html), encoding="utf-8")
        return
    (dest / "mineru_response.bin").write_bytes(payload)


def fetch_mineru_api(
    pdf_path: str | Path,
    base_url: str,
    dest_dir: str | Path,
    *,
    timeout: float = 20.0,
) -> dict[str, Any]:
    pdf_path = Path(pdf_path)
    dest = Path(dest_dir)
    last_error = "MinerU API was not reachable"
    for endpoint in _candidate_endpoints(base_url):
        try:
            with pdf_path.open("rb") as handle:
                response = requests.post(
                    endpoint,
                    files={"file": (pdf_path.name, handle, "application/pdf")},
                    data={"return_md": "true"},
                    timeout=timeout,
                )
        except requests.RequestException as exc:
            last_error = f"{endpoint}: {exc}"
            continue
        if response.status_code >= 400:
            last_error = f"{endpoint}: HTTP {response.status_code}"
            continue
        try:
            _write_response_payload(response.content, response.headers.get("content-type", ""), dest)
        except (OSError, zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError) as exc:
            last_error = f"{endpoint}: could not read MinerU response ({exc})"
            continue
        collected = collect_mineru_dir(dest)
        collected["endpoint"] = endpoint
        collected["ok"] = bool(collected.get("text") or collected.get("images"))
        if collected["ok"]:
            collected["warning"] = None
            return collected
        last_error = collected.get("warning") or last_error
    return {
        "ok": False,
        "text": "",
        "images": [],
        "tables_found": 0,
        "warning": f"MinerU API fallback: {last_error}",
        "source": base_url,
    }


def resolve_mineru_inputs(
    *,
    pdf_path: str | Path | None,
    mineru_dir: str | Path | None = None,
    mineru_url: str | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return MinerU text/images, or a fallback warning when MinerU is unused or unavailable."""
    if mineru_dir:
        collected = collect_mineru_dir(mineru_dir)
        if collected["ok"]:
            collected["mode"] = "dir"
            return collected
        collected["mode"] = "fallback"
        collected["warning"] = collected.get("warning") or "MinerU directory produced no usable output; falling back to the PDF parser."
        return collected

    url = mineru_url_from_env(mineru_url)
    if not url:
        return {
            "ok": False,
            "mode": "off",
            "text": "",
            "images": [],
            "warning": None,
        }
    if not pdf_path:
        return {
            "ok": False,
            "mode": "fallback",
            "text": "",
            "images": [],
            "warning": "MinerU URL was set but no PDF was provided; falling back to the PDF parser.",
        }
    dest = Path(work_dir or Path("/tmp") / "mineru_fetch")
    collected = fetch_mineru_api(pdf_path, url, dest)
    collected["mode"] = "api" if collected.get("ok") else "fallback"
    if not collected.get("ok"):
        collected["warning"] = collected.get("warning") or "MinerU API unavailable; falling back to the PDF parser."
    return collected
