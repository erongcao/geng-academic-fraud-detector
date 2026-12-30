from __future__ import annotations

from pathlib import Path

from mineru_ingest import collect_mineru_dir, resolve_mineru_inputs
from stats_checker import analyze_inputs
from tests.synth import save_png, textured_image


def test_mineru_dir_reads_markdown_tables_and_images(tmp_path: Path) -> None:
    mineru_dir = tmp_path / "mineru"
    image_dir = mineru_dir / "images"
    image_dir.mkdir(parents=True)
    (mineru_dir / "paper.md").write_text(
        "# Parsed paper\n\n"
        "| group | value |\n"
        "| --- | --- |\n"
        "| a | 1.2 |\n"
        "| b | 1.2 |\n",
        encoding="utf-8",
    )
    save_png(textured_image(seed=8, size=(80, 80)), image_dir / "fig1.png")
    collected = collect_mineru_dir(mineru_dir)
    assert collected["ok"] is True
    assert "Parsed paper" in collected["text"]
    assert collected["images"]
    result = analyze_inputs(text=collected["text"])
    assert result["metrics"]["structured_tables"] >= 1


def test_mineru_missing_dir_falls_back(tmp_path: Path) -> None:
    resolved = resolve_mineru_inputs(
        pdf_path=tmp_path / "missing.pdf",
        mineru_dir=tmp_path / "no-such-mineru",
    )
    assert resolved["ok"] is False
    assert resolved["mode"] == "fallback"
    assert "falling back" in (resolved.get("warning") or "").lower() or "not found" in (resolved.get("warning") or "").lower()


def test_mineru_api_unreachable_falls_back(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    resolved = resolve_mineru_inputs(
        pdf_path=pdf,
        mineru_url="http://127.0.0.1:9",
        work_dir=tmp_path / "mineru_api",
    )
    assert resolved["ok"] is False
    assert resolved["mode"] == "fallback"
    assert "fallback" in (resolved.get("warning") or "").lower() or "not reachable" in (resolved.get("warning") or "").lower() or "MinerU" in (resolved.get("warning") or "")
