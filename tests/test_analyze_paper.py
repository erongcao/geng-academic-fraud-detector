from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.synth import make_screening_pdf

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_skip_network(tmp_path: Path) -> None:
    pdf = make_screening_pdf(tmp_path / "synthetic.pdf")
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_paper.py"),
            str(pdf),
            "--out-dir",
            str(out_dir),
            "--skip-network",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report_json = out_dir / "report.json"
    report_md = out_dir / "report.md"
    assert report_json.exists()
    assert report_md.exists()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["screening_only"] is True
    types = {f["type"] for f in report["findings"]}
    assert "image_reuse" in types
    assert "grim_inconsistency" in types or "p_value_mismatch" in types
    markdown = report_md.read_text(encoding="utf-8")
    assert "筛查" in markdown or "screening" in markdown.lower()
    assert "第一式" in markdown
    # Evidence sheets should exist for flagged image pairs.
    comparisons = list((out_dir / "images_module" / "comparisons").glob("*.png"))
    assert comparisons
