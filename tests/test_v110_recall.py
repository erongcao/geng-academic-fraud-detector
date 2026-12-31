from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_paper import screening_level
from image_forensics import (
    HAS_CV2,
    ExtractedImage,
    analyze_images,
    deduplicate_extracted_images,
    is_kaplan_meier_plot,
    modality_kind,
    region_kind,
    sha256_pixels,
)
from lit_checker import normalize_doi, parse_identifiers
from numeric_checks import compare_numeric_series, load_source_data, table1_checks
from tests.synth import feature_rich_panel, overlapping_crops, save_png, simple_bar_chart, textured_image


def _item(path: Path, image_id: str, *, page: int = 1, source: str = "panel", parent_id: str | None = None) -> ExtractedImage:
    image = Image.open(path).convert("RGB")
    return ExtractedImage(
        image_id=image_id,
        path=path,
        page=page,
        source=source,
        width=image.size[0],
        height=image.size[1],
        sha256=sha256_pixels(image),
        parent_id=parent_id,
    )


def _km_curve() -> Image.Image:
    image = Image.new("RGB", (240, 180), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.line((30, 20, 30, 150), fill=(0, 0, 0), width=2)
    draw.line((30, 150, 220, 150), fill=(0, 0, 0), width=2)
    points = [(30, 40), (70, 40), (70, 70), (120, 70), (120, 95), (170, 95), (170, 120), (220, 120)]
    draw.line(points, fill=(20, 20, 20), width=2)
    return image


def test_partial_crop_cross_figure_rootsift_retrieval(tmp_path: Path) -> None:
    left, right = overlapping_crops()
    fig_a = Image.new("RGB", (420, 220), (255, 255, 255))
    fig_b = Image.new("RGB", (420, 220), (255, 255, 255))
    fig_a.paste(left, (12, 12))
    fig_a.paste(feature_rich_panel(seed=77, size=(160, 160)), (230, 30))
    fig_b.paste(feature_rich_panel(seed=91, size=(160, 160)), (18, 28))
    fig_b.paste(right, (230, 16))
    path_a = save_png(left, tmp_path / "fig2_panel.png")
    path_b = save_png(right, tmp_path / "fig5_panel.png")
    items = [
        _item(path_a, "fig2_panel", page=2),
        _item(path_b, "fig5_panel", page=6),
    ]
    result = analyze_images(items, tmp_path / "cross")
    assert result["metrics"]["reuse_candidates"] >= 1
    pair = result["reuse_pairs"][0]
    assert pair.get("difference_overlay_path")
    assert Path(pair["difference_overlay_path"]).exists()
    kinds = {pair["kind"] for pair in result["reuse_pairs"]}
    assert kinds & {"local_feature_overlap", "flipped_partial_overlap", "cropped_or_scaled_overlap", "exact_or_near_duplicate", "transformed_reuse"}
    if HAS_CV2:
        assert result["metrics"]["descriptor_candidate_pairs"] >= 1


def test_parent_vs_child_panel_is_not_compared(tmp_path: Path) -> None:
    parent = textured_image(seed=4, size=(220, 180))
    child = parent.crop((20, 16, 180, 150))
    parent_path = save_png(parent, tmp_path / "parent.png")
    child_path = save_png(child, tmp_path / "child.png")
    items = [
        ExtractedImage("p1_xref3", parent_path, 1, "embedded", parent.size[0], parent.size[1], sha256_pixels(parent)),
        ExtractedImage(
            "p1_xref3_panel1",
            child_path,
            1,
            "panel",
            child.size[0],
            child.size[1],
            sha256_pixels(child),
            parent_id="p1_xref3",
        ),
    ]
    result = analyze_images(items, tmp_path / "parent_child")
    assert result["metrics"]["reuse_candidates"] == 0
    identical = parent.copy()
    ident_path = save_png(identical, tmp_path / "dup.png")
    deduped = deduplicate_extracted_images(
        [
            ExtractedImage("p2_xref1", parent_path, 2, "embedded", parent.size[0], parent.size[1], sha256_pixels(parent)),
            ExtractedImage("p2_xref2", ident_path, 2, "embedded", identical.size[0], identical.size[1], sha256_pixels(identical)),
        ]
    )
    assert len(deduped) == 1


def test_kaplan_meier_curves_are_excluded_from_reuse_and_ela(tmp_path: Path) -> None:
    curve_a = _km_curve()
    curve_b = _km_curve()
    assert is_kaplan_meier_plot(curve_a) is True
    assert modality_kind(curve_a) == "statistical_plot"
    assert region_kind(curve_a) == "chart_or_label"
    path_a = save_png(curve_a, tmp_path / "km_a.png")
    path_b = save_png(curve_b, tmp_path / "km_b.png")
    result = analyze_images([_item(path_a, "km_a"), _item(path_b, "km_b")], tmp_path / "km_out")
    assert result["metrics"]["reuse_candidates"] == 0
    assert result["metrics"]["splice_candidates"] == 0
    chart = simple_bar_chart()
    assert modality_kind(chart) == "statistical_plot"


def test_table1_bare_integer_denominator_and_staging_exclusion() -> None:
    r1_like = (
        "complications included lymph node metastasis (n = 4).\n"
        "Table 1. Association of expression with clinicopathologic factors.\n"
        "All cases\n"
        "86\n"
        "46(53.5%)\n"
        "40(46.5%)\n"
        "Male\n"
        "54\n"
        "29(53.7%)\n"
        "25(46.3%)\n"
    )
    assert table1_checks(r1_like) == []
    staging = "T3 (42.55%) and T2 (32.98%) were most common. Stage II (30.1%) followed. n = 3 leftover."
    assert table1_checks(staging) == []
    labeled = "Table 1 Baseline\nTotal 86\nMale 46 (53.5%)\nFemale 40 (46.5%)\n"
    assert table1_checks(labeled) == []
    bad = "Table 1\nTotal 86\nMale 46 (20%)\nFemale 40 (46.5%)\n"
    kinds = {flag["kind"] for flag in table1_checks(bad)}
    assert "percent_count_mismatch" in kinds


def test_source_data_self_comparison_and_plain_control_columns_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "source.csv"
    path.write_text(
        "Control,Control,Time,meas_a,meas_b\n"
        "1.10,1.10,1,0.45,0.15\n"
        "1.20,1.20,2,0.60,0.30\n"
        "1.30,1.30,3,0.90,0.60\n"
        "1.40,1.40,4,1.20,0.90\n"
        "1.50,1.50,5,1.50,1.20\n",
        encoding="utf-8",
    )
    flags = compare_numeric_series(load_source_data([path]))
    self_hits = [flag for flag in flags if flag["series_a"] == flag["series_b"]]
    assert self_hits == []
    control_hits = [
        flag
        for flag in flags
        if flag["kind"] == "identical_sequence" and flag["series_a"].endswith(":Control") and flag["series_b"].endswith(":Control")
    ]
    # Distinct extracted Control columns that share a label key are treated as shared controls.
    assert control_hits == []
    kept = [
        flag
        for flag in flags
        if flag["kind"] == "constant_difference" and abs(abs(flag.get("difference", 0)) - 0.3) < 1e-9
    ]
    assert kept


def test_balanced_paren_doi_cleanup() -> None:
    assert normalize_doi("10.5281/zenodo.4849515)") == "10.5281/zenodo.4849515"
    assert normalize_doi("10.5281/zenodo.4849515].") == "10.5281/zenodo.4849515"
    elsevier = "10.1016/S0140-6736(20)30183-5"
    assert normalize_doi(elsevier) == elsevier
    assert normalize_doi(elsevier + ").") == elsevier
    parsed = parse_identifiers(
        "Archive 10.5281/zenodo.4849515) and Lancet 10.1016/S0140-6736(20)30183-5)."
    )
    assert "10.5281/zenodo.4849515" in parsed["dois"]
    assert elsevier in parsed["dois"]
    assert all(not doi.endswith(")") or "(20)" in doi for doi in parsed["dois"])


def test_risk_level_calibration_separates_clean_from_strong_signals() -> None:
    assert screening_level([])["code"] == "clean"
    mild = [
        {
            "type": "trailing_digit_anomaly",
            "severity": "low",
            "dimension": 2,
            "evidence": {"top_share": 0.14},
        }
    ]
    assert screening_level(mild)["code"] == "low"
    genuine = [
        {
            "type": "image_reuse",
            "severity": "medium",
            "dimension": 1,
            "evidence": {"page_a": 2, "page_b": 2, "kind": "local_feature_overlap"},
        }
    ]
    assert screening_level(genuine)["code"] == "review"
    strong = [
        {
            "type": "retraction_notice",
            "severity": "high",
            "dimension": 6,
            "evidence": {},
        },
        {
            "type": "image_reuse",
            "severity": "high",
            "dimension": 1,
            "evidence": {"page_a": 2, "page_b": 5, "kind": "local_feature_overlap"},
        },
    ]
    assert screening_level(strong)["code"] == "review_strongly"
    noisy_clean_paper = [
        {"type": "percent_count_mismatch", "severity": "medium", "dimension": 2, "evidence": {}},
        {"type": "trailing_digit_anomaly", "severity": "low", "dimension": 2, "evidence": {}},
        {"type": "publication_timeline", "severity": "low", "dimension": 5, "evidence": {}},
        {"type": "unresolved_reference_doi", "severity": "low", "dimension": 6, "evidence": {}},
    ]
    assert screening_level(noisy_clean_paper)["code"] == "low"
