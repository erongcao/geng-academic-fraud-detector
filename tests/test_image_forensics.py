from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageOps

from image_forensics import (
    HAS_CV2,
    ExtractedImage,
    analyze_images,
    compare_image_pair,
    ela_region_ok,
    ela_score,
    edge_overlap_match,
    feature_overlap_match,
    is_blank_or_low_information,
    is_informative,
    save_comparison_sheet,
    save_difference_overlay,
    ncc_overlap,
    region_kind,
    seam_discontinuity,
    sha256_pixels,
    split_panels,
    trim_label_margins,
)
from tests.synth import (
    blot_with_vertical_seam,
    channel_panel,
    dark_fluorescence_grid,
    dark_gutter_fluorescence_grid,
    fluorescence_panel,
    overlapping_crops,
    save_png,
    simple_bar_chart,
    spliced_ela_image,
    textured_image,
)


def _item(path: Path, image_id: str) -> ExtractedImage:
    image = Image.open(path)
    return ExtractedImage(
        image_id=image_id,
        path=path,
        page=1,
        source="fixture",
        width=image.size[0],
        height=image.size[1],
        sha256=sha256_pixels(image.convert("RGB")),
    )


def test_exact_reuse_detected(tmp_path: Path) -> None:
    image = textured_image(seed=1)
    a = save_png(image, tmp_path / "a.png")
    b = save_png(image.copy(), tmp_path / "b.png")
    pair = compare_image_pair(_item(a, "a"), _item(b, "b"))
    assert pair is not None
    assert pair["exact_pixels"] is True
    assert pair["kind"] == "exact_or_near_duplicate"


def test_rotated_and_flipped_reuse_detected(tmp_path: Path) -> None:
    image = textured_image(seed=2, size=(150, 170))
    original = save_png(image, tmp_path / "orig.png")
    rotated = save_png(image.rotate(90, expand=True), tmp_path / "rot.png")
    flipped = save_png(ImageOps.mirror(image), tmp_path / "flip.png")
    rot_pair = compare_image_pair(_item(original, "orig"), _item(rotated, "rot"))
    flip_pair = compare_image_pair(_item(original, "orig"), _item(flipped, "flip"))
    assert rot_pair is not None
    assert rot_pair["phash_distance"] <= 10 or rot_pair["ssim"] >= 0.82
    assert flip_pair is not None
    assert flip_pair["phash_distance"] <= 10 or flip_pair["ssim"] >= 0.82


def test_cropped_overlap_detected(tmp_path: Path) -> None:
    image = textured_image(seed=5, size=(200, 200))
    crop = image.crop((40, 50, 150, 170))
    a = save_png(image, tmp_path / "full.png")
    b = save_png(crop, tmp_path / "crop.png")
    ncc = ncc_overlap(image, crop)
    pair = compare_image_pair(_item(a, "full"), _item(b, "crop"))
    assert ncc["ncc"] >= 0.85
    assert pair is not None
    assert pair["kind"] in {"cropped_or_scaled_overlap", "transformed_reuse", "exact_or_near_duplicate", "keypoint_similarity"}


def test_unrelated_images_not_flagged(tmp_path: Path) -> None:
    a = save_png(textured_image(seed=11), tmp_path / "a.png")
    b = save_png(textured_image(seed=12), tmp_path / "b.png")
    pair = compare_image_pair(_item(a, "a"), _item(b, "b"))
    assert pair is None


def test_composite_white_background_is_not_oversplit() -> None:
    canvas = Image.new("RGB", (640, 480), (255, 255, 255))
    panels = [
        textured_image(seed=31, size=(180, 140)),
        textured_image(seed=32, size=(180, 140)),
        textured_image(seed=33, size=(180, 140)),
        textured_image(seed=34, size=(180, 140)),
    ]
    canvas.paste(panels[0], (40, 40))
    canvas.paste(panels[1], (360, 40))
    canvas.paste(panels[2], (40, 260))
    canvas.paste(panels[3], (360, 260))
    split = split_panels(canvas)
    assert 2 <= len(split) <= 12


@pytest.mark.skipif(not HAS_CV2, reason="OpenCV is required for local feature matching")
def test_partial_overlap_and_flip_feature_match() -> None:
    left, right = overlapping_crops()
    match = feature_overlap_match(left, right)
    assert match is not None
    assert match["inliers"] >= 14
    # The shared field sits on the right of the left crop and the left of the right crop.
    assert match["bbox_a"][0] > left.size[0] * 0.25
    assert match["bbox_b"][2] < right.size[0] * 0.80
    flipped = feature_overlap_match(left, ImageOps.mirror(left))
    assert flipped is not None
    assert flipped["transform"] == "flipH"
    assert flipped["inliers"] >= 14
    flipped_overlap = feature_overlap_match(left, ImageOps.mirror(right))
    # A flipped overlapping crop should match after the detector flips it back.
    assert flipped_overlap is not None
    assert flipped_overlap["transform"] == "flipH"
    # Facing-edge strips should recover a shared margin even when the rest of each panel differs.
    edge_left = left.copy()
    edge_right = Image.new("RGB", right.size, (236, 232, 226))
    shared = left.crop((left.size[0] // 2, 0, left.size[0], left.size[1]))
    edge_left.paste(shared, (left.size[0] // 2, 0))
    edge_right.paste(shared, (0, 0))
    edge_match = edge_overlap_match(edge_left, edge_right)
    assert edge_match is not None
    assert edge_match["inliers"] >= 14


def test_chart_regions_are_not_feature_matched_or_ela_flagged(tmp_path: Path) -> None:
    chart_a = simple_bar_chart(1)
    chart_b = simple_bar_chart(2)
    assert region_kind(chart_a) == "chart_or_label"
    assert feature_overlap_match(chart_a, chart_b) is None
    assert ela_region_ok(chart_a) is False
    path_a = save_png(chart_a, tmp_path / "chart_a.png")
    path_b = save_png(chart_b, tmp_path / "chart_b.png")
    result = analyze_images([_item(path_a, "chart_a"), _item(path_b, "chart_b")], tmp_path / "chart_out")
    assert result["metrics"]["splice_candidates"] == 0
    assert result["metrics"]["reuse_candidates"] == 0


def test_dark_fluorescence_grid_splits() -> None:
    panels = split_panels(dark_fluorescence_grid())
    assert len(panels) >= 3
    assert all(min(panel.size) >= 64 for panel in panels)


def test_dark_gutter_fluorescence_grid_splits() -> None:
    panels = split_panels(dark_gutter_fluorescence_grid())
    assert len(panels) >= 3
    assert all(region_kind(panel) == "fluorescence" for panel in panels)


def test_different_fluorescence_channels_are_not_hash_reuse(tmp_path: Path) -> None:
    green = save_png(channel_panel(channel="green"), tmp_path / "green.png")
    blue = save_png(channel_panel(channel="blue"), tmp_path / "blue.png")
    pair = compare_image_pair(_item(green, "green"), _item(blue, "blue"))
    assert pair is None
    assert feature_overlap_match(Image.open(green), Image.open(blue)) is None


def test_label_header_is_trimmed_before_panel_review() -> None:
    panel = Image.new("RGB", (220, 180), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((70, 8), "Paracentral", fill=(0, 0, 0))
    tissue = fluorescence_panel(size=(220, 140))
    panel.paste(tissue, (0, 40))
    trimmed = trim_label_margins(panel)
    assert trimmed.size[1] < panel.size[1]
    assert trimmed.size[1] >= 120


def test_difference_overlay_is_black_for_identical_pixels(tmp_path: Path) -> None:
    image = textured_image(seed=23, size=(120, 100))
    overlay = save_difference_overlay(image, image.copy(), tmp_path / "diff.png")
    assert Path(overlay["path"]).exists()
    assert overlay["identical_share"] >= 0.99
    assert overlay["mean_abs_diff"] <= 1.0
    path_a = save_png(image, tmp_path / "a.png")
    path_b = save_png(image.copy(), tmp_path / "b.png")
    result = analyze_images([_item(path_a, "a"), _item(path_b, "b")], tmp_path / "out")
    assert result["metrics"]["reuse_candidates"] >= 1
    pair = result["reuse_pairs"][0]
    assert pair.get("difference_overlay_path")
    assert Path(pair["difference_overlay_path"]).exists()


def test_comparison_sheet_does_not_mutate_source_images(tmp_path: Path) -> None:
    image = textured_image(seed=19, size=(160, 140))
    before = image.tobytes()
    save_comparison_sheet(
        image,
        image,
        tmp_path / "sheet.png",
        "sheet",
        bbox_a=[10, 10, 60, 80],
        bbox_b=[20, 20, 70, 90],
        points_a=[[24, 30]],
        points_b=[[28, 36]],
    )
    assert image.tobytes() == before


def test_fluorescence_panels_are_not_ela_flagged(tmp_path: Path) -> None:
    panel = fluorescence_panel()
    assert region_kind(panel) == "fluorescence"
    assert ela_region_ok(panel) is False
    path = save_png(panel, tmp_path / "fluor.png")
    result = analyze_images([_item(path, "fluor")], tmp_path / "fluor_out")
    assert result["metrics"]["splice_candidates"] == 0


def test_blank_blot_strips_are_not_reuse_flagged(tmp_path: Path) -> None:
    blank_a = Image.new("RGB", (180, 90), (248, 248, 248))
    blank_b = Image.new("RGB", (180, 90), (246, 246, 246))
    assert is_blank_or_low_information(blank_a) is True
    assert is_informative(blank_a) is False
    path_a = save_png(blank_a, tmp_path / "blank_a.png")
    path_b = save_png(blank_b, tmp_path / "blank_b.png")
    result = analyze_images([_item(path_a, "blank_a"), _item(path_b, "blank_b")], tmp_path / "blank_out")
    assert result["metrics"]["reuse_candidates"] == 0
    textured = textured_image(seed=8, size=(160, 160))
    assert is_blank_or_low_information(textured) is False
    assert is_informative(textured) is True


def test_seam_and_ela_flags(tmp_path: Path) -> None:
    seam_img = blot_with_vertical_seam()
    seams = seam_discontinuity(seam_img)
    assert seams["flagged"] is True
    assert seams["orientation"] == "vertical"

    spliced = spliced_ela_image()
    ela = ela_score(spliced)
    assert ela["flagged"] is True

    seam_path = save_png(seam_img, tmp_path / "seam.png")
    splice_path = save_png(spliced, tmp_path / "splice.png")
    result = analyze_images([_item(seam_path, "seam"), _item(splice_path, "splice")], tmp_path / "out")
    types = {f["type"] for f in result["findings"]}
    assert "image_splicing" in types
    assert result["screening_only"] is True
