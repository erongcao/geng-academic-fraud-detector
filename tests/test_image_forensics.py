from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from image_forensics import (
    ExtractedImage,
    analyze_images,
    compare_image_pair,
    ela_score,
    ncc_overlap,
    seam_discontinuity,
    sha256_pixels,
    split_panels,
)
from tests.synth import blot_with_vertical_seam, save_png, spliced_ela_image, textured_image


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
