"""Synthetic fixtures for screening tests. No real papers or researchers."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw


def textured_image(seed: int = 0, size: tuple[int, int] = (160, 160), label: str | None = None) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
    # Add low-frequency structure so hashes and NCC have something stable to lock onto.
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    noise[..., 0] = np.clip(noise[..., 0] * 0.55 + (xx * 3 + seed * 17) % 180, 0, 255)
    noise[..., 1] = np.clip(noise[..., 1] * 0.55 + (yy * 2 + seed * 11) % 180, 0, 255)
    image = Image.fromarray(noise, mode="RGB")
    draw = ImageDraw.Draw(image)
    # Vary geometry by seed so unrelated fixtures do not share the same layout.
    x0 = 8 + (seed * 7) % max(8, size[0] // 4)
    y0 = 8 + (seed * 11) % max(8, size[1] // 4)
    x1 = min(size[0] - 8, x0 + 30 + (seed * 5) % max(12, size[0] // 3))
    y1 = min(size[1] - 8, y0 + 24 + (seed * 3) % max(12, size[1] // 3))
    draw.rectangle((x0, y0, x1, y1), outline=(250, 250, 40), width=3)
    ex0 = 10 + (seed * 13) % max(8, size[0] // 3)
    ey0 = 10 + (seed * 17) % max(8, size[1] // 3)
    draw.ellipse((ex0, ey0, min(size[0] - 6, ex0 + 40), min(size[1] - 6, ey0 + 36)), outline=(20, 240, 220), width=3)
    if label:
        draw.text((8, size[1] - 18), label, fill=(255, 255, 255))
    return image


def save_png(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def blot_with_vertical_seam(size: tuple[int, int] = (240, 120)) -> Image.Image:
    rng = np.random.default_rng(7)
    width, height = size
    left = np.clip(rng.normal(175, 4.0, size=(height, width // 2)), 0, 255)
    right = np.clip(rng.normal(95, 22.0, size=(height, width - width // 2)), 0, 255)
    gray = np.concatenate([left, right], axis=1).astype(np.uint8)
    # Dark bands to mimic blot lanes, with a hard background jump at the join.
    gray[40:70, 30:55] = 40
    gray[42:68, width // 2 + 25 : width // 2 + 50] = 35
    rgb = np.stack([gray, gray, gray], axis=2)
    return Image.fromarray(rgb, mode="RGB")


def spliced_ela_image(size: tuple[int, int] = (180, 180)) -> Image.Image:
    """Create a JPEG with a pasted region that has a different compression history."""
    base = textured_image(seed=21, size=size)
    base_buf = io.BytesIO()
    base.save(base_buf, format="JPEG", quality=95)
    base_buf.seek(0)
    canvas = Image.open(base_buf).convert("RGB")
    rng = np.random.default_rng(0)
    patch = Image.fromarray(rng.integers(0, 255, (90, 90, 3), dtype=np.uint8), mode="RGB")
    canvas.paste(patch, (40, 40))
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=90)
    out.seek(0)
    return Image.open(out).convert("RGB")


def make_screening_pdf(path: Path) -> Path:
    """Create a synthetic PDF with duplicated images and statistical inconsistencies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img_a = textured_image(seed=3, size=(180, 180), label="panel-A")
    img_b = img_a.rotate(90, expand=True)
    img_c = textured_image(seed=44, size=(180, 180), label="panel-C")
    buf_a = io.BytesIO()
    buf_b = io.BytesIO()
    buf_c = io.BytesIO()
    img_a.save(buf_a, format="PNG")
    img_b.save(buf_b, format="PNG")
    img_c.save(buf_c, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page()
    text = "\n".join(
        [
            "Synthetic screening fixture (not a real paper)",
            "DOI: 10.5555/synthetic.fixture.0001",
            "Reported mean 1.23 with n = 10 for integer counts.",
            "The group mean was 1.23 ± 0.40, n = 10.",
            "t(20) = 2.10, p = 0.001",
            "F(2, 27) = 1.10, p = 0.040",
            "Additional p values: p = 0.041, p = 0.042, p = 0.043, p = 0.049, p = 0.20",
            "Table values with constant column difference:",
            "10.1  11.1  15.3",
            "12.4  13.4  18.0",
            "9.8   10.8  14.2",
            "11.0  12.0  16.6",
            "Last-digit heavy sample: 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0",
            "11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.5 22.5",
        ]
    )
    page.insert_text((48, 56), text, fontsize=10)
    page.insert_image(pymupdf.Rect(48, 430, 200, 582), stream=buf_a.getvalue())
    page.insert_image(pymupdf.Rect(220, 430, 372, 582), stream=buf_b.getvalue())
    page.insert_image(pymupdf.Rect(392, 430, 544, 582), stream=buf_c.getvalue())
    doc.save(path)
    doc.close()
    return path
