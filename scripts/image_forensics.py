#!/usr/bin/env python3
"""Image reuse and splice screening for academic PDFs.

All outputs are screening flags for human review, not proof of manipulation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dct
from scipy.ndimage import gaussian_filter, sobel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import DISCLAIMER, ensure_dir, finding, module_result, write_json

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


MIN_IMAGE_SIDE = 48
MIN_PANEL_SIDE = 96
MAX_PANELS_PER_FIGURE = 10
MAX_SCREEN_SIDE = 1000
HASH_SIZE = 8
PHASH_MATCH = 10
DHASH_MATCH = 12
PHASH_PREFILTER = 16
DHASH_PREFILTER = 18
SSIM_MATCH = 0.82
NCC_CROP_MATCH = 0.88
ORB_MATCH_MIN = 18


@dataclass
class ExtractedImage:
    image_id: str
    path: Path
    page: int
    source: str
    width: int
    height: int
    sha256: str
    parent_id: str | None = None
    panel_index: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode in {"RGBA", "LA", "P"}:
        return image.convert("RGB")
    return image.convert("RGB")


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        return _to_rgb(img.copy())


def gray_array(image: Image.Image) -> np.ndarray:
    return np.asarray(ImageOps.grayscale(image), dtype=np.float64)


def sha256_pixels(image: Image.Image) -> str:
    rgb = _to_rgb(image)
    return hashlib.sha256(rgb.tobytes() + f"{rgb.size}".encode()).hexdigest()


def is_informative(image: Image.Image, min_side: int = MIN_IMAGE_SIDE) -> bool:
    if min(image.size) < min_side:
        return False
    arr = gray_array(image)
    return float(arr.std()) >= 4.0


def _thumbnail_key(image: Image.Image) -> str:
    thumb = _to_rgb(image).resize((16, 16), Image.Resampling.BILINEAR)
    return hashlib.sha256(thumb.tobytes() + f"{image.size}".encode()).hexdigest()


def dihedral_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    variants: list[tuple[str, Image.Image]] = []
    base = _to_rgb(image)
    for rot in (0, 90, 180, 270):
        rotated = base.rotate(rot, expand=True) if rot else base
        variants.append((f"rot{rot}", rotated))
        variants.append((f"rot{rot}_flipH", ImageOps.mirror(rotated)))
        variants.append((f"rot{rot}_flipV", ImageOps.flip(rotated)))
    # Deduplicate identical geometries (e.g. rot0_flipH vs others already covered).
    unique: list[tuple[str, Image.Image]] = []
    seen: set[str] = set()
    for name, variant in variants:
        key = _thumbnail_key(variant)
        if key in seen:
            continue
        seen.add(key)
        unique.append((name, variant))
    return unique


def dhash_bits(image: Image.Image, hash_size: int = HASH_SIZE) -> np.ndarray:
    gray = ImageOps.grayscale(image).resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def phash_bits(image: Image.Image, hash_size: int = HASH_SIZE, highfreq: int = 4) -> np.ndarray:
    size = hash_size * highfreq
    gray = ImageOps.grayscale(image).resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    coeffs = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = coeffs[:hash_size, :hash_size]
    med = np.median(low)
    return (low > med).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def pack_bits(bits: np.ndarray) -> np.uint64:
    value = np.uint64(0)
    for bit in np.asarray(bits, dtype=np.uint8).flatten():
        value = np.uint64((int(value) << 1) | int(bit))
    return value


def hamming_u64(a: np.uint64, b: np.uint64) -> int:
    return int(int(a ^ b).bit_count())


def _downscale_for_screening(image: Image.Image, max_side: int = 384) -> Image.Image:
    rgb = _to_rgb(image)
    scale = min(1.0, max_side / max(rgb.size))
    if scale >= 1.0:
        return rgb
    size = (max(16, int(rgb.size[0] * scale)), max(16, int(rgb.size[1] * scale)))
    return rgb.resize(size, Image.Resampling.LANCZOS)


def hash_bundle(image: Image.Image) -> dict[str, Any]:
    screened = _downscale_for_screening(image)
    variants = []
    for name, variant in dihedral_variants(screened):
        variants.append(
            {
                "transform": name,
                "phash": phash_bits(variant),
                "dhash": dhash_bits(variant),
            }
        )
    packed_variants = [
        {
            "transform": item["transform"],
            "phash": item["phash"],
            "dhash": item["dhash"],
            "phash_u64": pack_bits(item["phash"]),
            "dhash_u64": pack_bits(item["dhash"]),
        }
        for item in variants
    ]
    base_p = phash_bits(screened)
    base_d = dhash_bits(screened)
    return {
        "phash": base_p,
        "dhash": base_d,
        "phash_u64": pack_bits(base_p),
        "dhash_u64": pack_bits(base_d),
        "variants": packed_variants,
    }


def min_hash_distance(bundle_a: dict[str, Any], bundle_b: dict[str, Any]) -> dict[str, Any]:
    best = {
        "phash": 64,
        "dhash": 64,
        "transform": "rot0",
    }
    target_p = bundle_b.get("phash_u64", pack_bits(bundle_b["phash"]))
    target_d = bundle_b.get("dhash_u64", pack_bits(bundle_b["dhash"]))
    for variant in bundle_a["variants"]:
        p_dist = hamming_u64(variant.get("phash_u64", pack_bits(variant["phash"])), target_p)
        d_dist = hamming_u64(variant.get("dhash_u64", pack_bits(variant["dhash"])), target_d)
        if (p_dist, d_dist) < (best["phash"], best["dhash"]):
            best = {"phash": p_dist, "dhash": d_dist, "transform": variant["transform"]}
    return best


def _resize_gray(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(img.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = _resize_gray(b, (a.shape[1], a.shape[0]))
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = gaussian_filter(a, 1.5)
    mu_b = gaussian_filter(b, 1.5)
    sigma_a = gaussian_filter(a * a, 1.5) - mu_a * mu_a
    sigma_b = gaussian_filter(b * b, 1.5) - mu_b * mu_b
    sigma_ab = gaussian_filter(a * b, 1.5) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a + sigma_b + c2)
    score = num / np.maximum(den, 1e-12)
    return float(np.clip(score.mean(), -1.0, 1.0))


def best_aligned_ssim(image_a: Image.Image, image_b: Image.Image) -> dict[str, Any]:
    image_a = _downscale_for_screening(image_a, max_side=192)
    image_b = _downscale_for_screening(image_b, max_side=192)
    target = gray_array(image_a)
    best = {"ssim": -1.0, "transform": "rot0"}
    for name, variant in dihedral_variants(image_b):
        arr = gray_array(variant)
        arr = _resize_gray(arr, (target.shape[1], target.shape[0]))
        score = ssim_score(target, arr)
        if score > best["ssim"]:
            best = {"ssim": score, "transform": name}
    return best


def _ncc_opencv(template: np.ndarray, image: np.ndarray) -> tuple[float, tuple[int, int]]:
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return -1.0, (0, 0)
    if min(template.shape) < 12:
        return -1.0, (0, 0)
    result = cv2.matchTemplate(
        image.astype(np.float32),
        template.astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )
    if not result.size:
        return -1.0, (0, 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return float(max_val), (int(max_loc[0]), int(max_loc[1]))


def _ncc_numpy(template: np.ndarray, image: np.ndarray) -> tuple[float, tuple[int, int]]:
    th, tw = template.shape
    ih, iw = image.shape
    if th > ih or tw > iw or min(th, tw) < 12:
        return -1.0, (0, 0)
    templ = template.astype(np.float64)
    templ = templ - templ.mean()
    denom_t = np.sqrt((templ * templ).sum())
    if denom_t < 1e-6:
        return -1.0, (0, 0)
    best = -1.0
    best_loc = (0, 0)
    # Coarse stride keeps the numpy fallback usable without OpenCV.
    stride_y = max(1, th // 12)
    stride_x = max(1, tw // 12)
    for y in range(0, ih - th + 1, stride_y):
        for x in range(0, iw - tw + 1, stride_x):
            patch = image[y : y + th, x : x + tw].astype(np.float64)
            patch = patch - patch.mean()
            denom_p = np.sqrt((patch * patch).sum())
            if denom_p < 1e-6:
                continue
            score = float((templ * patch).sum() / (denom_t * denom_p))
            if score > best:
                best = score
                best_loc = (x, y)
    return best, best_loc


def ncc_overlap(image_a: Image.Image, image_b: Image.Image) -> dict[str, Any]:
    """Search for cropped/scaled overlap via normalized cross-correlation."""
    # Scale both images by the same factor so a crop remains a subregion after resize.
    pair_max = max(max(image_a.size), max(image_b.size), 1)
    pair_scale = min(1.0, 192 / pair_max)
    if pair_scale < 1.0:
        image_a = image_a.resize(
            (max(16, int(image_a.size[0] * pair_scale)), max(16, int(image_a.size[1] * pair_scale))),
            Image.Resampling.LANCZOS,
        )
        image_b = image_b.resize(
            (max(16, int(image_b.size[0] * pair_scale)), max(16, int(image_b.size[1] * pair_scale))),
            Image.Resampling.LANCZOS,
        )
    gray_a = gray_array(image_a)
    gray_b = gray_array(image_b)
    matcher = _ncc_opencv if HAS_CV2 else _ncc_numpy
    best = {"ncc": -1.0, "scale": 1.0, "direction": "b_in_a", "transform": "rot0", "patch_ssim": -1.0}

    def _search(template_img: Image.Image, canvas: np.ndarray, direction: str) -> None:
        nonlocal best
        for name, variant in dihedral_variants(template_img):
            templ0 = gray_array(variant)
            fit = min(canvas.shape[0] / templ0.shape[0], canvas.shape[1] / templ0.shape[1], 1.0)
            for scale in (1.0, 0.75, 0.5):
                th = max(12, int(templ0.shape[0] * fit * scale))
                tw = max(12, int(templ0.shape[1] * fit * scale))
                if th > canvas.shape[0] or tw > canvas.shape[1]:
                    continue
                templ = _resize_gray(templ0, (tw, th))
                score, (x, y) = matcher(templ, canvas)
                patch = canvas[y : y + th, x : x + tw]
                patch_ssim = ssim_score(templ, patch) if patch.shape == templ.shape else -1.0
                if score > best["ncc"]:
                    best = {
                        "ncc": score,
                        "scale": scale,
                        "direction": direction,
                        "transform": name,
                        "patch_ssim": patch_ssim,
                    }
                if best["ncc"] >= 0.97 and best.get("patch_ssim", -1) >= 0.85:
                    return

    _search(image_b, gray_a, "b_in_a")
    _search(image_a, gray_b, "a_in_b")
    return best


def cheap_crop_probe(image_a: Image.Image, image_b: Image.Image) -> float:
    """Fast identity-only NCC on tiny thumbnails to reject obvious non-overlaps."""
    pair_max = max(max(image_a.size), max(image_b.size), 1)
    scale = min(1.0, 32 / pair_max)
    a = image_a.resize((max(12, int(image_a.size[0] * scale)), max(12, int(image_a.size[1] * scale))), Image.Resampling.BILINEAR)
    b = image_b.resize((max(12, int(image_b.size[0] * scale)), max(12, int(image_b.size[1] * scale))), Image.Resampling.BILINEAR)
    gray_a = gray_array(a)
    gray_b = gray_array(b)
    matcher = _ncc_opencv if HAS_CV2 else _ncc_numpy
    scores = []
    if gray_b.shape[0] <= gray_a.shape[0] and gray_b.shape[1] <= gray_a.shape[1]:
        scores.append(matcher(gray_b, gray_a)[0])
    if gray_a.shape[0] <= gray_b.shape[0] and gray_a.shape[1] <= gray_b.shape[1]:
        scores.append(matcher(gray_a, gray_b)[0])
    return max(scores) if scores else -1.0


def pair_is_promising(
    item_a: ExtractedImage,
    item_b: ExtractedImage,
    cache: dict[str, Any],
) -> bool:
    if item_a.sha256 == item_b.sha256:
        return True
    hashes = min_hash_distance(cache[item_a.image_id]["hashes"], cache[item_b.image_id]["hashes"])
    if hashes["phash"] <= PHASH_PREFILTER or hashes["dhash"] <= DHASH_PREFILTER:
        return True
    area_a = item_a.width * item_a.height
    area_b = item_b.width * item_b.height
    size_ratio = min(area_a, area_b) / max(1, max(area_a, area_b))
    if size_ratio > 0.85:
        return False
    # Crop search is only useful when at least one side is a panel or the sizes differ a lot.
    if item_a.source != "panel" and item_b.source != "panel" and size_ratio > 0.55:
        return False
    probe = cheap_crop_probe(cache[item_a.image_id]["image"], cache[item_b.image_id]["image"])
    return probe >= 0.82


def orb_match_count(image_a: Image.Image, image_b: Image.Image) -> int | None:
    if not HAS_CV2:
        return None
    a = gray_array(image_a).astype(np.uint8)
    b = gray_array(image_b).astype(np.uint8)
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(a, None)
    kp2, des2 = orb.detectAndCompute(b, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = 0
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good += 1
    return good


def ela_map(image: Image.Image, quality: int = 90) -> np.ndarray:
    rgb = _downscale_for_screening(image, max_side=512)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(rgb, dtype=np.float32) - np.asarray(recompressed, dtype=np.float32))
    return diff.mean(axis=2)


def ela_score(image: Image.Image) -> dict[str, Any]:
    ela = ela_map(image)
    median = float(np.median(ela))
    p99 = float(np.percentile(ela, 99))
    # Large black/white regions can drive median ELA to ~0 and explode ratios.
    median_floor = max(median, 1.0)
    # Local block means: spliced regions often keep a different error level.
    h, w = ela.shape
    bh, bw = max(8, h // 8), max(8, w // 8)
    block_means = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            block_means.append(float(ela[y : y + bh, x : x + bw].mean()))
    block_means_arr = np.asarray(block_means, dtype=np.float64) if block_means else np.array([0.0])
    block_cv = float(block_means_arr.std() / (block_means_arr.mean() + 1e-6))
    ratio = p99 / median_floor
    # Compare the hottest local block with the median block to catch pasted regions.
    hot_ratio = float(block_means_arr.max() / max(float(np.median(block_means_arr)), 1.0))
    score = float(
        min(
            1.0,
            0.35 * min(ratio / 10.0, 1.0)
            + 0.30 * min(block_cv / 1.0, 1.0)
            + 0.35 * min(hot_ratio / 4.0, 1.0),
        )
    )
    # Published multi-panel figures often have mixed contrast; require a stronger local spike.
    flagged = (score >= 0.60 and hot_ratio >= 2.8 and ratio >= 5.5) or (
        hot_ratio >= 4.0 and block_cv >= 0.85 and score >= 0.70
    )
    return {
        "score": round(score, 4),
        "p99_median_ratio": round(ratio, 4),
        "block_cv": round(block_cv, 4),
        "hot_block_ratio": round(hot_ratio, 4),
        "median": round(median, 4),
        "flagged": flagged,
        "map": ela,
    }


def seam_discontinuity(image: Image.Image) -> dict[str, Any]:
    gray = gray_array(image)
    if min(gray.shape) < 32:
        return {"flagged": False, "vertical": {}, "horizontal": {}, "score": 0.0}

    def _axis_stats(arr: np.ndarray, axis: int) -> dict[str, Any]:
        means = arr.mean(axis=axis)
        stds = arr.std(axis=axis)
        dmean = np.abs(np.diff(means))
        dstd = np.abs(np.diff(stds))
        # Ignore outer 6% borders, which often contain labels or crop edges.
        margin = max(2, int(0.06 * len(dmean)))
        inner_mean = dmean[margin : len(dmean) - margin] if len(dmean) > 2 * margin else dmean
        inner_std = dstd[margin : len(dstd) - margin] if len(dstd) > 2 * margin else dstd
        if inner_mean.size == 0:
            inner_mean = dmean
            inner_std = dstd
        mean_jump = float(inner_mean.max()) if inner_mean.size else 0.0
        std_jump = float(inner_std.max()) if inner_std.size else 0.0
        typical_mean = float(np.median(inner_mean) + 1e-6)
        typical_std = float(np.median(inner_std) + 1e-6)
        idx = int(np.argmax(inner_mean) + margin) if inner_mean.size else 0
        return {
            "max_mean_jump": round(mean_jump, 4),
            "max_std_jump": round(std_jump, 4),
            "mean_jump_ratio": round(mean_jump / typical_mean, 4),
            "std_jump_ratio": round(std_jump / typical_std, 4),
            "index": idx,
        }

    vertical = _axis_stats(gray, axis=0)  # discontinuities across columns
    horizontal = _axis_stats(gray, axis=1)
    # Gradient energy spikes also catch pasted lane boundaries.
    gx = np.abs(sobel(gray, axis=1)).mean(axis=0)
    gy = np.abs(sobel(gray, axis=0)).mean(axis=1)
    v_grad_ratio = float(gx.max() / (np.median(gx) + 1e-6))
    h_grad_ratio = float(gy.max() / (np.median(gy) + 1e-6))
    vertical["grad_ratio"] = round(v_grad_ratio, 4)
    horizontal["grad_ratio"] = round(h_grad_ratio, 4)

    v_flag = (
        vertical["mean_jump_ratio"] >= 8.0
        and vertical["max_mean_jump"] >= 12.0
        and vertical["std_jump_ratio"] >= 3.5
    ) or (vertical["grad_ratio"] >= 6.5 and vertical["max_mean_jump"] >= 10.0)
    h_flag = (
        horizontal["mean_jump_ratio"] >= 8.0
        and horizontal["max_mean_jump"] >= 12.0
        and horizontal["std_jump_ratio"] >= 3.5
    ) or (horizontal["grad_ratio"] >= 6.5 and horizontal["max_mean_jump"] >= 10.0)
    score = max(
        min(1.0, vertical["mean_jump_ratio"] / 16.0),
        min(1.0, horizontal["mean_jump_ratio"] / 16.0),
        min(1.0, v_grad_ratio / 12.0),
        min(1.0, h_grad_ratio / 12.0),
    )
    return {
        "flagged": bool(v_flag or h_flag),
        "score": round(float(score), 4),
        "vertical": vertical,
        "horizontal": horizontal,
        "orientation": "vertical" if vertical["max_mean_jump"] >= horizontal["max_mean_jump"] else "horizontal",
    }


def _whitespace_bands(mask: np.ndarray, min_gap: int = 4) -> list[tuple[int, int]]:
    bands = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_gap:
                bands.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_gap:
        bands.append((start, len(mask)))
    return bands


def split_panels(image: Image.Image, min_side: int = MIN_IMAGE_SIDE) -> list[Image.Image]:
    """Split a composite figure into panels using near-white, low-variance gutters."""
    gray = gray_array(image)
    height, width = gray.shape
    # Ignore label margins so gutters inside a composite figure are still visible.
    row_m = max(1, int(0.08 * width))
    col_m = max(1, int(0.08 * height))
    row_view = gray[:, row_m : max(row_m + 1, width - row_m)]
    col_view = gray[col_m : max(col_m + 1, height - col_m), :]
    # Use mean+variance so pale tissue rows inside a panel are not treated as gutters.
    row_white = (row_view.mean(axis=1) > 242) & (row_view.std(axis=1) < 14)
    col_white = (col_view.mean(axis=0) > 242) & (col_view.std(axis=0) < 14)
    min_gap = max(8, min(height, width) // 120)
    row_gaps = _whitespace_bands(row_white, min_gap=min_gap)
    col_gaps = _whitespace_bands(col_white, min_gap=min_gap)
    min_panel_w = max(min_side, MIN_PANEL_SIDE, int(0.08 * width))
    min_panel_h = max(min_side, MIN_PANEL_SIDE, int(0.08 * height))

    def _spans(length: int, gaps: list[tuple[int, int]], min_len: int) -> list[tuple[int, int]]:
        cuts = [0]
        for a, b in gaps:
            if a > 0:
                cuts.append(a)
            if b < length:
                cuts.append(b)
        cuts.append(length)
        spans = []
        for i in range(len(cuts) - 1):
            a, b = cuts[i], cuts[i + 1]
            if b - a >= min_len:
                spans.append((a, b))
        return spans or [(0, length)]

    row_spans = _spans(height, row_gaps, min_panel_h)
    col_spans = _spans(width, col_gaps, min_panel_w)
    if len(row_spans) == 1 and len(col_spans) == 1:
        return []
    panels = []
    rgb = _to_rgb(image)
    for y0, y1 in row_spans:
        for x0, x1 in col_spans:
            crop = rgb.crop((x0, y0, x1, y1))
            if crop.size[0] < min_panel_w or crop.size[1] < min_panel_h:
                continue
            aspect = max(crop.size) / max(1, min(crop.size))
            if aspect > 4.5:
                continue
            if is_informative(crop, min_side=min_side):
                panels.append(crop)
    # Oversplitting creates hundreds of fragments and quadratic comparison blow-ups.
    if len(panels) < 2:
        return []
    if len(panels) > MAX_PANELS_PER_FIGURE:
        # Prefer compact microscopy-like panels over leftover composite strips.
        panels = sorted(
            panels,
            key=lambda im: (abs((im.size[0] / max(1, im.size[1])) - 1.0), -(im.size[0] * im.size[1])),
        )[:MAX_PANELS_PER_FIGURE]
    return panels


def _pixmap_to_image(pix: Any) -> Image.Image:
    if pix.n >= 4 and pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    elif pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    mode = "RGB" if pix.n >= 3 else "L"
    image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    return _to_rgb(image)


def extract_pdf_images(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    render_pages: bool = False,
    min_side: int = MIN_IMAGE_SIDE,
) -> tuple[list[ExtractedImage], list[str]]:
    pdf_path = Path(pdf_path)
    image_dir = ensure_dir(Path(out_dir) / "images")
    warnings: list[str] = []
    extracted: list[ExtractedImage] = []

    if pymupdf is not None:
        doc = pymupdf.open(pdf_path)
        seen_xrefs: set[int] = set()
        for page_index, page in enumerate(doc, start=1):
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    pix = pymupdf.Pixmap(doc, xref)
                    image = _downscale_for_screening(_pixmap_to_image(pix), MAX_SCREEN_SIDE)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Failed to extract xref {xref} on page {page_index}: {exc}")
                    continue
                if min(image.size) < min_side:
                    continue
                image_id = f"p{page_index}_xref{xref}"
                dest = image_dir / f"{image_id}.png"
                image.save(dest, compress_level=1)
                extracted.append(
                    ExtractedImage(
                        image_id=image_id,
                        path=dest,
                        page=page_index,
                        source="embedded",
                        width=image.size[0],
                        height=image.size[1],
                        sha256=sha256_pixels(image),
                    )
                )
            if render_pages or not extracted:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                image = _downscale_for_screening(_pixmap_to_image(pix), MAX_SCREEN_SIDE)
                image_id = f"p{page_index}_render"
                dest = image_dir / f"{image_id}.png"
                image.save(dest, compress_level=1)
                extracted.append(
                    ExtractedImage(
                        image_id=image_id,
                        path=dest,
                        page=page_index,
                        source="page_render",
                        width=image.size[0],
                        height=image.size[1],
                        sha256=sha256_pixels(image),
                    )
                )
        doc.close()
    elif PdfReader is not None:
        reader = PdfReader(str(pdf_path))
        for page_index, page in enumerate(reader.pages, start=1):
            for img_index, img in enumerate(getattr(page, "images", []), start=1):
                try:
                    image = _downscale_for_screening(_to_rgb(Image.open(io.BytesIO(img.data))), MAX_SCREEN_SIDE)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"pypdf failed to decode image {img_index} on page {page_index}: {exc}")
                    continue
                if min(image.size) < min_side:
                    continue
                image_id = f"p{page_index}_img{img_index}"
                dest = image_dir / f"{image_id}.png"
                image.save(dest, compress_level=1)
                extracted.append(
                    ExtractedImage(
                        image_id=image_id,
                        path=dest,
                        page=page_index,
                        source="embedded",
                        width=image.size[0],
                        height=image.size[1],
                        sha256=sha256_pixels(image),
                    )
                )
        if not extracted:
            warnings.append("No embedded images extracted; install pymupdf to enable page rendering.")
    else:
        raise RuntimeError("Neither pymupdf nor pypdf is available for PDF image extraction.")

    # Split composite figures into candidate panels, then split wide row bands once more.
    panels: list[ExtractedImage] = []
    for item in extracted:
        image = load_image(item.path)
        first_pass = split_panels(image)
        collected: list[Image.Image] = []
        for panel in first_pass:
            nested = split_panels(panel)
            if nested:
                collected.extend(nested)
            else:
                collected.append(panel)
        collected = [
            panel
            for panel in collected
            if min(panel.size) >= MIN_PANEL_SIDE and is_informative(panel, min_side=MIN_PANEL_SIDE)
        ]
        if len(collected) > MAX_PANELS_PER_FIGURE:
            collected = sorted(
                collected,
                key=lambda im: (abs((im.size[0] / max(1, im.size[1])) - 1.0), -(im.size[0] * im.size[1])),
            )[:MAX_PANELS_PER_FIGURE]
        for idx, panel in enumerate(collected, start=1):
            panel_id = f"{item.image_id}_panel{idx}"
            dest = image_dir / f"{panel_id}.png"
            panel.save(dest, compress_level=1)
            panels.append(
                ExtractedImage(
                    image_id=panel_id,
                    path=dest,
                    page=item.page,
                    source="panel",
                    width=panel.size[0],
                    height=panel.size[1],
                    sha256=sha256_pixels(panel),
                    parent_id=item.image_id,
                    panel_index=idx,
                )
            )
    extracted.extend(panels)
    return extracted, warnings


def save_comparison_sheet(
    image_a: Image.Image,
    image_b: Image.Image,
    dest: Path,
    title: str,
    heatmap: np.ndarray | None = None,
) -> Path:
    a = _to_rgb(image_a)
    b = _to_rgb(image_b)
    height = 220
    a = a.resize((max(1, int(a.width * height / a.height)), height), Image.Resampling.LANCZOS)
    b = b.resize((max(1, int(b.width * height / b.height)), height), Image.Resampling.LANCZOS)
    heat_img = None
    if heatmap is not None:
        heat = heatmap - heatmap.min()
        if heat.max() > 0:
            heat = heat / heat.max()
        heat_rgb = np.zeros((heat.shape[0], heat.shape[1], 3), dtype=np.uint8)
        heat_rgb[..., 0] = np.clip(heat * 255, 0, 255)
        heat_rgb[..., 1] = np.clip((1 - np.abs(heat - 0.5) * 2) * 180, 0, 255)
        heat_img = Image.fromarray(heat_rgb, mode="RGB")
        heat_img = heat_img.resize((max(1, int(heat_img.width * height / heat_img.height)), height), Image.Resampling.LANCZOS)
    gap = 12
    width = a.width + b.width + gap + (heat_img.width + gap if heat_img else 0) + 20
    canvas = Image.new("RGB", (width, height + 36), (255, 255, 255))
    canvas.paste(a, (10, 28))
    canvas.paste(b, (10 + a.width + gap, 28))
    if heat_img:
        canvas.paste(heat_img, (10 + a.width + gap + b.width + gap, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:120], fill=(20, 20, 20))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


def save_ela_heatmap(image: Image.Image, ela: np.ndarray, dest: Path) -> Path:
    base = _to_rgb(image).resize((ela.shape[1], ela.shape[0]))
    heat = ela - ela.min()
    if heat.max() > 0:
        heat = heat / heat.max()
    overlay = np.asarray(base, dtype=np.float32)
    overlay[..., 0] = np.clip(overlay[..., 0] * 0.45 + heat * 255 * 0.55, 0, 255)
    overlay[..., 1] = overlay[..., 1] * 0.45
    overlay[..., 2] = overlay[..., 2] * 0.45
    Image.fromarray(overlay.astype(np.uint8), mode="RGB").save(dest)
    return dest


def compare_image_pair(
    item_a: ExtractedImage,
    item_b: ExtractedImage,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if item_a.image_id == item_b.image_id:
        return None
    # Skip comparing a composite figure with its own cropped panels.
    if item_a.parent_id == item_b.image_id or item_b.parent_id == item_a.image_id:
        return None
    if item_a.parent_id and item_a.parent_id == item_b.parent_id:
        # Sibling panels from the same composite can still be reused; keep them.
        pass

    cache = cache if cache is not None else {}
    image_a = cache.get(item_a.image_id, {}).get("image") or load_image(item_a.path)
    image_b = cache.get(item_b.image_id, {}).get("image") or load_image(item_b.path)
    if not is_informative(image_a) or not is_informative(image_b):
        return None

    exact = item_a.sha256 == item_b.sha256
    bundle_a = cache.get(item_a.image_id, {}).get("hashes") or hash_bundle(image_a)
    bundle_b = cache.get(item_b.image_id, {}).get("hashes") or hash_bundle(image_b)
    hashes = min_hash_distance(bundle_a, bundle_b)
    hash_close = hashes["phash"] <= PHASH_MATCH or hashes["dhash"] <= DHASH_MATCH
    hash_promising = hashes["phash"] <= PHASH_PREFILTER or hashes["dhash"] <= DHASH_PREFILTER
    aligned = {"ssim": -1.0, "transform": hashes["transform"]}
    if exact or hash_promising:
        aligned = best_aligned_ssim(image_a, image_b)
    ssim_hit = aligned["ssim"] >= SSIM_MATCH
    # Perceptual hashes can collide on similarly composed figures; require SSIM support.
    hash_hit = hash_close and aligned["ssim"] >= 0.75
    ncc = {"ncc": -1.0}
    orb = None
    crop_hit = False
    if not (exact or hash_hit or ssim_hit):
        size_ratio = min(image_a.size[0] * image_a.size[1], image_b.size[0] * image_b.size[1]) / max(
            1, max(image_a.size[0] * image_a.size[1], image_b.size[0] * image_b.size[1])
        )
        if size_ratio <= 0.85 and cheap_crop_probe(image_a, image_b) >= 0.78:
            ncc = ncc_overlap(image_a, image_b)
            crop_hit = ncc["ncc"] >= 0.95 and float(ncc.get("patch_ssim") or 0) >= 0.82
            if crop_hit:
                orb = orb_match_count(image_a, image_b)
    elif exact or hash_hit or ssim_hit:
        orb = orb_match_count(image_a, image_b)

    if not (exact or hash_hit or ssim_hit or crop_hit):
        return None

    if exact or (hashes["phash"] <= 4 and aligned["ssim"] >= 0.85):
        severity = "high"
        kind = "exact_or_near_duplicate"
    elif hash_hit or ssim_hit:
        severity = "high" if aligned["ssim"] >= 0.9 or hashes["phash"] <= 8 else "medium"
        kind = "transformed_reuse"
    else:
        severity = "medium"
        kind = "cropped_or_scaled_overlap"

    return {
        "image_a": item_a.image_id,
        "image_b": item_b.image_id,
        "page_a": item_a.page,
        "page_b": item_b.page,
        "kind": kind,
        "severity": severity,
        "exact_pixels": exact,
        "phash_distance": hashes["phash"],
        "dhash_distance": hashes["dhash"],
        "best_transform": hashes["transform"] if hash_hit else aligned["transform"],
        "ssim": round(float(aligned["ssim"]), 4),
        "ncc": None if ncc["ncc"] < 0 else round(float(ncc["ncc"]), 4),
        "orb_matches": orb,
        "note": "Candidate image reuse/overlap; visual inspection required.",
    }


def analyze_images(
    images: Iterable[ExtractedImage],
    out_dir: str | Path,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    compare_dir = ensure_dir(out_dir / "comparisons")
    ela_dir = ensure_dir(out_dir / "ela")
    items = list(images)
    findings: list[dict[str, Any]] = []
    artifacts: list[str] = []
    reuse_pairs: list[dict[str, Any]] = []
    splice_flags: list[dict[str, Any]] = []

    cache: dict[str, Any] = {}
    informative = []
    for item in items:
        image = load_image(item.path)
        if not is_informative(image):
            continue
        cache[item.image_id] = {"image": image, "hashes": hash_bundle(image)}
        informative.append(item)
    promising_pairs = 0
    compared_pairs = 0
    for i, item_a in enumerate(informative):
        for item_b in informative[i + 1 :]:
            compared_pairs += 1
            if item_a.parent_id == item_b.image_id or item_b.parent_id == item_a.image_id:
                continue
            if not pair_is_promising(item_a, item_b, cache):
                continue
            promising_pairs += 1
            pair = compare_image_pair(item_a, item_b, cache=cache)
            if not pair:
                continue
            sheet = compare_dir / f"{item_a.image_id}__{item_b.image_id}.png"
            save_comparison_sheet(
                load_image(item_a.path),
                load_image(item_b.path),
                sheet,
                title=f"{item_a.image_id} vs {item_b.image_id} | {pair['kind']}",
            )
            pair["comparison_sheet"] = str(sheet)
            reuse_pairs.append(pair)
            artifacts.append(str(sheet))
            findings.append(
                finding(
                    finding_id=f"reuse-{len(reuse_pairs)}",
                    dimension=1,
                    finding_type="image_reuse",
                    severity=pair["severity"],
                    summary=(
                        f"Candidate image reuse between {item_a.image_id} and {item_b.image_id} "
                        f"({pair['kind']}; pHash distance {pair['phash_distance']}, SSIM {pair['ssim']})."
                    ),
                    location=f"page {item_a.page} / page {item_b.page}",
                    evidence=pair,
                    artifacts=[str(sheet), str(item_a.path), str(item_b.path)],
                )
            )

    for item in informative:
        image = cache[item.image_id]["image"]
        ela = ela_score(image)
        seams = seam_discontinuity(image) if ela["flagged"] else {"flagged": False, "orientation": None}
        ela_path = None
        if ela["flagged"]:
            ela_path = ela_dir / f"{item.image_id}_ela.png"
            save_ela_heatmap(image, ela["map"], ela_path)
            artifacts.append(str(ela_path))
        ela_public = {k: v for k, v in ela.items() if k != "map"}
        record = {
            "image_id": item.image_id,
            "page": item.page,
            "ela": ela_public,
            "seams": seams,
            "ela_heatmap": str(ela_path) if ela_path else None,
        }
        # Full composite figures contain panel borders that mimic seams.
        seam_flag = bool(seams["flagged"] and item.source == "panel")
        # Require an ELA anomaly; seam-only hits on published panels were too noisy.
        if ela["flagged"]:
            splice_flags.append(record)
            reasons = [f"ELA anomaly score {ela['score']}"]
            if seam_flag:
                reasons.append(f"{seams['orientation']} seam/background discontinuity")
            findings.append(
                finding(
                    finding_id=f"splice-{item.image_id}",
                    dimension=3,
                    finding_type="image_splicing",
                    severity="medium" if ela["flagged"] and seams["flagged"] else "low",
                    summary=f"Candidate splice/manipulation signal in {item.image_id}: " + "; ".join(reasons) + ".",
                    location=f"page {item.page}",
                    evidence=record,
                    artifacts=[p for p in [str(ela_path) if ela_path else None, str(item.path)] if p],
                )
            )

    return module_result(
        "image_forensics",
        findings=findings,
        metrics={
            "images_considered": len(items),
            "informative_images": len(informative),
            "reuse_candidates": len(reuse_pairs),
            "splice_candidates": len(splice_flags),
            "pairs_considered": compared_pairs,
            "pairs_prefiltered": promising_pairs,
            "opencv_available": HAS_CV2,
        },
        artifacts=artifacts,
        extra={
            "reuse_pairs": reuse_pairs,
            "splice_flags": splice_flags,
            "images": [
                {
                    "image_id": item.image_id,
                    "path": str(item.path),
                    "page": item.page,
                    "source": item.source,
                    "width": item.width,
                    "height": item.height,
                    "parent_id": item.parent_id,
                }
                for item in items
            ],
        },
    )


def analyze_pdf(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    render_pages: bool = False,
    min_side: int = MIN_IMAGE_SIDE,
) -> dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    images, warnings = extract_pdf_images(
        pdf_path,
        out_dir,
        render_pages=render_pages,
        min_side=min_side,
    )
    result = analyze_images(images, out_dir)
    result["warnings"] = warnings + result.get("warnings", [])
    result["input"] = str(pdf_path)
    result["disclaimer"] = DISCLAIMER
    write_json(Path(out_dir) / "image_forensics.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Screen a PDF for candidate image reuse and splicing.")
    parser.add_argument("pdf", help="Path to the paper PDF")
    parser.add_argument("--out-dir", required=True, help="Directory for extracted images, sheets, and JSON")
    parser.add_argument("--render-pages", action="store_true", help="Also render full pages as candidate images")
    parser.add_argument("--min-side", type=int, default=MIN_IMAGE_SIDE, help="Ignore images smaller than this")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = analyze_pdf(args.pdf, args.out_dir, render_pages=args.render_pages, min_side=args.min_side)
    print(f"Wrote {Path(args.out_dir) / 'image_forensics.json'}")
    print(f"Reuse candidates: {result['metrics']['reuse_candidates']}")
    print(f"Splice candidates: {result['metrics']['splice_candidates']}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
