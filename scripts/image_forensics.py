#!/usr/bin/env python3
"""Image reuse and splice screening for academic PDFs.

All outputs are screening flags for human review, not proof of manipulation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dct
from scipy.ndimage import gaussian_filter, sobel, uniform_filter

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
MIN_PANEL_SIDE = 64
MAX_PANELS_PER_FIGURE = 48
MAX_SCREEN_SIDE = 1800
FEATURE_MIN_INLIERS = 14
FEATURE_MAX_SIDE = 640
FEATURE_NFEATURES = 800
FEATURE_KEYPOINT_CAP = 800
DESCRIPTOR_VOTE_MIN = 8
DESCRIPTOR_VOTE_RATIO = 0.80
HASH_SIZE = 8
PHASH_MATCH = 10
DHASH_MATCH = 12
PHASH_PREFILTER = 12
DHASH_PREFILTER = 14
SSIM_MATCH = 0.82
NCC_CROP_MATCH = 0.88
ORB_MATCH_MIN = 18
NEAR_EXACT_PHASH = 4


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


def is_blank_or_low_information(image: Image.Image) -> bool:
    """Near-blank blot strips and uniform gray/white backgrounds are not reuse evidence."""
    arr = gray_array(image)
    std = float(arr.std())
    contrast = float(np.percentile(arr, 95) - np.percentile(arr, 5))
    median = float(np.median(arr))
    # Count pixels that depart from the background; faint but real bands still occupy area.
    informative = float((np.abs(arr - median) >= 18.0).mean())
    near_uniform = float((np.abs(arr - median) <= 4.0).mean())
    if std < 3.5 and contrast < 12.0:
        return True
    if informative < 0.012 and std < 8.0 and contrast < 20.0:
        return True
    if near_uniform >= 0.985 and std < 6.0:
        return True
    return False


def is_informative(image: Image.Image, min_side: int = MIN_IMAGE_SIDE) -> bool:
    if min(image.size) < min_side:
        return False
    if is_blank_or_low_information(image):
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
    # Near-zero median ELA makes p99 ratios explode on ordinary tissue edges.
    if median < 1.8:
        flagged = False
    elif flagged:
        gray = np.asarray(
            ImageOps.grayscale(_to_rgb(image).resize((ela.shape[1], ela.shape[0]))),
            dtype=np.float64,
        )
        mag = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
        hot = ela >= np.percentile(ela, 95)
        edge = mag >= np.percentile(mag, 75)
        if hot.any() and float((hot & edge).sum() / hot.sum()) >= 0.80:
            flagged = False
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


def _axis_projection(gray: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if axis == 0:
        return gray.mean(axis=0), gray.std(axis=0), (gray > 245).mean(axis=0), (gray < 22).mean(axis=0)
    return gray.mean(axis=1), gray.std(axis=1), (gray > 245).mean(axis=1), (gray < 22).mean(axis=1)


def _light_gutter_mask(gray: np.ndarray, axis: int) -> np.ndarray:
    """Near-white, low-texture gutters used by light-background microscopy grids."""
    mean, std, light, _dark = _axis_projection(gray, axis)
    return ((light > 0.82) | ((mean > 246) & (std < 12))) & (std < 22)


def _dark_gutter_mask(gray: np.ndarray, axis: int) -> np.ndarray:
    """Uniform near-black gutters. Textured fluorescence interiors are not gutters."""
    mean, std, _light, dark = _axis_projection(gray, axis)
    return (dark > 0.96) & (std < 8) & (mean < 16)


def _has_internal_gap(gaps: list[tuple[int, int]], length: int) -> bool:
    return any(start > 1 and end < length - 1 for start, end in gaps)


def _split_panels_once(image: Image.Image, min_side: int = MIN_PANEL_SIDE) -> list[Image.Image]:
    gray = gray_array(image)
    height, width = gray.shape
    if min(height, width) < min_side * 2:
        return [image]
    min_gap = max(3, min(height, width) // 180)
    # Prefer light gutters when they exist so dark fluorescence tissue is not sliced.
    row_gaps = _whitespace_bands(_light_gutter_mask(gray, axis=1), min_gap=min_gap)
    col_gaps = _whitespace_bands(_light_gutter_mask(gray, axis=0), min_gap=min_gap)
    if not (_has_internal_gap(row_gaps, height) or _has_internal_gap(col_gaps, width)):
        row_gaps = _whitespace_bands(_dark_gutter_mask(gray, axis=1), min_gap=min_gap)
        col_gaps = _whitespace_bands(_dark_gutter_mask(gray, axis=0), min_gap=min_gap)

    def _spans(length: int, gaps: list[tuple[int, int]]) -> list[tuple[int, int]]:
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
            if b - a >= min_side:
                spans.append((a, b))
        return spans or [(0, length)]

    row_spans = _spans(height, row_gaps)
    col_spans = _spans(width, col_gaps)
    if len(row_spans) == 1 and len(col_spans) == 1:
        return [image]
    rgb = _to_rgb(image)
    panels = []
    # Split one axis at a time so mixed chart/microscopy figures do not get a bad global grid.
    if len(row_spans) > 1:
        for y0, y1 in row_spans:
            crop = rgb.crop((0, y0, width, y1))
            if min(crop.size) >= min_side:
                panels.append(crop)
        return panels or [image]
    for x0, x1 in col_spans:
        crop = rgb.crop((x0, 0, x1, height))
        if min(crop.size) >= min_side:
            panels.append(crop)
    return panels or [image]


def trim_label_margins(image: Image.Image) -> Image.Image:
    """Drop text headers and blank margins sitting above or below a panel."""
    rgb = _to_rgb(image)
    gray = gray_array(rgb)
    height, width = gray.shape

    def _margin_row(row: np.ndarray) -> bool:
        white = float((row > 240).mean())
        dark = float((row < 80).mean())
        # Blank canvas, or sparse dark text on a light header band.
        if white >= 0.90:
            return True
        return white >= 0.55 and 0.008 < dark < 0.32 and float(row.mean()) > 165.0

    top = 0
    saw_margin = False
    while top < height // 3 and _margin_row(gray[top]):
        saw_margin = True
        top += 1
    bottom = height
    while bottom > (2 * height) // 3 and _margin_row(gray[bottom - 1]):
        saw_margin = True
        bottom -= 1
    if not saw_margin or (top == 0 and bottom == height):
        return rgb
    if bottom - top < MIN_PANEL_SIDE or width < MIN_PANEL_SIDE:
        return rgb
    return rgb.crop((0, top, width, bottom))


def split_panels(image: Image.Image, min_side: int = MIN_PANEL_SIDE) -> list[Image.Image]:
    """Recursively split composite figures on light or dark gutters."""

    def _recurse(img: Image.Image, depth: int) -> list[Image.Image]:
        parts = _split_panels_once(img, min_side=min_side)
        if depth >= 6 or (len(parts) == 1 and parts[0].size == img.size):
            return parts
        out: list[Image.Image] = []
        for part in parts:
            out.extend(_recurse(part, depth + 1))
        return out

    panels = [
        trim_label_margins(panel)
        for panel in _recurse(_to_rgb(image), 0)
        if min(panel.size) >= min_side and is_informative(panel, min_side=min_side)
    ]
    panels = [
        panel
        for panel in panels
        if min(panel.size) >= min_side and is_informative(panel, min_side=min_side)
    ]
    # A single unsplit figure is not a panel list.
    if len(panels) < 2:
        thin = split_thin_fluorescence_grid(_to_rgb(image), min_side=min_side)
        thin = [panel for panel in thin if min(panel.size) >= min_side and is_informative(panel, min_side=min_side)]
        return thin if len(thin) >= 2 else []
    if len(panels) > MAX_PANELS_PER_FIGURE:
        panels = sorted(
            panels,
            key=lambda im: (region_kind(im) != "chart_or_label", im.size[0] * im.size[1]),
            reverse=True,
        )[:MAX_PANELS_PER_FIGURE]
    refined: list[Image.Image] = []
    changed = False
    for panel in panels:
        pieces = split_thin_fluorescence_grid(panel)
        if len(pieces) > 1:
            changed = True
        refined.extend(pieces)
    refined = [
        panel
        for panel in refined
        if min(panel.size) >= min_side and is_informative(panel, min_side=min_side)
    ]
    if changed and 2 <= len(refined) <= MAX_PANELS_PER_FIGURE:
        return refined
    return panels


def _thin_separator_cuts(gray: np.ndarray, axis: int) -> list[int]:
    """Find thin light or dark separator lines inside a fluorescence grid."""
    if axis == 0:
        mean = gray.mean(axis=0)
        std = gray.std(axis=0)
        dark = (gray < 35).mean(axis=0)
        light = (gray > 235).mean(axis=0)
        length = gray.shape[1]
    else:
        mean = gray.mean(axis=1)
        std = gray.std(axis=1)
        dark = (gray < 35).mean(axis=1)
        light = (gray > 235).mean(axis=1)
        length = gray.shape[0]
    cuts = []
    for i in range(2, length - 2):
        # Separators are uniform rules; tissue rows can be dark without being a gutter.
        is_light = light[i] >= 0.78 and std[i] <= 18 and mean[i] >= 220
        is_dark = dark[i] >= 0.78 and std[i] <= 16 and mean[i] <= 38
        if is_light or is_dark:
            cuts.append(i)
    # Keep one index per contiguous separator band.
    bands = []
    start = None
    prev = None
    for idx in cuts:
        if start is None:
            start = prev = idx
            continue
        if idx <= prev + 1:
            prev = idx
            continue
        bands.append((start + prev) // 2)
        start = prev = idx
    if start is not None:
        bands.append((start + prev) // 2)
    return [c for c in bands if 8 < c < length - 8]


def split_thin_fluorescence_grid(image: Image.Image, min_side: int = MIN_PANEL_SIDE) -> list[Image.Image]:
    """Split leftover 2x2 / stacked fluorescence fields that use thin separators."""
    rgb = _to_rgb(image)
    if region_kind(rgb) not in {"fluorescence", "continuous"}:
        return [rgb]
    gray = gray_array(rgb)
    if float((gray < 30).mean()) < 0.22:
        return [rgb]
    row_cuts = _thin_separator_cuts(gray, axis=1)
    col_cuts = _thin_separator_cuts(gray, axis=0)
    if not row_cuts and not col_cuts:
        return [rgb]
    # Only split near-regular grids or stacked pairs, not already isolated fields.
    if len(row_cuts) > 3 or len(col_cuts) > 3:
        return [rgb]
    ys = [0] + row_cuts + [gray.shape[0]]
    xs = [0] + col_cuts + [gray.shape[1]]
    panels = []
    parent_kind = region_kind(rgb)
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            if y1 - y0 < min_side or x1 - x0 < min_side:
                continue
            crop = rgb.crop((x0, y0, x1, y1))
            if not is_informative(crop, min_side=min_side):
                continue
            if parent_kind == "fluorescence" and region_kind(crop) != "fluorescence":
                continue
            panels.append(crop)
    return panels if len(panels) >= 2 else [rgb]


def is_statistical_plot(image: Image.Image) -> bool:
    """UMAP / t-SNE / scatter / bar / violin plots: light canvas with sparse colored marks."""
    rgb = np.asarray(_to_rgb(image), dtype=np.float32)
    gray = gray_array(image)
    white = float((gray > 235).mean())
    black = float((gray < 25).mean())
    if black >= 0.28 or white < 0.32:
        return False
    sat = (rgb.max(axis=2) - rgb.min(axis=2) > 28) & (gray < 242)
    sat_share = float(sat.mean())
    mid = float(((gray > 40) & (gray < 220)).mean())
    # Plots keep a large light canvas; tissue photos occupy more mid-tones.
    if white >= 0.34 and sat_share >= 0.015 and mid <= 0.62:
        return True
    if white >= 0.50 and sat_share >= 0.008 and black < 0.08:
        return True
    return False


def is_smooth_canvas_plot(image: Image.Image) -> bool:
    """Line, bar, and Kaplan–Meier plots keep large low-texture canvas regions."""
    gray = gray_array(image)
    if min(gray.shape) < 80:
        return False
    if float(np.median(gray)) < 70 or float((gray < 30).mean()) >= 0.25:
        return False
    mean = uniform_filter(gray, 7)
    sq = uniform_filter(gray * gray, 7)
    local_std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    smooth = float((local_std < 6.0).mean())
    edge = float((local_std >= 12.0).mean())
    # Sparse plotted marks on a quiet canvas; microscopy fields stay textured.
    return smooth >= 0.70 and edge <= 0.18


def is_kaplan_meier_plot(image: Image.Image) -> bool:
    """Kaplan–Meier step curves sit on a smooth canvas with sparse axis ink."""
    if is_smooth_canvas_plot(image):
        gray = gray_array(image)
        # Survival curves are sparse ink on a quiet canvas, unlike tissue fields.
        ink = float((gray < 210).mean())
        if 0.01 <= ink <= 0.35:
            return True
    gray = gray_array(image)
    white = float((gray > 235).mean())
    black = float((gray < 40).mean())
    if white < 0.48 or black >= 0.22:
        return False
    rgb = np.asarray(_to_rgb(image), dtype=np.float32)
    sat_share = float(((rgb.max(axis=2) - rgb.min(axis=2)) > 28).mean())
    if sat_share > 0.16:
        return False
    # Step curves produce long horizontal/vertical runs rather than tissue texture.
    ink = gray < 210
    if float(ink.mean()) < 0.01 or float(ink.mean()) > 0.28:
        return False
    row_ink = ink.mean(axis=1)
    col_ink = ink.mean(axis=0)
    axis_like = float((row_ink > 0.35).mean() + (col_ink > 0.35).mean())
    return white >= 0.52 and axis_like >= 0.01


def modality_kind(image: Image.Image) -> str:
    """Route panels into microscopy/photo/blot versus statistical plots."""
    if (
        is_statistical_plot(image)
        or is_kaplan_meier_plot(image)
        or is_smooth_canvas_plot(image)
        or region_kind(image) == "chart_or_label"
    ):
        return "statistical_plot"
    return "microscopy_photo_blot"


def region_kind(image: Image.Image) -> str:
    """Classify chart/label regions versus continuous-tone microscopy/blot/photo."""
    gray = gray_array(image)
    # Ignore outer margins so fluorescence panels with white padding are not treated as charts.
    h, w = gray.shape
    inner = gray[int(0.08 * h) : max(int(0.08 * h) + 1, int(0.92 * h)), int(0.08 * w) : max(int(0.08 * w) + 1, int(0.92 * w))]
    white = float((inner > 240).mean())
    black = float((inner < 25).mean())
    # Charts and text labels are mostly blank canvas with sparse ink.
    if white >= 0.58 and black < 0.25:
        return "chart_or_label"
    if is_statistical_plot(image) or is_kaplan_meier_plot(image) or is_smooth_canvas_plot(image):
        return "chart_or_label"
    if black >= 0.30:
        return "fluorescence"
    return "continuous"


def ela_region_ok(image: Image.Image) -> bool:
    """ELA is meaningful on continuous-tone photos, blots, and bright-field microscopy."""
    if region_kind(image) != "continuous":
        return False
    gray = gray_array(image)
    if float((gray < 30).mean()) >= 0.28:
        return False
    if float(np.median(gray)) < 45:
        return False
    mid = float(((gray > 35) & (gray < 235)).mean())
    return mid >= 0.28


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

    # Recursively split composite figures on light or dark gutters.
    panels: list[ExtractedImage] = []
    for item in extracted:
        image = load_image(item.path)
        collected = split_panels(image)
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
    return deduplicate_extracted_images(extracted), warnings


def save_comparison_sheet(
    image_a: Image.Image,
    image_b: Image.Image,
    dest: Path,
    title: str,
    heatmap: np.ndarray | None = None,
    bbox_a: list[float] | None = None,
    bbox_b: list[float] | None = None,
    points_a: list[list[float]] | None = None,
    points_b: list[list[float]] | None = None,
) -> Path:
    # Copy before drawing so cached screening images stay unchanged for later ELA checks.
    a = _to_rgb(image_a).copy()
    b = _to_rgb(image_b).copy()
    if bbox_a:
        draw_a = ImageDraw.Draw(a)
        draw_a.rectangle(tuple(bbox_a), outline=(220, 30, 30), width=max(2, a.width // 120))
    if bbox_b:
        draw_b = ImageDraw.Draw(b)
        draw_b.rectangle(tuple(bbox_b), outline=(220, 30, 30), width=max(2, b.width // 120))
    if points_a:
        draw_a = ImageDraw.Draw(a)
        radius = max(2, a.width // 140)
        for x, y in points_a[:80]:
            draw_a.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(30, 90, 220), width=2)
    if points_b:
        draw_b = ImageDraw.Draw(b)
        radius = max(2, b.width // 140)
        for x, y in points_b[:80]:
            draw_b.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(30, 90, 220), width=2)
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


def _apply_named_transform(image: Image.Image, transform: str | None) -> Image.Image:
    rgb = _to_rgb(image)
    if not transform or transform in {"identity", "rot0"}:
        return rgb
    if transform in {"flipH", "rot0_flipH"}:
        return ImageOps.mirror(rgb)
    if transform in {"flipV", "rot0_flipV"}:
        return ImageOps.flip(rgb)
    for name, variant in dihedral_variants(rgb):
        if name == transform:
            return variant
    return rgb


def save_difference_overlay(
    image_a: Image.Image,
    image_b: Image.Image,
    dest: Path,
    *,
    transform: str | None = None,
    points_a: list[list[float]] | None = None,
    points_b: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Align B onto A and save a difference image. Identical pixels become black."""
    a = np.asarray(_to_rgb(image_a).copy(), dtype=np.float32)
    compare_b = _apply_named_transform(image_b, transform)
    b_img = compare_b
    warped = None
    valid = None
    if HAS_CV2 and points_a and points_b and len(points_a) >= 4 and len(points_b) >= 4:
        src = np.float32(points_b).reshape(-1, 1, 2)
        dst = np.float32(points_a).reshape(-1, 1, 2)
        try:
            homography, _mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        except cv2.error:
            homography = None
        if homography is not None:
            array_b = np.asarray(_to_rgb(compare_b))
            warped = cv2.warpPerspective(array_b, homography, (a.shape[1], a.shape[0]))
            valid = cv2.warpPerspective(
                np.full(array_b.shape[:2], 255, dtype=np.uint8),
                homography,
                (a.shape[1], a.shape[0]),
            ) > 127
    if warped is None:
        b_resized = b_img.resize((image_a.size[0], image_a.size[1]), Image.Resampling.LANCZOS)
        warped = np.asarray(b_resized, dtype=np.float32)
        valid = np.ones(a.shape[:2], dtype=bool)
    warped_f = warped.astype(np.float32)
    diff = np.abs(a - warped_f).mean(axis=2)
    # Identical overlap pixels become black; larger differences stay bright.
    # Pixels outside the aligned overlap stay mid-gray so they are not mistaken for a match.
    overlay = np.clip(diff * 3.0, 0, 255).astype(np.uint8)
    overlay[~valid] = 128
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay, mode="L").save(dest)
    overlap = diff[valid] if valid.any() else diff.ravel()
    identical_share = float((overlap <= 6.0).mean()) if overlap.size else 0.0
    return {
        "path": str(dest),
        "mean_abs_diff": round(float(overlap.mean()) if overlap.size else 0.0, 4),
        "identical_share": round(identical_share, 4),
        "overlap_fraction": round(float(valid.mean()), 4),
    }


def maybe_downrank_zoomed_inset(
    pair: dict[str, Any],
    item_a: ExtractedImage,
    item_b: ExtractedImage,
    overlay: dict[str, Any],
) -> dict[str, Any]:
    """Down-rank a same-figure crop only when the aligned difference is nearly empty."""
    same_parent = bool(item_a.parent_id) and item_a.parent_id == item_b.parent_id
    area_a = max(1, item_a.width * item_a.height)
    area_b = max(1, item_b.width * item_b.height)
    size_ratio = min(area_a, area_b) / max(area_a, area_b)
    reliable = (
        same_parent
        and size_ratio <= 0.55
        and overlay.get("identical_share", 0) >= 0.92
        and overlay.get("mean_abs_diff", 99) <= 6.0
        and overlay.get("overlap_fraction", 0) >= 0.35
    )
    pair["difference_overlay"] = overlay
    if reliable:
        pair["possible_zoomed_inset"] = True
        pair["severity"] = "low"
        pair["note"] = (
            "Aligned difference is nearly empty and one same-figure panel is much smaller; "
            "this may be a zoomed inset rather than undisclosed reuse."
        )
    else:
        pair["possible_zoomed_inset"] = False
    return pair


def extract_image_files(
    paths: Iterable[str | Path],
    out_dir: str | Path,
    *,
    min_side: int = MIN_IMAGE_SIDE,
) -> tuple[list[ExtractedImage], list[str]]:
    image_dir = ensure_dir(Path(out_dir) / "images")
    extracted: list[ExtractedImage] = []
    warnings: list[str] = []
    for index, raw in enumerate(paths, start=1):
        path = Path(raw)
        try:
            image = _downscale_for_screening(load_image(path), MAX_SCREEN_SIDE)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Failed to read MinerU image {path}: {exc}")
            continue
        if min(image.size) < min_side:
            continue
        image_id = f"mineru_{index}_{path.stem}"
        dest = image_dir / f"{image_id}.png"
        image.save(dest, compress_level=1)
        extracted.append(
            ExtractedImage(
                image_id=image_id,
                path=dest,
                page=0,
                source="embedded",
                width=image.size[0],
                height=image.size[1],
                sha256=sha256_pixels(image),
            )
        )
    panels: list[ExtractedImage] = []
    for item in extracted:
        image = load_image(item.path)
        for idx, panel in enumerate(split_panels(image), start=1):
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
    return deduplicate_extracted_images(extracted), warnings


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


_FEATURE_DETECTOR: Any = None
_FEATURE_NORM: int | None = None


def _create_feature_detector() -> tuple[Any, int] | tuple[None, None]:
    global _FEATURE_DETECTOR, _FEATURE_NORM
    if not HAS_CV2:
        return None, None
    if _FEATURE_DETECTOR is not None and _FEATURE_NORM is not None:
        return _FEATURE_DETECTOR, _FEATURE_NORM
    if hasattr(cv2, "SIFT_create"):
        _FEATURE_DETECTOR, _FEATURE_NORM = cv2.SIFT_create(nfeatures=FEATURE_NFEATURES), cv2.NORM_L2
    elif hasattr(cv2, "AKAZE_create"):
        _FEATURE_DETECTOR, _FEATURE_NORM = cv2.AKAZE_create(), cv2.NORM_HAMMING
    else:
        _FEATURE_DETECTOR, _FEATURE_NORM = cv2.ORB_create(nfeatures=FEATURE_NFEATURES), cv2.NORM_HAMMING
    return _FEATURE_DETECTOR, _FEATURE_NORM


def extract_local_features(image: Image.Image) -> dict[str, Any] | None:
    detector, norm = _create_feature_detector()
    if detector is None:
        return None
    gray = np.asarray(ImageOps.grayscale(_to_rgb(image)), dtype=np.uint8)
    max_side = max(gray.shape)
    # Small microscopy panels need an upsample so SIFT can lock onto partial overlaps.
    if max_side < 420:
        scale = 420.0 / max_side
    else:
        scale = min(1.0, FEATURE_MAX_SIDE / max_side)
    if abs(scale - 1.0) > 1e-3:
        gray = cv2.resize(
            gray,
            (max(32, int(gray.shape[1] * scale)), max(32, int(gray.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )
    # Contrast-limited enhancement helps dark fluorescence panels yield stable keypoints.
    if float(np.median(gray)) < 60:
        gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or keypoints is None or len(keypoints) < 8:
        return {"keypoints": [], "descriptors": None, "shape": gray.shape, "norm": norm, "scale": scale}
    if len(keypoints) > FEATURE_KEYPOINT_CAP:
        order = np.argsort([-float(kp.response) for kp in keypoints])[:FEATURE_KEYPOINT_CAP]
        keypoints = [keypoints[int(i)] for i in order]
        descriptors = descriptors[order]
    if norm == cv2.NORM_L2:
        descriptors = rootsift_descriptors(descriptors)
    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "shape": gray.shape,
        "norm": norm,
        "scale": scale,
    }


def rootsift_descriptors(descriptors: np.ndarray) -> np.ndarray:
    """RootSIFT: L1-normalize, square-root, then L2-normalize."""
    desc = np.asarray(descriptors, dtype=np.float32)
    if desc.ndim != 2 or desc.size == 0:
        return desc
    desc = desc / (np.sum(np.abs(desc), axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(np.maximum(desc, 0.0))
    desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-7)
    return desc.astype(np.float32)


def _inliers_are_collinear(points: np.ndarray) -> bool:
    """Scale bars, rulers, and text baselines collapse onto a line."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 8:
        return True
    centered = pts - pts.mean(axis=0)
    try:
        singular = np.linalg.svd(centered, compute_uv=False)
    except np.linalg.LinAlgError:
        return True
    if singular.size < 2 or float(singular[0]) < 1e-6:
        return True
    return float(singular[1] / singular[0]) < 0.08


def _ransac_inlier_mask(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Keep the stronger of homography and affine RANSAC consensus sets."""
    best_mask = None
    best_count = 0
    estimators = []
    try:
        _H, mask_h = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        estimators.append(mask_h)
        if mask_h is not None and int(mask_h.sum()) >= FEATURE_MIN_INLIERS:
            return mask_h
    except cv2.error:
        pass
    try:
        _A, mask_a = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        estimators.append(mask_a)
    except cv2.error:
        pass
    try:
        _P, mask_p = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        estimators.append(mask_p)
    except cv2.error:
        pass
    for mask in estimators:
        if mask is None:
            continue
        count = int(mask.sum())
        if count > best_count:
            best_mask = mask
            best_count = count
    return best_mask


def _match_feature_sets(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> dict[str, Any]:
    empty = {"good": 0, "inliers": 0, "spread": 0.0, "bbox_a": None, "bbox_b": None, "points_a": [], "points_b": []}
    if not feat_a or not feat_b or feat_a.get("descriptors") is None or feat_b.get("descriptors") is None:
        return empty
    matcher = cv2.BFMatcher(feat_a["norm"])
    try:
        pairs = matcher.knnMatch(feat_a["descriptors"], feat_b["descriptors"], k=2)
    except cv2.error:
        return empty
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 8:
        return {**empty, "good": len(good)}
    src = np.float32([feat_a["keypoints"][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([feat_b["keypoints"][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    mask = _ransac_inlier_mask(src, dst)
    if mask is None:
        return {**empty, "good": len(good)}
    inlier_idx = [i for i, flag in enumerate(mask.ravel()) if flag]
    if not inlier_idx:
        return {**empty, "good": len(good)}
    pts_a = src[inlier_idx].reshape(-1, 2)
    pts_b = dst[inlier_idx].reshape(-1, 2)
    span_x = float(np.ptp(pts_a[:, 0]))
    span_y = float(np.ptp(pts_a[:, 1]))
    # Reject matches collapsed onto a line of repeated labels, axes, or tick marks.
    if span_x < 12 or span_y < 12:
        return {**empty, "good": len(good), "inliers": len(inlier_idx)}
    if _inliers_are_collinear(pts_a) or _inliers_are_collinear(pts_b):
        return {**empty, "good": len(good), "inliers": len(inlier_idx)}
    spread = span_x * span_y
    # Map boxes and points back toward the screening-image scale.
    scale_a = float(feat_a.get("scale") or 1.0)
    scale_b = float(feat_b.get("scale") or 1.0)
    bbox_a = [float(pts_a[:, 0].min() / scale_a), float(pts_a[:, 1].min() / scale_a), float(pts_a[:, 0].max() / scale_a), float(pts_a[:, 1].max() / scale_a)]
    bbox_b = [float(pts_b[:, 0].min() / scale_b), float(pts_b[:, 1].min() / scale_b), float(pts_b[:, 0].max() / scale_b), float(pts_b[:, 1].max() / scale_b)]
    return {
        "good": len(good),
        "inliers": len(inlier_idx),
        "spread": spread,
        "bbox_a": bbox_a,
        "bbox_b": bbox_b,
        "points_a": (pts_a / scale_a).tolist(),
        "points_b": (pts_b / scale_b).tolist(),
    }


def color_profile_distance(image_a: Image.Image, image_b: Image.Image) -> float:
    """L1 distance between normalized RGB mean profiles. Channel composites differ here."""
    def _profile(image: Image.Image) -> np.ndarray:
        mean = np.asarray(_to_rgb(image).resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32).mean(axis=(0, 1))
        return mean / (float(mean.sum()) + 1e-6)

    return float(np.abs(_profile(image_a) - _profile(image_b)).sum())


def channel_profile_distance(image_a: Image.Image, image_b: Image.Image) -> float:
    """Compare fluorescence channel balance on non-background pixels."""
    def _profile(image: Image.Image) -> np.ndarray:
        rgb = np.asarray(_to_rgb(image).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        mask = rgb.max(axis=2) > 28
        mean = rgb[mask].mean(axis=0) if int(mask.sum()) >= 20 else rgb.mean(axis=(0, 1))
        return mean / (float(mean.sum()) + 1e-6)

    return float(np.abs(_profile(image_a) - _profile(image_b)).sum())


def exclusive_channel_counts(image: Image.Image) -> dict[str, int]:
    """Count pixels uniquely dominated by one fluorescence channel."""
    rgb = np.asarray(_to_rgb(image), dtype=np.int16)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return {
        "red": int(((red > green + 18) & (red > blue + 18) & (red > 40)).sum()),
        "green": int(((green > red + 18) & (green > blue + 18) & (green > 40)).sum()),
        "blue": int(((blue > red + 18) & (blue > green + 18) & (blue > 40)).sum()),
    }


def occupied_fluorescence_channels(image: Image.Image) -> set[str]:
    """Channels with a visible fluorescence signal, including overlapping merges."""
    rgb = np.asarray(_to_rgb(image), dtype=np.float32)
    names = ("red", "green", "blue")
    occupied: set[str] = set()
    for idx, name in enumerate(names):
        channel = rgb[..., idx]
        if float(np.percentile(channel, 95)) >= 40 or float((channel > 40).mean()) >= 0.01:
            occupied.add(name)
    return occupied


def active_fluorescence_channels(image: Image.Image) -> set[str]:
    """Return RGB channel names that uniquely dominate a non-trivial pixel set."""
    counts = exclusive_channel_counts(image)
    total = max(1, sum(counts.values()))
    active = {name for name, count in counts.items() if count >= 20 and count / total >= 0.04}
    if active:
        return active
    occupied = occupied_fluorescence_channels(image)
    if occupied:
        return occupied
    # Fallback for dim single-channel fields: use whole-image channel means.
    rgb = np.asarray(_to_rgb(image), dtype=np.float32)
    means = rgb.mean(axis=(0, 1))
    order = list(np.argsort(means)[::-1])
    names = ("red", "green", "blue")
    if means[order[0]] >= 1.18 * max(float(means[order[1]]), 1e-6) and means[order[0]] >= 3.0:
        return {names[int(order[0])]}
    return set()


def composite_channel_strip(image: Image.Image) -> bool:
    """True when a wide panel is a DAPI/Red/Green/Merge strip of one field."""
    rgb = _to_rgb(image)
    width, height = rgb.size
    if width < height * 1.8 or width < 180:
        return False
    strips = 4 if width >= height * 3.2 else 3
    tile_w = width // strips
    if tile_w < 40:
        return False
    occupied = []
    for idx in range(strips):
        tile = rgb.crop((idx * tile_w, 0, width if idx == strips - 1 else (idx + 1) * tile_w, height))
        occupied.append(frozenset(occupied_fluorescence_channels(tile) or active_fluorescence_channels(tile)))
    nonempty = [item for item in occupied if item]
    if len(nonempty) < 2:
        return False
    return len(set(nonempty)) >= 2


def immunofluorescence_channel_split(image_a: Image.Image, image_b: Image.Image) -> bool:
    """True when two panels look like expected single-channel vs merge splits of one field."""
    gray_a = gray_array(image_a)
    gray_b = gray_array(image_b)
    dark_a = float((gray_a < 25).mean()) >= 0.30
    dark_b = float((gray_b < 25).mean()) >= 0.30
    if not (dark_a and dark_b):
        return False
    excl_a = {name for name, count in exclusive_channel_counts(image_a).items() if count >= 20}
    excl_b = {name for name, count in exclusive_channel_counts(image_b).items() if count >= 20}
    set_a = excl_a or occupied_fluorescence_channels(image_a) or active_fluorescence_channels(image_a)
    set_b = excl_b or occupied_fluorescence_channels(image_b) or active_fluorescence_channels(image_b)
    if not set_a or not set_b:
        return False
    if set_a != set_b:
        return True
    counts_a = exclusive_channel_counts(image_a)
    counts_b = exclusive_channel_counts(image_b)
    # DAPI-only vs a blue-heavy merge: merge carries extra red/green nuclei.
    extra_a = sum(counts_a[name] for name in ("red", "green", "blue") if name not in set_a)
    extra_b = sum(counts_b[name] for name in ("red", "green", "blue") if name not in set_b)
    if len(set_a) == 1 and extra_b >= 25:
        return True
    if len(set_b) == 1 and extra_a >= 25:
        return True
    occ_a = occupied_fluorescence_channels(image_a)
    occ_b = occupied_fluorescence_channels(image_b)
    if occ_a and occ_b and occ_a != occ_b:
        return True
    return False


def appearance_compatible(
    image_a: Image.Image,
    image_b: Image.Image,
    kind_a: str | None = None,
    kind_b: str | None = None,
) -> bool:
    """Reject same-structure images whose color channels do not agree."""
    kind_a = kind_a or region_kind(image_a)
    kind_b = kind_b or region_kind(image_b)
    if kind_a == "chart_or_label" or kind_b == "chart_or_label":
        return False
    if modality_kind(image_a) == "statistical_plot" or modality_kind(image_b) == "statistical_plot":
        return False
    if composite_channel_strip(image_a) or composite_channel_strip(image_b):
        return False
    if immunofluorescence_channel_split(image_a, image_b):
        return False
    if kind_a == "fluorescence" and kind_b == "fluorescence":
        if active_fluorescence_channels(image_a) != active_fluorescence_channels(image_b):
            return False
        return channel_profile_distance(image_a, image_b) <= 0.22
    return color_profile_distance(image_a, image_b) <= 0.28


def gray_thumb_vector(image: Image.Image) -> np.ndarray:
    return gray_array(_to_rgb(image).resize((32, 32), Image.Resampling.BILINEAR)).ravel()


def gray_thumb_correlation(
    image_a: Image.Image,
    image_b: Image.Image,
    thumb_a: np.ndarray | None = None,
    thumbs_b: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """Coarse grayscale correlation, including flips, for reuse prefiltering."""
    a = thumb_a if thumb_a is not None else gray_thumb_vector(image_a)
    if thumbs_b is None:
        thumbs_b = (
            gray_thumb_vector(image_b),
            gray_thumb_vector(ImageOps.mirror(_to_rgb(image_b))),
            gray_thumb_vector(ImageOps.flip(_to_rgb(image_b))),
        )
    best = -1.0
    for b in thumbs_b:
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best


def is_low_saturation(image: Image.Image) -> bool:
    rgb = np.asarray(_to_rgb(image), dtype=np.float32)
    return float((rgb.max(axis=2) - rgb.min(axis=2)).mean()) < 8.0


def cheap_appearance_score(image_a: Image.Image, image_b: Image.Image) -> float:
    """Fast color-histogram correlation used to skip unrelated feature matches."""
    a = np.asarray(_to_rgb(image_a).resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(_to_rgb(image_b).resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32)
    scores = []
    for src in (b, np.asarray(ImageOps.mirror(_to_rgb(image_b)).resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32)):
        corr = []
        for c in range(3):
            ha, _ = np.histogram(a[..., c], bins=16, range=(0, 255), density=True)
            hb, _ = np.histogram(src[..., c], bins=16, range=(0, 255), density=True)
            if ha.std() < 1e-6 or hb.std() < 1e-6:
                corr.append(0.0)
            else:
                corr.append(float(np.corrcoef(ha, hb)[0, 1]))
        scores.append(float(np.mean(corr)))
    return max(scores)


def _cached_features(cache: dict[str, Any] | None, key: str, image: Image.Image) -> dict[str, Any] | None:
    if cache is not None and cache.get(key) is not None:
        return cache[key]
    feat = extract_local_features(image)
    if cache is not None:
        cache[key] = feat
    return feat


def _unmap_flipped_geometry(match: dict[str, Any], transform: str, size: tuple[int, int]) -> dict[str, Any]:
    """Map boxes and points from a flipped copy back onto the original panel."""
    if transform == "identity" or not match.get("bbox_b"):
        return match
    width, height = size
    box = match["bbox_b"]
    points = match.get("points_b") or []
    mapped = dict(match)
    if transform == "flipH":
        mapped["bbox_b"] = [width - box[2], box[1], width - box[0], box[3]]
        mapped["points_b"] = [[width - 1 - point[0], point[1]] for point in points]
    elif transform == "flipV":
        mapped["bbox_b"] = [box[0], height - box[3], box[2], height - box[1]]
        mapped["points_b"] = [[point[0], height - 1 - point[1]] for point in points]
    return mapped


def _comparison_image(image_b: Image.Image, transform: str) -> Image.Image:
    if transform == "flipH":
        return ImageOps.mirror(image_b)
    if transform == "flipV":
        return ImageOps.flip(image_b)
    return image_b


def _warped_overlap_score(
    image_a: Image.Image,
    image_b: Image.Image,
    match: dict[str, Any],
) -> tuple[float | None, list[float] | None, list[float] | None]:
    """Warp B onto A with the inlier homography and score only the overlapping field."""
    if not HAS_CV2:
        return None, None, None
    points_a = match.get("points_a") or []
    points_b = match.get("points_b") or []
    if len(points_a) < 8 or len(points_b) < 8:
        return None, None, None
    src = np.float32(points_b).reshape(-1, 1, 2)
    dst = np.float32(points_a).reshape(-1, 1, 2)
    try:
        homography, _mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    except cv2.error:
        return None, None, None
    if homography is None:
        return None, None, None
    array_a = np.asarray(_to_rgb(image_a))
    array_b = np.asarray(_to_rgb(image_b))
    warped = cv2.warpPerspective(array_b, homography, (array_a.shape[1], array_a.shape[0]))
    valid = cv2.warpPerspective(
        np.full(array_b.shape[:2], 255, dtype=np.uint8),
        homography,
        (array_a.shape[1], array_a.shape[0]),
    ) > 127
    if float(valid.mean()) < 0.04:
        return None, None, None
    ys, xs = np.where(valid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if min(y1 - y0, x1 - x0) < 16:
        return None, None, None
    crop_a = Image.fromarray(array_a[y0:y1, x0:x1])
    crop_w = Image.fromarray(warped[y0:y1, x0:x1])
    score = ssim_score(
        gray_array(_downscale_for_screening(crop_a, max_side=160)),
        gray_array(_downscale_for_screening(crop_w, max_side=160)),
    )
    bbox_a = [float(x0), float(y0), float(x1), float(y1)]
    bbox_b = match.get("bbox_b")
    try:
        inverse = np.linalg.inv(homography)
        corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(corners, inverse).reshape(-1, 2)
        bbox_b = [
            float(np.clip(mapped[:, 0].min(), 0, image_b.size[0])),
            float(np.clip(mapped[:, 1].min(), 0, image_b.size[1])),
            float(np.clip(mapped[:, 0].max(), 0, image_b.size[0])),
            float(np.clip(mapped[:, 1].max(), 0, image_b.size[1])),
        ]
    except np.linalg.LinAlgError:
        pass
    return float(score), bbox_a, bbox_b


def _box_agrees_with_inliers(warp_box: list[float], inlier_box: list[float]) -> bool:
    """Keep a warped box only when it overlaps the inlier region and is not wildly larger."""
    ix0, iy0, ix1, iy1 = inlier_box
    wx0, wy0, wx1, wy1 = warp_box
    overlap_w = max(0.0, min(ix1, wx1) - max(ix0, wx0))
    overlap_h = max(0.0, min(iy1, wy1) - max(iy0, wy0))
    inlier_area = max(1.0, (ix1 - ix0) * (iy1 - iy0))
    warp_area = max(1.0, (wx1 - wx0) * (wy1 - wy0))
    if overlap_w * overlap_h < 0.35 * inlier_area:
        return False
    return warp_area <= 2.5 * inlier_area


def _local_crop_ssim(image_a: Image.Image, image_b: Image.Image, match: dict[str, Any], transform: str) -> float | None:
    crop_a = image_a.crop(tuple(int(v) for v in match["bbox_a"]))
    crop_b = image_b.crop(tuple(int(v) for v in match["bbox_b"]))
    if transform == "flipH":
        crop_b = ImageOps.mirror(crop_b)
    elif transform == "flipV":
        crop_b = ImageOps.flip(crop_b)
    if min(crop_a.size) < 16 or min(crop_b.size) < 16:
        return None
    target = gray_array(_downscale_for_screening(crop_a, max_side=160))
    other = gray_array(_downscale_for_screening(crop_b, max_side=160))
    return ssim_score(target, other)


def _accept_feature_match(
    image_a: Image.Image,
    image_b: Image.Image,
    match: dict[str, Any],
    transform: str,
    identity_inliers: int,
) -> dict[str, Any] | None:
    min_inliers = 16 if transform != "identity" else FEATURE_MIN_INLIERS
    # Repeated blot lanes can produce a few coherent keypoints; demand a stronger blot consensus.
    if is_low_saturation(image_a) and is_low_saturation(image_b):
        min_inliers = max(min_inliers, 20)
    if match["inliers"] < min_inliers or match["spread"] < 600:
        return None
    if match["good"] and match["inliers"] / max(1, match["good"]) < 0.22:
        return None
    # Flip calls need a clear advantage over the unflipped match.
    if transform != "identity" and match["inliers"] < identity_inliers + 5:
        return None
    compare_b = _comparison_image(image_b, transform)
    warp_score, warp_box_a, warp_box_b = _warped_overlap_score(image_a, compare_b, match)
    match = dict(match)
    match["inlier_bbox_a"] = match.get("bbox_a")
    match["inlier_bbox_b"] = match.get("bbox_b")
    # Prefer the warped overlap box only when it stays close to the inlier consensus.
    # A loose homography can otherwise paint the whole panel or collapse to a sliver.
    if warp_box_a and warp_box_b and match.get("bbox_a") and match.get("bbox_b"):
        if _box_agrees_with_inliers(warp_box_a, match["bbox_a"]) and _box_agrees_with_inliers(warp_box_b, match["bbox_b"]):
            match["bbox_a"] = warp_box_a
            match["bbox_b"] = warp_box_b
    mapped = _unmap_flipped_geometry(match, transform, image_b.size)
    if mapped.get("inlier_bbox_b") and transform != "identity":
        mapped = dict(mapped)
        mapped["inlier_bbox_b"] = _unmap_flipped_geometry(
            {"bbox_b": mapped["inlier_bbox_b"], "points_b": []},
            transform,
            image_b.size,
        )["bbox_b"]
    # Reject tiny boxes that usually come from repeated labels or scale bars.
    # Thin overlapping tissue bands can cover less than 8% of a panel, so allow a
    # smaller box when the geometric consensus is already strong.
    min_area_frac = 0.04 if mapped["inliers"] >= 20 else 0.06
    for box_key, image in (("inlier_bbox_a", image_a), ("inlier_bbox_b", image_b)):
        box = mapped.get(box_key) or mapped.get(box_key.replace("inlier_", ""))
        if not box:
            return None
        area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        if area < min_area_frac * image.size[0] * image.size[1]:
            return None
    local = None
    try:
        local = _local_crop_ssim(image_a, image_b, mapped, transform)
    except Exception:
        local = None
    # Warped overlap SSIM is the appearance check: axis-aligned boxes often miss a shifted field.
    appearance = warp_score if warp_score is not None else local
    if appearance is not None:
        if is_low_saturation(image_a) and is_low_saturation(image_b):
            min_local = 0.45
        else:
            min_local = 0.39
        if appearance < min_local:
            return None
    return {
        "transform": transform,
        "inliers": mapped["inliers"],
        "good_matches": mapped["good"],
        "spread": round(mapped["spread"], 2),
        "bbox_a": mapped.get("inlier_bbox_a") or mapped["bbox_a"],
        "bbox_b": mapped.get("inlier_bbox_b") or mapped["bbox_b"],
        "points_a": mapped.get("points_a") or [],
        "points_b": mapped.get("points_b") or [],
        "identity_inliers": identity_inliers,
        "local_ssim": None if local is None else round(float(local), 4),
        "warp_ssim": None if warp_score is None else round(float(warp_score), 4),
    }


def feature_overlap_match(image_a: Image.Image, image_b: Image.Image, cache_a: dict[str, Any] | None = None, cache_b: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Detect partial overlap or flipped reuse with local features and RANSAC."""
    if not HAS_CV2:
        return None
    kind_a = (cache_a or {}).get("kind") or region_kind(image_a)
    kind_b = (cache_b or {}).get("kind") or region_kind(image_b)
    if kind_a == "chart_or_label" or kind_b == "chart_or_label":
        return None
    if modality_kind(image_a) == "statistical_plot" or modality_kind(image_b) == "statistical_plot":
        return None
    if min(image_a.size) < 80 or min(image_b.size) < 80:
        return None
    # Same tissue photographed in different fluorescence channels is not reuse.
    if not appearance_compatible(image_a, image_b, kind_a, kind_b):
        return None
    feat_a = _cached_features(cache_a, "feat", image_a)
    identity_feat = _cached_features(cache_b, "feat", image_b)
    identity = _match_feature_sets(feat_a, identity_feat)
    accepted = _accept_feature_match(image_a, image_b, identity, "identity", identity["inliers"])
    if accepted is not None:
        return accepted
    # A weak or reflected identity consensus is not enough to skip the flip check.
    flip_variants = {
        "flipH": _cached_features(cache_b, "feat_h", ImageOps.mirror(image_b)),
        "flipV": _cached_features(cache_b, "feat_v", ImageOps.flip(image_b)),
    }
    best_flip = None
    for name, feat in flip_variants.items():
        candidate = _accept_feature_match(
            image_a,
            image_b,
            _match_feature_sets(feat_a, feat),
            name,
            identity["inliers"],
        )
        if candidate is None:
            continue
        if best_flip is None or (candidate["inliers"], candidate["spread"]) > (best_flip["inliers"], best_flip["spread"]):
            best_flip = candidate
    return best_flip


def _shift_match_boxes(match: dict[str, Any], origin_a: tuple[int, int], origin_b: tuple[int, int]) -> dict[str, Any]:
    shifted = dict(match)
    ax, ay = origin_a
    bx, by = origin_b
    box_a = match["bbox_a"]
    box_b = match["bbox_b"]
    shifted["bbox_a"] = [box_a[0] + ax, box_a[1] + ay, box_a[2] + ax, box_a[3] + ay]
    shifted["bbox_b"] = [box_b[0] + bx, box_b[1] + by, box_b[2] + bx, box_b[3] + by]
    shifted["points_a"] = [[point[0] + ax, point[1] + ay] for point in match.get("points_a") or []]
    shifted["points_b"] = [[point[0] + bx, point[1] + by] for point in match.get("points_b") or []]
    shifted["edge_fallback"] = True
    return shifted


def edge_overlap_match(image_a: Image.Image, image_b: Image.Image) -> dict[str, Any] | None:
    """Match facing edges of similarly sized panels when the shared field is a narrow strip."""
    if min(image_a.size) < 80 or min(image_b.size) < 80:
        return None
    width_ratio = min(image_a.size[0], image_b.size[0]) / max(image_a.size[0], image_b.size[0])
    height_ratio = min(image_a.size[1], image_b.size[1]) / max(image_a.size[1], image_b.size[1])
    if width_ratio < 0.75 or height_ratio < 0.75:
        return None
    # Keep each facing strip at least 80 px wide so local-feature matching can run.
    min_width = min(image_a.size[0], image_b.size[0])
    frac = min(0.62, max(0.52, 84.0 / max(1, min_width)))
    candidates = []
    # Right edge of A against left edge of B, and the reverse scan direction.
    specs = [
        ((int(image_a.size[0] * (1.0 - frac)), 0), (0, 0)),
        ((0, 0), (int(image_b.size[0] * (1.0 - frac)), 0)),
    ]
    for origin_a, origin_b in specs:
        crop_a = image_a.crop((origin_a[0], 0, min(image_a.size[0], origin_a[0] + int(image_a.size[0] * frac)), image_a.size[1]))
        crop_b = image_b.crop((origin_b[0], 0, min(image_b.size[0], origin_b[0] + int(image_b.size[0] * frac)), image_b.size[1]))
        match = feature_overlap_match(crop_a, crop_b)
        if match is None:
            continue
        candidates.append(_shift_match_boxes(match, origin_a, origin_b))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item["inliers"], item["spread"]))


def compare_image_pair(
    item_a: ExtractedImage,
    item_b: ExtractedImage,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if item_a.image_id == item_b.image_id:
        return None
    # Skip comparing a composite figure with its own cropped panels.
    if pair_is_parent_child(item_a, item_b):
        return None
    if item_a.parent_id and item_a.parent_id == item_b.parent_id:
        # Sibling panels from the same composite can still be reused; keep them.
        pass

    cache = cache if cache is not None else {}
    image_a = cache.get(item_a.image_id, {}).get("image") or load_image(item_a.path)
    image_b = cache.get(item_b.image_id, {}).get("image") or load_image(item_b.path)
    if not is_informative(image_a) or not is_informative(image_b):
        return None
    kind_a = cache.get(item_a.image_id, {}).get("kind") or region_kind(image_a)
    kind_b = cache.get(item_b.image_id, {}).get("kind") or region_kind(image_b)
    if kind_a == "chart_or_label" or kind_b == "chart_or_label":
        return None
    if modality_kind(image_a) == "statistical_plot" or modality_kind(image_b) == "statistical_plot":
        return None
    if min(image_a.size) < 80 or min(image_b.size) < 80:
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
    # Similar grayscale structure across fluorescence channels is not reuse.
    appearance_ok = appearance_compatible(image_a, image_b, kind_a, kind_b)
    hash_hit = hash_close and aligned["ssim"] >= 0.75 and appearance_ok
    ssim_hit = ssim_hit and appearance_ok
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


def pair_is_parent_child(item_a: ExtractedImage, item_b: ExtractedImage) -> bool:
    return item_a.parent_id == item_b.image_id or item_b.parent_id == item_a.image_id


def deduplicate_extracted_images(items: list[ExtractedImage]) -> list[ExtractedImage]:
    """Drop same-page extraction duplicates while keeping genuine reused panels."""
    kept: list[ExtractedImage] = []
    seen_embedded: dict[tuple[int, str], ExtractedImage] = {}
    parent_sha: dict[str, str] = {}
    for item in items:
        if item.source == "embedded":
            key = (item.page, item.sha256)
            previous = seen_embedded.get(key)
            if previous is not None:
                # Keep the larger extraction of the same pixels on one page.
                if item.width * item.height > previous.width * previous.height:
                    kept = [previous if other.image_id != previous.image_id else item for other in kept]
                    seen_embedded[key] = item
                continue
            seen_embedded[key] = item
        parent_sha[item.image_id] = item.sha256
        kept.append(item)
    # A split panel that is pixel-identical to its parent is not a distinct subpanel.
    filtered = []
    for item in kept:
        if item.parent_id and parent_sha.get(item.parent_id) == item.sha256:
            continue
        filtered.append(item)
    # Near-exact same-page embedded duplicates (identical crop vs whole object).
    # Compare unrotated hashes only: a 90-degree reuse on the same page is real evidence.
    drop: set[str] = set()
    embedded = [item for item in filtered if item.source == "embedded"]
    images: dict[str, Image.Image] = {}
    hashes: dict[str, np.ndarray] = {}
    for item in embedded:
        try:
            image = load_image(item.path)
            images[item.image_id] = image
            hashes[item.image_id] = phash_bits(_downscale_for_screening(image))
        except Exception:
            continue
    for i, item_a in enumerate(embedded):
        if item_a.image_id in drop or item_a.image_id not in hashes:
            continue
        for item_b in embedded[i + 1 :]:
            if item_b.image_id in drop or item_b.page != item_a.page or item_b.image_id not in hashes:
                continue
            size_ratio = min(item_a.width * item_a.height, item_b.width * item_b.height) / max(
                1, max(item_a.width * item_a.height, item_b.width * item_b.height)
            )
            if size_ratio < 0.92:
                continue
            if item_a.sha256 == item_b.sha256 or (
                hamming(hashes[item_a.image_id], hashes[item_b.image_id]) <= NEAR_EXACT_PHASH
                and ssim_score(gray_array(images[item_a.image_id]), gray_array(images[item_b.image_id])) >= 0.95
            ):
                smaller = item_a if item_a.width * item_a.height < item_b.width * item_b.height else item_b
                drop.add(smaller.image_id)
    if not drop:
        return filtered
    drop_parents = set(drop)
    return [item for item in filtered if item.image_id not in drop and item.parent_id not in drop_parents]


def _feature_descriptors(feat: dict[str, Any] | None) -> np.ndarray | None:
    if not feat or feat.get("descriptors") is None:
        return None
    desc = np.asarray(feat["descriptors"])
    if desc.ndim != 2 or desc.shape[0] < 8:
        return None
    return desc


def descriptor_vote_pairs(
    feature_items: list[ExtractedImage],
    cache: dict[str, Any],
    *,
    key: str = "feat",
    query_key: str | None = None,
) -> dict[tuple[str, str], int]:
    """Retrieve candidate pairs from a global descriptor index, bypassing pHash."""
    votes: dict[tuple[str, str], int] = {}
    packed: list[np.ndarray] = []
    owners: list[int] = []
    usable: list[int] = []
    query_key = query_key or key
    for idx, item in enumerate(feature_items):
        desc = _feature_descriptors(cache.get(item.image_id, {}).get(key))
        query = _feature_descriptors(cache.get(item.image_id, {}).get(query_key))
        if desc is None or query is None:
            continue
        packed.append(desc)
        owners.extend([idx] * int(desc.shape[0]))
        usable.append(idx)
    if len(usable) < 2 or not packed:
        return votes
    stacked = np.vstack(packed)
    owner_arr = np.asarray(owners, dtype=np.int32)
    float_desc = stacked.dtype != np.uint8
    matcher = None
    if HAS_CV2 and float_desc and stacked.shape[0] >= 16:
        try:
            matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
            matcher.add([stacked.astype(np.float32)])
            matcher.train()
        except cv2.error:
            matcher = None
    for idx in usable:
        item = feature_items[idx]
        desc = _feature_descriptors(cache[item.image_id].get(query_key))
        if desc is None:
            continue
        local: dict[int, int] = {}
        if matcher is not None:
            try:
                neigh = matcher.knnMatch(desc.astype(np.float32), k=min(5, stacked.shape[0]))
            except cv2.error:
                neigh = []
            for group in neigh:
                chosen = None
                second = None
                for match in group:
                    owner = int(owner_arr[int(match.trainIdx)])
                    if owner == idx:
                        continue
                    if chosen is None:
                        chosen = match
                    elif int(owner_arr[int(match.trainIdx)]) != int(owner_arr[int(chosen.trainIdx)]):
                        second = match
                        break
                    elif second is None:
                        second = match
                if chosen is None:
                    continue
                if second is not None and chosen.distance >= DESCRIPTOR_VOTE_RATIO * max(second.distance, 1e-6):
                    continue
                owner = int(owner_arr[int(chosen.trainIdx)])
                local[owner] = local.get(owner, 0) + 1
        else:
            # Small papers or binary descriptors: vote with batched L2 / Hamming against other panels.
            for other_idx in usable:
                if other_idx == idx:
                    continue
                other = _feature_descriptors(cache[feature_items[other_idx].image_id].get(key))
                if other is None:
                    continue
                if float_desc:
                    # RootSIFT vectors are L2-normalized; cosine distance is 1 - dot.
                    sim = desc.astype(np.float32) @ other.astype(np.float32).T
                    best = sim.max(axis=1)
                    local[other_idx] = int((best >= 0.72).sum())
                elif HAS_CV2:
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
                    pairs = bf.knnMatch(desc, other, k=2)
                    good = 0
                    for pair in pairs:
                        if len(pair) < 2:
                            continue
                        if pair[0].distance < 0.80 * pair[1].distance:
                            good += 1
                    local[other_idx] = good
        for other_idx, count in local.items():
            if count < DESCRIPTOR_VOTE_MIN:
                continue
            a_id = feature_items[min(idx, other_idx)].image_id
            b_id = feature_items[max(idx, other_idx)].image_id
            votes[(a_id, b_id)] = max(votes.get((a_id, b_id), 0), count)
    return votes


def analyze_images(
    images: Iterable[ExtractedImage],
    out_dir: str | Path,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    compare_dir = ensure_dir(out_dir / "comparisons")
    overlay_dir = ensure_dir(out_dir / "overlays")
    ela_dir = ensure_dir(out_dir / "ela")
    items = deduplicate_extracted_images(list(images))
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
        kind = region_kind(image)
        cache[item.image_id] = {
            "image": image,
            "hashes": hash_bundle(image),
            "kind": kind,
            "modality": modality_kind(image),
        }
        informative.append(item)
    promising_pairs = 0
    compared_pairs = 0
    for i, item_a in enumerate(informative):
        for item_b in informative[i + 1 :]:
            compared_pairs += 1
            if pair_is_parent_child(item_a, item_b):
                continue
            if cache[item_a.image_id]["kind"] == "chart_or_label" or cache[item_b.image_id]["kind"] == "chart_or_label":
                continue
            if cache[item_a.image_id].get("modality") == "statistical_plot" or cache[item_b.image_id].get("modality") == "statistical_plot":
                continue
            if min(cache[item_a.image_id]["image"].size) < 80 or min(cache[item_b.image_id]["image"].size) < 80:
                continue
            hashes = min_hash_distance(cache[item_a.image_id]["hashes"], cache[item_b.image_id]["hashes"])
            exact = item_a.sha256 == item_b.sha256
            # Hash/SSIM handles near-duplicates; local features handle crops, overlaps, and flips.
            if not exact and hashes["phash"] > PHASH_PREFILTER and hashes["dhash"] > DHASH_PREFILTER:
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
            overlay_path = overlay_dir / f"{item_a.image_id}__{item_b.image_id}_diff.png"
            overlay = save_difference_overlay(
                cache[item_a.image_id]["image"],
                cache[item_b.image_id]["image"],
                overlay_path,
                transform=pair.get("best_transform"),
            )
            pair = maybe_downrank_zoomed_inset(pair, item_a, item_b, overlay)
            pair["difference_overlay_path"] = str(overlay_path)
            reuse_pairs.append(pair)
            artifacts.append(str(sheet))
            artifacts.append(str(overlay_path))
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
                    artifacts=[str(sheet), str(overlay_path), str(item_a.path), str(item_b.path)],
                )
            )

    # Local-feature pass catches partial overlaps and flipped panels that hashes miss.
    feature_items = []
    if HAS_CV2:
        for item in informative:
            image = cache[item.image_id]["image"]
            kind = cache[item.image_id]["kind"]
            if kind == "chart_or_label" or cache[item.image_id].get("modality") == "statistical_plot" or min(image.size) < 80:
                continue
            if item.source == "page_render":
                continue
            # Prefer split panels; whole composites are matched only when splitting failed.
            has_panels = any(other.parent_id == item.image_id for other in informative)
            if item.source != "panel" and has_panels:
                continue
            cache[item.image_id]["feat"] = extract_local_features(image)
            cache[item.image_id]["thumb"] = gray_thumb_vector(image)
            feature_items.append(item)
    already = {(p["image_a"], p["image_b"]) for p in reuse_pairs} | {(p["image_b"], p["image_a"]) for p in reuse_pairs}
    candidate_pairs: list[tuple[ExtractedImage, ExtractedImage]] = []
    vote_map: dict[tuple[str, str], int] = {}
    vote_map = descriptor_vote_pairs(feature_items, cache, key="feat") if HAS_CV2 else {}
    # Modest panel counts can also query flipped descriptors so rotated/flipped crops are retrieved.
    if HAS_CV2 and 2 <= len(feature_items) <= 48:
        for item in feature_items:
            image = cache[item.image_id]["image"]
            cache[item.image_id]["feat_h"] = extract_local_features(ImageOps.mirror(image))
            cache[item.image_id]["feat_v"] = extract_local_features(ImageOps.flip(image))
        for key in ("feat_h", "feat_v"):
            # Query unflipped descriptors against a flipped gallery to retrieve mirrored crops.
            for pair_ids, count in descriptor_vote_pairs(feature_items, cache, key=key, query_key="feat").items():
                vote_map[pair_ids] = max(vote_map.get(pair_ids, 0), count)
    elif HAS_CV2:
        # Larger papers: extract flips only for panels that already have identity votes.
        voted_ids = {image_id for pair in vote_map for image_id in pair}
        for item in feature_items:
            if item.image_id not in voted_ids:
                continue
            image = cache[item.image_id]["image"]
            cache[item.image_id]["feat_h"] = extract_local_features(ImageOps.mirror(image))
            cache[item.image_id]["feat_v"] = extract_local_features(ImageOps.flip(image))
    by_id = {item.image_id: item for item in feature_items}
    seen_pairs: set[tuple[str, str]] = set()
    for (id_a, id_b), _votes in sorted(vote_map.items(), key=lambda kv: kv[1], reverse=True):
        item_a = by_id.get(id_a)
        item_b = by_id.get(id_b)
        if item_a is None or item_b is None:
            continue
        if pair_is_parent_child(item_a, item_b):
            continue
        ordered = (item_a.image_id, item_b.image_id)
        if ordered in already or (ordered[1], ordered[0]) in already or ordered in seen_pairs:
            continue
        image_a = cache[item_a.image_id]["image"]
        image_b = cache[item_b.image_id]["image"]
        if not appearance_compatible(
            image_a,
            image_b,
            cache[item_a.image_id]["kind"],
            cache[item_b.image_id]["kind"],
        ):
            continue
        seen_pairs.add(ordered)
        candidate_pairs.append((item_a, item_b))
    # Keep a cheap sibling-panel fallback when descriptor votes are sparse.
    for i, item_a in enumerate(feature_items):
        for item_b in feature_items[i + 1 :]:
            if pair_is_parent_child(item_a, item_b):
                continue
            ordered = (item_a.image_id, item_b.image_id)
            if ordered in already or (ordered[1], ordered[0]) in already or ordered in seen_pairs:
                continue
            same_parent = bool(item_a.parent_id) and item_a.parent_id == item_b.parent_id
            if not same_parent:
                continue
            image_a = cache[item_a.image_id]["image"]
            image_b = cache[item_b.image_id]["image"]
            gray = gray_thumb_correlation(
                image_a,
                image_b,
                cache[item_a.image_id].get("thumb"),
                (
                    cache[item_b.image_id]["thumb"],
                    gray_thumb_vector(ImageOps.mirror(image_b)),
                    gray_thumb_vector(ImageOps.flip(image_b)),
                ),
            )
            if gray < 0.22:
                continue
            if not appearance_compatible(
                image_a,
                image_b,
                cache[item_a.image_id]["kind"],
                cache[item_b.image_id]["kind"],
            ):
                continue
            seen_pairs.add(ordered)
            candidate_pairs.append((item_a, item_b))

    def _match_candidate(pair_items: tuple[ExtractedImage, ExtractedImage]) -> tuple[ExtractedImage, ExtractedImage, dict[str, Any] | None]:
        item_a, item_b = pair_items
        match = feature_overlap_match(
            cache[item_a.image_id]["image"],
            cache[item_b.image_id]["image"],
            cache[item_a.image_id],
            cache[item_b.image_id],
        )
        return item_a, item_b, match

    workers = min(4, max(1, os.cpu_count() or 1))
    if HAS_CV2 and workers > 1 and len(candidate_pairs) > 8:
        previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                matched = list(pool.map(_match_candidate, candidate_pairs))
        finally:
            cv2.setNumThreads(previous_threads)
    else:
        matched = [_match_candidate(pair_items) for pair_items in candidate_pairs]

    for item_a, item_b, match in matched:
        if not match:
            continue
        kind = "flipped_partial_overlap" if match["transform"] != "identity" else "local_feature_overlap"
        same_page = item_a.page == item_b.page
        same_parent = bool(item_a.parent_id) and item_a.parent_id == item_b.parent_id
        severity = "high" if match["inliers"] >= 24 else "medium"
        # Within-page spatial H&E / sibling tiles are review candidates, not automatic high-confidence reuse.
        if same_page and same_parent and severity == "high":
            severity = "medium"
        pair = {
            "image_a": item_a.image_id,
            "image_b": item_b.image_id,
            "page_a": item_a.page,
            "page_b": item_b.page,
            "kind": kind,
            "severity": severity,
            "feature_match": match,
            "descriptor_votes": vote_map.get((item_a.image_id, item_b.image_id))
            or vote_map.get((item_b.image_id, item_a.image_id)),
            "note": "Candidate local-feature overlap/flip; visual inspection required.",
        }
        sheet = compare_dir / f"{item_a.image_id}__{item_b.image_id}.png"
        save_comparison_sheet(
            cache[item_a.image_id]["image"],
            cache[item_b.image_id]["image"],
            sheet,
            title=f"{item_a.image_id} vs {item_b.image_id} | {kind} | inliers {match['inliers']}",
            bbox_a=match.get("bbox_a"),
            bbox_b=match.get("bbox_b"),
            points_a=match.get("points_a"),
            points_b=match.get("points_b"),
        )
        pair["comparison_sheet"] = str(sheet)
        overlay_path = overlay_dir / f"{item_a.image_id}__{item_b.image_id}_diff.png"
        overlay = save_difference_overlay(
            cache[item_a.image_id]["image"],
            cache[item_b.image_id]["image"],
            overlay_path,
            transform=match.get("transform"),
            points_a=match.get("points_a"),
            points_b=match.get("points_b"),
        )
        pair = maybe_downrank_zoomed_inset(pair, item_a, item_b, overlay)
        pair["difference_overlay_path"] = str(overlay_path)
        reuse_pairs.append(pair)
        artifacts.append(str(sheet))
        artifacts.append(str(overlay_path))
        findings.append(
            finding(
                finding_id=f"reuse-{len(reuse_pairs)}",
                dimension=1,
                finding_type="image_reuse",
                severity=pair["severity"],
                summary=(
                    f"Candidate local-feature overlap between {item_a.image_id} and {item_b.image_id} "
                    f"({pair['kind']}; inliers {pair['feature_match']['inliers']}, transform {pair['feature_match']['transform']})."
                ),
                location=f"page {item_a.page} / page {item_b.page}",
                evidence=pair,
                artifacts=[str(sheet), str(overlay_path), str(item_a.path), str(item_b.path)],
            )
        )

    for item in informative:
        image = cache[item.image_id]["image"]
        kind = cache[item.image_id].get("kind") or region_kind(image)
        cache[item.image_id]["kind"] = kind
        # ELA on charts, labels, fluorescence rings, and multi-panel composites is noisy.
        if item.source in {"embedded", "page_render"}:
            continue
        if cache[item.image_id].get("modality") == "statistical_plot" or not ela_region_ok(image):
            continue
        # Tiny fragments create unstable ELA spikes.
        if min(image.size) < 120:
            continue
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
            "descriptor_candidate_pairs": len(candidate_pairs) if HAS_CV2 else 0,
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
    image_paths: Iterable[str | Path] | None = None,
) -> dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    if image_paths:
        images, warnings = extract_image_files(image_paths, out_dir, min_side=min_side)
        if not images:
            images, pdf_warnings = extract_pdf_images(
                pdf_path,
                out_dir,
                render_pages=render_pages,
                min_side=min_side,
            )
            warnings.extend(pdf_warnings)
            warnings.append("MinerU images were unusable; fell back to PDF image extraction.")
    else:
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
