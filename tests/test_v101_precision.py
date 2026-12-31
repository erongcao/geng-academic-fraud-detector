from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from image_forensics import (
    appearance_compatible,
    ela_region_ok,
    immunofluorescence_channel_split,
    is_statistical_plot,
    region_kind,
)
from lit_checker import clean_glued_doi, parse_identifiers
from numeric_checks import compare_numeric_series, strip_back_matter, table1_checks, trailing_digit_distribution
from stats_checker import analyze_text, grim_sample_applicable, parse_means
from tests.synth import channel_panel, save_png, textured_image


def test_glued_doi_correspondence_is_cleaned() -> None:
    glued = "10.1038/s41467-024-53104-9.Correspondence"
    assert clean_glued_doi(glued) == "10.1038/s41467-024-53104-9"
    text = (
        "Article https://doi.org/10.1038/s41467-024-53104-9\n"
        "https://doi.org/10.1038/s41467-024-53104-9.Correspondence and requests for materials\n"
        "See also 10.1016/j.jhep.2022.06.014.\n"
        "https://doi.org/10.1038/s41467-024-53104-9.Published online\n"
    )
    parsed = parse_identifiers(text)
    assert "10.1038/s41467-024-53104-9" in parsed["dois"]
    assert all("Correspondence" not in doi and "Published" not in doi for doi in parsed["dois"])
    assert parsed["dois"][0] == "10.1038/s41467-024-53104-9"


def test_table1_ignores_reference_page_ranges_and_years() -> None:
    text = (
        "Table 1 Baseline characteristics\n"
        "Group n = 50\n"
        "Male 20 (40%)\n"
        "Female 30 (60%)\n"
        "References\n"
        "1. enterol. Hepatol. 17, 93–110 (2020).\n"
        "2. review. J. Hepatol. 56, 1181–1188 (2012).\n"
        "3. 306–315 (2020).\n"
    )
    assert "93–110" not in strip_back_matter(text)
    flags = table1_checks(text)
    assert flags == []
    bad = "Group n = 50\nMale 20 (55%)\nFemale 20 (40%)\n"
    kinds = {flag["kind"] for flag in table1_checks(bad)}
    assert "percent_count_mismatch" in kinds
    # Years and page ranges must never be treated as n (%), even without a References heading.
    noisy = "Cited as 93–110 (2020) and 1181–1188 (2012) with n = 50 leftover."
    assert table1_checks(noisy) == []


def test_grim_skips_continuous_units_and_tiny_or_glued_n() -> None:
    clinical = (
        "TBIL (n = 3, 5.6 ± 2.1 μmol/L), DBIL (n = 3, 2.5 ± 0.90 μmol/L). "
        "TBIL (n = 4, 14.2 ± 7.7 μmol/L). "
        "DBIL (n = 9, 3.7 ± 1.7 μmol/L), IgG (n = 1,1837.0 mg/dL)."
    )
    result = analyze_text(clinical)
    types = {f["type"] for f in result["findings"]}
    assert "grim_inconsistency" not in types
    assert "grimmer_inconsistency" not in types
    assert grim_sample_applicable(3, "5.6 ± 2.1 μmol/L") is False
    assert grim_sample_applicable(1, "3.7 ± 1.7", "IgG (n = 1,1837.0 mg/dL)") is False
    likert = "Score 1.23 ± 0.40, n = 10."
    likert_result = analyze_text(likert)
    assert any(f["type"] == "grim_inconsistency" for f in likert_result["findings"])
    parsed = parse_means("Mean 2.50 ± 0.4, n = 12")
    assert parsed[0]["n"] == 12


def test_trailing_digit_requires_effect_size_but_keeps_digit_five_spikes() -> None:
    # Virtually uniform large-N sample: 12% top digit should not flag.
    digits = ([0] * 12 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10 + [5] * 10 + [6] * 10 + [7] * 10 + [8] * 9 + [9] * 9) * 80
    mild = trailing_digit_distribution(digits)
    assert mild["applicable"] is True
    assert mild["top_share"] < 0.18
    assert mild["flagged"] is False
    # Wang Ping-like digit-5 spike: 116/486 ≈ 23.9% and 462/1363 ≈ 33.9%.
    spike_small = [5] * 116 + [d for d in range(10) if d != 5] * 41 + [0] * 1
    spike_small = spike_small[:486]
    while len(spike_small) < 486:
        spike_small.append(1)
    # Force exactly 116 fives if the filler changed the count.
    spike_small = [5] * 116 + [((i % 9) + (0 if i % 9 < 5 else 1)) for i in range(370)]
    check_small = trailing_digit_distribution(spike_small)
    assert check_small["digit5_count"] == 116
    assert check_small["flagged"] is True
    spike_large = [5] * 462 + [i % 10 for i in range(1363 - 462)]
    # Avoid inflating digit 5 via the filler.
    spike_large = [5] * 462 + [0, 1, 2, 3, 4, 6, 7, 8, 9] * 100
    spike_large = spike_large[:1363]
    check_large = trailing_digit_distribution(spike_large)
    assert check_large["digit5_share"] >= 0.30
    assert check_large["flagged"] is True


def test_stat_columns_and_self_split_are_filtered_but_score_reuse_is_kept(tmp_path: Path) -> None:
    p_a = [0.00123456789, 0.00456789123, 0.00011222333, 0.02000011122, 0.03333000011, 0.04111000022]
    p_b = [0.00123456780, 0.00456789120, 0.00011222330, 0.02000011120, 0.03333000010, 0.04111000020]
    scores = [0.11, 0.42, 0.18, 0.77, 0.35, 0.64, 0.29, 0.51]
    path = tmp_path / "source.csv"
    path.write_text(
        "p_val,p_val_adj,Inflammatory score,Cytokine score\n"
        + "\n".join(
            f"{p_a[i % 6]},{p_b[i % 6]},{scores[i % 8]},{scores[i % 8]}"
            for i in range(44)
        )
        + "\n",
        encoding="utf-8",
    )
    from numeric_checks import load_source_data

    flags = compare_numeric_series(load_source_data([path]))
    near_stat = [
        flag
        for flag in flags
        if flag["kind"] == "near_identical_sequence"
        and ("p_val" in flag["series_a"] or "p_val" in flag["series_b"])
    ]
    assert near_stat == []
    self_split = [
        flag
        for flag in flags
        if flag["kind"] == "templated_decimal_sequence" and flag["series_a"] == flag["series_b"]
    ]
    assert self_split == []
    kept = [
        flag
        for flag in flags
        if flag["kind"] == "identical_sequence"
        and "Inflammatory score" in flag["series_a"] + flag["series_b"]
        and "Cytokine score" in flag["series_a"] + flag["series_b"]
    ]
    assert kept
    assert kept[0]["n_a"] == 44


def _umap_like(seed: int = 3) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (220, 200), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    colors = [(220, 40, 70), (40, 90, 200), (40, 170, 90), (230, 160, 40)]
    for _ in range(180):
        x = int(rng.integers(18, 200))
        y = int(rng.integers(18, 180))
        color = colors[int(rng.integers(0, len(colors)))]
        draw.ellipse((x, y, x + 3, y + 3), fill=color)
    return image


def _merge_from_channels(blue: Image.Image, red: Image.Image, green: Image.Image) -> Image.Image:
    b = np.asarray(blue.convert("RGB"), dtype=np.uint16)
    r = np.asarray(red.convert("RGB"), dtype=np.uint16)
    g = np.asarray(green.convert("RGB"), dtype=np.uint16)
    merged = np.clip(b + r + g, 0, 255).astype(np.uint8)
    return Image.fromarray(merged, mode="RGB")


def test_umap_plots_are_excluded_from_ela_and_reuse(tmp_path: Path) -> None:
    plot_a = _umap_like(1)
    plot_b = _umap_like(2)
    assert is_statistical_plot(plot_a) is True
    assert region_kind(plot_a) == "chart_or_label"
    assert ela_region_ok(plot_a) is False
    from image_forensics import ExtractedImage, analyze_images, sha256_pixels

    path_a = save_png(plot_a, tmp_path / "umap_a.png")
    path_b = save_png(plot_b, tmp_path / "umap_b.png")
    items = [
        ExtractedImage("umap_a", path_a, 1, "panel", plot_a.size[0], plot_a.size[1], sha256_pixels(plot_a)),
        ExtractedImage("umap_b", path_b, 1, "panel", plot_b.size[0], plot_b.size[1], sha256_pixels(plot_b)),
    ]
    result = analyze_images(items, tmp_path / "umap_out")
    assert result["metrics"]["splice_candidates"] == 0
    assert result["metrics"]["reuse_candidates"] == 0
    # Continuous-tone reuse must still be detected.
    photo = textured_image(seed=9, size=(160, 160))
    assert region_kind(photo) == "continuous"


def test_multichannel_immunofluorescence_splits_are_not_reuse() -> None:
    blue = channel_panel(channel="blue")
    red = channel_panel(channel="red")
    green = channel_panel(channel="green")
    merge = _merge_from_channels(blue, red, green)
    assert immunofluorescence_channel_split(blue, merge) is True
    assert appearance_compatible(blue, merge) is False
    assert immunofluorescence_channel_split(red, green) is True
    assert appearance_compatible(red, green) is False
    # The same single channel against itself remains comparable.
    assert immunofluorescence_channel_split(blue, blue.copy()) is False
