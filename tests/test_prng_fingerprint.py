from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from analyze_paper import screening_level
from prng_checks import (
    generate_stream,
    screen_source_data_files,
    uniform_noise_fingerprint,
)
from stats_checker import analyze_inputs


BLACKLIGHT_SEED = 20251015
BLACKLIGHT_N = 2399
BLACKLIGHT_GAPS = ((180, 28), (520, 30), (900, 28), (1280, 28), (1700, 28))


def _blacklight_columns() -> dict[str, np.ndarray]:
    rng = np.random.RandomState(BLACKLIGHT_SEED)
    gas_flow = 64 + 0.016 * np.round(8000 * rng.random_sample(BLACKLIGHT_N))
    t_top = np.round(553 + 30 * rng.random_sample(BLACKLIGHT_N), 1)
    t_mid = np.round(548 + 15 * rng.random_sample(BLACKLIGHT_N), 1)
    t_bottom = np.round(538 + 15 * rng.random_sample(BLACKLIGHT_N), 1)
    x_c2h2 = np.round(98.87 + 0.45 * rng.random_sample(BLACKLIGHT_N), 3)
    return {
        "gas_flow": gas_flow,
        "T_top": t_top,
        "T_mid": t_mid,
        "T_bottom": t_bottom,
        "X_C2H2": x_c2h2,
    }


def _write_blacklight_xlsx(path: Path) -> Path:
    columns = _blacklight_columns()
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Supplementary Figure 54"
    headers = ["gas_flow", "T_top", "T_mid", "T_bottom", "X_C2H2"]
    sheet.append(headers)
    blank = set()
    for start, length in BLACKLIGHT_GAPS:
        blank.update(range(start, start + length))
    for idx in range(BLACKLIGHT_N):
        if idx in blank:
            sheet.append([None, None, None, None, None])
            continue
        sheet.append(
            [
                float(columns["gas_flow"][idx]),
                float(columns["T_top"][idx]),
                float(columns["T_mid"][idx]),
                float(columns["T_bottom"][idx]),
                float(columns["X_C2H2"][idx]),
            ]
        )
    workbook.save(path)
    return path


def _write_csv(path: Path, headers: list[str], columns: list[np.ndarray]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in zip(*columns):
            writer.writerow([f"{float(value):.10g}" for value in row])
    return path


def test_blacklight_seed_20251015_recovers_five_columns(tmp_path: Path) -> None:
    path = _write_blacklight_xlsx(tmp_path / "fig_s54.xlsx")
    payload = screen_source_data_files([path], prng_year=2026)
    matches = payload["seed_matches"]
    assert matches, payload
    hit = next(item for item in matches if item["seed"] == BLACKLIGHT_SEED)
    assert hit["generator"] == "numpy_mt19937"
    labels = {col["label"] for col in hit["columns"]}
    assert labels == {"gas_flow", "T_top", "T_mid", "T_bottom", "X_C2H2"}
    for col in hit["columns"]:
        assert col["pearson_r"] >= 0.9999
        assert col["matched_count"] == col["total_count"]
        assert col["total_count"] >= 2200
        assert col["snippet"]
        assert "20251015" in col["snippet"]
    result = analyze_inputs(source_data=[path], prng_year=2026)
    types = {item["type"] for item in result["findings"]}
    assert "prng_seed_match" in types
    finding = next(item for item in result["findings"] if item["type"] == "prng_seed_match")
    assert finding["severity"] == "high"
    assert finding["evidence"]["seed"] == BLACKLIGHT_SEED
    level = screening_level(result["findings"])
    assert level["code"] == "review_strongly"


def test_numpy_pcg64_seed_is_recovered(tmp_path: Path) -> None:
    seed = 20260315
    u = generate_stream("numpy_pcg64", seed, 80)
    values = np.round(12.5 + 7.5 * u, 4)
    path = _write_csv(tmp_path / "pcg64.csv", ["signal"], [values])
    payload = screen_source_data_files([path], prng_year=2026)
    hit = next(item for item in payload["seed_matches"] if item["seed"] == seed)
    assert hit["generator"] == "numpy_pcg64"
    assert hit["columns"][0]["pearson_r"] >= 0.9999


def test_python_random_seed_is_recovered(tmp_path: Path) -> None:
    seed = 12345
    u = generate_stream("python_random", seed, 90)
    values = np.round(3.0 + 4.0 * u, 5)
    path = _write_csv(tmp_path / "py_random.csv", ["trace"], [values])
    payload = screen_source_data_files([path])
    hit = next(item for item in payload["seed_matches"] if item["seed"] == seed)
    assert hit["generator"] == "python_random"
    assert hit["columns"][0]["match_rate"] >= 0.98


def test_normal_and_autocorrelated_series_have_zero_prng_false_positives(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    normal = rng.normal(25.0, 3.5, 160)
    ar = np.zeros(160)
    for i in range(1, 160):
        ar[i] = 0.82 * ar[i - 1] + rng.normal(0.0, 1.0)
    seasonal = 10 + np.sin(np.linspace(0, 18, 160)) + rng.normal(0, 0.25, 160)
    path = _write_csv(tmp_path / "clean.csv", ["normal", "ar1", "seasonal"], [normal, ar, seasonal])
    payload = screen_source_data_files([path], prng_year=2025)
    assert payload["seed_matches"] == []
    result = analyze_inputs(source_data=[path], prng_year=2025)
    assert not any(item["type"] == "prng_seed_match" for item in result["findings"])


def test_layer1_flags_uniform_noise_but_not_normal_series() -> None:
    rng = np.random.default_rng(11)
    uniform = {
        "source": "synth.csv",
        "label": "uniform_draw",
        "values": rng.uniform(4.0, 9.0, 180).tolist(),
    }
    uniform["tokens"] = [f"{v:.5f}" for v in uniform["values"]]
    flagged = uniform_noise_fingerprint(uniform)
    assert flagged["applicable"] is True
    assert flagged["flagged"] is True
    assert -1.35 <= flagged["excess_kurtosis"] <= -1.05
    normal = {
        "source": "synth.csv",
        "label": "normal_draw",
        "values": rng.normal(0.0, 1.0, 180).tolist(),
    }
    normal["tokens"] = [f"{v:.5f}" for v in normal["values"]]
    clean = uniform_noise_fingerprint(normal)
    assert clean["flagged"] is False


def test_uniform_lead_alone_does_not_force_review_strongly(tmp_path: Path) -> None:
    rng = np.random.default_rng(424242)
    values = rng.uniform(100.0, 140.0, 160)
    path = _write_csv(tmp_path / "uniform.csv", ["assay"], [values])
    result = analyze_inputs(source_data=[path])
    types = {item["type"] for item in result["findings"]}
    assert "prng_seed_match" not in types
    assert "synthetic_uniform_noise" in types
    finding = next(item for item in result["findings"] if item["type"] == "synthetic_uniform_noise")
    assert finding["severity"] in {"low", "medium"}
    level = screening_level(result["findings"])
    assert level["code"] != "review_strongly"


def test_integer_time_and_short_columns_are_skipped() -> None:
    integers = {
        "source": "s",
        "label": "count",
        "values": list(range(80)),
        "tokens": [str(v) for v in range(80)],
    }
    assert uniform_noise_fingerprint(integers)["flagged"] is False
    short = {
        "source": "s",
        "label": "short",
        "values": np.linspace(1.1, 2.2, 20).tolist(),
        "tokens": [f"{v:.2f}" for v in np.linspace(1.1, 2.2, 20)],
    }
    assert uniform_noise_fingerprint(short)["applicable"] is False
