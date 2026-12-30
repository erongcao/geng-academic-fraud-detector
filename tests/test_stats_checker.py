from __future__ import annotations

from pathlib import Path

from numeric_checks import (
    compare_numeric_series,
    grimmer_consistent,
    load_source_data,
    table1_checks,
)
from stats_checker import (
    analyze_inputs,
    analyze_text,
    constant_column_differences,
    grim_consistent,
    last_digits,
    recompute_p,
    trailing_digit_test,
)


def test_grim_inconsistency_and_consistency() -> None:
    bad = grim_consistent(1.23, 10, 2, "1.23")
    good = grim_consistent(1.20, 10, 2, "1.20")
    assert bad["consistent"] is False
    assert good["consistent"] is True


def test_statcheck_detects_p_mismatch() -> None:
    computed = recompute_p("t", 2.10, 20)
    assert 0.04 < computed < 0.06
    text = "The contrast was significant, t(20) = 2.10, p = 0.001."
    result = analyze_text(text)
    types = {f["type"] for f in result["findings"]}
    assert "p_value_mismatch" in types
    mismatch = next(f for f in result["findings"] if f["type"] == "p_value_mismatch")
    assert mismatch["evidence"]["computed_p"] > 0.04
    assert mismatch["screening_flag"] is True


def test_constant_column_differences() -> None:
    table = [
        [10.1, 11.1, 4.0],
        [12.4, 13.4, 5.5],
        [9.8, 10.8, 3.2],
        [11.0, 12.0, 8.1],
    ]
    flags = constant_column_differences(table)
    assert any(f.get("difference") == 1.0 or abs(f.get("difference", 0) + 1.0) < 1e-9 for f in flags)
    result = analyze_text("placeholder", table=table)
    assert any(f["type"] == "constant_difference" for f in result["findings"])


def test_last_digit_anomaly() -> None:
    tokens = [f"{i}.0" for i in range(1, 31)]
    digits = last_digits([], tokens)
    check = trailing_digit_test(digits)
    assert check["applicable"] is True
    assert check["flagged"] is True
    text = "Values: " + " ".join(tokens)
    result = analyze_text(text)
    assert any(f["type"] == "trailing_digit_anomaly" for f in result["findings"])


def test_threshold_p_values_are_not_cluster_flags() -> None:
    text = " ".join(["*P < 0.05."] * 8)
    result = analyze_text(text)
    assert not any(f["type"] == "p_value_clustering" for f in result["findings"])


def test_integer_pdf_noise_does_not_trigger_trailing_digits() -> None:
    text = "Pages 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 years 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023"
    result = analyze_text(text)
    assert not any(f["type"] == "trailing_digit_anomaly" for f in result["findings"])


def test_doi_prefixes_do_not_trigger_trailing_digits() -> None:
    text = " ".join(["https://doi.org/10.1371/journal.pone.0313446"] * 26)
    result = analyze_text(text)
    assert not any(f["type"] == "trailing_digit_anomaly" for f in result["findings"])


def test_csv_and_grim_from_text(tmp_path: Path) -> None:
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,b\n1.0,2.0\n3.0,4.0\n5.0,6.0\n7.0,8.0\n", encoding="utf-8")
    text = "Mean 1.23, n = 10. The score was 1.23 ± 0.2, n = 10."
    result = analyze_inputs(text=text, csv_path=csv_path, out_dir=tmp_path)
    types = {f["type"] for f in result["findings"]}
    assert "grim_inconsistency" in types
    assert (tmp_path / "stats_checker.json").exists()


def test_grimmer_accepts_real_integer_sd_and_rejects_impossible_sd() -> None:
    values = [3, 4, 5, 6, 7, 4, 5, 6]
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
    good = grimmer_consistent(round(mean, 2), round(sd, 2), n, 2, 2)
    bad = grimmer_consistent(round(mean, 2), 0.11, n, 2, 2)
    assert good["consistent"] is True
    assert bad["consistent"] is False
    text = f"Score {mean:.2f} ± 0.11, n = {n}."
    result = analyze_text(text)
    assert any(f["type"] == "grimmer_inconsistency" for f in result["findings"])


def test_source_data_detects_identical_and_reordered_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        "fig1_control,fig4_control,fig1_shuffled,other\n"
        "74,74,58,11\n"
        "73,73,74,12\n"
        "55,55,73,13\n"
        "74,74,55,14\n"
        "58,58,74,15\n"
        "58,58,58,16\n",
        encoding="utf-8",
    )
    columns = load_source_data([csv_path])
    flags = compare_numeric_series(columns)
    kinds = {flag["kind"] for flag in flags}
    assert "identical_sequence" in kinds
    assert "reordered_identical_sequence" in kinds
    result = analyze_inputs(source_data=[csv_path], out_dir=tmp_path / "stats")
    result_kinds = {f["type"] for f in result["findings"]}
    assert "identical_sequence" in result_kinds
    assert "reordered_identical_sequence" in result_kinds


def test_table1_percent_and_count_consistency() -> None:
    good = "Group n = 50\nMale 20 (40%)\nFemale 30 (60%)\n"
    bad = "Group n = 50\nMale 20 (55%)\nFemale 20 (40%)\n"
    assert table1_checks(good) == []
    bad_flags = table1_checks(bad)
    kinds = {flag["kind"] for flag in bad_flags}
    assert "percent_count_mismatch" in kinds
    assert "subgroup_count_mismatch" in kinds
    result = analyze_text(bad)
    assert any(f["type"] in {"percent_count_mismatch", "subgroup_count_mismatch"} for f in result["findings"])


def test_markdown_table_identical_columns() -> None:
    text = """
| a | b | c |
| --- | --- | --- |
| 1 | 1 | 9 |
| 2 | 2 | 8 |
| 3 | 3 | 7 |
| 4 | 4 | 6 |
| 5 | 5 | 5 |
"""
    result = analyze_text(text)
    assert any(f["type"] == "identical_sequence" for f in result["findings"])
