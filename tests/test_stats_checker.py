from __future__ import annotations

from pathlib import Path

from numeric_checks import (
    compare_numeric_series,
    grimmer_consistent,
    load_source_data,
    source_trailing_digit_checks,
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


def _write_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    import openpyxl

    workbook = openpyxl.Workbook()
    first = True
    for title, rows in sheets.items():
        sheet = workbook.active if first else workbook.create_sheet(title)
        if first:
            sheet.title = title
            first = False
        for row in rows:
            sheet.append(row)
    workbook.save(path)
    workbook.close()
    return path


def test_unequal_length_constant_difference(tmp_path: Path) -> None:
    shorter = [0.45, 0.60, 0.90, 1.20, 0.90, 2.40, 2.60, 2.80]
    longer = [0.15, 0.30, 0.60, 0.90, 0.60, 2.10, 2.30, 2.50, 0.9998]
    path = _write_xlsx(
        tmp_path / "unequal.xlsx",
        {
            "Fig4": [
                ["group_a", "group_b"],
                *[[shorter[i], longer[i]] for i in range(len(shorter))],
                [None, longer[-1]],
            ]
        },
    )
    columns = load_source_data([path])
    flags = compare_numeric_series(columns)
    matches = [
        flag
        for flag in flags
        if flag["kind"] == "constant_difference" and abs(abs(flag.get("difference", 0)) - 0.3) < 1e-9
    ]
    assert matches
    assert any(flag.get("unequal_length") for flag in matches)
    result = analyze_inputs(source_data=[path], out_dir=tmp_path / "stats")
    assert any(f["type"] == "constant_difference" for f in result["findings"])


def test_templated_decimal_sequence_across_groups(tmp_path: Path) -> None:
    left = [0.29, 1.33, 3.14, 1.04, 2.34, 2.903, 2.30, 1.71]
    right = [2.29, 2.33, 2.14, 2.04, 1.34, 0.903, 1.90, 2.71]
    path = tmp_path / "templated.csv"
    lines = ["left,right"] + [f"{a},{b}" for a, b in zip(left, right)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    flags = compare_numeric_series(load_source_data([path]))
    assert any(flag["kind"] == "templated_decimal_sequence" for flag in flags)
    result = analyze_inputs(source_data=[path], out_dir=tmp_path / "stats")
    assert any(f["type"] == "templated_decimal_sequence" for f in result["findings"])


def test_rounded_half_decimals_do_not_trigger_templated_check(tmp_path: Path) -> None:
    path = tmp_path / "rounded.csv"
    path.write_text(
        "a,b\n1.50,8.50\n2.00,9.00\n3.50,4.50\n4.00,5.00\n5.50,6.50\n6.00,7.00\n7.50,1.00\n",
        encoding="utf-8",
    )
    flags = compare_numeric_series(load_source_data([path]))
    assert not any(flag["kind"] == "templated_decimal_sequence" for flag in flags)


def test_source_data_trailing_digit_five_anomaly(tmp_path: Path) -> None:
    rows = [["measurement"]]
    values = []
    for i in range(40):
        values.append(1.15 + 0.1 * (i % 3))
    for value in values:
        rows.append([f"{value:.2f}"])
    path = tmp_path / "digits.csv"
    path.write_text("\n".join(f"{row[0]}" for row in rows) + "\n", encoding="utf-8")
    columns = load_source_data([path])
    checks = source_trailing_digit_checks(columns)
    flagged = [check for check in checks if check.get("flagged")]
    assert flagged
    assert any(check["digit5_count"] >= 30 for check in flagged)
    result = analyze_inputs(source_data=[path], out_dir=tmp_path / "stats")
    digit_flags = [f for f in result["findings"] if f["type"] == "trailing_digit_anomaly"]
    assert digit_flags
    evidence = digit_flags[0]["evidence"]
    assert evidence["digit5_count"] >= 30
    assert evidence["n"] >= 30


def _write_sparse_xlsx(path: Path) -> Path:
    """Write a tiny workbook whose sheet XML declares a 16,384-column span."""
    import zipfile

    sheet = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:XFD5"/>
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>gene</t></is></c><c r="B1" t="inlineStr"><is><t>meas_a</t></is></c><c r="C1" t="inlineStr"><is><t>meas_b</t></is></c></row>
    <row r="2"><c r="A2" t="inlineStr"><is><t>g1</t></is></c><c r="B2"><v>1.23</v></c><c r="C2"><v>4.56</v></c></row>
    <row r="3"><c r="A3" t="inlineStr"><is><t>g2</t></is></c><c r="B3"><v>1.29</v></c><c r="C3"><v>4.33</v></c></row>
    <row r="4"><c r="A4" t="inlineStr"><is><t>g3</t></is></c><c r="B4"><v>1.41</v></c><c r="C4"><v>4.18</v></c></row>
    <row r="5"><c r="A5" t="inlineStr"><is><t>g4</t></is></c><c r="B5"><v>1.55</v></c><c r="C5"><v>4.07</v></c></row>
  </sheetData>
</worksheet>
"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="sparse" sheetId="1" r:id="rId1"/></sheets>
</workbook>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>
"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>
"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
    return path


def test_fast_xml_reader_ignores_sparse_empty_columns(tmp_path: Path) -> None:
    import time

    from xlsx_fast import read_xlsx_sheets

    path = _write_sparse_xlsx(tmp_path / "sparse.xlsx")
    t0 = time.perf_counter()
    sheets = read_xlsx_sheets(path)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert sheets[0]["name"] == "sparse"
    assert sheets[0]["max_col"] == 3
    assert sheets[0]["populated_cells"] == 15
    columns = load_source_data([path])
    labels = {column["label"] for column in columns}
    assert any("meas_a" in label for label in labels)
    assert any("meas_b" in label for label in labels)


def test_long_column_tier_detects_copy_offset_template_and_digits(tmp_path: Path) -> None:
    import time

    n = 2105
    base = [round(1.10 + 0.01 * (i % 17) + 0.001 * (i % 9), 3) for i in range(n)]
    copy = list(base)
    offset = [round(v + 0.30, 3) for v in base]
    frac_cycle = ["29", "33", "14", "04", "34", "91", "18", "27"]
    templ_a = [float(f"{10 + (i % 7)}.{frac_cycle[i % 8]}") for i in range(n)]
    templ_b = [float(f"{40 + (i % 5)}.{frac_cycle[i % 8]}") for i in range(n)]
    digit5 = [float(f"{1 + (i % 8)}.{i % 9}5") for i in range(n)]
    digit5_b = [float(f"{3 + (i % 6)}.{(i + 2) % 9}5") for i in range(n)]
    digit5_c = [float(f"{5 + (i % 4)}.{(i + 4) % 9}5") for i in range(n)]
    rows = [["copy_a", "copy_b", "offset_b", "templ_a", "templ_b", "digit5", "digit5_b", "digit5_c"]]
    for i in range(n):
        rows.append([base[i], copy[i], offset[i], templ_a[i], templ_b[i], digit5[i], digit5_b[i], digit5_c[i]])
    path = _write_xlsx(tmp_path / "long.xlsx", {"long": rows})
    meta: dict = {}
    t0 = time.perf_counter()
    columns = load_source_data([path], meta=meta)
    flags = compare_numeric_series(columns)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert meta["large_sheets_tiered_screened"]
    assert meta["large_sheets_tiered_screened"][0]["sheet"] == "long"
    kinds = {flag["kind"] for flag in flags}
    assert "identical_sequence" in kinds
    assert "constant_difference" in kinds
    assert any(
        flag["kind"] == "constant_difference" and abs(abs(flag.get("difference", 0)) - 0.3) < 1e-9
        for flag in flags
    )
    assert "templated_decimal_sequence" in kinds
    result = analyze_inputs(source_data=[path], out_dir=tmp_path / "stats")
    assert result["metrics"]["large_sheets_tiered_screened"] == 1
    digit_flags = [f for f in result["findings"] if f["type"] == "trailing_digit_anomaly"]
    assert digit_flags
    assert any(f["evidence"].get("digit5_share", 0) >= 0.20 or f["evidence"].get("top_digit") == 5 for f in digit_flags)


def test_large_sparse_sheet_is_screened_and_indexing_stays_fast(tmp_path: Path) -> None:
    import time

    path = _write_xlsx(
        tmp_path / "ok.xlsx",
        {"ok": [["a", "b"], [1.2, 1.5], [1.3, 1.6], [1.4, 1.7], [1.8, 2.1], [1.9, 2.2]]},
    )
    meta: dict = {}
    t0 = time.perf_counter()
    columns = load_source_data([path], meta=meta)
    flags = compare_numeric_series(columns)
    elapsed = time.perf_counter() - t0
    assert meta.get("skipped_large_sheets") == []
    assert any(col["source"].endswith(":ok") or ":ok:" in col["source"] or col["source"].endswith("ok") for col in columns)
    assert elapsed < 5.0
    many = []
    for i in range(400):
        many.append(
            {
                "source": "synth",
                "label": f"s{i}",
                "values": [float(i), float(i) + 0.17, float(i) + 0.31, float(i) + 0.48, float(i) + 0.62],
                "tokens": [f"{i:.2f}", f"{i + 0.17:.2f}", f"{i + 0.31:.2f}", f"{i + 0.48:.2f}", f"{i + 0.62:.2f}"],
            }
        )
    t1 = time.perf_counter()
    compare_numeric_series(many)
    assert time.perf_counter() - t1 < 3.0
    assert isinstance(flags, list)


def test_integer_step_and_go_columns_are_filtered(tmp_path: Path) -> None:
    path = tmp_path / "noise.csv"
    path.write_text(
        "day,tumor_a,tumor_b,go_rank_a,go_rank_b,meas_a,meas_b\n"
        "1,7,14,1,3,0.45,0.15\n"
        "2,8,15,2,4,0.60,0.30\n"
        "3,9,16,3,5,0.90,0.60\n"
        "4,10,17,4,6,1.20,0.90\n"
        "5,11,18,5,7,1.50,1.20\n"
        "6,12,19,6,8,1.80,1.50\n",
        encoding="utf-8",
    )
    flags = compare_numeric_series(load_source_data([path]))
    noisy = [
        flag
        for flag in flags
        if flag["kind"] == "constant_difference"
        and (
            "day" in flag["series_a"]
            or "day" in flag["series_b"]
            or "tumor_" in flag["series_a"]
            or "go_rank" in flag["series_a"]
        )
    ]
    assert noisy == []
    kept = [
        flag
        for flag in flags
        if flag["kind"] == "constant_difference" and abs(abs(flag.get("difference", 0)) - 0.3) < 1e-9
    ]
    assert kept
    assert flags[0]["kind"] in {"constant_difference", "identical_sequence", "templated_decimal_sequence"}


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
