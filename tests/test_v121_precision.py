from __future__ import annotations

import zipfile
from pathlib import Path

from lit_checker import normalize_doi, parse_identifiers
from numeric_checks import coerce_numeric_token, load_source_data, load_xlsx_columns
from stats_checker import analyze_text, grim_sample_applicable, grimmer_sample_applicable
from xlsx_fast import read_xlsx_sheets


def test_publisher_and_glued_doi_normalization() -> None:
    assert normalize_doi("10.3390/ijms272310823/s1") == "10.3390/ijms272310823"
    assert normalize_doi("10.3390/biom16101437/s1") == "10.3390/biom16101437"
    assert normalize_doi("10.21037/tp-2026-0643/rc") == "10.21037/tp-2026-0643"
    assert normalize_doi("10.21037/tp-2026-0643/prf") == "10.21037/tp-2026-0643"
    assert normalize_doi("10.21037/tp-2026-0643/coif") == "10.21037/tp-2026-0643"
    assert normalize_doi("10.21037/tp-2026-0643/dss") == "10.21037/tp-2026-0643"
    assert normalize_doi("10.7554/eLife.111156.3.sa0") == "10.7554/eLife.111156"
    assert normalize_doi("10.7554/eLife.111156.3.sa1") == "10.7554/eLife.111156"
    assert normalize_doi("10.7554/eLife.111156.3") == "10.7554/eLife.111156"
    assert normalize_doi("10.1172/JCI204312.The") == "10.1172/JCI204312"
    assert normalize_doi("10.1172/JCI202399.This") == "10.1172/JCI202399"
    assert normalize_doi("10.1172/JCI204312.In") == "10.1172/JCI204312"
    glued_url = "10.1080/13880209.2026.2668138https://doi.org/10.1080/13880209.2026.2668138"
    assert normalize_doi(glued_url) == "10.1080/13880209.2026.2668138"
    # Existing cleanup stays in place.
    assert normalize_doi("10.1038/s41467-024-53104-9.Correspondence") == "10.1038/s41467-024-53104-9"
    assert normalize_doi("10.5281/zenodo.4849515)") == "10.5281/zenodo.4849515"
    elsevier = "10.1016/S0140-6736(20)30183-5"
    assert normalize_doi(elsevier + ").") == elsevier
    parsed = parse_identifiers(
        "Article DOI 10.1172/JCI204312.The authors thank the reviewers. "
        "Supplement 10.3390/biom16101437/s1. "
        "See 10.1080/13880209.2026.2668138https://example.test/paper."
    )
    assert parsed["dois"][0] == "10.1172/JCI204312"
    assert "10.3390/biom16101437" in parsed["dois"]
    assert "10.1080/13880209.2026.2668138" in parsed["dois"]
    assert all("/s1" not in doi and ".The" not in doi and "https://" not in doi for doi in parsed["dois"])


def _write_minimal_xlsx(path: Path, sheet_xml: str, shared_xml: str | None = None, *, prefixed: bool = False) -> Path:
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Table" sheetId="1" r:id="rId1"/></sheets>
</workbook>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>
"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr(
            "_rels/.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
""",
        )
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        if shared_xml:
            archive.writestr("xl/sharedStrings.xml", shared_xml)
    return path


def test_xlsx_loader_reads_sc28_sc40_like_categorical_tables(tmp_path: Path) -> None:
    shared = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="8" uniqueCount="8">
  <si><t>Patient ID</t></si><si><t>Gene</t></si><si><t>P1</t></si><si><t>STXBP2</t></si>
  <si><t>Forward primer</t></si><si><t>TRIM71</t></si><si><t>F-GGGCTCTCTGGAAGCACTTT</t></si>
  <si><t>c.260T&gt;A; p.(Leu87Gln); missense variant</t></si>
</sst>
"""
    sheet = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>4</v></c></row>
    <row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="s"><v>3</v></c><c r="C2" t="s"><v>6</v></c></row>
    <row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3" t="s"><v>5</v></c><c r="C3" t="s"><v>7</v></c></row>
    <row r="4"><c r="A4" t="inlineStr"><is><t>P4</t></is></c><c r="B4" t="s"><v>3</v></c><c r="C4" t="s"><v>6</v></c></row>
  </sheetData>
</worksheet>
"""
    path = _write_minimal_xlsx(tmp_path / "categorical.xlsx", sheet, shared)
    sheets = read_xlsx_sheets(path)
    assert sheets[0]["populated_cells"] == 12
    assert load_xlsx_columns(path) == []
    assert load_source_data([path]) == []


def test_xlsx_loader_numeric_edge_cases(tmp_path: Path) -> None:
    sheet = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<x:worksheet xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <x:sheetData>
    <x:row r="1">
      <x:c r="A1" t="inlineStr"><x:is><x:t>pct</x:t></x:is></x:c>
      <x:c r="B1" t="inlineStr"><x:is><x:t>comma</x:t></x:is></x:c>
      <x:c r="C1" t="inlineStr"><x:is><x:t>formula</x:t></x:is></x:c>
    </x:row>
    <x:row r="2"><x:c t="inlineStr"><x:is><x:t>11.72%</x:t></x:is></x:c><x:c t="inlineStr"><x:is><x:t>1,234.5</x:t></x:is></x:c><x:c><x:f>A2</x:f><x:v>0.41</x:v></x:c></x:row>
    <x:row r="3"><x:c t="inlineStr"><x:is><x:t>26.90%</x:t></x:is></x:c><x:c t="inlineStr"><x:is><x:t>1,240.0</x:t></x:is></x:c><x:c><x:f>A3</x:f><x:v>0.55</x:v></x:c></x:row>
    <x:row r="4"><x:c t="inlineStr"><x:is><x:t>27.32%</x:t></x:is></x:c><x:c t="inlineStr"><x:is><x:t>1,255.2</x:t></x:is></x:c><x:c><x:f>A4</x:f><x:v>0.62</x:v></x:c></x:row>
    <x:row r="5"><x:c t="inlineStr"><x:is><x:t>18.10%</x:t></x:is></x:c><x:c t="inlineStr"><x:is><x:t>1,260.8</x:t></x:is></x:c><x:c><x:f>A5</x:f><x:v>0.70</x:v></x:c></x:row>
  </x:sheetData>
</x:worksheet>
"""
    path = _write_minimal_xlsx(tmp_path / "numeric_edges.xlsx", sheet)
    sheets = read_xlsx_sheets(path)
    assert sheets[0]["populated_cells"] == 15
    columns = load_xlsx_columns(path)
    labels = " ".join(column["label"] for column in columns)
    assert any(len(column["values"]) >= 4 for column in columns)
    assert "pct" in labels or any(column["values"][0] == 11.72 for column in columns)
    assert coerce_numeric_token(" 1,234.5 ") == "1234.5"
    assert coerce_numeric_token("11.72%") == "11.72"
    values = {tuple(column["values"]) for column in columns}
    assert (11.72, 26.90, 27.32, 18.10) in values
    assert (1234.5, 1240.0, 1255.2, 1260.8) in values
    assert (0.41, 0.55, 0.62, 0.70) in values


def test_grim_skips_continuous_biomedical_means_but_keeps_discrete_scores() -> None:
    continuous = (
        "MICA-positive area: normal controls, 11.72 ± 0.98% of total area; n = 6. "
        "Hydrodynamic diameter 169.1 ± 1.9 nm, n = 6. "
        "OD630 values were 0.75 ± 0.10, n = 6. "
        "Wall thickness 24.87 ± 3.70 µm, n = 6. "
        "Refractive error 9.25 ± 0.82 D, n = 8. "
        "SQI 0.79 ± 0.11, n = 9378. "
        "Relative mRNA expression 5.85 ± 0.44, n = 6. "
        "Normalized trabecular morphometrics 0.63 ± 0.33, n = 6."
    )
    result = analyze_text(continuous)
    types = {f["type"] for f in result["findings"]}
    assert "grim_inconsistency" not in types
    assert "grimmer_inconsistency" not in types
    assert grim_sample_applicable(6, "11.72 ± 0.98", "MICA-positive area 11.72 ± 0.98% of total area") is False
    assert grim_sample_applicable(6, "0.75 ± 0.10", "OD630 values were 0.75 ± 0.10") is False
    assert grimmer_sample_applicable(9378, "0.79 ± 0.11", "PPG SQI 0.79 ± 0.11") is False

    likert = analyze_text("Likert questionnaire score 1.23 ± 0.40, n = 10.")
    assert any(f["type"] == "grim_inconsistency" for f in likert["findings"])
    lesions = analyze_text("Number of lesions 1.23 ± 0.40, n = 10.")
    assert grim_sample_applicable(10, "1.23 ± 0.40", "Number of lesions 1.23 ± 0.40, n = 10") is True
    assert any(f["type"] == "grim_inconsistency" for f in lesions["findings"])
    integer_scale = analyze_text("Clinical rating scale 1.23 ± 0.40, n = 10.")
    assert grim_sample_applicable(10, "1.23 ± 0.40", "Clinical rating scale 1.23 ± 0.40, n = 10") is True
    assert any(f["type"] == "grim_inconsistency" for f in integer_scale["findings"])
