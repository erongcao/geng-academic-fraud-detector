#!/usr/bin/env python3
"""Statistical screening: GRIM, statcheck-style recomputation, and data anomalies.

Flags are screening signals for human review, not proof of fabrication.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import DISCLAIMER, ensure_dir, finding, module_result, write_json
from numeric_checks import (
    CARLISLE_STATUS,
    compare_numeric_series,
    decimal_places as numeric_decimal_places,
    fixed_sd_percent_of_mean,
    grimmer_consistent,
    load_source_data,
    numeric_columns_from_table,
    source_trailing_digit_checks,
    parse_html_tables,
    parse_markdown_tables,
    table1_checks,
    tables_to_text,
    welch_marker_checks,
)
from prng_checks import extract_pdf_year, screen_source_data_files, uniform_severity

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


NUM = r"[-+]?(?:\d+\.\d+|\.\d+|\d+)"
P_TOKEN = rf"(?:{NUM}|<\s*{NUM}|>\s*{NUM})"

T_RE = re.compile(
    rf"\bt\s*\(\s*(?P<df>\d+)\s*\)\s*=\s*(?P<stat>{NUM})\s*[,;]?\s*p\s*(?P<op>[=<>]+)\s*(?P<p>{NUM})",
    re.IGNORECASE,
)
F_RE = re.compile(
    rf"\bF\s*\(\s*(?P<df1>\d+)\s*,\s*(?P<df2>\d+)\s*\)\s*=\s*(?P<stat>{NUM})\s*[,;]?\s*p\s*(?P<op>[=<>]+)\s*(?P<p>{NUM})",
    re.IGNORECASE,
)
CHI_RE = re.compile(
    rf"(?:χ|chi)\s*(?:2|²|\^2)?\s*\(\s*(?P<df>\d+)(?:\s*,\s*N\s*=\s*\d+)?\s*\)\s*=\s*(?P<stat>{NUM})\s*[,;]?\s*p\s*(?P<op>[=<>]+)\s*(?P<p>{NUM})",
    re.IGNORECASE,
)
R_RE = re.compile(
    rf"\br\s*\(\s*(?P<df>\d+)\s*\)\s*=\s*(?P<stat>{NUM})\s*[,;]?\s*p\s*(?P<op>[=<>]+)\s*(?P<p>{NUM})",
    re.IGNORECASE,
)
N_VALUE = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
MEAN_SD_RE = re.compile(
    rf"(?P<mean>{NUM})\s*(?:±|\+/-|\+\/-)\s*(?P<sd>{NUM})(?:[^\n]{{0,40}}?\bn\s*=\s*(?P<n>{N_VALUE})\b)?",
    re.IGNORECASE,
)
MEAN_N_RE = re.compile(
    rf"(?:mean|均值|M)\s*[=:]\s*(?P<mean>{NUM}).{{0,40}}?\bn\s*=\s*(?P<n>{N_VALUE})\b",
    re.IGNORECASE,
)
N_RE = re.compile(rf"\bn\s*=\s*({N_VALUE})\b", re.IGNORECASE)
CONTINUOUS_UNIT_RE = re.compile(
    r"(?:μmol/L|µmol/L|umol/L|mmol/L|nmol/L|mg/dL|g/L|g/dL|U/L|IU/L|ng/mL|pg/mL|µg/mL|ug/mL|"
    r"kPa|mmHg|cmH2O|mL/min|ml/min|"
    r"\bnm\b|\bµm\b|\bμm\b|\bum\b|\bmm\b|\bcm\b|"
    r"mm(?:\^?2|²)|cm(?:\^?2|²)|µm(?:\^?2|²)|μm(?:\^?2|²)|"
    r"mm(?:\^?3|³)|cm(?:\^?3|³)|"
    r"\bmV\b|\bµV\b|\buV\b|\bAU\b|a\.u\.|"
    r"\bbpm\b|beats/min|"
    r"\bTBIL\b|\bDBIL\b|\bALT\b|\bAST\b|\bALP\b|\bGGT\b|\bALB\b|\bIgG\b)",
    re.IGNORECASE,
)
PERCENT_RE = re.compile(r"%|％|\bpercent(?:age)?\b", re.IGNORECASE)
CONTINUOUS_CONTEXT_RE = re.compile(
    r"(?:"
    r"\barea\b|\bvolume\b|\bthickness\b|\bdiameter\b|\bpressure\b|\bvoltage\b|"
    r"\bintensity\b|\bconcentration\b|\bratio\b|\bindex\b|\bindices\b|"
    r"fold[- ]change|\blatency\b|\bvelocity\b|\bexpression\b|\bviability\b|"
    r"fluorescence|\bcytokine\b|optical density|\bMFI\b|\bOD\d*\b|absorbance|"
    r"hydrodynamic|polydispersity|trabecula|morphometr|diopt(?:er|re)|"
    r"\brefractive\b|axial length|\bppg\b|\bsqi\b|blood pressure|heart rate|"
    r"tumor volume|tumou?r weight|signal quality|wall thickness|"
    r"quantification|normalized|relative (?:mRNA|protein|expression)|"
    r"ventricle|atrium|atria|\bLA\b|\bRA\b|\bLV\b|\bRV\b|"
    r"\bD\b(?=\s*(?:vs|,|;|\)|$))"
    r")",
    re.IGNORECASE,
)
DISCRETE_CONTEXT_RE = re.compile(
    r"(?:"
    r"likert|questionnaire|survey item|rating scale|"
    r"number of (?:lesions|episodes|days|questions|items|events|errors)|"
    r"\b(?:lesion|episode|question)s?\b|"
    r"integer[- ]scale|counted"
    r")",
    re.IGNORECASE,
)
GRIM_MIN_N = 5
GRIMMER_LARGE_N = 80
P_VALUE_RE = re.compile(rf"\bp\s*(?P<op>[=<>]+)\s*(?P<p>{NUM})", re.IGNORECASE)
SD_RE = re.compile(rf"(?:SD|sd|标准差)\s*[=:]\s*(?P<sd>{NUM})")
NUMBER_RE = re.compile(rf"(?<![\w.])({NUM})(?![\w.])")


def parse_number(token: str) -> float:
    return float(token.strip().replace(",", ""))


def parse_n_token(token: str | None) -> int | None:
    if token is None:
        return None
    cleaned = str(token).replace(",", "").strip()
    if not cleaned.isdigit():
        return None
    return int(cleaned)


def grim_sample_applicable(n: int | None, span: str, context: str = "") -> bool:
    """GRIM/GRIMMER need integer item scores and a realistic sample size."""
    if n is None or int(n) < GRIM_MIN_N:
        return False
    window = re.sub(r"-\s+", "", f"{span} {context}")
    if DISCRETE_CONTEXT_RE.search(window) and not PERCENT_RE.search(window) and not CONTINUOUS_UNIT_RE.search(window):
        return True
    if PERCENT_RE.search(window) or CONTINUOUS_UNIT_RE.search(window) or CONTINUOUS_CONTEXT_RE.search(window):
        return False
    if n is not None and int(n) >= GRIMMER_LARGE_N and not DISCRETE_CONTEXT_RE.search(window):
        return False
    return True


def grimmer_sample_applicable(n: int | None, span: str, context: str = "", mean_token: str = "") -> bool:
    """GRIMMER is uninformative for large-n continuous rounding."""
    if not grim_sample_applicable(n, span, context):
        return False
    window = re.sub(r"-\s+", "", f"{span} {context}")
    if n is not None and int(n) >= GRIMMER_LARGE_N and not DISCRETE_CONTEXT_RE.search(window):
        return False
    return True


def decimal_places(token: str) -> int:
    token = token.strip()
    if "." not in token:
        return 0
    return len(token.split(".", 1)[1])


def round_half_up(value: float, decimals: int) -> float:
    factor = 10 ** decimals
    scaled = value * factor
    if scaled >= 0:
        rounded = math.floor(scaled + 0.5)
    else:
        rounded = math.ceil(scaled - 0.5)
    return rounded / factor


def extract_pdf_text(pdf_path: str | Path) -> str:
    pdf_path = Path(pdf_path)
    if pymupdf is not None:
        doc = pymupdf.open(pdf_path)
        text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
        return text
    if PdfReader is not None:
        reader = PdfReader(str(pdf_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise RuntimeError("Neither pymupdf nor pypdf is available for PDF text extraction.")


def grim_consistent(mean: float, n: int, decimals: int, mean_token: str | None = None) -> dict[str, Any]:
    """GRIM test: is a reported mean possible for n integer observations?"""
    if n <= 0:
        return {"consistent": False, "reason": "n must be positive"}
    target = mean_token if mean_token is not None else f"{mean:.{decimals}f}"
    reported = round_half_up(mean, decimals)
    # Search integer sums around mean * n.
    center = int(round(mean * n))
    window = max(5, n)
    matches = []
    for total in range(center - window, center + window + 1):
        candidate = round_half_up(total / n, decimals)
        candidate_token = f"{candidate:.{decimals}f}"
        if candidate_token == f"{reported:.{decimals}f}" or candidate_token == target:
            matches.append(total)
    consistent = bool(matches)
    nearest_total = min(range(center - window, center + window + 1), key=lambda s: abs(s / n - mean))
    nearest_mean = round_half_up(nearest_total / n, decimals)
    return {
        "consistent": consistent,
        "mean": mean,
        "n": n,
        "decimals": decimals,
        "matching_sums": matches[:8],
        "nearest_possible_mean": nearest_mean,
        "reason": None if consistent else "No integer sum yields the reported mean at this sample size.",
    }


def recompute_p(test: str, stat: float, df: tuple[int, ...] | int, two_tailed: bool = True) -> float:
    if test == "t":
        df_val = int(df if isinstance(df, int) else df[0])
        p = float(stats.t.sf(abs(stat), df_val))
        return 2 * p if two_tailed else p
    if test == "F":
        df1, df2 = df  # type: ignore[misc]
        return float(stats.f.sf(stat, df1, df2))
    if test == "chi2":
        df_val = int(df if isinstance(df, int) else df[0])
        return float(stats.chi2.sf(stat, df_val))
    if test == "r":
        df_val = int(df if isinstance(df, int) else df[0])
        if abs(stat) >= 1:
            return 0.0
        t_stat = stat * math.sqrt(df_val / (1 - stat * stat))
        p = float(stats.t.sf(abs(t_stat), df_val))
        return 2 * p if two_tailed else p
    raise ValueError(f"Unsupported test: {test}")


def p_reported_consistent(reported: float, op: str, computed: float, decimals: int) -> dict[str, Any]:
    op = op.replace(" ", "")
    rounded = round_half_up(computed, max(decimals, 2))
    if op in {"<", "<="}:
        consistent = computed < reported + 10 ** (-(decimals + 1)) or computed <= reported
        decision_reported = reported <= 0.05
        decision_computed = computed < reported or computed <= 0.05
        # For p < .05, decision is significant if computed p < .05.
        decision_changing = (computed < 0.05) != (reported <= 0.05 and computed < reported + 1e-12)
        # Simpler: if they claim p < 0.05 but computed p >= 0.05, that's decision-changing.
        if reported <= 0.05 and computed >= 0.05:
            decision_changing = True
        elif reported > 0.05 and computed < 0.05 and op.startswith("<"):
            decision_changing = False
        else:
            decision_changing = False
        gross = (not consistent) and abs(computed - reported) > 0.02
        return {
            "consistent": consistent,
            "decision_changing": decision_changing,
            "gross": gross,
            "rounded_computed": rounded,
        }

    abs_diff = abs(computed - reported)
    # Allow rounding to the reported precision, plus a small absolute tolerance.
    tol = max(0.5 * 10 ** (-decimals) + 1e-12, 0.01 if decimals <= 2 else 0.0)
    # Also accept if rounding computed p to reported decimals matches.
    consistent = abs_diff <= max(tol, 0.015) or round_half_up(computed, decimals) == round_half_up(reported, decimals)
    reported_sig = reported < 0.05
    computed_sig = computed < 0.05
    decision_changing = reported_sig != computed_sig
    gross = abs_diff >= 0.05 or (reported > 0 and computed / max(reported, 1e-12) >= 10) or (
        computed > 0 and reported / max(computed, 1e-12) >= 10
    )
    return {
        "consistent": bool(consistent) and not decision_changing,
        "decision_changing": decision_changing,
        "gross": bool(gross or decision_changing),
        "abs_diff": abs_diff,
        "rounded_computed": rounded,
    }


def parse_reported_tests(text: str) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []

    def _add(kind: str, match: re.Match[str], df: tuple[int, ...] | int) -> None:
        tests.append(
            {
                "test": kind,
                "stat": parse_number(match.group("stat")),
                "df": df,
                "op": match.group("op"),
                "p_token": match.group("p"),
                "p": parse_number(match.group("p")),
                "span": match.group(0),
            }
        )

    for match in T_RE.finditer(text):
        _add("t", match, int(match.group("df")))
    for match in F_RE.finditer(text):
        _add("F", match, (int(match.group("df1")), int(match.group("df2"))))
    for match in CHI_RE.finditer(text):
        _add("chi2", match, int(match.group("df")))
    for match in R_RE.finditer(text):
        _add("r", match, int(match.group("df")))
    return tests


def parse_means(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in MEAN_SD_RE.finditer(text):
        n = parse_n_token(match.group("n")) if match.group("n") else None
        start = max(0, match.start() - 160)
        end = min(len(text), match.end() + 160)
        rows.append(
            {
                "mean": parse_number(match.group("mean")),
                "mean_token": match.group("mean"),
                "sd": parse_number(match.group("sd")),
                "n": n,
                "span": match.group(0),
                "context": text[start:end],
            }
        )
    for match in MEAN_N_RE.finditer(text):
        start = max(0, match.start() - 160)
        end = min(len(text), match.end() + 160)
        rows.append(
            {
                "mean": parse_number(match.group("mean")),
                "mean_token": match.group("mean"),
                "sd": None,
                "n": parse_n_token(match.group("n")),
                "span": match.group(0),
                "context": text[start:end],
            }
        )
    # If n is reported globally and a mean±SD lacks n, attach the most common n when unique.
    ns = [parse_n_token(x) for x in N_RE.findall(text)]
    ns = [n for n in ns if n is not None and n >= GRIM_MIN_N]
    unique_ns = sorted(set(ns))
    if len(unique_ns) == 1:
        for row in rows:
            if row["n"] is None:
                row["n"] = unique_ns[0]
                row["n_source"] = "document"
    return rows


def parse_p_values(text: str, *, exact_only: bool = False) -> list[float]:
    values = []
    for match in P_VALUE_RE.finditer(text):
        op = match.group("op")
        if exact_only and "=" not in op:
            continue
        try:
            values.append(parse_number(match.group("p")))
        except ValueError:
            continue
    return values


def decimal_tokens(tokens: Iterable[str]) -> list[str]:
    kept = []
    for token in tokens:
        cleaned = token.strip()
        if "." not in cleaned:
            continue
        # Drop DOI fragments and other long dotted identifiers.
        if cleaned.count(".") > 2:
            continue
        if re.fullmatch(r"10\.\d{4,9}", cleaned):
            continue
        kept.append(cleaned)
    return kept


def last_digits(numbers: Iterable[float], tokens: Iterable[str] | None = None) -> list[int]:
    digits = []
    if tokens is not None:
        for token in tokens:
            cleaned = token.strip().lstrip("+-")
            if not cleaned or cleaned in {".", ""}:
                continue
            last = cleaned[-1]
            if last.isdigit():
                digits.append(int(last))
        return digits
    for value in numbers:
        token = f"{value:.10f}".rstrip("0").rstrip(".")
        if token and token[-1].isdigit():
            digits.append(int(token[-1]))
    return digits


def trailing_digit_test(digits: list[int]) -> dict[str, Any]:
    if len(digits) < 20:
        return {"applicable": False, "n": len(digits), "reason": "Need at least 20 trailing digits."}
    counts = np.array([digits.count(d) for d in range(10)], dtype=np.float64)
    expected = np.full(10, len(digits) / 10.0)
    chi2, p = stats.chisquare(counts, expected)
    zero_five_share = float((counts[0] + counts[5]) / len(digits))
    top_share = float(counts.max() / len(digits))
    flagged = bool(p < 0.01 or zero_five_share >= 0.45)
    return {
        "applicable": True,
        "n": len(digits),
        "counts": counts.astype(int).tolist(),
        "chi2": float(chi2),
        "p": float(p),
        "zero_five_share": round(zero_five_share, 4),
        "top_share": round(top_share, 4),
        "flagged": flagged,
    }


def identical_sd_check(sds: list[float]) -> dict[str, Any]:
    if len(sds) < 3:
        return {"applicable": False, "n": len(sds)}
    counts = Counter(round(sd, 6) for sd in sds)
    value, freq = counts.most_common(1)[0]
    share = freq / len(sds)
    flagged = freq >= 3 and share >= 0.6
    return {
        "applicable": True,
        "n": len(sds),
        "most_common_sd": value,
        "frequency": freq,
        "share": round(share, 4),
        "flagged": flagged,
    }


def constant_column_differences(table: list[list[float]], tol: float = 1e-9) -> list[dict[str, Any]]:
    if not table or len(table) < 3:
        return []
    cols = list(zip(*table))
    flags = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = np.asarray(cols[i], dtype=np.float64)
            b = np.asarray(cols[j], dtype=np.float64)
            if a.size != b.size or a.size < 3:
                continue
            diff = a - b
            if np.allclose(diff, diff[0], atol=tol, rtol=0) and not np.allclose(a, b):
                flags.append(
                    {
                        "column_a": i,
                        "column_b": j,
                        "difference": float(diff[0]),
                        "n_rows": int(a.size),
                    }
                )
            # Also flag nearly constant ratios.
            if np.all(np.abs(b) > 1e-12):
                ratio = a / b
                if np.allclose(ratio, ratio[0], atol=1e-6, rtol=0) and not np.allclose(a, b):
                    flags.append(
                        {
                            "column_a": i,
                            "column_b": j,
                            "ratio": float(ratio[0]),
                            "n_rows": int(a.size),
                            "kind": "constant_ratio",
                        }
                    )
    return flags


def p_value_clustering(p_values: list[float]) -> dict[str, Any]:
    usable = [p for p in p_values if 0 <= p <= 1]
    if len(usable) < 5:
        return {"applicable": False, "n": len(usable)}
    cluster = [p for p in usable if 0.04 <= p <= 0.05]
    share = len(cluster) / len(usable)
    flagged = len(cluster) >= 3 and share >= 0.3
    return {
        "applicable": True,
        "n": len(usable),
        "cluster_count": len(cluster),
        "cluster_share": round(share, 4),
        "flagged": flagged,
        "cluster_values": cluster,
    }


def extract_numeric_table_from_text(text: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for line in text.splitlines():
        low = line.lower()
        if "doi.org" in low or "pmid" in low or "http" in low:
            continue
        tokens = NUMBER_RE.findall(line)
        if len(tokens) >= 3:
            try:
                rows.append([parse_number(tok) for tok in tokens])
            except ValueError:
                continue
    # Keep only rectangular blocks with consistent width.
    if not rows:
        return []
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    rect = [r for r in rows if len(r) == width]
    return rect if len(rect) >= 3 else []


def load_csv_table(path: str | Path) -> tuple[list[list[float]], list[str]]:
    numbers: list[list[float]] = []
    tokens: list[str] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            numeric_row = []
            for cell in row:
                cell = cell.strip()
                if re.fullmatch(NUM, cell):
                    numeric_row.append(parse_number(cell))
                    tokens.append(cell)
            if numeric_row:
                numbers.append(numeric_row)
    width = Counter(len(r) for r in numbers).most_common(1)[0][0] if numbers else 0
    table = [r for r in numbers if len(r) == width] if width else []
    return table, tokens


def load_json_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {"table": payload}
    return payload


def collect_numbers_from_text(text: str) -> tuple[list[float], list[str]]:
    tokens = NUMBER_RE.findall(text)
    values = []
    kept_tokens = []
    for token in tokens:
        try:
            values.append(parse_number(token))
            kept_tokens.append(token)
        except ValueError:
            continue
    return values, kept_tokens


def analyze_text(
    text: str,
    *,
    table: list[list[float]] | None = None,
    extra_tokens: list[str] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    tests = parse_reported_tests(text)
    means = parse_means(text)
    p_values = parse_p_values(text)
    values, tokens = collect_numbers_from_text(text)
    if extra_tokens:
        tokens = extra_tokens + tokens
        values = [parse_number(t) for t in extra_tokens] + values
    # Trailing-digit screening is meaningful for reported decimals, not every integer in a PDF.
    digit_tokens = extra_tokens[:] if extra_tokens else decimal_tokens(tokens)

    grim_results = []
    grimmer_results: list[dict[str, Any]] = []
    for idx, row in enumerate(means, start=1):
        if row.get("n") is None:
            continue
        if not grim_sample_applicable(row.get("n"), row.get("span") or "", row.get("context") or ""):
            continue
        decimals = decimal_places(row["mean_token"])
        if decimals == 0:
            continue
        result = grim_consistent(row["mean"], int(row["n"]), decimals, row["mean_token"])
        result["span"] = row["span"]
        grim_results.append(result)
        if not result["consistent"]:
            findings.append(
                finding(
                    finding_id=f"grim-{idx}",
                    dimension=2,
                    finding_type="grim_inconsistency",
                    severity="high",
                    summary=(
                        f"GRIM inconsistency: mean {row['mean_token']} with n={row['n']} "
                        f"is not possible for integer-scale observations "
                        f"(nearest possible mean {result['nearest_possible_mean']})."
                    ),
                    evidence=result,
                    location=row["span"],
                )
            )
        if row.get("sd") is not None and grimmer_sample_applicable(
            row.get("n"), row.get("span") or "", row.get("context") or "", row.get("mean_token") or ""
        ):
            sd_token = None
            sd_match = re.search(rf"(?:±|\+/-|\+\/-)\s*({NUM})", row["span"])
            if sd_match:
                sd_token = sd_match.group(1)
            grimmer = grimmer_consistent(
                row["mean"],
                float(row["sd"]),
                int(row["n"]),
                decimals,
                numeric_decimal_places(sd_token) if sd_token else 2,
                mean_token=row["mean_token"],
                sd_token=sd_token,
            )
            grimmer["span"] = row["span"]
            grimmer_results.append(grimmer)
            if grimmer.get("applicable") and not grimmer["consistent"]:
                findings.append(
                    finding(
                        finding_id=f"grimmer-{idx}",
                        dimension=2,
                        finding_type="grimmer_inconsistency",
                        severity="high",
                        summary=(
                            f"GRIMMER inconsistency: mean {row['mean_token']} ± {row['sd']} "
                            f"with n={row['n']} is not possible for integer-scale observations "
                            f"under a sample-SD assumption."
                        ),
                        evidence=grimmer,
                        location=row["span"],
                    )
                )

    statcheck_results = []
    for idx, test in enumerate(tests, start=1):
        computed = recompute_p(test["test"], test["stat"], test["df"])
        check = p_reported_consistent(test["p"], test["op"], computed, decimal_places(test["p_token"]))
        record = {**test, "computed_p": computed, **check}
        # JSON-serialize df tuples.
        if isinstance(record["df"], tuple):
            record["df"] = list(record["df"])
        statcheck_results.append(record)
        if check["decision_changing"] or check["gross"] or not check["consistent"]:
            severity = "high" if check["decision_changing"] or check["gross"] else "medium"
            findings.append(
                finding(
                    finding_id=f"statcheck-{idx}",
                    dimension=4,
                    finding_type="p_value_mismatch",
                    severity=severity,
                    summary=(
                        f"Reported {test['span']} recomputes to p={computed:.4g} "
                        f"(decision_changing={check['decision_changing']})."
                    ),
                    evidence=record,
                    location=test["span"],
                )
            )

    digit_result = trailing_digit_test(last_digits(values, digit_tokens))
    if digit_result.get("flagged"):
        strong_digits = float(digit_result.get("zero_five_share") or 0) >= 0.45 or float(
            digit_result.get("top_share") or 0
        ) >= 0.22
        findings.append(
            finding(
                finding_id="digits-1",
                dimension=2,
                finding_type="trailing_digit_anomaly",
                severity="high" if strong_digits else "low",
                summary=(
                    f"Trailing digits deviate from uniformity "
                    f"(chi-square p={digit_result['p']:.4g}, n={digit_result['n']})."
                ),
                evidence=digit_result,
            )
        )

    sds = [row["sd"] for row in means if row.get("sd") is not None]
    sds.extend(parse_number(m.group("sd")) for m in SD_RE.finditer(text))
    sd_result = identical_sd_check(sds)
    if sd_result.get("flagged"):
        findings.append(
            finding(
                finding_id="sd-1",
                dimension=2,
                finding_type="identical_sds",
                severity="medium",
                summary=(
                    f"Many reported SDs are identical ({sd_result['most_common_sd']} "
                    f"in {sd_result['frequency']}/{sd_result['n']} values)."
                ),
                evidence=sd_result,
            )
        )

    parsed_table = table if table is not None else extract_numeric_table_from_text(text)
    col_flags = constant_column_differences(parsed_table) if parsed_table else []
    for idx, flag in enumerate(col_flags, start=1):
        kind = flag.get("kind", "constant_difference")
        findings.append(
            finding(
                finding_id=f"coldiff-{idx}",
                dimension=2,
                finding_type=kind,
                severity="high",
                summary=(
                    f"Numeric columns {flag['column_a']} and {flag['column_b']} show a {kind.replace('_', ' ')} "
                    f"across {flag['n_rows']} rows."
                ),
                evidence=flag,
            )
        )

    cluster = p_value_clustering(parse_p_values(text, exact_only=True))
    if cluster.get("flagged"):
        findings.append(
            finding(
                finding_id="pcluster-1",
                dimension=4,
                finding_type="p_value_clustering",
                severity="medium",
                summary=(
                    f"{cluster['cluster_count']} of {cluster['n']} p-values fall in 0.04–0.05 "
                    f"(share {cluster['cluster_share']})."
                ),
                evidence=cluster,
            )
        )

    sd_percent = fixed_sd_percent_of_mean(
        [(row["mean"], row["sd"]) for row in means if row.get("sd") is not None]
    )
    if sd_percent.get("flagged"):
        findings.append(
            finding(
                finding_id="sd-percent-1",
                dimension=2,
                finding_type="sd_fixed_percent_of_mean",
                severity="medium",
                summary=(
                    f"Reported SDs stay near {sd_percent['mean_ratio']:.3f} of the corresponding means "
                    f"across {sd_percent['n']} values."
                ),
                evidence=sd_percent,
            )
        )

    welch_flags = welch_marker_checks(text)
    for idx, flag in enumerate(welch_flags, start=1):
        findings.append(
            finding(
                finding_id=f"welch-{idx}",
                dimension=4,
                finding_type="welch_marker_mismatch",
                severity="medium",
                summary=(
                    f"Welch recomputation from mean ± SD (n) gives p={flag['welch']['p']:.4g}, "
                    f"which disagrees with the nearby marker '{flag['marker']}'."
                ),
                evidence=flag,
                location=flag.get("window"),
            )
        )

    table_flags = table1_checks(text)
    for idx, flag in enumerate(table_flags, start=1):
        findings.append(
            finding(
                finding_id=f"table1-{idx}",
                dimension=2,
                finding_type=flag["kind"],
                severity="medium",
                summary=(
                    f"Table count/percentage check failed ({flag['kind'].replace('_', ' ')})."
                ),
                evidence=flag,
                location=flag.get("line"),
            )
        )

    structured_tables = parse_markdown_tables(text) + parse_html_tables(text)
    structured_columns = []
    for idx, table_rows in enumerate(structured_tables, start=1):
        structured_columns.extend(numeric_columns_from_table(table_rows, source=f"table{idx}"))
    structured_flags = compare_numeric_series(structured_columns) if structured_columns else []
    for idx, flag in enumerate(structured_flags, start=1):
        findings.append(
            finding(
                finding_id=f"table-series-{idx}",
                dimension=2,
                finding_type=flag["kind"],
                severity="high" if "identical" in flag["kind"] else "medium",
                summary=(
                    f"Structured table series {flag['series_a']} and {flag['series_b']} "
                    f"show a {flag['kind'].replace('_', ' ')}."
                ),
                evidence=flag,
            )
        )

    return module_result(
        "stats_checker",
        findings=findings,
        metrics={
            "reported_tests": len(tests),
            "means_parsed": len(means),
            "p_values_parsed": len(p_values),
            "grim_checks": len(grim_results),
            "grimmer_checks": len(grimmer_results),
            "table_rows": len(parsed_table or []),
            "structured_tables": len(structured_tables),
            "welch_checks": len(welch_flags),
            "table1_checks": len(table_flags),
        },
        extra={
            "grim": grim_results,
            "grimmer": grimmer_results,
            "statcheck": statcheck_results,
            "trailing_digits": digit_result,
            "identical_sds": sd_result,
            "column_relationships": col_flags,
            "p_clustering": cluster,
            "parsed_means": means,
            "sd_percent_of_mean": sd_percent,
            "welch_marker_checks": welch_flags,
            "table1": table_flags,
            "structured_series": structured_flags,
            "carlisle": CARLISLE_STATUS,
        },
    )


def analyze_inputs(
    *,
    pdf: str | Path | None = None,
    text: str | None = None,
    text_file: str | Path | None = None,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    source_data: list[str | Path] | None = None,
    out_dir: str | Path | None = None,
    prng_check: bool = True,
    prng_year: int | None = None,
) -> dict[str, Any]:
    chunks: list[str] = []
    table = None
    extra_tokens: list[str] = []
    if pdf:
        chunks.append(extract_pdf_text(pdf))
    if text:
        chunks.append(text)
    if text_file:
        file_text = Path(text_file).read_text(encoding="utf-8")
        chunks.append(file_text)
        structured = parse_markdown_tables(file_text) + parse_html_tables(file_text)
        if structured:
            chunks.append(tables_to_text(structured))
    if csv_path:
        table, extra_tokens = load_csv_table(csv_path)
        chunks.append(Path(csv_path).read_text(encoding="utf-8"))
    if json_path:
        payload = load_json_payload(json_path)
        if "text" in payload:
            chunks.append(str(payload["text"]))
        if "table" in payload:
            table = [[float(x) for x in row] for row in payload["table"]]
        if "tests" in payload:
            # Allow structured tests by rendering them back into parseable text.
            rendered = []
            for item in payload["tests"]:
                rendered.append(str(item))
            chunks.append("\n".join(rendered))
        chunks.append(json.dumps(payload, ensure_ascii=False))
    combined = "\n".join(chunks)
    result = analyze_text(combined, table=table, extra_tokens=extra_tokens or None)
    source_meta: dict[str, Any] = {}
    source_columns = load_source_data(source_data, meta=source_meta) if source_data else []
    source_flags = compare_numeric_series(source_columns) if source_columns else []
    unique_flags = []
    seen_pairs: set[tuple[str, str, str]] = set()
    value_lookup = {
        f"{column['source']}:{column['label']}": tuple(round(v, 6) for v in column["values"])
        for column in source_columns
    }
    for flag in source_flags:
        key_a = value_lookup.get(flag["series_a"], ())
        key_b = value_lookup.get(flag["series_b"], ())
        pair_key = (flag["kind"], str(sorted([key_a, key_b])), str(flag.get("split_at")))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        unique_flags.append(flag)
    source_flags = unique_flags
    for idx, flag in enumerate(source_flags, start=1):
        kind = flag["kind"]
        high = kind in {
            "identical_sequence",
            "templated_decimal_sequence",
            "constant_difference",
        } or "identical" in kind
        if flag.get("series_a") == flag.get("series_b"):
            continue
        extra = ""
        if kind == "constant_difference" and flag.get("difference") is not None:
            extra = f" (difference {flag['difference']})"
        if kind == "templated_decimal_sequence":
            extra = f" (fractional match ratio {flag.get('match_ratio')})"
        result["findings"].append(
            finding(
                finding_id=f"source-{idx}",
                dimension=2,
                finding_type=kind,
                severity="high" if high else "medium",
                summary=(
                    f"Source-data series {flag['series_a']} and {flag['series_b']} "
                    f"show a {kind.replace('_', ' ')}{extra}."
                ),
                evidence=flag,
            )
        )
    digit_checks = source_trailing_digit_checks(source_columns) if source_columns else []
    for idx, check in enumerate(digit_checks, start=1):
        if not check.get("flagged"):
            continue
        strong_digits = float(check.get("digit5_share") or 0) >= 0.22 or float(check.get("top_share") or 0) >= 0.22
        result["findings"].append(
            finding(
                finding_id=f"source-digits-{idx}",
                dimension=2,
                finding_type="trailing_digit_anomaly",
                severity="high" if strong_digits else "low",
                summary=(
                    f"Source-data trailing digits in {check['scope']} deviate from uniformity "
                    f"(n={check['n']}, digit {check['top_digit']} count {check['top_count']} "
                    f"share {check['top_share']}; digit 5 count {check['digit5_count']} "
                    f"share {check['digit5_share']}; chi-square p={check['p']:.4g})."
                ),
                evidence=check,
            )
        )
    year = prng_year if prng_year is not None else extract_pdf_year(pdf)
    prng_payload = screen_source_data_files(
        source_data,
        prng_year=year,
        enabled=bool(prng_check),
    )
    uniform_flags = prng_payload.get("uniform_flags") or []
    if uniform_flags:
        severity = uniform_severity(uniform_flags)
        labels = [f"{item.get('source')}:{item.get('label')}" for item in uniform_flags[:8]]
        result["findings"].append(
            finding(
                finding_id="source-uniform-1",
                dimension=2,
                finding_type="synthetic_uniform_noise",
                severity=severity,
                summary=(
                    f"{len(uniform_flags)} source-data column(s) look like synthetic uniform white noise "
                    f"(excess kurtosis near -1.2, weak lag-1 autocorrelation). "
                    f"This is a review lead, not a high-severity finding by itself. "
                    f"Examples: {', '.join(labels)}."
                ),
                evidence={"columns": uniform_flags, "n_columns": len(uniform_flags)},
            )
        )
    for idx, match in enumerate(prng_payload.get("seed_matches") or [], start=1):
        columns = match.get("columns") or []
        labels = [str(item.get("label") or "") for item in columns]
        first = columns[0] if columns else {}
        result["findings"].append(
            finding(
                finding_id=f"source-prng-{idx}",
                dimension=2,
                finding_type="prng_seed_match",
                severity="high",
                summary=(
                    f"Source-data column(s) {', '.join(labels)} reproduce "
                    f"{match.get('generator')} seed {match.get('seed')} "
                    f"({match.get('matched_count')}/{match.get('total_count')} values)."
                ),
                evidence={
                    "generator": match.get("generator"),
                    "seed": match.get("seed"),
                    "matched_count": match.get("matched_count"),
                    "total_count": match.get("total_count"),
                    "inferred_range": first.get("inferred_range"),
                    "columns": columns,
                    "snippet": first.get("snippet"),
                    "source": match.get("source"),
                },
                location=str(match.get("source") or ""),
            )
        )
    skipped = source_meta.get("skipped_large_sheets") or []
    tiered = source_meta.get("large_sheets_tiered_screened") or []
    result["metrics"]["source_series"] = len(source_columns)
    result["metrics"]["source_flags"] = len(source_flags)
    result["metrics"]["skipped_large_sheets"] = len(skipped)
    result["metrics"]["large_sheets_tiered_screened"] = len(tiered)
    result["metrics"]["source_trailing_digit_flags"] = sum(1 for check in digit_checks if check.get("flagged"))
    result["metrics"].update(prng_payload.get("metrics") or {})
    result["source_data_flags"] = source_flags
    result["source_trailing_digits"] = digit_checks
    result["synthetic_uniform_noise"] = uniform_flags
    result["prng_seed_matches"] = prng_payload.get("seed_matches") or []
    result["skipped_large_sheets"] = skipped
    result["large_sheets_tiered_screened"] = tiered
    for warning in prng_payload.get("warnings") or []:
        result.setdefault("warnings", []).append(warning)
    result["input"] = {
        "pdf": str(pdf) if pdf else None,
        "text_file": str(text_file) if text_file else None,
        "csv": str(csv_path) if csv_path else None,
        "json": str(json_path) if json_path else None,
        "source_data": [str(path) for path in source_data] if source_data else [],
        "prng_check": bool(prng_check),
        "prng_year": year,
    }
    if out_dir:
        out = ensure_dir(out_dir)
        write_json(out / "stats_checker.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Screen reported statistics and numeric tables.")
    parser.add_argument("--pdf", help="Paper PDF")
    parser.add_argument("--text", help="Raw text to parse")
    parser.add_argument("--text-file", help="Path to a text file")
    parser.add_argument("--csv", help="CSV table of numeric values")
    parser.add_argument("--json", help="JSON payload with text/table/tests")
    parser.add_argument(
        "--source-data",
        nargs="+",
        help="One or more supplementary .xlsx or .csv source-data files",
    )
    parser.add_argument(
        "--prng-check",
        dest="prng_check",
        action="store_true",
        default=True,
        help="Scan source-data columns for PRNG seed inversion (default: on)",
    )
    parser.add_argument(
        "--no-prng-check",
        dest="prng_check",
        action="store_false",
        help="Disable PRNG seed inversion",
    )
    parser.add_argument(
        "--prng-year",
        type=int,
        help="Paper publication/submission year; date seeds cover [year-2, year+1]",
    )
    parser.add_argument("--out-dir", help="Directory for stats_checker.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not any([args.pdf, args.text, args.text_file, args.csv, args.json, args.source_data]):
        raise SystemExit("Provide --pdf, --text, --text-file, --csv, --json, and/or --source-data")
    result = analyze_inputs(
        pdf=args.pdf,
        text=args.text,
        text_file=args.text_file,
        csv_path=args.csv,
        json_path=args.json,
        source_data=args.source_data,
        out_dir=args.out_dir,
        prng_check=args.prng_check,
        prng_year=args.prng_year,
    )
    print(json.dumps({"findings": len(result["findings"]), "metrics": result["metrics"]}, ensure_ascii=False, indent=2))
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
