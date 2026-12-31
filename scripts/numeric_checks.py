"""Additional numeric screening checks: GRIMMER, source data, tables, and Table 1.

Flags are screening signals for human review, not proof of fabrication.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

NUM = r"[-+]?(?:\d+\.\d+|\.\d+|\d+)"
NUM_TOKEN = r"[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?"
N_PERCENT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<count>\d+)\s*[\(（]\s*(?P<pct>{NUM})\s*(?P<pct_sign>%?)\s*[\)）]"
)
N_VALUE = r"\d{1,3}(?:,\d{3})+|\d+"
TOTAL_N_RE = re.compile(rf"\b(?:n|N)\s*=\s*({N_VALUE})\b")
TABLE1_HEADER_RE = re.compile(r"(?i)\btable\s*1\b")
BARE_TOTAL_LINE_RE = re.compile(r"^\s*(\d{2,5})\s*$")
LABELED_TOTAL_RE = re.compile(
    rf"(?i)\b(?:total|all cases|cases|patients|subjects|samples)\b(?:\s*[:=]?\s*|\s*[\(（]\s*)({N_VALUE})(?:\s*[\)）])?"
)
STAGING_PERCENT_RE = re.compile(
    r"(?i)\b(?:t[0-4][a-c]?|n[0-3]|m[01]|stage\s*[0-4ivx]+|[ivx]{1,4})\s*[\(（]\s*\d+(?:\.\d+)?\s*%"
)
PLAIN_CONTROL_LABELS = {
    "control",
    "ctrl",
    "dmso",
    "mock",
    "vehicle",
    "untreated",
    "baseline",
    "sham",
    "scramble",
    "nc",
    "negative control",
    "negative_control",
}
AXIS_OR_ID_TOKENS = (
    "time",
    "day",
    "days",
    "week",
    "hour",
    "concentration",
    "dose",
    "patient",
    "patient_id",
    "patient-id",
    "sample_id",
    "subject",
    "metadata",
)
BACK_MATTER_RE = re.compile(
    r"(?im)^[ \t]*(references|bibliography|acknowledgements|acknowledgments|reference list)[ \t]*$"
)
YEAR_PAREN_RE = re.compile(r"[\(（]\s*(?:19|20)\d{2}\s*[\)）]")
PAGE_RANGE_YEAR_RE = re.compile(
    r"\d+\s*[–\-−]\s*\d+\s*[\(（]\s*(?:19|20)\d{2}\s*[\)）]"
)
TABLE1_CONTEXT_RE = re.compile(
    r"(table\s*1|baseline|characteristic|male|female|n\s*\(%\)|no\.\s*\(%\))",
    re.IGNORECASE,
)
STAT_COLUMN_TOKENS = (
    "p_val",
    "pval",
    "p_val_adj",
    "padj",
    "p.adj",
    "p.adjust",
    "p_adjust",
    "fdr",
    "q_val",
    "qvalue",
    "q_value",
    "avg_log2fc",
    "avg_logfc",
    "log2fc",
    "logfc",
    "pct.1",
    "pct.2",
    "pct_1",
    "pct_2",
)
MARKER_SUMMARY_TOKENS = (
    "avg.exp",
    "pct.exp",
    "avg.exp.scaled",
    "avg_exp",
    "pct_exp",
)
CELLTYPE_TOKENS = (
    "cell type",
    "cell subset",
    "naive cd4",
    "th1-like",
    "treg",
    "cd8+",
    "mait",
    "kupffer",
    "hepatocyte",
    "monocyte",
    "nk",
    "b cell",
    "plasma",
    "cholangiocyte",
    "stellate",
)
MEAN_SD_N_RE = re.compile(
    rf"(?P<mean>{NUM})\s*(?:±|\+/-|\+\/-)\s*(?P<sd>{NUM})"
    rf"(?:[^\n]{{0,48}}?\bn\s*=\s*(?P<n>{N_VALUE})\b)?",
    re.IGNORECASE,
)
SIG_MARKER_RE = re.compile(
    r"(?P<marker>p\s*[<＜]\s*0\.0*5|p\s*[<＜]\s*0\.01|p\s*[<＜]\s*0\.001|"
    r"p\s*=\s*(?:ns|n\.s\.)|\bns\b|\*{1,3}|＃|#)",
    re.IGNORECASE,
)


def parse_number(token: str) -> float:
    return float(token.strip().replace(",", ""))


def parse_sample_size(token: str | int | None) -> int | None:
    if token is None:
        return None
    text = str(token).strip().replace(",", "")
    if not text.isdigit():
        return None
    return int(text)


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


def rounding_interval(value: float, decimals: int) -> tuple[float, float]:
    half = 0.5 * 10 ** (-decimals)
    return value - half, value + half


def grim_possible_sums(mean: float, n: int, decimals: int, mean_token: str | None = None) -> list[int]:
    if n <= 0:
        return []
    target = mean_token if mean_token is not None else f"{mean:.{decimals}f}"
    reported = f"{round_half_up(mean, decimals):.{decimals}f}"
    center = int(round(mean * n))
    window = max(5, n)
    matches = []
    for total in range(center - window, center + window + 1):
        candidate = f"{round_half_up(total / n, decimals):.{decimals}f}"
        if candidate == reported or candidate == target:
            matches.append(total)
    return matches


def _min_sum_squares(n: int, total: int) -> int:
    base, rem = divmod(total, n)
    return (n - rem) * base * base + rem * (base + 1) * (base + 1)


def grimmer_consistent(
    mean: float,
    sd: float,
    n: int,
    mean_decimals: int,
    sd_decimals: int,
    *,
    mean_token: str | None = None,
    sd_token: str | None = None,
    sample_sd: bool = True,
) -> dict[str, Any]:
    """Analytic GRIMMER for integer-scale data.

    Uses the sample SD (n-1) by default, which is what most statistical software reports.
    """
    if n <= 1:
        return {"consistent": False, "applicable": False, "reason": "n must be at least 2"}
    sums = grim_possible_sums(mean, n, mean_decimals, mean_token)
    if not sums:
        return {
            "consistent": False,
            "applicable": True,
            "reason": "Mean fails GRIM, so the SD cannot be GRIMMER-consistent.",
            "mean": mean,
            "sd": sd,
            "n": n,
        }

    mean_lo, mean_hi = rounding_interval(mean, mean_decimals)
    sd_lo, sd_hi = rounding_interval(max(sd, 0.0), sd_decimals)
    # Inclusive rounding: a reported value can come from the closed interval around the midpoint.
    sd_lo = max(0.0, sd_lo)
    divisor = (n - 1) if sample_sd else n
    reachable = []
    for total in sums:
        reconstructed_mean = total / n
        if reconstructed_mean < mean_lo - 1e-12 or reconstructed_mean > mean_hi + 1e-12:
            # Still allow GRIM token matches even if the raw mean sits on a rounding edge.
            pass
        ss_lo = divisor * (sd_lo ** 2) + n * (reconstructed_mean ** 2)
        ss_hi = divisor * (sd_hi ** 2) + n * (reconstructed_mean ** 2)
        start = int(math.ceil(ss_lo - 1e-8))
        end = int(math.floor(ss_hi + 1e-8))
        min_ss = _min_sum_squares(n, total)
        for sum_squares in range(start, end + 1):
            if sum_squares < min_ss:
                continue
            if (sum_squares - total) % 2 != 0:
                continue
            reconstructed_sd = math.sqrt(max(0.0, (sum_squares - n * reconstructed_mean ** 2) / divisor))
            token = sd_token if sd_token is not None else f"{sd:.{sd_decimals}f}"
            if f"{round_half_up(reconstructed_sd, sd_decimals):.{sd_decimals}f}" == f"{round_half_up(sd, sd_decimals):.{sd_decimals}f}" or (
                f"{round_half_up(reconstructed_sd, sd_decimals):.{sd_decimals}f}" == token
            ):
                reachable.append({"sum": total, "sum_squares": sum_squares, "sd": reconstructed_sd})
                break
        if reachable:
            break

    consistent = bool(reachable)
    return {
        "consistent": consistent,
        "applicable": True,
        "mean": mean,
        "sd": sd,
        "n": n,
        "sample_sd": sample_sd,
        "grim_sums": sums[:8],
        "reachable": reachable[:4],
        "reason": None if consistent else "No integer sample matches the reported mean and SD at this n.",
    }


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if any(cell for cell in self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            if self._table:
                self.tables.append(self._table)
            self._table = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_html_tables(text: str) -> list[list[list[str]]]:
    parser = _HTMLTableParser()
    parser.feed(text)
    return parser.tables


def parse_markdown_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                continue
            current.append(cells)
        elif current:
            if len(current) >= 2:
                tables.append(current)
            current = []
    if len(current) >= 2:
        tables.append(current)
    return tables


def tables_to_text(tables: Iterable[list[list[str]]]) -> str:
    lines = []
    for table in tables:
        for row in table:
            lines.append(" | ".join(row))
        lines.append("")
    return "\n".join(lines)


def numeric_columns_from_table(table: list[list[str]], *, source: str) -> list[dict[str, Any]]:
    if not table:
        return []
    width = max(len(row) for row in table)
    columns: list[dict[str, Any]] = []
    for col in range(width):
        values: list[float] = []
        tokens: list[str] = []
        header = ""
        for row in table:
            cell = row[col].strip() if col < len(row) else ""
            if not cell:
                continue
            if re.fullmatch(NUM, cell):
                values.append(parse_number(cell))
                tokens.append(cell)
            elif not values and not header:
                header = cell
        if len(values) >= 4:
            columns.append(
                {
                    "source": source,
                    "label": header or f"col{col}",
                    "values": values,
                    "tokens": tokens,
                }
            )
    return columns


LONG_SERIES_MIN_ROWS = 2000
EXTREME_SHEET_ROWS = 500_000
EXTREME_SHEET_NUMERIC_COLS = 500
LENGTH_ALIGN_ABS = 3
LENGTH_ALIGN_FRAC = 0.15
MIN_OVERLAP_RATIO = 0.85
TRAILING_DIGIT_MIN_N = 30
TEMPLATED_MIN_LEN = 6
TEMPLATED_MULTISET_MIN_DISTINCT = 8


def _series_key(values: list[float], decimals: int = 6) -> tuple[float, ...]:
    return tuple(round(float(v), decimals) for v in values)


def length_difference_allowed(n_a: int, n_b: int) -> bool:
    min_len = min(n_a, n_b)
    if min_len < 4:
        return False
    return abs(n_a - n_b) <= max(LENGTH_ALIGN_ABS, int(LENGTH_ALIGN_FRAC * min_len))


def _overlap_ratio(n_overlap: int, n_a: int, n_b: int) -> float:
    return n_overlap / max(1, min(n_a, n_b))


def aligned_windows(a: np.ndarray, b: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Return high-overlap alignments, preferring the longest exact window."""
    if a.size == b.size:
        return [(a, b, {"offset_a": 0, "offset_b": 0, "overlap": int(a.size), "unequal_length": False})]
    if not length_difference_allowed(int(a.size), int(b.size)):
        return []
    shorter, longer = (a, b) if a.size <= b.size else (b, a)
    swapped = a.size > b.size
    windows: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    max_offset = int(longer.size - shorter.size)
    for offset in range(max_offset + 1):
        left = longer[offset : offset + shorter.size]
        meta = {
            "offset_a": 0 if swapped else offset,
            "offset_b": offset if swapped else 0,
            "overlap": int(shorter.size),
            "unequal_length": True,
            "overlap_ratio": round(_overlap_ratio(int(shorter.size), int(a.size), int(b.size)), 4),
        }
        if swapped:
            windows.append((left, shorter, meta))
        else:
            windows.append((shorter, left, meta))
    return windows


def _best_alignment(
    a: np.ndarray,
    b: np.ndarray,
    predicate,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    best = None
    best_score = -1.0
    for wa, wb, meta in aligned_windows(a, b):
        score = predicate(wa, wb)
        if score is None:
            continue
        ranked = float(score) + 0.001 * meta["overlap"]
        if ranked > best_score:
            best_score = ranked
            best = (wa, wb, meta)
    if best is None:
        return None
    if best[2].get("unequal_length") and best[2].get("overlap_ratio", 0) < MIN_OVERLAP_RATIO:
        return None
    return best


def _is_monotonic(values: np.ndarray) -> bool:
    if values.size < 4:
        return False
    diffs = np.diff(values)
    return bool(np.all(diffs >= -1e-12) or np.all(diffs <= 1e-12))


def _is_small_integer_series(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    if not np.allclose(values, np.round(values), atol=1e-9):
        return False
    return float(np.max(np.abs(values))) <= 400


def _label_looks_like_axis(column: dict[str, Any]) -> bool:
    label_l = f"{column.get('source', '')} {column.get('label', '')}".lower()
    tokens = ("day", "days", "time", "timepoint", "week", "hour", "month", "index", "rank", "μm", "µm", "dose", "conc")
    return any(tok in label_l for tok in tokens)


def _is_index_or_time_series(values: np.ndarray, label: str = "") -> bool:
    label_l = label.lower()
    time_tokens = (
        "day",
        "days",
        "time",
        "timepoint",
        "week",
        "hour",
        "month",
        "index",
        "rank",
        "μm",
        "um)",
        "µm",
        "mm)",
        "dose",
        "conc",
    )
    if any(tok in label_l for tok in time_tokens) and _is_monotonic(values):
        return True
    if _is_small_integer_series(values) and _is_monotonic(values):
        return True
    return False


def _column_blob(column: dict[str, Any]) -> str:
    return f"{column.get('source', '')} {column.get('label', '')}".lower()


def _looks_like_stat_output_column(column: dict[str, Any]) -> bool:
    blob = _column_blob(column)
    return any(tok in blob for tok in STAT_COLUMN_TOKENS)


def _looks_like_marker_summary_column(column: dict[str, Any]) -> bool:
    blob = _column_blob(column)
    if any(tok in blob for tok in MARKER_SUMMARY_TOKENS):
        return True
    # Marker-gene tables often carry avg.exp / pct.exp next to gene symbols.
    return "marker gene" in blob and any(tok in blob for tok in ("avg", "pct", "p_val", "padj"))


def _looks_like_celltype_composition_column(column: dict[str, Any]) -> bool:
    blob = _column_blob(column)
    return any(tok in blob for tok in CELLTYPE_TOKENS)


def _sheet_key(column: dict[str, Any]) -> str:
    source = str(column.get("source") or "")
    parts = source.split(":")
    if len(parts) >= 2:
        return ":".join(parts[:2])
    return source


def noise_near_identical_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Drop benign near-matches among stats outputs, marker summaries, and same-sheet composition columns."""
    if _looks_like_stat_output_column(a) or _looks_like_stat_output_column(b):
        return True
    if _looks_like_marker_summary_column(a) and _looks_like_marker_summary_column(b):
        return True
    if _sheet_key(a) == _sheet_key(b) and (
        _looks_like_celltype_composition_column(a) or _looks_like_celltype_composition_column(b)
    ):
        return True
    return False


def _looks_like_gene_or_go_series(column: dict[str, Any]) -> bool:
    blob = f"{column.get('source', '')} {column.get('label', '')}".lower()
    markers = (
        "go:",
        "go_",
        "gsea",
        "enrich",
        "pvalue",
        "p-value",
        "p.adjust",
        "padj",
        "qvalue",
        "fdr",
        "rank",
        "nes",
        "enrichment",
        "leading_edge",
        "gene",
        "ensembl",
        "symbol",
        "term",
        "ontology",
        "kegg",
        "reactome",
        "promoter",
        "region (bp)",
        "(bp)",
    )
    return any(marker in blob for marker in markers)


def _is_probability_series(values: np.ndarray) -> bool:
    if values.size < 4:
        return False
    return bool(np.all((values >= 0) & (values <= 1)) and np.mean(values < 0.2) >= 0.6)


def noise_constant_difference(
    a: dict[str, Any],
    b: dict[str, Any],
    va: np.ndarray,
    vb: np.ndarray,
    difference: float,
) -> bool:
    """Drop integer-step, index, GO-table, and monotonic time-column offsets."""
    label = f"{a.get('label', '')} {b.get('label', '')}"
    if _looks_like_gene_or_go_series(a) or _looks_like_gene_or_go_series(b):
        return True
    if _is_index_or_time_series(va, label) or _is_index_or_time_series(vb, label):
        return True
    integer_diff = abs(difference - round(difference)) <= 1e-9
    if integer_diff and _is_small_integer_series(va) and _is_small_integer_series(vb):
        return True
    if integer_diff and (_is_monotonic(va) or _is_monotonic(vb)) and _is_small_integer_series(va):
        return True
    if _is_probability_series(va) and _is_probability_series(vb):
        return True
    return False


def _fractional_token(value: float, token: str | None = None) -> str | None:
    raw = (token or "").strip()
    if raw and re.fullmatch(NUM, raw) and "." in raw:
        frac = raw.split(".", 1)[1]
        return frac if frac else None
    text = f"{float(value):.12f}".rstrip("0").rstrip(".")
    if "." not in text:
        return None
    return text.split(".", 1)[1]


def fractional_parts(column: dict[str, Any], *, min_decimals: int = 2) -> list[str]:
    values = column.get("values") or []
    tokens = column.get("tokens") or []
    parts: list[str] = []
    for idx, value in enumerate(values):
        token = tokens[idx] if idx < len(tokens) else None
        frac = _fractional_token(float(value), token)
        if frac is None or len(frac) < min_decimals:
            continue
        parts.append(frac)
    return parts


def _nontrivial_fractional_diversity(parts: list[str]) -> bool:
    if len(parts) < TEMPLATED_MIN_LEN:
        return False
    trivial = {"0", "00", "000", "5", "50", "500", "0000"}
    nontrivial = [p for p in parts if p not in trivial and set(p) != {"0"}]
    if len(nontrivial) < max(4, int(0.6 * len(parts))):
        return False
    return len(set(parts)) >= 4


def _fractional_match_ratio(a: list[str], b: list[str]) -> float:
    n = min(len(a), len(b))
    if n <= 0:
        return 0.0
    hits = sum(1 for i in range(n) if a[i] == b[i])
    return hits / n


def _skip_self_split_template(column: dict[str, Any]) -> bool:
    """A single p-value / score column split into sub-blocks is not cross-group templating."""
    if _looks_like_stat_output_column(column) or _looks_like_marker_summary_column(column):
        return True
    values = np.asarray(column.get("values") or [], dtype=np.float64)
    if values.size and _is_probability_series(values):
        return True
    tokens = [str(t) for t in (column.get("tokens") or [])]
    # Excel float tails on one exported column often share long fractional endings after a blank split.
    long_tails = [t for t in tokens if "." in t and len(t.split(".", 1)[1]) >= 8]
    if tokens and len(long_tails) >= max(4, int(0.6 * len(tokens))):
        return True
    return False


def _split_group_fractional_match(column: dict[str, Any]) -> dict[str, Any] | None:
    """Catch templated decimals when two groups sit on one spreadsheet row."""
    values = [float(v) for v in column.get("values") or []]
    tokens = list(column.get("tokens") or [])
    if len(values) < 2 * TEMPLATED_MIN_LEN:
        return None
    parts = []
    kept_values = []
    for idx, value in enumerate(values):
        token = tokens[idx] if idx < len(tokens) else None
        frac = _fractional_token(value, token)
        if frac is None or len(frac) < 2:
            parts.append(None)
        else:
            parts.append(frac)
        kept_values.append(value)
    usable = [p for p in parts if p is not None]
    if not _nontrivial_fractional_diversity(usable):
        return None
    best = None
    for split in range(TEMPLATED_MIN_LEN, len(values) - TEMPLATED_MIN_LEN + 1):
        left = [p for p in parts[:split] if p is not None]
        right = [p for p in parts[split:] if p is not None]
        if len(left) < TEMPLATED_MIN_LEN or len(right) < TEMPLATED_MIN_LEN:
            continue
        n = min(len(left), len(right))
        ratio = _fractional_match_ratio(left[:n], right[:n])
        ints_differ = any(
            abs(kept_values[i] - kept_values[split + i]) > 1e-9
            for i in range(min(split, len(values) - split))
        )
        if ratio >= 0.75 and ints_differ and _nontrivial_fractional_diversity(left) and _nontrivial_fractional_diversity(right):
            record = {
                "kind": "templated_decimal_sequence",
                "match_ratio": round(ratio, 4),
                "split_at": split,
                "fractional_a": left[:n],
                "fractional_b": right[:n],
                "n_overlap": n,
            }
            if best is None or record["match_ratio"] > best["match_ratio"]:
                best = record
    return best


def _series_id(column: dict[str, Any]) -> str:
    return f"{column['source']}:{column['label']}"


def _pair_record(a: dict[str, Any], b: dict[str, Any], va: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
    return {
        "series_a": _series_id(a),
        "series_b": _series_id(b),
        "n_a": int(va.size),
        "n_b": int(vb.size),
    }


def _same_extracted_run(a: dict[str, Any], b: dict[str, Any], va: np.ndarray, vb: np.ndarray) -> bool:
    return (
        a["label"] == b["label"]
        and a["source"].split(":")[0] == b["source"].split(":")[0]
        and va.size == vb.size
        and np.allclose(va, vb)
    )


def _series_column_key(column: dict[str, Any]) -> tuple[str, str]:
    return (str(column.get("source") or ""), str(column.get("label") or ""))


def _plain_label(column: dict[str, Any]) -> str:
    return str(column.get("label") or "").strip().lower().replace("-", "_")


def _looks_like_axis_or_id_column(column: dict[str, Any]) -> bool:
    label = _plain_label(column)
    if label in {tok.replace(" ", "_") for tok in AXIS_OR_ID_TOKENS}:
        return True
    blob = _column_blob(column)
    return any(tok in blob for tok in ("patient_id", "patient-id", "sample_id", "subject_id"))


def _looks_like_plain_control_column(column: dict[str, Any]) -> bool:
    label = _plain_label(column).replace("_", " ")
    return label in PLAIN_CONTROL_LABELS or label.replace(" ", "_") in PLAIN_CONTROL_LABELS


def noise_shared_control_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Repeated Control/DMSO/axis/ID columns are expected, not high-severity reuse."""
    if _series_id(a) == _series_id(b) or _series_column_key(a) == _series_column_key(b):
        return True
    if _looks_like_axis_or_id_column(a) or _looks_like_axis_or_id_column(b):
        return True
    return _looks_like_plain_control_column(a) and _looks_like_plain_control_column(b)


def _first_diff_signature(values: np.ndarray, k: int = 6) -> tuple[float, ...] | None:
    if values.size < 4:
        return None
    diffs = np.diff(values)
    take = min(k, diffs.size)
    return tuple(round(float(x), 6) for x in diffs[:take])


def _append_flag(flags: list[dict[str, Any]], seen: set[tuple[Any, ...]], flag: dict[str, Any]) -> None:
    key = (
        flag.get("kind"),
        tuple(sorted([flag.get("series_a", ""), flag.get("series_b", "")])),
        flag.get("difference"),
        flag.get("split_at"),
    )
    if key in seen:
        return
    seen.add(key)
    flags.append(flag)


def _series_digest(values: np.ndarray, decimals: int = 6) -> str:
    rounded = np.round(np.asarray(values, dtype=np.float64), decimals)
    return hashlib.sha1(rounded.tobytes()).hexdigest()


def _long_column_degenerate(column: dict[str, Any], values: np.ndarray) -> bool:
    if values.size < 4:
        return True
    if np.allclose(values, values[0]) or np.allclose(values, 0.0):
        return True
    label = f"{column.get('source', '')} {column.get('label', '')}".lower()
    coord_tokens = ("start", "end", "chr", "width", "position", "coord", "index", "rank")
    if any(tok in label for tok in coord_tokens) and _is_monotonic(values):
        return True
    if _is_monotonic(values) and np.allclose(values, np.round(values)) and float(np.nanmax(np.abs(values))) > 400:
        return True
    if _is_index_or_time_series(values, label):
        return True
    return False


def compare_long_numeric_series(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """O(N) whole-column screening for series longer than 2,000 rows."""
    prepared: list[dict[str, Any]] = []
    for column in columns:
        values = np.asarray(column["values"], dtype=np.float64)
        if _long_column_degenerate(column, values):
            continue
        prepared.append({**column, "_values": values})

    flags: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    identical_buckets: dict[str, list[int]] = {}
    diff_buckets: dict[str, list[int]] = {}
    ratio_buckets: dict[str, list[int]] = {}
    frac_buckets: dict[str, list[int]] = {}

    for idx, column in enumerate(prepared):
        values = column["_values"]
        identical_buckets.setdefault(_series_digest(values), []).append(idx)
        if values.size >= 2:
            diffs = np.diff(values)
            diff_buckets.setdefault(_series_digest(diffs), []).append(idx)
        positive = np.all(values > 1e-12)
        if positive:
            scaled = values / values[0]
            ratio_buckets.setdefault(_series_digest(scaled), []).append(idx)
        parts = fractional_parts(column)
        if _nontrivial_fractional_diversity(parts) and len(parts) >= TEMPLATED_MIN_LEN:
            frac_buckets.setdefault(hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest(), []).append(idx)

    def _emit_pairs(bucket: list[int], kind: str) -> None:
        if len(bucket) < 2:
            return
        for i in range(len(bucket)):
            for j in range(i + 1, len(bucket)):
                a = prepared[bucket[i]]
                b = prepared[bucket[j]]
                va = a["_values"]
                vb = b["_values"]
                if va.size != vb.size:
                    continue
                if _same_extracted_run(a, b, va, vb) or noise_shared_control_pair(a, b):
                    continue
                record = {**_pair_record(a, b, va, vb), "tier": "long_column", "overlap": int(va.size)}
                if kind == "identical_sequence":
                    if np.allclose(va, vb, atol=1e-9, rtol=0):
                        if not (_looks_like_gene_or_go_series(a) and _looks_like_gene_or_go_series(b) and _is_monotonic(va)):
                            _append_flag(flags, seen, {**record, "kind": "identical_sequence"})
                elif kind == "constant_difference":
                    delta = va - vb
                    if np.allclose(delta, delta[0], atol=1e-8, rtol=0) and not np.allclose(va, vb):
                        difference = float(delta[0])
                        if not noise_constant_difference(a, b, va, vb, difference):
                            _append_flag(flags, seen, {**record, "kind": "constant_difference", "difference": difference})
                elif kind == "constant_ratio":
                    if np.all(np.abs(vb) > 1e-12):
                        ratio = va / vb
                        if np.allclose(ratio, ratio[0], atol=1e-6, rtol=0) and not np.allclose(va, vb):
                            _append_flag(flags, seen, {**record, "kind": "constant_ratio", "ratio": float(ratio[0])})
                elif kind == "templated_decimal_sequence":
                    parts_a = fractional_parts(a)
                    parts_b = fractional_parts(b)
                    if parts_a == parts_b and not np.allclose(va, vb, atol=1e-9, rtol=0):
                        _append_flag(
                            flags,
                            seen,
                            {
                                **record,
                                "kind": "templated_decimal_sequence",
                                "match_ratio": 1.0,
                                "fractional_a": parts_a[:12],
                                "fractional_b": parts_b[:12],
                            },
                        )

    for bucket in identical_buckets.values():
        _emit_pairs(bucket, "identical_sequence")
    for bucket in diff_buckets.values():
        _emit_pairs(bucket, "constant_difference")
    for bucket in ratio_buckets.values():
        _emit_pairs(bucket, "constant_ratio")
    for bucket in frac_buckets.values():
        _emit_pairs(bucket, "templated_decimal_sequence")
    flags.sort(key=_flag_rank, reverse=True)
    return flags


def compare_numeric_series(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    short_columns = [column for column in columns if len(column.get("values") or []) <= LONG_SERIES_MIN_ROWS]
    long_columns = [column for column in columns if len(column.get("values") or []) > LONG_SERIES_MIN_ROWS]
    long_flags = compare_long_numeric_series(long_columns) if long_columns else []

    prepared: list[dict[str, Any]] = []
    for column in short_columns:
        values = np.asarray(column["values"], dtype=np.float64)
        if values.size < 4:
            continue
        if np.allclose(values, values[0]):
            continue
        prepared.append({**column, "_values": values})

    flags: list[dict[str, Any]] = list(long_flags)
    seen: set[tuple[Any, ...]] = set()
    identical_buckets: dict[tuple[float, ...], list[int]] = {}
    reordered_buckets: dict[tuple[float, ...], list[int]] = {}
    diff_buckets: dict[tuple[float, ...], list[int]] = {}
    frac_buckets: dict[tuple[str, ...], list[int]] = {}
    frac_multi_buckets: dict[tuple[str, ...], list[int]] = {}
    length_buckets: dict[int, list[int]] = {}

    for idx, column in enumerate(prepared):
        values = column["_values"]
        identical_buckets.setdefault(_series_key(values.tolist()), []).append(idx)
        reordered_buckets.setdefault(_series_key(sorted(values.tolist())), []).append(idx)
        signature = _first_diff_signature(values)
        if signature is not None:
            diff_buckets.setdefault(signature, []).append(idx)
        parts = fractional_parts(column)
        if _nontrivial_fractional_diversity(parts):
            frac_buckets.setdefault(tuple(parts), []).append(idx)
            if len(set(parts)) >= TEMPLATED_MULTISET_MIN_DISTINCT:
                frac_multi_buckets.setdefault(tuple(sorted(parts)), []).append(idx)
        length_buckets.setdefault(int(values.size), []).append(idx)

        # Do not emit self-comparisons of one extracted column against itself.

    def _consider_pair(i: int, j: int, *, expensive: bool) -> None:
        if i == j:
            return
        if i > j:
            i, j = j, i
        a = prepared[i]
        b = prepared[j]
        va = a["_values"]
        vb = b["_values"]
        if _same_extracted_run(a, b, va, vb) or noise_shared_control_pair(a, b):
            return
        if _series_id(a) == _series_id(b):
            return
        record = _pair_record(a, b, va, vb)

        aligned = _best_alignment(va, vb, lambda x, y: 1.0 if np.allclose(x, y, atol=1e-9, rtol=0) else None)
        if aligned is not None:
            wa, wb, meta = aligned
            axis_like = _label_looks_like_axis(a) and _label_looks_like_axis(b) and _is_monotonic(wa) and _is_monotonic(wb)
            if not (_looks_like_gene_or_go_series(a) or _looks_like_gene_or_go_series(b) or axis_like):
                _append_flag(flags, seen, {**record, "kind": "identical_sequence", **meta})
            return

        if va.size == vb.size and _series_key(sorted(va.tolist())) == _series_key(sorted(vb.tolist())):
            _append_flag(flags, seen, {**record, "kind": "reordered_identical_sequence"})
            return

        def _near(x: np.ndarray, y: np.ndarray) -> float | None:
            if np.mean(np.isclose(x, y, atol=1e-6, rtol=1e-4)) >= 0.9 and not np.allclose(x, y):
                return float(np.mean(np.isclose(x, y, atol=1e-6, rtol=1e-4)))
            return None

        near = _best_alignment(va, vb, _near)
        if near is not None:
            if not noise_near_identical_pair(a, b):
                _append_flag(flags, seen, {**record, "kind": "near_identical_sequence", **near[2]})
            return

        def _const_diff(x: np.ndarray, y: np.ndarray) -> float | None:
            diff = x - y
            if np.allclose(diff, diff[0], atol=1e-8, rtol=0) and not np.allclose(x, y):
                return 1.0
            return None

        const = _best_alignment(va, vb, _const_diff)
        if const is not None:
            wa, wb, meta = const
            difference = float((wa - wb)[0])
            if not noise_constant_difference(a, b, wa, wb, difference):
                _append_flag(
                    flags,
                    seen,
                    {**record, "kind": "constant_difference", "difference": difference, **meta},
                )
            return

        parts_a = fractional_parts(a)
        parts_b = fractional_parts(b)
        if _nontrivial_fractional_diversity(parts_a) and _nontrivial_fractional_diversity(parts_b):
            n = min(len(parts_a), len(parts_b))
            sequential = parts_a == parts_b or (
                length_difference_allowed(len(parts_a), len(parts_b))
                and (
                    parts_a[:n] == parts_b[:n]
                    or parts_a[-n:] == parts_b[-n:]
                    or _fractional_match_ratio(parts_a[:n], parts_b[:n]) >= 0.85
                )
            )
            distinct = len(set(parts_a) & set(parts_b))
            multiset = (
                len(set(parts_a)) >= TEMPLATED_MULTISET_MIN_DISTINCT
                and tuple(sorted(parts_a)) == tuple(sorted(parts_b))
            )
            if _looks_like_stat_output_column(a) and _looks_like_stat_output_column(b):
                sequential = False
                multiset = False
            values_differ = not (
                va.size == vb.size and np.allclose(va, vb, atol=1e-9, rtol=0)
            )
            if values_differ and (sequential or (multiset and distinct >= TEMPLATED_MULTISET_MIN_DISTINCT)):
                _append_flag(
                    flags,
                    seen,
                    {
                        **record,
                        "kind": "templated_decimal_sequence",
                        "match_ratio": round(
                            1.0 if parts_a == parts_b else _fractional_match_ratio(parts_a[:n], parts_b[:n]),
                            4,
                        ),
                        "fractional_a": parts_a[:12],
                        "fractional_b": parts_b[:12],
                    },
                )
                return

        if _looks_like_gene_or_go_series(a) or _looks_like_gene_or_go_series(b):
            return
        if not expensive or va.size != vb.size:
            return
        if np.all(np.abs(vb) > 1e-12):
            ratio = va / vb
            if np.allclose(ratio, ratio[0], atol=1e-6, rtol=0) and not np.allclose(va, vb):
                if not (
                    _is_small_integer_series(va)
                    and _is_small_integer_series(vb)
                    and abs(float(ratio[0]) - round(float(ratio[0]))) <= 1e-9
                ):
                    _append_flag(flags, seen, {**record, "kind": "constant_ratio", "ratio": float(ratio[0])})
                return
        if va.std() > 1e-12 and vb.std() > 1e-12:
            slope, intercept, r_value, _p, _stderr = stats.linregress(va, vb)
            if abs(r_value) >= 0.995 and abs(slope) > 1e-9:
                predicted = slope * va + intercept
                if np.allclose(predicted, vb, atol=1e-4, rtol=1e-3):
                    _append_flag(
                        flags,
                        seen,
                        {
                            **record,
                            "kind": "linear_relationship",
                            "slope": float(slope),
                            "intercept": float(intercept),
                            "r": float(r_value),
                        },
                    )

    compared: set[tuple[int, int]] = set()

    def _queue_bucket(bucket: list[int], *, expensive: bool) -> None:
        if len(bucket) < 2:
            return
        # Identical signatures can still explode if a workbook repeats one dummy series.
        limit = bucket if len(bucket) <= 80 else bucket[:80]
        for x in range(len(limit)):
            for y in range(x + 1, len(limit)):
                pair = (limit[x], limit[y]) if limit[x] < limit[y] else (limit[y], limit[x])
                if pair in compared:
                    continue
                compared.add(pair)
                _consider_pair(pair[0], pair[1], expensive=expensive)

    for bucket in identical_buckets.values():
        _queue_bucket(bucket, expensive=False)
    for bucket in reordered_buckets.values():
        _queue_bucket(bucket, expensive=False)
    for bucket in diff_buckets.values():
        _queue_bucket(bucket, expensive=False)
    for bucket in frac_buckets.values():
        _queue_bucket(bucket, expensive=False)
    for bucket in frac_multi_buckets.values():
        _queue_bucket(bucket, expensive=False)

    # Near-identical and remaining equal-length relationships stay inside length buckets.
    exhaustive_ok = len(prepared) <= 350
    for length, bucket in length_buckets.items():
        if length < 4:
            continue
        if exhaustive_ok:
            _queue_bucket(bucket, expensive=True)
            continue
        # Large runs: only compare neighbors that share a coarse prefix signature.
        prefix_buckets: dict[tuple[float, ...], list[int]] = {}
        for idx in bucket:
            prefix = _series_key(prepared[idx]["_values"][:3].tolist(), decimals=3)
            prefix_buckets.setdefault(prefix, []).append(idx)
        for group in prefix_buckets.values():
            _queue_bucket(group, expensive=True)

    # Unequal-length identical / constant-difference candidates share a first-diff prefix.
    short_diff_buckets: dict[tuple[float, ...], list[int]] = {}
    for idx, column in enumerate(prepared):
        signature = _first_diff_signature(column["_values"], k=4)
        if signature is not None:
            short_diff_buckets.setdefault(signature, []).append(idx)
    for bucket in short_diff_buckets.values():
        if len(bucket) < 2 or len(bucket) > 120:
            continue
        for x in range(len(bucket)):
            for y in range(x + 1, len(bucket)):
                i, j = bucket[x], bucket[y]
                if prepared[i]["_values"].size == prepared[j]["_values"].size:
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in compared:
                    continue
                compared.add(pair)
                _consider_pair(pair[0], pair[1], expensive=False)

    flags.sort(key=_flag_rank, reverse=True)
    return flags


def _flag_rank(flag: dict[str, Any]) -> tuple[Any, ...]:
    kind = flag.get("kind")
    priority = {
        "templated_decimal_sequence": 6,
        "identical_sequence": 5,
        "constant_difference": 5,
        "near_identical_sequence": 4,
        "reordered_identical_sequence": 3,
        "constant_ratio": 2,
        "linear_relationship": 1,
    }.get(kind, 0)
    difference = abs(float(flag.get("difference") or 0.0))
    fractional_offset = 1 if kind == "constant_difference" and abs(difference - round(difference)) > 1e-9 else 0
    return (priority, fractional_offset, float(flag.get("match_ratio") or 0.0), int(flag.get("overlap") or flag.get("n_a") or 0))


def load_csv_columns(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    columns = numeric_columns_from_table(rows, source=path.name)
    # Also scan rows so horizontally laid-out groups remain comparable.
    if rows:
        width = max((len(row) for row in rows), default=0)
        transposed = [[row[col] if col < len(row) else "" for row in rows] for col in range(width)]
        columns.extend(_xlsx_vertical_runs(transposed, source=f"{path.name}:rows"))
    return _dedupe_columns(columns)


def _decimals_from_format(number_format: str | None) -> int | None:
    if not number_format:
        return None
    fmt = number_format.split(";")[0]
    if "." not in fmt:
        return None
    frac = []
    for char in fmt.split(".", 1)[1]:
        if char in {"0", "#"}:
            frac.append(char)
        elif frac:
            break
    return len(frac) if frac else None


def _cell_token(value: Any, number_format: str | None = None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        decimals = _decimals_from_format(number_format)
        if value != 0.0 and (abs(value) < 1e-6 or abs(value) >= 1e12):
            return f"{value:.12g}"
        compact = f"{value:.12f}".rstrip("0").rstrip(".")
        compact_decimals = len(compact.split(".", 1)[1]) if "." in compact else 0
        if decimals is not None:
            # Keep stored precision when the display format would hide digits such as .903.
            if compact_decimals > decimals:
                return compact if compact else "0"
            return f"{value:.{decimals}f}"
        return compact if compact else "0"
    return str(value).strip()


def _trim_sheet_rows(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return []
    last_row = -1
    last_col = -1
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            if str(cell).strip():
                last_row = r_idx
                last_col = max(last_col, c_idx)
    if last_row < 0:
        return []
    trimmed = []
    for row in rows[: last_row + 1]:
        trimmed.append([(row[c] if c < len(row) else "") for c in range(last_col + 1)])
    return trimmed


def _sheet_numeric_shape(rows: list[list[str]]) -> tuple[int, int]:
    numeric_rows = 0
    numeric_cols: set[int] = set()
    for row in rows:
        row_hits = 0
        for c_idx, cell in enumerate(row):
            token = str(cell).strip()
            if token and coerce_numeric_token(token) is not None:
                row_hits += 1
                numeric_cols.add(c_idx)
        if row_hits >= 1:
            numeric_rows += 1
    return numeric_rows, len(numeric_cols)


def coerce_numeric_token(token: str) -> str | None:
    """Return a plain numeric token, accepting thousands separators and trailing %."""
    text = str(token).strip().replace("\u00a0", "").replace("−", "-").replace("–", "-")
    if not text:
        return None
    if text.endswith("%"):
        text = text[:-1].strip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][-+]?\d+)?", text):
        text = text.replace(",", "")
    if re.fullmatch(NUM_TOKEN, text):
        return text
    return None


def _normalize_sheet_token(token: str) -> str:
    text = str(token).strip()
    if not text:
        return ""
    numeric = coerce_numeric_token(text)
    if numeric is not None:
        try:
            return _cell_token(float(numeric))
        except ValueError:
            return numeric
    return text


def _rows_from_openpyxl(path: Path) -> list[tuple[str, list[list[str]]]]:
    import openpyxl

    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sheets: list[tuple[str, list[list[str]]]] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[list[str]] = []
            for row in sheet.iter_rows():
                tokens = [
                    _cell_token(getattr(cell, "value", None), getattr(cell, "number_format", None))
                    for cell in row
                ]
                used = 0
                for idx, token in enumerate(tokens, start=1):
                    if token:
                        used = idx
                rows.append(tokens[:used] if used else [])
            sheets.append((sheet.title, _trim_sheet_rows(rows)))
    finally:
        workbook.close()
    return sheets


def _rows_from_calamine(path: Path) -> list[tuple[str, list[list[str]]]] | None:
    try:
        from python_calamine import CalamineWorkbook
    except ImportError:
        return None
    workbook = CalamineWorkbook.from_path(str(path))
    sheets: list[tuple[str, list[list[str]]]] = []
    for name in workbook.sheet_names:
        raw_rows = workbook.get_sheet_by_name(name).to_python()
        rows = [[_normalize_sheet_token(cell) for cell in row] for row in raw_rows]
        sheets.append((name, _trim_sheet_rows(rows)))
    return sheets


def _load_xlsx_sheet_rows(path: Path) -> list[tuple[str, list[list[str]]]]:
    try:
        import sys

        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from xlsx_fast import read_xlsx_sheets, sheet_to_rows

        sheets = []
        for sheet in read_xlsx_sheets(path):
            rows = [[_normalize_sheet_token(cell) for cell in row] for row in sheet_to_rows(sheet)]
            sheets.append((sheet["name"], _trim_sheet_rows(rows)))
        if sheets:
            return sheets
    except Exception:
        pass
    calamine_sheets = _rows_from_calamine(path)
    if calamine_sheets is not None:
        return calamine_sheets
    try:
        return _rows_from_openpyxl(path)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("openpyxl is required to read .xlsx source data") from exc


def load_xlsx_columns(
    path: str | Path,
    *,
    skipped_large_sheets: list[dict[str, Any]] | None = None,
    large_sheets_tiered_screened: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    path = Path(path)
    columns: list[dict[str, Any]] = []
    skipped = skipped_large_sheets if skipped_large_sheets is not None else []
    tiered = large_sheets_tiered_screened if large_sheets_tiered_screened is not None else []
    for sheet_name, trimmed in _load_xlsx_sheet_rows(path):
        numeric_rows, numeric_cols = _sheet_numeric_shape(trimmed)
        if numeric_rows > EXTREME_SHEET_ROWS or numeric_cols > EXTREME_SHEET_NUMERIC_COLS:
            skipped.append(
                {
                    "file": path.name,
                    "sheet": sheet_name,
                    "reason": "extreme_oom_guardrail",
                    "numeric_rows": numeric_rows,
                    "numeric_cols": numeric_cols,
                }
            )
            continue
        source = f"{path.name}:{sheet_name}"
        if numeric_rows > LONG_SERIES_MIN_ROWS:
            sheet_columns = _xlsx_whole_columns(trimmed, source=source)
            for column in sheet_columns:
                column["tier"] = "long_column" if len(column["values"]) > LONG_SERIES_MIN_ROWS else "short_column"
            columns.extend(sheet_columns)
            tiered.append(
                {
                    "file": path.name,
                    "sheet": sheet_name,
                    "numeric_rows": numeric_rows,
                    "numeric_cols": numeric_cols,
                    "series": len(sheet_columns),
                    "tier": "long_column_o_n",
                }
            )
            continue
        sheet_columns = _xlsx_vertical_runs(trimmed, source=source)
        columns.extend(sheet_columns)
        if trimmed:
            width = max((len(row) for row in trimmed), default=0)
            transposed = []
            for col in range(width):
                transposed.append([row[col] if col < len(row) else "" for row in trimmed])
            columns.extend(_xlsx_vertical_runs(transposed, source=f"{source}:rows"))
    return _dedupe_columns(columns)


def _xlsx_whole_columns(rows: list[list[str]], *, source: str) -> list[dict[str, Any]]:
    """Extract one numeric series per column, skipping blank cells instead of splitting runs."""
    if not rows:
        return []
    width = max(len(row) for row in rows)
    columns: list[dict[str, Any]] = []
    for col in range(width):
        values: list[float] = []
        tokens: list[str] = []
        label_bits: list[str] = []
        start = 0
        for idx, row in enumerate(rows):
            cell = row[col].strip() if col < len(row) else ""
            numeric = coerce_numeric_token(cell) if cell else None
            if numeric is not None:
                if not values:
                    start = idx
                    label_bits = _nearby_labels(rows, idx, col)
                values.append(parse_number(numeric))
                tokens.append(numeric)
        if len(values) >= 4:
            label = "/".join(label_bits) if label_bits else f"c{col}r{start}"
            columns.append({"source": source, "label": label, "values": values, "tokens": tokens})
    return columns


def _xlsx_vertical_runs(rows: list[list[str]], *, source: str) -> list[dict[str, Any]]:
    if not rows:
        return []
    width = max(len(row) for row in rows)
    columns: list[dict[str, Any]] = []
    for col in range(width):
        run: list[float] = []
        tokens: list[str] = []
        label_bits: list[str] = []
        start = 0
        for idx, row in enumerate(rows + [[]]):
            cell = row[col].strip() if col < len(row) else ""
            numeric = coerce_numeric_token(cell) if cell else None
            if numeric is not None:
                if not run:
                    start = idx
                    label_bits = _nearby_labels(rows, idx, col)
                run.append(parse_number(numeric))
                tokens.append(numeric)
                continue
            if len(run) >= 4:
                label = "/".join(label_bits) if label_bits else f"c{col}r{start}"
                columns.append({"source": source, "label": label, "values": run, "tokens": tokens})
            run = []
            tokens = []
    return columns


def _nearby_labels(rows: list[list[str]], row_idx: int, col: int) -> list[str]:
    labels: list[str] = []
    for r in range(max(0, row_idx - 4), row_idx):
        for c in range(max(0, col - 2), col + 1):
            if r < len(rows) and c < len(rows[r]):
                cell = rows[r][c].strip()
                if cell and not re.fullmatch(NUM_TOKEN, cell) and cell not in labels:
                    labels.append(cell)
    return labels[:4]


def _dedupe_columns(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, tuple[float, ...]]] = set()
    unique = []
    for column in columns:
        key = (column["source"], column["label"], _series_key(column["values"]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(column)
    return unique


def _column_is_trivial_for_digits(column: dict[str, Any]) -> bool:
    values = np.asarray(column.get("values") or [], dtype=np.float64)
    tokens = [str(t) for t in (column.get("tokens") or [])]
    label = f"{column.get('source', '')} {column.get('label', '')}".lower()
    if values.size == 0:
        return True
    long_column = values.size > LONG_SERIES_MIN_ROWS or column.get("tier") == "long_column"
    if _looks_like_gene_or_go_series(column) and not long_column:
        return True
    if any(tok in label for tok in ("time", "day", "week", "index", "rank", "id")):
        if _is_small_integer_series(values) or _is_monotonic(values):
            return True
    if all("." not in token for token in tokens):
        return True
    unique = set(np.round(values, 6).tolist())
    if unique <= {0.0, 1.0}:
        return True
    if _is_index_or_time_series(values, label):
        return True
    decimal_tokens = [token for token in tokens if "." in token]
    return len(decimal_tokens) < 4


def last_significant_decimal_digit(token: str) -> int | None:
    cleaned = token.strip().lstrip("+-")
    if "." not in cleaned:
        return None
    frac = cleaned.split(".", 1)[1].rstrip("0")
    if not frac or not frac[-1].isdigit():
        return None
    return int(frac[-1])


def trailing_digit_distribution(digits: list[int], *, min_n: int = TRAILING_DIGIT_MIN_N) -> dict[str, Any]:
    if len(digits) < min_n:
        return {"applicable": False, "n": len(digits), "reason": f"Need at least {min_n} trailing digits."}
    counts = np.array([digits.count(d) for d in range(10)], dtype=np.float64)
    expected = np.full(10, len(digits) / 10.0)
    chi2, p = stats.chisquare(counts, expected)
    proportions = (counts / len(digits)).tolist()
    top_digit = int(np.argmax(counts))
    top_count = int(counts[top_digit])
    top_share = float(proportions[top_digit])
    digit5_count = int(counts[5])
    digit5_share = float(proportions[5])
    # Large scRNA-seq sheets make tiny 11–13% skews statistically significant.
    # Require both significance and a practical concentration / effect-size threshold.
    cramers_v = float(math.sqrt(max(chi2, 0.0) / (len(digits) * 9.0)))
    significant = bool(p < 0.01)
    effect = bool(top_share >= 0.18 or cramers_v >= 0.12 or digit5_share >= 0.20)
    flagged = bool(significant and effect)
    return {
        "applicable": True,
        "n": len(digits),
        "counts": counts.astype(int).tolist(),
        "proportions": [round(x, 4) for x in proportions],
        "chi2": float(chi2),
        "p": float(p),
        "cramers_v": round(cramers_v, 4),
        "top_digit": top_digit,
        "top_count": top_count,
        "top_share": round(top_share, 4),
        "digit5_count": digit5_count,
        "digit5_share": round(digit5_share, 4),
        "flagged": flagged,
    }


def source_trailing_digit_checks(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = {"overall": []}
    # Prefer column scans; row scans duplicate the same spreadsheet cells.
    preferred = [column for column in columns if not str(column.get("source") or "").endswith(":rows")]
    pool = preferred or columns
    for column in pool:
        if _column_is_trivial_for_digits(column):
            continue
        source = str(column.get("source") or "")
        workbook = source.split(":")[0]
        sheet = source.split(":")[1] if ":" in source else ""
        digits = []
        for token in column.get("tokens") or []:
            digit = last_significant_decimal_digit(str(token))
            if digit is not None:
                digits.append(digit)
        if not digits:
            continue
        groups["overall"].extend(digits)
        groups.setdefault(f"workbook:{workbook}", []).extend(digits)
        if sheet:
            groups.setdefault(f"sheet:{workbook}:{sheet}", []).extend(digits)
    results = []
    for name, digits in groups.items():
        check = trailing_digit_distribution(digits)
        check["scope"] = name
        results.append(check)
    return results


def load_source_data(
    paths: Iterable[str | Path],
    *,
    meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    columns: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    tiered: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            columns.extend(load_csv_columns(path))
        elif suffix in {".xlsx", ".xlsm"}:
            columns.extend(
                load_xlsx_columns(
                    path,
                    skipped_large_sheets=skipped,
                    large_sheets_tiered_screened=tiered,
                )
            )
        else:
            raise ValueError(f"Unsupported source-data file: {path}")
    if meta is not None:
        meta["skipped_large_sheets"] = skipped
        meta["large_sheets_tiered_screened"] = tiered
        meta["source_series"] = len(columns)
    return columns


def fixed_sd_percent_of_mean(pairs: list[tuple[float, float]], tol: float = 0.02) -> dict[str, Any]:
    usable = [(mean, sd) for mean, sd in pairs if abs(mean) > 1e-12 and sd >= 0]
    if len(usable) < 4:
        return {"applicable": False, "n": len(usable)}
    ratios = np.array([sd / abs(mean) for mean, sd in usable], dtype=np.float64)
    mean_ratio = float(ratios.mean())
    spread = float(ratios.std())
    flagged = mean_ratio > 0 and spread <= tol and (ratios.max() - ratios.min()) <= 3 * tol
    return {
        "applicable": True,
        "n": len(usable),
        "mean_ratio": round(mean_ratio, 6),
        "ratio_sd": round(spread, 6),
        "flagged": bool(flagged),
    }


def welch_p(mean_a: float, sd_a: float, n_a: int, mean_b: float, sd_b: float, n_b: int) -> dict[str, Any]:
    if min(n_a, n_b) < 2 or sd_a < 0 or sd_b < 0:
        return {"applicable": False}
    se2 = (sd_a ** 2) / n_a + (sd_b ** 2) / n_b
    if se2 <= 0:
        return {"applicable": False}
    t_stat = (mean_a - mean_b) / math.sqrt(se2)
    df_num = se2 ** 2
    df_den = ((sd_a ** 2) / n_a) ** 2 / (n_a - 1) + ((sd_b ** 2) / n_b) ** 2 / (n_b - 1)
    df = df_num / df_den if df_den > 0 else float(n_a + n_b - 2)
    p = float(2 * stats.t.sf(abs(t_stat), df))
    return {"applicable": True, "t": float(t_stat), "df": float(df), "p": p}


def parse_significance_marker(text: str) -> str | None:
    match = SIG_MARKER_RE.search(text)
    if not match:
        return None
    marker = match.group("marker").lower().replace(" ", "")
    if marker in {"ns", "n.s.", "p=ns", "p=n.s."} or marker.startswith("p=ns"):
        return "ns"
    if "*" in marker or marker.startswith("p<"):
        return "significant"
    return None


def welch_marker_checks(text: str) -> list[dict[str, Any]]:
    groups = []
    for match in MEAN_SD_N_RE.finditer(text):
        if not match.group("n"):
            continue
        groups.append(
            {
                "mean": parse_number(match.group("mean")),
                "sd": parse_number(match.group("sd")),
                "n": int(match.group("n")),
                "span": match.group(0),
                "end": match.end(),
                "start": match.start(),
            }
        )
    flags = []
    for i in range(len(groups) - 1):
        left, right = groups[i], groups[i + 1]
        window = text[left["start"] : min(len(text), right["end"] + 80)]
        marker = parse_significance_marker(window)
        if marker is None:
            continue
        result = welch_p(left["mean"], left["sd"], left["n"], right["mean"], right["sd"], right["n"])
        if not result.get("applicable"):
            continue
        computed_sig = result["p"] < 0.05
        mismatch = (marker == "significant" and not computed_sig) or (marker == "ns" and computed_sig)
        if mismatch:
            flags.append(
                {
                    "group_a": left,
                    "group_b": right,
                    "marker": marker,
                    "welch": result,
                    "window": window[:160],
                }
            )
    return flags


def strip_back_matter(text: str) -> str:
    """Drop References / Bibliography / Acknowledgements so page ranges are not parsed as n (%)."""
    match = BACK_MATTER_RE.search(text or "")
    if match:
        return text[: match.start()]
    # Some PDFs emit the heading without a clean line break.
    loose = re.search(
        r"(?i)(?:\n|\A)\s*(references|bibliography|acknowledgements|acknowledgments)\s*(?:\n|$)",
        text or "",
    )
    if loose:
        return text[: loose.start()]
    return text or ""


def _table1_percent_match_ok(line: str, match: re.Match[str], text_window: str) -> bool:
    raw = match.group(0)
    pct_token = match.group("pct")
    has_percent = bool(match.group("pct_sign"))
    if PAGE_RANGE_YEAR_RE.search(line) or YEAR_PAREN_RE.search(raw):
        return False
    if re.fullmatch(r"(?:19|20)\d{2}", pct_token or ""):
        return False
    if STAGING_PERCENT_RE.search(line):
        # Clinical staging prose such as "T3 (42.55%)" or "Stage II (30.1%)" is not n (%).
        prefix = line[: match.start()]
        if re.search(r"(?i)(?:t[0-4][a-c]?|n[0-3]|m[01]|stage\s*[0-4ivx]+|[ivx]{1,4})\s*$", prefix):
            return False
        if re.search(r"(?i)\b(?:t[0-4]|stage)\b", line) and not TABLE1_CONTEXT_RE.search(line):
            return False
    # Require an explicit percent sign so mean (SD) values are not treated as n (%).
    return bool(has_percent)


def _parse_table_total(line: str, *, in_table1: bool) -> int | None:
    total = TOTAL_N_RE.search(line)
    if total:
        return parse_sample_size(total.group(1))
    labeled = LABELED_TOTAL_RE.search(line)
    if labeled:
        return parse_sample_size(labeled.group(1))
    if in_table1:
        bare = BARE_TOTAL_LINE_RE.match(line)
        if bare:
            value = parse_sample_size(bare.group(1))
            if value is not None and 8 <= value <= 20000:
                return value
    return None


def table1_checks(text: str) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    text = strip_back_matter(text)
    lines = text.splitlines()
    current_n = None
    subgroup_counts: list[int] = []
    subgroup_line = None
    in_table1 = False
    table1_n = None
    for idx, line in enumerate(lines):
        window = "\n".join(lines[max(0, idx - 3) : idx + 1])
        if TABLE1_HEADER_RE.search(line):
            in_table1 = True
            table1_n = None
            # A methods-section n such as n = 4 must not leak into Table 1.
            current_n = None
            subgroup_counts = []
        parsed_total = _parse_table_total(line, in_table1=in_table1)
        if parsed_total:
            if current_n is not None and subgroup_counts:
                total = sum(subgroup_counts)
                multi_partition = any(abs(total - k * current_n) <= 1 for k in (2, 3, 4))
                plausible = current_n * 0.5 <= total <= current_n * 1.35
                if total != current_n and len(subgroup_counts) >= 2 and not multi_partition and plausible:
                    flags.append(
                        {
                            "kind": "subgroup_count_mismatch",
                            "reported_n": current_n,
                            "subgroup_sum": total,
                            "counts": subgroup_counts,
                            "line": subgroup_line,
                        }
                    )
            current_n = parsed_total
            if in_table1 and (table1_n is None or parsed_total >= table1_n):
                table1_n = parsed_total
            subgroup_counts = []
            subgroup_line = line
        for match in N_PERCENT_RE.finditer(line):
            if not _table1_percent_match_ok(line, match, window):
                continue
            count = int(match.group("count"))
            pct = parse_number(match.group("pct"))
            denom = current_n or table1_n
            if denom:
                if count > denom:
                    continue
                expected = 100.0 * count / denom
                if abs(expected - pct) > 0.6 and abs(expected - pct) / max(expected, 1e-6) > 0.08:
                    flags.append(
                        {
                            "kind": "percent_count_mismatch",
                            "count": count,
                            "reported_percent": pct,
                            "expected_percent": round(expected, 2),
                            "n": denom,
                            "line": line.strip(),
                        }
                    )
            subgroup_counts.append(count)
            subgroup_line = line
        if in_table1 and idx + 1 < len(lines) and TABLE1_HEADER_RE.search(lines[idx + 1] or ""):
            in_table1 = False
    denom = current_n or table1_n
    if denom is not None and subgroup_counts and len(subgroup_counts) >= 2:
        total = sum(subgroup_counts)
        multi_partition = any(abs(total - k * denom) <= 1 for k in (2, 3, 4))
        plausible = denom * 0.5 <= total <= denom * 1.35
        if total != denom and not multi_partition and plausible:
            flags.append(
                {
                    "kind": "subgroup_count_mismatch",
                    "reported_n": denom,
                    "subgroup_sum": total,
                    "counts": subgroup_counts,
                    "line": subgroup_line,
                }
            )
    return flags


CARLISLE_STATUS = {
    "implemented": False,
    "reason": (
        "A Carlisle-style baseline balance test is not implemented. "
        "A correct test needs a complete baseline table, distributional assumptions, "
        "and Monte Carlo calibration; shipping a partial version would be misleading."
    ),
}
