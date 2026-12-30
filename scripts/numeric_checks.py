"""Additional numeric screening checks: GRIMMER, source data, tables, and Table 1.

Flags are screening signals for human review, not proof of fabrication.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

NUM = r"[-+]?(?:\d+\.\d+|\.\d+|\d+)"
N_PERCENT_RE = re.compile(
    rf"(?P<count>\d+)\s*[\(（]\s*(?P<pct>{NUM})\s*%?\s*[\)）]"
)
TOTAL_N_RE = re.compile(r"\b(?:n|N)\s*=\s*(\d+)")
MEAN_SD_N_RE = re.compile(
    rf"(?P<mean>{NUM})\s*(?:±|\+/-|\+\/-)\s*(?P<sd>{NUM})"
    rf"(?:[^\n]{{0,48}}?\bn\s*=\s*(?P<n>\d+))?",
    re.IGNORECASE,
)
SIG_MARKER_RE = re.compile(
    r"(?P<marker>p\s*[<＜]\s*0\.0*5|p\s*[<＜]\s*0\.01|p\s*[<＜]\s*0\.001|"
    r"p\s*=\s*(?:ns|n\.s\.)|\bns\b|\*{1,3}|＃|#)",
    re.IGNORECASE,
)


def parse_number(token: str) -> float:
    return float(token.strip())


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


def _series_key(values: list[float], decimals: int = 6) -> tuple[float, ...]:
    return tuple(round(float(v), decimals) for v in values)


def compare_numeric_series(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            a = columns[i]
            b = columns[j]
            va = np.asarray(a["values"], dtype=np.float64)
            vb = np.asarray(b["values"], dtype=np.float64)
            if va.size < 4 or vb.size < 4:
                continue
            if np.allclose(va, va[0]) and np.allclose(vb, vb[0]):
                continue
            # The same extracted run can appear twice after row/column scans.
            if (
                a["label"] == b["label"]
                and a["source"].split(":")[0] == b["source"].split(":")[0]
                and va.size == vb.size
                and np.allclose(va, vb)
            ):
                continue
            record = {
                "series_a": f"{a['source']}:{a['label']}",
                "series_b": f"{b['source']}:{b['label']}",
                "n_a": int(va.size),
                "n_b": int(vb.size),
            }
            if va.size == vb.size and np.allclose(va, vb, atol=1e-9, rtol=0):
                flags.append({**record, "kind": "identical_sequence"})
                continue
            if va.size == vb.size and _series_key(sorted(va.tolist())) == _series_key(sorted(vb.tolist())):
                flags.append({**record, "kind": "reordered_identical_sequence"})
                continue
            if va.size == vb.size:
                if np.mean(np.isclose(va, vb, atol=1e-6, rtol=1e-4)) >= 0.9 and not np.allclose(va, vb):
                    flags.append({**record, "kind": "near_identical_sequence"})
                    continue
                diff = va - vb
                if np.allclose(diff, diff[0], atol=1e-8, rtol=0) and not np.allclose(va, vb):
                    flags.append({**record, "kind": "constant_difference", "difference": float(diff[0])})
                    continue
                if np.all(np.abs(vb) > 1e-12):
                    ratio = va / vb
                    if np.allclose(ratio, ratio[0], atol=1e-6, rtol=0) and not np.allclose(va, vb):
                        flags.append({**record, "kind": "constant_ratio", "ratio": float(ratio[0])})
                        continue
                if va.std() > 1e-12 and vb.std() > 1e-12:
                    slope, intercept, r_value, _p, _stderr = stats.linregress(va, vb)
                    if abs(r_value) >= 0.995 and abs(slope) > 1e-9:
                        predicted = slope * va + intercept
                        if np.allclose(predicted, vb, atol=1e-4, rtol=1e-3):
                            flags.append(
                                {
                                    **record,
                                    "kind": "linear_relationship",
                                    "slope": float(slope),
                                    "intercept": float(intercept),
                                    "r": float(r_value),
                                }
                            )
    return flags


def load_csv_columns(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    return numeric_columns_from_table(rows, source=path.name)


def load_xlsx_columns(path: str | Path) -> list[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("openpyxl is required to read .xlsx source data") from exc
    path = Path(path)
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    columns: list[dict[str, Any]] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[list[str]] = []
            for row in sheet.iter_rows(values_only=True):
                rows.append(["" if cell is None else str(cell).strip() for cell in row])
            # Spreadsheet blocks are often laid out horizontally; scan both orientations.
            # Prefer contiguous runs so unrelated spreadsheet blocks are not concatenated.
            columns.extend(_xlsx_vertical_runs(rows, source=f"{path.name}:{sheet.title}"))
            if rows:
                width = max((len(row) for row in rows), default=0)
                transposed = []
                for col in range(width):
                    transposed.append([row[col] if col < len(row) else "" for row in rows])
                columns.extend(_xlsx_vertical_runs(transposed, source=f"{path.name}:{sheet.title}:rows"))
    finally:
        workbook.close()
    return _dedupe_columns(columns)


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
            if cell and re.fullmatch(NUM, cell):
                if not run:
                    start = idx
                    label_bits = _nearby_labels(rows, idx, col)
                run.append(parse_number(cell))
                tokens.append(cell)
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
                if cell and not re.fullmatch(NUM, cell) and cell not in labels:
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


def load_source_data(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    columns: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            columns.extend(load_csv_columns(path))
        elif suffix in {".xlsx", ".xlsm"}:
            columns.extend(load_xlsx_columns(path))
        else:
            raise ValueError(f"Unsupported source-data file: {path}")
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


def table1_checks(text: str) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    lines = text.splitlines()
    current_n = None
    subgroup_counts: list[int] = []
    subgroup_line = None
    for line in lines:
        total = TOTAL_N_RE.search(line)
        if total:
            if current_n is not None and subgroup_counts:
                if sum(subgroup_counts) != current_n and len(subgroup_counts) >= 2:
                    flags.append(
                        {
                            "kind": "subgroup_count_mismatch",
                            "reported_n": current_n,
                            "subgroup_sum": sum(subgroup_counts),
                            "counts": subgroup_counts,
                            "line": subgroup_line,
                        }
                    )
            current_n = int(total.group(1))
            subgroup_counts = []
            subgroup_line = line
        for match in N_PERCENT_RE.finditer(line):
            count = int(match.group("count"))
            pct = parse_number(match.group("pct"))
            if current_n:
                expected = 100.0 * count / current_n
                if abs(expected - pct) > 0.6 and abs(expected - pct) / max(expected, 1e-6) > 0.08:
                    flags.append(
                        {
                            "kind": "percent_count_mismatch",
                            "count": count,
                            "reported_percent": pct,
                            "expected_percent": round(expected, 2),
                            "n": current_n,
                            "line": line.strip(),
                        }
                    )
            subgroup_counts.append(count)
            subgroup_line = line
    if current_n is not None and subgroup_counts and len(subgroup_counts) >= 2:
        if sum(subgroup_counts) != current_n:
            flags.append(
                {
                    "kind": "subgroup_count_mismatch",
                    "reported_n": current_n,
                    "subgroup_sum": sum(subgroup_counts),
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
