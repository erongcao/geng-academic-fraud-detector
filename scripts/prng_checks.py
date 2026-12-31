"""Synthetic uniform-noise fingerprints and PRNG seed inversion.

Layer 1 (`synthetic_uniform_noise`) is an informational review lead: genuine
uniform experimental designs can look similar, so this flag alone must not
escalate a paper to ``review_strongly``.

Layer 2 (`prng_seed_match`) is a high-severity mathematical reproduction of
published values from a named generator and seed. It still does not establish
intent; screening flags remain for human review.
"""

from __future__ import annotations

import csv
import math
import random
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

from numeric_checks import (
    NUM_TOKEN,
    _is_monotonic,
    _load_xlsx_sheet_rows,
    _looks_like_gene_or_go_series,
    _looks_like_stat_output_column,
    parse_number,
)

LAYER1_MIN_N = 50
PRNG_MIN_N = 20
PRNG_FAST_MIN_N = 30
PREFIX_K = 24
PREFIX_CORR_K = 20
PREFIX_R_CANDIDATE = 0.998
CONFIRM_R = 0.9999
CONFIRM_MATCH_RATE = 0.98
CONFIRM_MATCH_MIN_R = 0.999
WORKBOOK_TIME_BUDGET_S = 2.0
DEFAULT_DATE_START = date(2022, 1, 1)
DEFAULT_DATE_END = date(2026, 12, 31)
KURTOSIS_RANGE = (-1.35, -1.05)
MAX_ABS_LAG1 = 0.12
MAX_KS_DISTANCE = 0.12

SKIP_LABEL_TOKENS = (
    "time",
    "day",
    "days",
    "week",
    "hour",
    "month",
    "index",
    "rank",
    "patient_id",
    "sample_id",
    "subject",
    "gene",
    "ensembl",
    "fpkm",
    "tpm",
    "rpkm",
    "umi",
    "barcode",
    "pvalue",
    "p-value",
    "p_val",
    "pval",
    "padj",
    "p.adj",
    "qvalue",
    "fdr",
)

COMMON_FIXED_SEEDS = (
    list(range(0, 101))
    + [123, 1234, 12345, 123456, 999, 1000, 1337, 31415, 20240101]
    + list(range(2020, 2028))
)

GENERATORS = ("numpy_mt19937", "numpy_pcg64", "python_random")

_PREFIX_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _finite(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]


def infer_decimal_places(tokens: Iterable[str] | None, values: np.ndarray | None = None) -> int:
    places = 0
    if tokens:
        for token in tokens:
            cleaned = str(token).strip()
            if "." not in cleaned:
                continue
            frac = cleaned.split(".", 1)[1]
            frac = re.split(r"[eE]", frac, maxsplit=1)[0]
            places = max(places, len(frac.rstrip()) if frac else 0)
    if places == 0 and values is not None:
        finite = _finite(values)
        for value in finite[:80]:
            text = f"{float(value):.12f}".rstrip("0").rstrip(".")
            if "." in text:
                places = max(places, min(6, len(text.split(".", 1)[1])))
    return int(min(max(places, 0), 8))


def _label_blob(column: dict[str, Any]) -> str:
    return f"{column.get('source', '')} {column.get('label', '')}".lower()


def _looks_like_skipped_label(column: dict[str, Any]) -> bool:
    blob = _label_blob(column)
    if _looks_like_gene_or_go_series(column) or _looks_like_stat_output_column(column):
        return True
    return any(tok in blob for tok in SKIP_LABEL_TOKENS)


def _is_integer_series(values: np.ndarray) -> bool:
    finite = _finite(values)
    if finite.size == 0:
        return False
    return bool(np.allclose(finite, np.round(finite), atol=1e-9, rtol=0.0))


def _is_binary_series(values: np.ndarray) -> bool:
    finite = _finite(values)
    if finite.size == 0:
        return False
    uniq = set(np.round(finite, 8).tolist())
    return uniq <= {0.0, 1.0}


def _is_sparse_zero(values: np.ndarray) -> bool:
    finite = _finite(values)
    if finite.size == 0:
        return False
    return float(np.mean(np.abs(finite) <= 1e-15)) >= 0.40


def _is_probability_like(values: np.ndarray, label: str) -> bool:
    finite = _finite(values)
    if finite.size < 4:
        return False
    in_unit = bool(np.all((finite >= 0.0) & (finite <= 1.0)))
    if not in_unit:
        return False
    tokens = ("p_val", "pval", "p-value", "pvalue", "padj", "p.adj", "qvalue", "q_val", "fdr")
    return any(tok in label for tok in tokens)


def column_skip_reason(column: dict[str, Any], *, min_n: int) -> str | None:
    values = np.asarray(column.get("values") or [], dtype=np.float64)
    finite = _finite(values)
    label = _label_blob(column)
    if finite.size < min_n:
        return "too_short"
    if _looks_like_skipped_label(column):
        return "label"
    if _is_binary_series(finite):
        return "binary"
    if _is_integer_series(finite):
        return "integer"
    if _is_sparse_zero(finite):
        return "sparse_zero"
    if _is_probability_like(finite, label):
        return "p_value"
    if _is_monotonic(finite):
        return "monotonic"
    source = str(column.get("source") or "")
    if source.endswith(":rows"):
        return "row_scan"
    return None


def lag1_autocorr(values: np.ndarray) -> float:
    finite = _finite(values)
    if finite.size < 3:
        return 0.0
    a = finite[:-1]
    b = finite[1:]
    if float(np.std(a)) < 1e-15 or float(np.std(b)) < 1e-15:
        return 0.0
    corr = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(corr) else corr


def uniform_noise_fingerprint(column: dict[str, Any]) -> dict[str, Any]:
    """Layer 1: informational fingerprint for synthetic uniform white noise."""
    skip = column_skip_reason(column, min_n=LAYER1_MIN_N)
    values = np.asarray(column.get("values") or [], dtype=np.float64)
    finite = _finite(values)
    result: dict[str, Any] = {
        "applicable": skip is None,
        "skip_reason": skip,
        "n": int(finite.size),
        "flagged": False,
        "label": column.get("label"),
        "source": column.get("source"),
    }
    if skip is not None:
        return result

    lo = float(np.min(finite))
    hi = float(np.max(finite))
    span = hi - lo
    if span <= 1e-15:
        result["skip_reason"] = "constant"
        result["applicable"] = False
        return result

    excess_kurtosis = float(stats.kurtosis(finite, fisher=True, bias=False))
    ks = stats.kstest(finite, "uniform", args=(lo, span))
    lag1 = lag1_autocorr(finite)
    decimals = infer_decimal_places(column.get("tokens"), finite)
    n_unique = int(np.unique(np.round(finite, max(decimals, 8))).size)
    grid = int(round(span * (10 ** decimals))) + 1 if decimals > 0 else n_unique
    unique_ratio = n_unique / float(finite.size)
    grid_unique_ratio = n_unique / float(max(1, min(int(finite.size), max(grid, 1))))
    p01, p99 = np.percentile(finite, [1.0, 99.0])
    boundary_ok = bool((p01 - lo) <= 0.08 * span and (hi - p99) <= 0.08 * span)
    kurt_ok = KURTOSIS_RANGE[0] <= excess_kurtosis <= KURTOSIS_RANGE[1]
    # Short uniform samples have noisier KS / lag-1 estimates; keep the long-series
    # cut-offs from the spec, and widen them only with 1/sqrt(n).
    ks_limit = max(MAX_KS_DISTANCE, 1.45 / math.sqrt(finite.size))
    ks_ok = float(ks.statistic) <= ks_limit and (float(ks.pvalue) >= 0.01 or float(ks.statistic) <= 0.08)
    lag_limit = max(MAX_ABS_LAG1, 2.8 / math.sqrt(finite.size))
    lag_ok = abs(lag1) < lag_limit
    unique_ok = n_unique >= 12 and (unique_ratio >= 0.45 or grid_unique_ratio >= 0.55)
    flagged = bool(kurt_ok and ks_ok and lag_ok and unique_ok and boundary_ok)
    result.update(
        {
            "excess_kurtosis": round(excess_kurtosis, 4),
            "ks_distance": round(float(ks.statistic), 4),
            "ks_pvalue": float(ks.pvalue),
            "lag1": round(lag1, 4),
            "unique_count": n_unique,
            "unique_ratio": round(unique_ratio, 4),
            "grid_unique_ratio": round(grid_unique_ratio, 4),
            "decimals": decimals,
            "min": lo,
            "max": hi,
            "boundary_ok": boundary_ok,
            "flagged": flagged,
        }
    )
    return result


def date_seed_window(year: int | None) -> tuple[date, date]:
    if year is None:
        return DEFAULT_DATE_START, DEFAULT_DATE_END
    year = int(year)
    start = date(max(1990, year - 2), 1, 1)
    end = date(min(2100, year + 1), 12, 31)
    return start, end


def candidate_seeds(year: int | None = None) -> list[int]:
    seeds = set(int(s) for s in COMMON_FIXED_SEEDS)
    start, end = date_seed_window(year)
    cursor = start
    while cursor <= end:
        seeds.add(cursor.year * 10000 + cursor.month * 100 + cursor.day)
        cursor += timedelta(days=1)
    return sorted(s for s in seeds if 0 <= s <= 0xFFFFFFFF)


def generate_stream(generator: str, seed: int, n: int, *, offset: int = 0) -> np.ndarray:
    total = int(offset) + int(n)
    if total <= 0:
        return np.zeros(0, dtype=np.float64)
    if generator == "numpy_mt19937":
        stream = np.random.RandomState(int(seed)).random_sample(total)
    elif generator == "numpy_pcg64":
        stream = np.random.default_rng(int(seed)).random(total)
    elif generator == "python_random":
        rng = random.Random(int(seed))
        stream = np.fromiter((rng.random() for _ in range(total)), dtype=np.float64, count=total)
    else:
        raise ValueError(f"Unsupported generator: {generator}")
    return np.asarray(stream[offset:], dtype=np.float64)


def _prefix_matrix(generator: str, seeds: list[int], k: int) -> np.ndarray:
    matrix = np.empty((len(seeds), k), dtype=np.float64)
    if generator == "numpy_mt19937":
        for i, seed in enumerate(seeds):
            matrix[i] = np.random.RandomState(int(seed)).random_sample(k)
    elif generator == "numpy_pcg64":
        for i, seed in enumerate(seeds):
            matrix[i] = np.random.default_rng(int(seed)).random(k)
    elif generator == "python_random":
        for i, seed in enumerate(seeds):
            rng = random.Random(int(seed))
            matrix[i] = [rng.random() for _ in range(k)]
    else:
        raise ValueError(f"Unsupported generator: {generator}")
    return matrix


def get_prefix_cache(year: int | None = None, k: int = PREFIX_K) -> dict[str, Any]:
    key = (year, k, tuple(GENERATORS))
    cached = _PREFIX_CACHE.get(key)
    if cached is not None:
        return cached
    seeds = candidate_seeds(year)
    payload = {
        "seeds": seeds,
        "k": k,
        "matrices": {name: _prefix_matrix(name, seeds, k) for name in GENERATORS},
    }
    _PREFIX_CACHE[key] = payload
    return payload


def _standardize_rows(matrix: np.ndarray) -> np.ndarray:
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    return centered / norms


def pearson_prefix_hits(
    prefix: np.ndarray,
    cache: dict[str, Any],
    *,
    threshold: float = PREFIX_R_CANDIDATE,
    corr_k: int = PREFIX_CORR_K,
) -> list[dict[str, Any]]:
    y = np.asarray(prefix[:corr_k], dtype=np.float64)
    if y.size < corr_k or float(np.std(y)) < 1e-15:
        return []
    yc = y - y.mean()
    yn = yc / np.linalg.norm(yc)
    hits: list[dict[str, Any]] = []
    seeds: list[int] = cache["seeds"]
    for generator, matrix in cache["matrices"].items():
        block = matrix[:, :corr_k]
        corr = _standardize_rows(block) @ yn
        idx = np.where(corr >= threshold)[0]
        for i in idx.tolist():
            hits.append(
                {
                    "generator": generator,
                    "seed": int(seeds[i]),
                    "prefix_r": float(corr[i]),
                }
            )
    hits.sort(key=lambda item: item["prefix_r"], reverse=True)
    return hits


def _ols_scale(u: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if u.size < 2 or float(np.std(u)) < 1e-15:
        lo = float(np.min(y))
        hi = float(np.max(y))
        return lo, hi
    slope, intercept = np.polyfit(u, y, 1)
    low = float(intercept)
    high = float(intercept + slope)
    if high < low:
        low, high = high, low
    return low, high


def _rounded_match_rate(y: np.ndarray, pred: np.ndarray, decimals: int) -> float:
    if y.size == 0:
        return 0.0
    if decimals <= 0:
        matched = np.abs(np.round(pred) - np.round(y)) <= 0.0
        # Integer-looking published values still use a half-unit tolerance.
        matched = np.abs(pred - y) <= 0.51
    else:
        tol = 0.51 * 10 ** (-decimals)
        matched = np.abs(np.round(pred, decimals) - np.round(y, decimals)) <= 10 ** (-(decimals + 6))
        matched = matched | (np.abs(pred - y) <= tol)
    return float(np.mean(matched))


def _column_span_and_finite(column: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = column.get("gapped_values")
    if raw is None:
        values = np.asarray(column.get("values") or [], dtype=np.float64)
        mask = np.isfinite(values)
        return values, values[mask], mask
    values = np.asarray(raw, dtype=np.float64)
    mask = np.isfinite(values)
    return values, values[mask], mask


def consecutive_prefix(column: dict[str, Any], k: int = PREFIX_K) -> np.ndarray | None:
    gapped, finite, mask = _column_span_and_finite(column)
    if finite.size < k:
        return None
    # Prefer a fully populated prefix so blank-row gaps do not shift the stream.
    if gapped.size >= k and bool(np.all(mask[:k])):
        return np.asarray(gapped[:k], dtype=np.float64)
    # If the first blank appears after k finite observations, the compacted
    # prefix is still consecutive PRNG output.
    first_gap = int(np.argmax(~mask)) if (mask.size and not bool(np.all(mask))) else mask.size
    if first_gap >= k:
        return finite[:k]
    return None


def verify_stream_match(
    column: dict[str, Any],
    generator: str,
    seed: int,
    *,
    offset: int = 0,
    stream: np.ndarray | None = None,
) -> dict[str, Any] | None:
    gapped, finite, mask = _column_span_and_finite(column)
    n = int(finite.size)
    if n < PRNG_MIN_N:
        return None
    span = int(gapped.size)
    need = offset + span
    if stream is None or stream.size < need:
        stream = generate_stream(generator, seed, need, offset=0)
    window = np.asarray(stream[offset : offset + span], dtype=np.float64)
    if window.size < span:
        return None
    u = window[mask] if mask.size == window.size else window[:n]
    if u.size != n:
        return None
    if float(np.std(u)) < 1e-15 or float(np.std(finite)) < 1e-15:
        return None
    full_r = float(np.corrcoef(finite, u)[0, 1])
    if not math.isfinite(full_r):
        return None
    low, high = _ols_scale(u, finite)
    decimals = infer_decimal_places(column.get("tokens"), finite)
    pred = low + (high - low) * u
    match_rate = _rounded_match_rate(finite, pred, decimals)
    confirmed = bool(full_r >= CONFIRM_R or (match_rate >= CONFIRM_MATCH_RATE and full_r >= CONFIRM_MATCH_MIN_R))
    if not confirmed:
        return None
    snippet = reproducible_snippet(generator, seed, n=span, offset=offset, low=low, high=high, decimals=decimals)
    # Quantized series such as 0.016-step gas flow can have Pearson r ≈ 1 while a
    # plain rounded linear reconstruction misses the published step size.
    matched_count = n if full_r >= CONFIRM_R else int(round(match_rate * n))
    return {
        "generator": generator,
        "seed": int(seed),
        "offset": int(offset),
        "matched_count": matched_count,
        "total_count": n,
        "match_rate": round(match_rate, 6),
        "pearson_r": full_r,
        "inferred_range": [round(low, 8), round(high, 8)],
        "decimals": decimals,
        "blank_rows": int(span - n),
        "span": span,
        "snippet": snippet,
        "label": column.get("label"),
        "source": column.get("source"),
    }


def reproducible_snippet(
    generator: str,
    seed: int,
    *,
    n: int,
    offset: int,
    low: float,
    high: float,
    decimals: int,
) -> str:
    if generator == "numpy_mt19937":
        draw = (
            "import numpy as np\n"
            f"u = np.random.RandomState({int(seed)}).random_sample({int(offset + n)})\n"
        )
    elif generator == "numpy_pcg64":
        draw = (
            "import numpy as np\n"
            f"u = np.random.default_rng({int(seed)}).random({int(offset + n)})\n"
        )
    else:
        draw = (
            "import random\n"
            f"rng = random.Random({int(seed)})\n"
            f"u = [rng.random() for _ in range({int(offset + n)})]\n"
        )
    scale = (
        f"y = {low:.8g} + ({high:.8g} - {low:.8g}) * u[{int(offset)}:{int(offset + n)}]\n"
        f"y = [round(float(v), {int(decimals)}) for v in y]"
    )
    return draw + scale


def _sliding_best_offset(prefix: np.ndarray, stream: np.ndarray, *, threshold: float = PREFIX_R_CANDIDATE) -> int | None:
    k = int(prefix.size)
    if stream.size < k or k < 8:
        return None
    yc = prefix - prefix.mean()
    yn = yc / max(float(np.linalg.norm(yc)), 1e-15)
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(stream, dtype=np.float64), k)
    centered = windows - windows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    valid = norms >= 1e-15
    corr = np.full(windows.shape[0], -1.0, dtype=np.float64)
    corr[valid] = (centered[valid] / norms[valid, None]) @ yn
    best_off = int(np.argmax(corr))
    if float(corr[best_off]) < threshold:
        return None
    return best_off


def _sheet_key(column: dict[str, Any]) -> str:
    source = str(column.get("source") or "")
    parts = source.split(":")
    if len(parts) >= 2:
        return ":".join(parts[:2])
    return source


def scan_sheet_prng(
    columns: list[dict[str, Any]],
    cache: dict[str, Any],
    *,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    used_labels: set[str] = set()
    independent_hits: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for column in columns:
        if deadline is not None and time.perf_counter() > deadline:
            break
        if column_skip_reason(column, min_n=PRNG_FAST_MIN_N) is not None:
            continue
        prefix = consecutive_prefix(column)
        if prefix is None:
            continue
        hits = pearson_prefix_hits(prefix, cache)
        confirmed = None
        for hit in hits[:6]:
            verified = verify_stream_match(column, hit["generator"], hit["seed"], offset=0)
            if verified is not None:
                verified["prefix_r"] = hit["prefix_r"]
                confirmed = verified
                break
        if confirmed is not None:
            independent_hits.append((column, confirmed))

    for column, confirmed in independent_hits:
        label = str(column.get("label") or "")
        if label in used_labels:
            continue
        group = [confirmed]
        used_labels.add(label)
        span = int(confirmed["span"])
        stream_len = max(span * (len(columns) + 2), span + PREFIX_K)
        stream = generate_stream(confirmed["generator"], confirmed["seed"], stream_len)
        for other in columns:
            other_label = str(other.get("label") or "")
            if other_label in used_labels:
                continue
            if column_skip_reason(other, min_n=PRNG_MIN_N) is not None:
                continue
            prefix = consecutive_prefix(other)
            if prefix is None:
                continue
            candidate_offsets = [0]
            for mult in range(1, len(columns) + 2):
                candidate_offsets.append(mult * span)
            verified = None
            for offset in candidate_offsets:
                verified = verify_stream_match(
                    other,
                    confirmed["generator"],
                    confirmed["seed"],
                    offset=offset,
                    stream=stream,
                )
                if verified is not None:
                    break
            if verified is None:
                # Fall back to a short sliding search on the continued stream.
                if stream.size < stream_len + span:
                    stream = generate_stream(confirmed["generator"], confirmed["seed"], stream_len + span * 2)
                slide = _sliding_best_offset(prefix[:PREFIX_CORR_K], stream[: min(stream.size, stream_len)])
                if slide is not None:
                    verified = verify_stream_match(
                        other,
                        confirmed["generator"],
                        confirmed["seed"],
                        offset=slide,
                        stream=stream,
                    )
            if verified is not None:
                group.append(verified)
                used_labels.add(other_label)
        matches.append(
            {
                "generator": confirmed["generator"],
                "seed": confirmed["seed"],
                "source": column.get("source"),
                "columns": group,
                "matched_count": int(sum(item["matched_count"] for item in group)),
                "total_count": int(sum(item["total_count"] for item in group)),
            }
        )
    return matches


def _header_and_body(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if not rows:
        return [], []
    first_numeric = None
    for idx, row in enumerate(rows):
        numeric_hits = sum(1 for cell in row if str(cell).strip() and re.fullmatch(NUM_TOKEN, str(cell).strip()))
        if numeric_hits >= 1:
            first_numeric = idx
            break
    if first_numeric is None:
        return [], []
    header_row = rows[first_numeric - 1] if first_numeric > 0 else []
    width = max((len(row) for row in rows), default=0)
    labels = []
    for col in range(width):
        label = ""
        if col < len(header_row):
            label = str(header_row[col]).strip()
        labels.append(label or f"col{col}")
    return labels, rows[first_numeric:]


def columns_from_rows(rows: list[list[str]], *, source: str) -> list[dict[str, Any]]:
    labels, body = _header_and_body(rows)
    if not body:
        return []
    width = max(len(labels), max((len(row) for row in body), default=0))
    columns: list[dict[str, Any]] = []
    for col in range(width):
        gapped: list[float] = []
        tokens: list[str] = []
        started = False
        for row in body:
            cell = str(row[col]).strip() if col < len(row) else ""
            if cell and re.fullmatch(NUM_TOKEN, cell):
                started = True
                value = parse_number(cell)
                gapped.append(value)
                tokens.append(cell)
            elif started:
                gapped.append(float("nan"))
        while gapped and not math.isfinite(gapped[-1]):
            gapped.pop()
        finite = [v for v in gapped if math.isfinite(v)]
        if len(finite) < 4:
            continue
        label = labels[col] if col < len(labels) else f"col{col}"
        columns.append(
            {
                "source": source,
                "label": label,
                "values": finite,
                "gapped_values": gapped,
                "tokens": tokens,
                "col_index": col,
            }
        )
    return columns


def load_prng_sheets(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    sheets: list[dict[str, Any]] = []
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        sheets.append({"source": path.name, "columns": columns_from_rows(rows, source=path.name)})
        return sheets
    if suffix in {".xlsx", ".xlsm"}:
        for sheet_name, rows in _load_xlsx_sheet_rows(path):
            source = f"{path.name}:{sheet_name}"
            sheets.append({"source": source, "columns": columns_from_rows(rows, source=source)})
        return sheets
    raise ValueError(f"Unsupported source-data file: {path}")


def extract_pdf_year(pdf_path: str | Path | None) -> int | None:
    if not pdf_path:
        return None
    path = Path(pdf_path)
    if not path.exists():
        return None
    try:
        import pymupdf

        doc = pymupdf.open(path)
        meta = doc.metadata or {}
        doc.close()
    except Exception:
        meta = {}
    for key in ("creationDate", "modDate", "creationdate", "moddate"):
        raw = str(meta.get(key) or "")
        match = re.search(r"(20\d{2}|19\d{2})", raw)
        if match:
            year = int(match.group(1))
            if 1990 <= year <= 2100:
                return year
    return None


def screen_source_data_files(
    paths: Iterable[str | Path] | None,
    *,
    prng_year: int | None = None,
    enabled: bool = True,
    time_budget_s: float = WORKBOOK_TIME_BUDGET_S,
) -> dict[str, Any]:
    findings_payload: list[dict[str, Any]] = []
    uniform_flags: list[dict[str, Any]] = []
    seed_matches: list[dict[str, Any]] = []
    metrics = {
        "prng_check_enabled": bool(enabled),
        "prng_year": prng_year,
        "workbooks": 0,
        "sheets": 0,
        "columns_considered": 0,
        "synthetic_uniform_noise": 0,
        "prng_seed_matches": 0,
        "prng_scan_seconds": 0.0,
        "prefix_cache_seconds": 0.0,
    }
    if not paths:
        return {"uniform_flags": [], "seed_matches": [], "metrics": metrics}

    t_cache = time.perf_counter()
    cache = get_prefix_cache(prng_year) if enabled else None
    metrics["prefix_cache_seconds"] = round(time.perf_counter() - t_cache, 4)

    scan_seconds = 0.0
    for raw in paths:
        path = Path(raw)
        metrics["workbooks"] += 1
        try:
            sheets = load_prng_sheets(path)
        except Exception as exc:  # pragma: no cover - defensive
            findings_payload.append({"warning": f"PRNG screen skipped {path.name}: {exc}"})
            continue
        # Budget applies to fingerprint / seed inversion, not workbook I/O.
        t_scan = time.perf_counter()
        deadline = t_scan + float(time_budget_s)
        for sheet in sheets:
            metrics["sheets"] += 1
            columns = sheet.get("columns") or []
            metrics["columns_considered"] += len(columns)
            sheet_uniform = []
            for column in columns:
                fingerprint = uniform_noise_fingerprint(column)
                if fingerprint.get("flagged"):
                    sheet_uniform.append(fingerprint)
                    uniform_flags.append(fingerprint)
            if enabled and cache is not None:
                # Layer 2 runs on Layer 1 candidates and on other long continuous columns.
                # Pass the full sheet so sequential continuation can recover later draws.
                sheet_matches = scan_sheet_prng(columns, cache, deadline=deadline)
                seed_matches.extend(sheet_matches)
            if time.perf_counter() > deadline:
                break
        scan_seconds += time.perf_counter() - t_scan
    metrics["synthetic_uniform_noise"] = len(uniform_flags)
    metrics["prng_seed_matches"] = len(seed_matches)
    metrics["prng_scan_seconds"] = round(scan_seconds, 4)
    return {
        "uniform_flags": uniform_flags,
        "seed_matches": seed_matches,
        "metrics": metrics,
        "warnings": [item["warning"] for item in findings_payload if item.get("warning")],
    }


def uniform_severity(flags: list[dict[str, Any]]) -> str:
    return "medium" if len(flags) >= 2 else "low"
