#!/usr/bin/env python3
"""Literature metadata screening via Crossref, PubMed, and PubPeer lookups.

Network failures, timeouts, and rate limits are recorded rather than treated as findings.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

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


DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+(?:[)\].,;]+)?", re.IGNORECASE)
FIGURE_DOI_RE = re.compile(r"\.(?:g|t|s|fig|table)\d+$", re.IGNORECASE)
# PDF extractors often glue the article DOI to the next heading, e.g.
# 10.1038/s41467-024-53104-9.Correspondence
DOI_GLUED_LABELS = {
    "correspondence",
    "published",
    "received",
    "accepted",
    "supplementary",
    "nature",
    "open",
    "abstract",
    "article",
    "copyright",
    "author",
    "citation",
    "rights",
    "license",
    "licence",
    "online",
    "editor",
    "publisher",
    "check",
    "updated",
    "revised",
    "available",
    "the",
    "this",
    "that",
    "these",
    "those",
    "in",
    "on",
    "for",
    "and",
    "but",
    "with",
    "from",
    "here",
    "our",
    "we",
    "to",
    "a",
    "an",
}
DOI_GLUED_TAIL_RE = re.compile(
    r"^(?P<doi>10\.\d{4,9}/[-._;()/:A-Za-z0-9]+?)"
    r"(?:[.\s,;:]+)(?P<label>[A-Z][A-Za-z]{1,})$"
)
DOI_GLUED_URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)
MDPI_SUPPLEMENT_RE = re.compile(r"^(10\.3390/.+?)/s\d+[a-z]?$", re.IGNORECASE)
AME_SUPPLEMENT_RE = re.compile(r"^(10\.21037/.+?)/(?:rc|prf|coif|dss)$", re.IGNORECASE)
ELIFE_DOI_RE = re.compile(
    r"^(10\.7554/elife\.\d+)(?:\.\d+)?(?:\.sa\d+)?$",
    re.IGNORECASE,
)
TITLE_SKIP = {
    "research article",
    "plos one",
    "abstract",
    "introduction",
    "materials and methods",
}
PMID_RE = re.compile(r"\bPMID[:\s]*(\d{5,9})\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
USER_AGENT = "geng-academic-fraud-detector/1.2.1 (academic integrity screening; mailto:research@example.invalid)"
DEFAULT_TIMEOUT = 12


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


def _paren_balance(token: str) -> int:
    return token.count("(") - token.count(")")


def _bracket_balance(token: str) -> int:
    return token.count("[") - token.count("]")


def strip_unbalanced_doi_tail(doi: str) -> str:
    """Drop glued trailing punctuation while keeping Elsevier internal parentheses."""
    token = (doi or "").strip()
    while token:
        last = token[-1]
        if last in ".,;:":
            token = token[:-1]
            continue
        if last == ")" and _paren_balance(token) < 0:
            token = token[:-1]
            continue
        if last == "]" and _bracket_balance(token) < 0:
            token = token[:-1]
            continue
        break
    return token


def strip_glued_reference_digits(doi: str) -> str:
    """Trim reference numbers glued onto well-known DOI stems when detectable."""
    token = doi or ""
    zenodo = re.fullmatch(r"(10\.5281/zenodo\.\d{7})(\d{1,3})", token, flags=re.IGNORECASE)
    if zenodo:
        return zenodo.group(1)
    nature = re.fullmatch(
        r"(10\.1038/(?:s[0-9]{5}|nature)[-a-z0-9]*\d)(\d{1,2})",
        token,
        flags=re.IGNORECASE,
    )
    # Nature article DOIs already end with a digit run; only strip when a short ref index is obvious.
    glued = re.fullmatch(
        r"(10\.1038/[^\s]+?\d)(?:[\.])(\d{1,2})$",
        token,
        flags=re.IGNORECASE,
    )
    if glued:
        return glued.group(1)
    return token


def strip_glued_url(doi: str) -> str:
    """Drop a URL token glued onto a DOI, e.g. 10.1080/...8138https://doi.org/..."""
    token = doi or ""
    match = DOI_GLUED_URL_RE.search(token)
    if not match or match.start() == 0:
        return token
    return token[: match.start()].rstrip(" ./;,-")


def strip_publisher_doi_suffix(doi: str) -> str:
    """Remove publisher supplement / review-file suffixes that are not the article DOI."""
    token = doi or ""
    mdpi = MDPI_SUPPLEMENT_RE.fullmatch(token)
    if mdpi:
        return mdpi.group(1)
    ame = AME_SUPPLEMENT_RE.fullmatch(token)
    if ame:
        return ame.group(1)
    elife = re.match(r"(10\.7554/eLife\.\d+)(?:\.\d+)?(?:\.sa\d+)?$", token, flags=re.IGNORECASE)
    if elife:
        return elife.group(1)
    return token


def normalize_doi(doi: str) -> str:
    doi = doi.strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = strip_glued_url(doi)
    doi = strip_unbalanced_doi_tail(doi)
    doi = clean_glued_doi(doi)
    doi = strip_publisher_doi_suffix(doi)
    doi = strip_unbalanced_doi_tail(doi)
    return strip_glued_reference_digits(doi)


def clean_glued_doi(doi: str) -> str:
    """Strip trailing prose glued onto a DOI by PDF text extraction."""
    token = strip_glued_url(strip_unbalanced_doi_tail(doi or ""))
    if not token:
        return token
    # Iteratively peel punctuation + Capitalized English labels.
    for _ in range(4):
        match = DOI_GLUED_TAIL_RE.match(token)
        if not match:
            break
        label = match.group("label")
        stem = match.group("doi").rstrip(" .;,-/")
        label_l = label.lower()
        looks_like_label = label_l in DOI_GLUED_LABELS or (
            label[0].isupper() and label[1:].islower() and len(label) >= 4
        )
        if not looks_like_label:
            break
        if "/" not in stem or len(stem.split("/", 1)[1]) < 4:
            break
        token = stem
    return token


def repair_broken_dois(text: str) -> str:
    """Rejoin DOIs split across PDF line breaks, e.g. '10.1371/journal.\\npone.0123'."""
    return re.sub(
        r"(10\.\d{4,9}/[-._;()/:A-Z0-9]*[./-])\s*\n\s*([A-Za-z0-9])",
        r"\1\2",
        text or "",
        flags=re.IGNORECASE,
    )


def is_plausible_doi(doi: str) -> bool:
    if FIGURE_DOI_RE.search(doi):
        return False
    if "/" not in doi:
        return False
    suffix = doi.split("/", 1)[1]
    if len(suffix) < 4:
        return False
    # Truncated prefixes such as 10.1371/journal are not usable work DOIs.
    if suffix.lower() in {"journal", "journal.pone", "nature", "science"}:
        return False
    return True


def parse_identifiers(text: str) -> dict[str, Any]:
    repaired = repair_broken_dois(text or "")
    raw_dois = []
    seen = set()
    for match in DOI_RE.findall(repaired):
        doi = normalize_doi(match)
        key = doi.lower()
        if key not in seen:
            seen.add(key)
            raw_dois.append(doi)
    plausible = [doi for doi in raw_dois if is_plausible_doi(doi)]
    dois = []
    seen_clean: set[str] = set()
    for doi in plausible:
        # Drop truncated prefixes when a longer plausible DOI with the same stem is present.
        if any(other.lower().startswith(doi.lower()) and other.lower() != doi.lower() for other in plausible):
            continue
        key = doi.lower()
        if key in seen_clean:
            continue
        seen_clean.add(key)
        dois.append(doi)
    dois = prioritize_article_dois(repaired, dois)
    pmids = []
    seen_pmid = set()
    for pmid in PMID_RE.findall(repaired):
        if pmid not in seen_pmid:
            seen_pmid.add(pmid)
            pmids.append(pmid)
    years = [int(y) for y in YEAR_RE.findall(repaired)]
    title = None
    lines = [line.strip() for line in repaired.splitlines() if line.strip()]
    for idx, stripped in enumerate(lines):
        low = stripped.lower()
        if low in TITLE_SKIP or low.startswith("doi") or low.startswith("http"):
            continue
        if 20 <= len(stripped) <= 240 and not stripped.isupper():
            title = stripped
            # PLOS titles often wrap onto the next line.
            if idx + 1 < len(lines) and 8 <= len(lines[idx + 1]) <= 80 and not lines[idx + 1].lower().startswith("http"):
                nxt = lines[idx + 1]
                if not nxt[0].isdigit() and "department" not in nxt.lower() and "@" not in nxt:
                    if len(title) < 80:
                        title = f"{title} {nxt}"
            break
    return {"dois": dois, "pmids": pmids, "years": years[:12], "title_guess": title}


def prioritize_article_dois(text: str, dois: list[str]) -> list[str]:
    """Prefer the article's own DOI: earliest mention, then highest frequency."""
    if not dois:
        return []
    blob = text or ""
    low = blob.lower()

    def _score(doi: str) -> tuple[int, int, int]:
        key = doi.lower()
        first = low.find(key)
        if first < 0:
            first = 10**9
        count = low.count(key)
        # Header DOIs usually appear in the first page of extracted text.
        early = 0 if first <= 2500 else 1
        return (early, first, -count)

    return sorted(dois, key=_score)


def pubpeer_url(doi: str | None = None, title: str | None = None) -> str:
    query = doi or title or ""
    return f"https://pubpeer.com/search?q={quote(query)}"


class HttpClient:
    def __init__(self, timeout: float = DEFAULT_TIMEOUT, session: requests.Session | None = None):
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
        except requests.Timeout:
            return {"ok": False, "error": "timeout", "url": url}
        except requests.RequestException as exc:
            return {"ok": False, "error": f"network: {exc}", "url": url}
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 1.5
            time.sleep(min(wait_s, 4.0))
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                return {"ok": False, "error": f"network: {exc}", "url": url}
            if response.status_code == 429:
                return {"ok": False, "error": "rate_limited", "status": 429, "url": url}
        if response.status_code >= 400:
            return {"ok": False, "error": f"http_{response.status_code}", "status": response.status_code, "url": url}
        try:
            payload = response.json()
        except ValueError:
            return {"ok": False, "error": "invalid_json", "status": response.status_code, "url": url}
        return {"ok": True, "status": response.status_code, "url": url, "data": payload}

    def get_status(self, url: str) -> dict[str, Any]:
        try:
            response = self.session.get(url, timeout=self.timeout, allow_redirects=True)
        except requests.Timeout:
            return {"ok": False, "error": "timeout", "url": url}
        except requests.RequestException as exc:
            return {"ok": False, "error": f"network: {exc}", "url": url}
        if response.status_code == 429:
            return {"ok": False, "error": "rate_limited", "status": 429, "url": url}
        return {
            "ok": response.status_code < 400,
            "status": response.status_code,
            "url": url,
            "final_url": str(response.url),
        }


def query_crossref(doi: str, client: HttpClient) -> dict[str, Any]:
    url = f"https://api.crossref.org/works/{quote(doi)}"
    result = client.get_json(url)
    if not result.get("ok"):
        return {"doi": doi, "ok": False, "error": result.get("error"), "source": "crossref"}
    message = result["data"].get("message", {})
    updates = list(message.get("update-to") or []) + list(message.get("updated-by") or [])
    relations = message.get("relation") or {}
    notices = []
    for item in updates:
        notices.append(
            {
                "type": item.get("type"),
                "label": item.get("label"),
                "doi": item.get("DOI"),
                "source": item.get("source"),
            }
        )
    retracted = any(str(n.get("type", "")).lower() in {"retraction", "withdrawal", "removal"} for n in notices)
    corrected = any("correct" in str(n.get("type", "")).lower() or "erratum" in str(n.get("type", "")).lower() for n in notices)
    issued = None
    date_parts = ((message.get("issued") or {}).get("date-parts") or [[]])[0]
    if date_parts:
        issued = "-".join(str(x) for x in date_parts)
    authors = []
    for author in message.get("author") or []:
        name = " ".join(part for part in [author.get("given"), author.get("family")] if part)
        if name:
            authors.append(name)
    references = []
    for ref in message.get("reference") or []:
        if ref.get("DOI"):
            references.append(normalize_doi(ref["DOI"]))
    return {
        "doi": doi,
        "ok": True,
        "source": "crossref",
        "title": (message.get("title") or [None])[0],
        "container": (message.get("container-title") or [None])[0],
        "issued": issued,
        "authors": authors,
        "publisher": message.get("publisher"),
        "type": message.get("type"),
        "update_notices": notices,
        "retracted": retracted,
        "corrected": corrected,
        "relation_keys": sorted(relations.keys()),
        "reference_dois": references[:50],
        "reference_count": len(message.get("reference") or []),
    }


def check_reference_dois(dois: list[str], client: HttpClient, limit: int = 8) -> list[dict[str, Any]]:
    checks = []
    for doi in dois[:limit]:
        result = client.get_json(f"https://api.crossref.org/works/{quote(doi)}")
        checks.append(
            {
                "doi": doi,
                "ok": bool(result.get("ok")),
                "error": result.get("error"),
            }
        )
        time.sleep(0.05)
    return checks


def query_pubmed_by_doi(doi: str, client: HttpClient) -> dict[str, Any]:
    search = client.get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pubmed", "term": f"{doi}[doi]", "retmode": "json", "retmax": 5},
    )
    if not search.get("ok"):
        return {"ok": False, "error": search.get("error"), "doi": doi, "source": "pubmed"}
    ids = (((search["data"] or {}).get("esearchresult") or {}).get("idlist")) or []
    if not ids:
        return {"ok": True, "doi": doi, "pmid": None, "source": "pubmed", "found": False}
    return query_pubmed_summary(ids[0], client)


def query_pubmed_summary(pmid: str, client: HttpClient) -> dict[str, Any]:
    summary = client.get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "pubmed", "id": pmid, "retmode": "json"},
    )
    if not summary.get("ok"):
        return {"ok": False, "error": summary.get("error"), "pmid": pmid, "source": "pubmed"}
    record = ((summary["data"] or {}).get("result") or {}).get(str(pmid), {})
    authors = [a.get("name") for a in record.get("authors") or [] if a.get("name")]
    return {
        "ok": True,
        "found": True,
        "source": "pubmed",
        "pmid": str(pmid),
        "title": record.get("title"),
        "pubdate": record.get("pubdate"),
        "epubdate": record.get("epubdate"),
        "source_journal": record.get("source"),
        "authors": authors,
        "articleids": record.get("articleids") or [],
    }


def author_recent_volume(author: str, client: HttpClient, years: int = 3) -> dict[str, Any]:
    # PubMed author query; counts are a coarse sanity check, not an authorship proof.
    current_year = time.gmtime().tm_year
    mindate = current_year - years + 1
    result = client.get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={
            "db": "pubmed",
            "term": f"{author}[Author]",
            "retmode": "json",
            "retmax": 0,
            "datetype": "pdat",
            "mindate": str(mindate),
            "maxdate": str(current_year),
        },
    )
    if not result.get("ok"):
        return {"ok": False, "author": author, "error": result.get("error")}
    count = int((((result["data"] or {}).get("esearchresult") or {}).get("count")) or 0)
    return {
        "ok": True,
        "author": author,
        "window_years": years,
        "count": count,
        "high_volume_flag": count >= 40,
    }


def timeline_check(crossref: dict[str, Any] | None, pubmed: dict[str, Any] | None, text_years: list[int]) -> dict[str, Any]:
    issued_year = None
    if crossref and crossref.get("issued"):
        try:
            issued_year = int(str(crossref["issued"]).split("-")[0])
        except ValueError:
            issued_year = None
    pubmed_year = None
    if pubmed and pubmed.get("pubdate"):
        match = YEAR_RE.search(str(pubmed["pubdate"]))
        if match:
            pubmed_year = int(match.group(0))
    flags = []
    if issued_year and pubmed_year and abs(issued_year - pubmed_year) >= 2:
        flags.append("Crossref issued year and PubMed pubdate differ by 2+ years.")
    if issued_year and text_years:
        future_mentions = [y for y in text_years if y > issued_year + 1]
        if future_mentions:
            flags.append("Document text mentions years after the recorded publication year.")
    return {
        "crossref_year": issued_year,
        "pubmed_year": pubmed_year,
        "flags": flags,
        "flagged": bool(flags),
    }


def check_pubpeer(doi: str | None, title: str | None, client: HttpClient | None, skip_network: bool) -> dict[str, Any]:
    url = pubpeer_url(doi, title)
    payload = {"url": url, "doi": doi, "checked": False}
    if skip_network or client is None:
        payload["note"] = "Network skipped; open the PubPeer search URL manually."
        return payload
    status = client.get_status(url)
    payload["checked"] = True
    payload["status"] = status
    if not status.get("ok"):
        payload["note"] = "PubPeer public check failed or timed out; use the lookup URL."
    else:
        payload["note"] = "PubPeer search page was reachable; inspect comments manually."
    return payload


def analyze_literature(
    *,
    text: str = "",
    doi: str | None = None,
    pmid: str | None = None,
    title: str | None = None,
    authors: list[str] | None = None,
    skip_network: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    client: HttpClient | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    parsed = parse_identifiers(text)
    dois = [normalize_doi(doi)] if doi else list(parsed["dois"])
    pmids = [pmid] if pmid else list(parsed["pmids"])
    title = title or parsed.get("title_guess")
    authors = authors or []
    findings: list[dict[str, Any]] = []
    warnings: list[str] = []
    records: dict[str, Any] = {
        "parsed": parsed,
        "crossref": [],
        "pubmed": [],
        "reference_checks": [],
        "author_volume": [],
        "pubpeer": [],
        "timeline": [],
    }

    http = None if skip_network else (client or HttpClient(timeout=timeout))

    if skip_network:
        warnings.append("Network checks skipped; identifiers and PubPeer URLs were still collected.")

    primary_doi = dois[0] if dois else None
    if not skip_network and http is not None:
        # Keep network work bounded: fully screen the paper DOI, then Crossref-check a few references.
        for item in dois[:3]:
            crossref = query_crossref(item, http)
            records["crossref"].append(crossref)
            if not crossref.get("ok"):
                warnings.append(f"Crossref lookup failed for {item}: {crossref.get('error')}")
            elif crossref.get("retracted"):
                findings.append(
                    finding(
                        finding_id=f"retraction-{item}",
                        dimension=6,
                        finding_type="retraction_notice",
                        severity="high",
                        summary=f"Crossref lists a retraction/withdrawal update for DOI {item}.",
                        evidence=crossref,
                        location=item,
                    )
                )
            elif crossref.get("corrected"):
                findings.append(
                    finding(
                        finding_id=f"correction-{item}",
                        dimension=6,
                        finding_type="correction_notice",
                        severity="medium",
                        summary=f"Crossref lists a correction/erratum update for DOI {item}.",
                        evidence=crossref,
                        location=item,
                    )
                )
            if item == primary_doi and crossref.get("ok") and crossref.get("reference_dois"):
                ref_checks = check_reference_dois(crossref["reference_dois"], http)
                records["reference_checks"].extend(ref_checks)
                missing = [
                    c["doi"]
                    for c in ref_checks
                    if (not c.get("ok")) and c.get("error") not in {"rate_limited", "timeout"}
                ]
                if missing:
                    findings.append(
                        finding(
                            finding_id=f"refs-{item}",
                            dimension=6,
                            finding_type="unresolved_reference_doi",
                            severity="low",
                            summary=f"{len(missing)} sampled reference DOI(s) did not resolve in Crossref.",
                            evidence={"missing": missing, "checked": ref_checks},
                            location=item,
                        )
                    )
            pubmed = {"ok": True, "found": False, "doi": item, "source": "pubmed"}
            if item == primary_doi:
                pubmed = query_pubmed_by_doi(item, http)
                records["pubmed"].append(pubmed)
                if pubmed.get("ok") is False:
                    warnings.append(f"PubMed lookup failed for {item}: {pubmed.get('error')}")
            if crossref.get("ok"):
                timeline = timeline_check(crossref, pubmed if pubmed.get("ok") else None, parsed.get("years") or [])
                records["timeline"].append({"doi": item, **timeline})
                if timeline.get("flagged"):
                    findings.append(
                        finding(
                            finding_id=f"timeline-{item}",
                            dimension=5,
                            finding_type="publication_timeline",
                            severity="low",
                            summary="; ".join(timeline["flags"]),
                            evidence=timeline,
                            location=item,
                        )
                    )
            if item == primary_doi and not authors and crossref.get("authors"):
                authors = crossref["authors"][:3]
            time.sleep(0.05)

        for item in pmids[:3]:
            if any(rec.get("pmid") == item for rec in records["pubmed"] if isinstance(rec, dict)):
                continue
            summary = query_pubmed_summary(item, http)
            records["pubmed"].append(summary)
            if summary.get("ok") is False:
                warnings.append(f"PubMed summary failed for PMID {item}: {summary.get('error')}")

        for author in authors[:2]:
            volume = author_recent_volume(author, http)
            records["author_volume"].append(volume)
            if volume.get("ok") and volume.get("high_volume_flag"):
                findings.append(
                    finding(
                        finding_id=f"volume-{author}",
                        dimension=5,
                        finding_type="author_publication_volume",
                        severity="low",
                        summary=(
                            f"PubMed returned {volume['count']} records for author query '{author}' "
                            f"in the last {volume['window_years']} years. This is a coarse volume signal only."
                        ),
                        evidence=volume,
                    )
                )
            elif volume.get("ok") is False:
                warnings.append(f"Author volume check failed for {author}: {volume.get('error')}")
            time.sleep(0.1)

    for item in ([primary_doi] if primary_doi else [None]):
        records["pubpeer"].append(check_pubpeer(item or primary_doi, title, http, skip_network))

    result = module_result(
        "lit_checker",
        findings=findings,
        metrics={
            "dois": len(dois),
            "pmids": len(pmids),
            "network_skipped": skip_network,
            "crossref_ok": sum(1 for r in records["crossref"] if r.get("ok")),
        },
        warnings=warnings,
        extra={
            "identifiers": {"dois": dois, "pmids": pmids, "title": title, "authors": authors},
            "records": records,
        },
    )
    if out_dir:
        out = ensure_dir(out_dir)
        write_json(out / "lit_checker.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Screen publication metadata, retractions, and literature identifiers.")
    parser.add_argument("--pdf", help="Paper PDF")
    parser.add_argument("--text", help="Raw text")
    parser.add_argument("--text-file", help="Text file")
    parser.add_argument("--doi", help="DOI")
    parser.add_argument("--pmid", help="PMID")
    parser.add_argument("--title", help="Paper title")
    parser.add_argument("--authors", help="Comma-separated author names")
    parser.add_argument("--skip-network", action="store_true")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--out-dir", help="Directory for lit_checker.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    text = args.text or ""
    if args.text_file:
        text += "\n" + Path(args.text_file).read_text(encoding="utf-8")
    if args.pdf:
        text += "\n" + extract_pdf_text(args.pdf)
    authors = [a.strip() for a in args.authors.split(",")] if args.authors else None
    result = analyze_literature(
        text=text,
        doi=args.doi,
        pmid=args.pmid,
        title=args.title,
        authors=authors,
        skip_network=args.skip_network,
        timeout=args.timeout,
        out_dir=args.out_dir,
    )
    print(json.dumps({"findings": len(result["findings"]), "identifiers": result["identifiers"], "warnings": result["warnings"]}, ensure_ascii=False, indent=2))
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
