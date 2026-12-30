from __future__ import annotations

from typing import Any

from lit_checker import HttpClient, analyze_literature, parse_identifiers, pubpeer_url


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, url: str = "https://example.test"):
        self.status_code = status_code
        self._payload = payload
        self.url = url
        self.headers = {}

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, routes: dict[str, FakeResponse]):
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.calls: list[str] = []

    def get(self, url: str, params: dict | None = None, timeout: float | None = None, allow_redirects: bool = True):
        self.calls.append(url)
        if params and "term" in params:
            key = f"{url}?term={params['term']}"
            if key in self.routes:
                return self.routes[key]
        if params and "id" in params:
            key = f"{url}?id={params['id']}"
            if key in self.routes:
                return self.routes[key]
        if url in self.routes:
            return self.routes[url]
        return FakeResponse(404, {"error": "missing"}, url=url)


def test_parse_doi_pmid_and_pubpeer_url() -> None:
    text = "See doi 10.1038/s41586-020-2649-2 and PMID: 32939066 for details."
    parsed = parse_identifiers(text)
    assert parsed["dois"] == ["10.1038/s41586-020-2649-2"]
    assert parsed["pmids"] == ["32939066"]
    url = pubpeer_url(parsed["dois"][0])
    assert url.startswith("https://pubpeer.com/search?q=")
    assert "10.1038" in url


def test_parse_repairs_broken_dois_and_drops_figure_ids() -> None:
    text = (
        "https://doi.org/10.1371/journal.\n"
        "pone.0313446\n"
        "https://doi.org/10.1371/journal.pone.0313446.g001\n"
        "10.1371/journal\n"
    )
    parsed = parse_identifiers(text)
    assert parsed["dois"] == ["10.1371/journal.pone.0313446"]


def test_skip_network_still_parses() -> None:
    result = analyze_literature(text="DOI: 10.5555/abc.def", skip_network=True)
    assert result["metrics"]["network_skipped"] is True
    assert result["identifiers"]["dois"] == ["10.5555/abc.def"]
    assert result["records"]["pubpeer"][0]["url"].startswith("https://pubpeer.com/search")
    assert result["findings"] == []


def test_mocked_crossref_retraction_and_pubmed() -> None:
    doi = "10.5555/retracted.example"
    session = FakeSession(
        {
            f"https://api.crossref.org/works/{doi}": FakeResponse(
                200,
                {
                    "message": {
                        "title": ["Synthetic retracted record"],
                        "container-title": ["Journal of Fixtures"],
                        "issued": {"date-parts": [[2020, 1, 2]]},
                        "author": [{"given": "Ada", "family": "Fixture"}],
                        "update-to": [{"type": "retraction", "DOI": "10.5555/retraction.notice", "label": "Retraction"}],
                        "reference": [{"DOI": "10.5555/missing.ref"}],
                    }
                },
            ),
            "https://api.crossref.org/works/10.5555/missing.ref": FakeResponse(404, {"error": "missing"}),
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=10.5555/retracted.example[doi]": FakeResponse(
                200,
                {"esearchresult": {"idlist": ["12345678"], "count": "1"}},
            ),
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?id=12345678": FakeResponse(
                200,
                {
                    "result": {
                        "12345678": {
                            "title": "Synthetic retracted record",
                            "pubdate": "2020 Jan",
                            "source": "J Fixture",
                            "authors": [{"name": "Fixture A"}],
                            "articleids": [],
                        }
                    }
                },
            ),
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=Ada Fixture[Author]": FakeResponse(
                200,
                {"esearchresult": {"idlist": [], "count": "2"}},
            ),
            pubpeer_url(doi): FakeResponse(200, {}, url=pubpeer_url(doi)),
        }
    )
    client = HttpClient(session=session)  # type: ignore[arg-type]
    result = analyze_literature(doi=doi, skip_network=False, client=client)
    types = {f["type"] for f in result["findings"]}
    assert "retraction_notice" in types
    assert "unresolved_reference_doi" in types
    assert result["records"]["crossref"][0]["retracted"] is True
    assert result["records"]["pubmed"][0]["pmid"] == "12345678"


def test_crossref_updated_by_retraction() -> None:
    doi = "10.5555/updated.by.example"
    session = FakeSession(
        {
            f"https://api.crossref.org/works/{doi}": FakeResponse(
                200,
                {
                    "message": {
                        "title": ["Synthetic updated-by record"],
                        "issued": {"date-parts": [[2024, 11, 11]]},
                        "updated-by": [{"type": "retraction", "DOI": "10.5555/retraction.notice", "label": "Retraction"}],
                    }
                },
            ),
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=10.5555/updated.by.example[doi]": FakeResponse(
                200,
                {"esearchresult": {"idlist": [], "count": "0"}},
            ),
            pubpeer_url(doi): FakeResponse(200, {}, url=pubpeer_url(doi)),
        }
    )
    client = HttpClient(session=session)  # type: ignore[arg-type]
    result = analyze_literature(doi=doi, client=client)
    assert any(f["type"] == "retraction_notice" for f in result["findings"])


def test_timeout_and_rate_limit_are_warnings() -> None:
    class TimeoutSession(FakeSession):
        def get(self, url: str, params: dict | None = None, timeout: float | None = None, allow_redirects: bool = True):
            import requests

            raise requests.Timeout("simulated timeout")

    client = HttpClient(session=TimeoutSession({}))  # type: ignore[arg-type]
    result = analyze_literature(doi="10.5555/timeout.example", client=client)
    assert result["findings"] == []
    assert any("timeout" in w or "Crossref lookup failed" in w for w in result["warnings"])

    class RateSession(FakeSession):
        def get(self, url: str, params: dict | None = None, timeout: float | None = None, allow_redirects: bool = True):
            return FakeResponse(429, {"error": "slow down"}, url=url)

    client = HttpClient(session=RateSession({}))  # type: ignore[arg-type]
    result = analyze_literature(doi="10.5555/rate.example", client=client)
    assert any("rate_limited" in w for w in result["warnings"])
