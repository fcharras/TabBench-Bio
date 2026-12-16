"""Network-free guards that every bio HTTP client identifies itself as ``tabbench-bio``.

Zenodo answers anonymous ``python-requests`` agents with 403, so each loader must send
the same agent string the already-conformant clients use.  Nothing here opens a socket:
every session and every ``requests.get`` is replaced by a recorder.
"""

from __future__ import annotations

import gzip
import importlib
import inspect
import io
from dataclasses import dataclass

import pandas as pd
import pytest

AGENT = "tabbench-bio"


@dataclass
class _Spec:
    """Stand-in for ``BioDatasetSpec`` carrying only the fields under test."""

    bio_id: str
    fetch_id: str
    target: str | None = None
    problem_type: str | None = None
    source_max_features: int | None = None
    group_column: str | None = None
    license: str | None = None


class _FakeResponse:
    """Minimal stand-in for a streamed ``requests`` response."""

    def __init__(self, body: bytes, *, content_length: int | None = None) -> None:
        self.raw = io.BytesIO(body)
        length = len(body) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def raise_for_status(self) -> None:
        return None


def _gzip_response(text: str) -> _FakeResponse:
    return _FakeResponse(gzip.compress(text.encode("utf-8")))


def test_fusionai_range_reader_session_sends_agent(monkeypatch):
    import requests

    from tabbench_bio.bio.loaders.fusionai import _HttpRangeReader

    seen: dict[str, object] = {}

    def fake_head(self, url, **kwargs):
        seen["session"] = self
        return _FakeResponse(b"", content_length=8)

    monkeypatch.setattr(requests.Session, "head", fake_head)
    reader = _HttpRangeReader("https://example.invalid/archive.zip", expected_bytes=8)
    try:
        assert seen["session"].headers["User-Agent"] == AGENT
    finally:
        reader.close()


def test_mgnify_session_sends_agent_and_keeps_accept(tmp_path):
    from tabbench_bio.bio.loaders.mgnify import MgnifyLoader

    session = MgnifyLoader(cache_dir=tmp_path)._session()
    assert session.headers["User-Agent"] == AGENT
    assert session.headers["Accept"] == "application/json"


def _record_sessions(monkeypatch):
    import requests

    sessions = []
    real_session = requests.Session

    def recording_session():
        session = real_session()
        sessions.append(session)
        return session

    monkeypatch.setattr(requests, "Session", recording_session)
    return sessions


def test_tcga_sample_type_matrix_session_sends_agent(monkeypatch, tmp_path):
    from tabbench_bio.bio.loaders.tcga import TcgaLoader

    sessions = _record_sessions(monkeypatch)
    loader = TcgaLoader(max_samples=1, cache_dir=tmp_path)
    monkeypatch.setattr(
        loader,
        "_query_files",
        lambda session, *, project, cfg: ({"f1": "Primary Tumor"}, {"f1": "p1"}),
    )
    monkeypatch.setattr(
        loader,
        "_download_matrix",
        lambda session, *, file_ids, cfg: pd.DataFrame({"g": [1.0]}, index=file_ids),
    )
    spec = _Spec(bio_id="TCGA-test", fetch_id="TCGA-BRCA|Gene Expression Quantification")

    loader._sample_type_matrix(spec, project="TCGA-BRCA", cfg={})

    assert len(sessions) == 1
    assert sessions[0].headers["User-Agent"] == AGENT


def test_tcga_clinical_matrix_session_sends_agent(monkeypatch, tmp_path):
    from tabbench_bio.bio.loaders.tcga import TcgaLoader

    sessions = _record_sessions(monkeypatch)
    loader = TcgaLoader(max_samples=1, cache_dir=tmp_path)
    monkeypatch.setattr(loader, "_load_cache", lambda spec: None)
    monkeypatch.setattr(
        loader,
        "_download_matrix",
        lambda session, *, file_ids, cfg: pd.DataFrame({"g": [1.0, 2.0]}, index=file_ids),
    )
    spec = _Spec(bio_id="TCGA-test", fetch_id="TCGA-BRCA|Gene Expression Quantification")
    rows = [{"profile": "f1", "patient": "p1"}, {"profile": "f2", "patient": "p2"}]

    X = loader._clinical_matrix(spec, "TCGA-legacy", rows, {})

    assert list(X.index) == ["f1", "f2"]
    assert len(sessions) == 1
    assert sessions[0].headers["User-Agent"] == AGENT


def test_geo_matrix_downloads_send_agent(monkeypatch):
    import requests

    from tabbench_bio.bio.loaders import geo_matrix

    record = geo_matrix.GeoMatrixRecord(
        "binary",
        "Network-free test record.",
        target_mapping=(("case", "case"), ("control", "control")),
        processed_signals_url="https://example.invalid/supplement.csv.gz",
    )
    monkeypatch.setattr(geo_matrix, "RECORDS", {"GSETEST": record})
    series = "\n".join(
        [
            '!Sample_geo_accession\t"S1"\t"S2"',
            '!Sample_title\t"S1"\t"S2"',
            '!Sample_characteristics_ch1\t"disease state: case"\t"disease state: control"',
            "!series_matrix_table_begin",
        ]
    )
    supplement = "\n".join(
        [
            ",S1,S1_Detection_Pval,S2,S2_Detection_Pval",
            "cg1,0.1,0.01,0.2,0.02",
            "cg2,0.3,0.03,0.4,0.04",
        ]
    )
    responses = [_gzip_response(series), _gzip_response(supplement)]
    calls: list[dict] = []

    def fake_get(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return responses[len(calls) - 1]

    monkeypatch.setattr(requests, "get", fake_get)
    spec = _Spec(
        bio_id="GEO-GSETEST",
        fetch_id="GSETEST",
        target="disease state",
        problem_type="binary",
        source_max_features=2,
    )

    geo_matrix.GeoMatrixLoader().fetch(spec)

    assert len(calls) == 2
    assert calls[0]["url"] == geo_matrix._series_url("GSETEST")
    assert calls[1]["url"] == record.processed_signals_url
    for call in calls:
        assert call["headers"]["User-Agent"] == AGENT
        assert call["stream"] is True
        assert call["timeout"] == 180


@pytest.mark.parametrize(
    "module_name",
    [
        "tabbench_bio.bio.loaders.fusionai",
        "tabbench_bio.bio.loaders.geo_matrix",
        "tabbench_bio.bio.loaders.mgnify",
        "tabbench_bio.bio.loaders.tcga",
    ],
)
def test_loader_source_names_the_agent(module_name):
    module = importlib.import_module(module_name)
    assert AGENT in inspect.getsource(module)
