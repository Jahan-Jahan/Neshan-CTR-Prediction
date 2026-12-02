"""HTTP-level tests. Needs `pip install httpx pytest` and artifacts/serving (run `python -m src.train_final` first).

    pytest -q tests
"""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ART = Path(os.environ.get("NESHAN_ARTIFACTS", "artifacts/serving"))
pytestmark = pytest.mark.skipif(not (ART / "meta.json").exists(), reason="train artifacts first: python -m src.train_final")


@pytest.fixture(scope="module")
def client():
    os.environ["NESHAN_RESUME"] = "0"                       # always start from the exported state
    os.environ["NESHAN_SAVE_ON_EXIT"] = "0"                 # and never overwrite the live state
    from serve import app as app_module
    with TestClient(app_module.app) as c:
        yield c


def point_id(client):
    from serve import app as app_module
    return int(app_module._scorer.feat.points["point_id"].iloc[0])


def body(client, **kw):
    d = {"query": "رستوران", "point_id": point_id(client), "lat": 35.70, "lon": 51.40, "time": "2025-05-01T12:30:00"}
    d.update(kw)
    return d


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_probability(client):
    r = client.post("/predict", json=body(client, search_id="t1"))
    assert r.status_code == 200
    j = r.json()
    assert 0 < j["ctr"] < 1 and 0 < j["ctr_raw"] < 1


def test_duplicate_search_id_is_rejected(client):
    client.post("/predict", json=body(client, search_id="t2"))
    assert client.post("/predict", json=body(client, search_id="t2")).status_code == 409


def test_unknown_point_is_404(client):
    assert client.post("/predict", json=body(client, point_id=-1)).status_code == 404


def test_feedback_updates_history_once(client):
    n0 = client.get("/stats").json()["history_size"]
    client.post("/predict", json=body(client, search_id="t3"))
    assert client.post("/feedback", json={"search_id": "t3", "clicked": True}).status_code == 200
    assert client.get("/stats").json()["history_size"] == n0 + 1
    assert client.post("/feedback", json={"search_id": "t3", "clicked": True}).status_code == 404


def test_click_raises_later_scores_for_same_point_and_query(client):
    j1 = client.post("/predict", json=body(client, search_id="t4")).json()
    client.post("/feedback", json={"search_id": "t4", "clicked": True})
    j2 = client.post("/predict", json=body(client, search_id="t5")).json()
    assert j2["ctr_raw"] != j1["ctr_raw"]
