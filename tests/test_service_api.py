import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routing.service import RouteService
from app.service_api import get_service

MALL = 7


class Oracle:
    def predict(self, ds, day, t):
        return day.run.times_clean[t].astype(np.float64)


@pytest.fixture(scope="module")
def client():
    svc = RouteService({"gbdt": Oracle()}, budget_ms=300)  # stands in for a trained model
    app.dependency_overrides[get_service] = lambda: svc
    yield TestClient(app)
    app.dependency_overrides.clear()


def body(**kw):
    return {"mall_seed": MALL, "day": 1, "time": "13:00", "source": 0, "target": 40, **kw}


def test_status_lists_models(client):
    st = client.get("/api/status").json()
    assert st["models"]["gbdt"]["available"] and st["models"]["classic"]["available"]
    assert st["first"] == "10:00" and st["last"] == "21:55"


def test_geometry_is_consistent(client):
    g = client.get(f"/api/malls/{MALL}").json()
    n = len(g["nodes"])
    assert g["floors"] >= 1 and all(0 <= e["u"] < n and 0 <= e["v"] < n for e in g["edges"])
    assert g["sensors"] and all(0 <= s < n for s in g["sensors"])
    assert any(x["label"] for x in g["nodes"])


def test_route_ai_and_classic(client):
    ai = client.post("/api/route", json=body()).json()
    cl = client.post("/api/route", json=body(model="classic")).json()
    assert ai["mode_used"] == "gbdt" and ai["fallback_reason"] is None and ai["regret"] == pytest.approx(0, abs=1e-9)
    assert cl["mode_used"] == "classic" and cl["regret"] >= 0
    for r in (ai, cl):
        assert r["path"][0]["id"] == 0 and r["path"][-1]["id"] == 40 and len(r["edges"]) == len(r["path"]) - 1


def test_route_fallback_is_visible(client):
    r = client.post("/api/route", json=body(model="gnn")).json()  # not loaded in this service
    assert r["mode_used"] == "classic" and r["fallback_reason"] == "model_unavailable"
    r = client.post("/api/route", json=body(inject_fault="error")).json()
    assert r["mode_used"] == "classic" and r["fallback_reason"] == "model_error"


def test_state_and_day(client):
    st = client.get(f"/api/malls/{MALL}/state", params={"day": 1, "time": "13:00"}).json()
    g = client.get(f"/api/malls/{MALL}").json()
    assert len(st["true_slowdown"]) == len(st["pred_slowdown"]) == len(g["edges"])
    assert st["true_slowdown"] == st["pred_slowdown"] or st["mode_used"] == "gbdt"
    assert len(st["sensor_readings"]) == len(g["sensors"])
    d = client.get(f"/api/malls/{MALL}/day", params={"day": 1}).json()
    assert 1 <= len(d["events"]) <= 3 and all(e["label"] for e in d["events"])


@pytest.mark.parametrize("bad", [
    {"time": "23:00"}, {"time": "noon"}, {"model": "magic"}, {"target": 10**6}, {"mall_seed": -1}, {"algorithm": "bfs"},
])
def test_invalid_requests_rejected(client, bad):
    assert client.post("/api/route", json=body(**bad)).status_code == 422


def test_demo_page_served(client):
    r = client.get("/demo/")
    assert r.status_code == 200 and "<html" in r.text.lower()
