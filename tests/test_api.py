from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_search_by_category():
    r = client.get("/shops", params={"category": "кав'ярня"})
    assert [s["id"] for s in r.json()] == ["aroma"]


def test_search_by_name_case_insensitive():
    assert [s["id"] for s in client.get("/shops", params={"q": "zara"}).json()] == ["zara"]


def test_route_same_floor():
    r = client.post("/route", json={"from_node": "entrance_main", "to_shop_id": "zara"})
    assert r.status_code == 200
    assert r.json()["distance_m"] == 40.0


def test_route_uses_escalator_by_default():
    r = client.post("/route", json={"from_node": "entrance_main", "to_shop_id": "aroma"})
    kinds = [s["kind"] for s in r.json()["steps"]]
    assert "escalator" in kinds and "elevator" not in kinds


def test_accessible_route_avoids_escalator():
    r = client.post("/route", json={"from_node": "entrance_main", "to_shop_id": "aroma", "accessible": True})
    kinds = [s["kind"] for s in r.json()["steps"]]
    assert "elevator" in kinds and "escalator" not in kinds


def test_route_from_position_snaps_to_nearest_node():
    r = client.post("/route", json={"from_position": {"x": 21, "y": 1, "floor": 1}, "to_shop_id": "zara"})
    assert r.json()["steps"][0]["node_id"] == "f1_a"


def test_unknown_shop_404():
    assert client.post("/route", json={"from_node": "f1_a", "to_shop_id": "nope"}).status_code == 404


def test_missing_start_422():
    assert client.post("/route", json={"to_shop_id": "zara"}).status_code == 422


def test_localize_without_index_503():
    r = client.post("/localize", files={"image": ("a.png", b"x", "image/png")})
    assert r.status_code == 503
