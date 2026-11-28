import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.localization.locator import LocalizationResult as R, Locator, aggregate_sweep
from tests.test_localization import PLACES, build, emb, img, noisy, scene


def r(x, y, floor=1, conf=0.8):
    return R(x, y, floor, conf, conf, 0.0)


def test_majority_outvotes_wrong_frame():
    agg = aggregate_sweep([r(20, 0), r(20.5, 0.2), r(19.8, -0.1), r(40, 0, conf=0.9)])
    res, n_agree, n_rec = agg
    assert n_agree == 3 and n_rec == 4
    assert abs(res.x - 20) < 0.5


def test_unrecognised_frames_ignored():
    res, n_agree, n_rec = aggregate_sweep([None, r(20, 0), None, r(20.2, 0)])
    assert (n_agree, n_rec) == (2, 2)
    assert res.confidence > 0.7  # blank-wall frames don't lower confidence


def test_no_consensus_rejected():
    assert aggregate_sweep([r(0, 0), r(40, 0), r(20, 20, floor=2)]) is None


def test_all_unrecognised_rejected():
    assert aggregate_sweep([None, None]) is None


def test_floors_not_mixed():
    res, n_agree, _ = aggregate_sweep([r(5, 5, floor=1), r(5, 5, floor=2), r(5.1, 5, floor=2)])
    assert res.floor == 2 and n_agree == 2


def png(a):
    b = io.BytesIO()
    img(a).save(b, "PNG")
    return b.getvalue()


def test_endpoint_sweep(monkeypatch):
    monkeypatch.setattr(main, "locator", Locator(emb, build(PLACES)))
    c = TestClient(main.app)
    files = [("images", (f"{i}.png", png(noisy(scene(s), seed=i)), "image/png"))
             for i, s in enumerate([2, 2, 3, 2])]  # one frame from another place
    resp = c.post("/localize/sweep", files=files)
    assert resp.status_code == 200
    j = resp.json()
    assert round(j["x"]) == 20 and j["frames_agreeing"] == 3 and j["frames_sent"] == 4


def test_endpoint_sweep_validation(monkeypatch):
    monkeypatch.setattr(main, "locator", Locator(emb, build(PLACES)))
    c = TestClient(main.app)
    one = [("images", ("a.png", png(scene(1)), "image/png"))]
    assert c.post("/localize/sweep", files=one).status_code == 422
    bad = one + [("images", ("b.png", b"junk", "image/png"))]
    assert c.post("/localize/sweep", files=bad).status_code == 422


def test_endpoint_sweep_without_index_503(monkeypatch):
    monkeypatch.setattr(main, "locator", None)
    two = [("images", (f"{i}.png", png(scene(1)), "image/png")) for i in range(2)]
    assert TestClient(main.app).post("/localize/sweep", files=two).status_code == 503
