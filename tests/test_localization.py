import io

import numpy as np
from PIL import Image

from app.localization.embedder import ThumbnailEmbedder
from app.localization.index import MapEntry, VectorIndex
from app.localization.locator import Locator

emb = ThumbnailEmbedder()


def scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8), dtype=np.uint8)
    return np.kron(base, np.ones((16, 16), dtype=np.uint8))  # blocky 128x128 "place"


def img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a)


def noisy(a: np.ndarray, seed: int = 99) -> np.ndarray:
    n = np.random.default_rng(seed).normal(0, 12, a.shape)
    return np.clip(a + n, 0, 255).astype(np.uint8)


def build(places):
    idx = VectorIndex()
    for seed, (x, y, floor) in places.items():
        idx.add(emb.embed(img(scene(seed))), MapEntry(x, y, floor))
    return idx


PLACES = {1: (0, 0, 1), 2: (20, 0, 1), 3: (40, 0, 1), 4: (20, 20, 2)}


def test_recognises_known_place_under_noise():
    loc = Locator(emb, build(PLACES))
    r = loc.locate(img(noisy(scene(2))))
    assert (round(r.x), round(r.y), r.floor) == (20, 0, 1)
    assert r.confidence > 0.5


def test_other_floor_not_mixed():
    loc = Locator(emb, build(PLACES))
    r = loc.locate(img(noisy(scene(4))))
    assert r.floor == 2


def test_unknown_place_rejected():
    loc = Locator(emb, build(PLACES), min_similarity=0.6)
    assert loc.locate(img(scene(12345))) is None


def test_index_save_load_roundtrip(tmp_path):
    idx = build(PLACES)
    p = tmp_path / "m.npz"
    idx.save(p)
    loaded = VectorIndex.load(p)
    assert len(loaded) == 4
    r = Locator(emb, loaded).locate(img(noisy(scene(3))))
    assert (round(r.x), r.floor) == (40, 1)
