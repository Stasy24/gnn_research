import numpy as np
import pytest

from app.routing.baselines import GBDT
from app.routing.dataset import build_dataset
from app.routing.wifi import (
    N_WIFI_COLS, WifiConfig, WifiFeatureModel, make_layout, readings, silent_mask, wifi_edge_features,
)

CFG = WifiConfig()


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=5, variants=1, seed=0)


def _multi_floor(ds):
    return next(i for i, md in enumerate(ds.malls) if md.mall.floors > 1)


def test_layout_structure(ds):
    md = ds.malls[_multi_floor(ds)]
    lay = make_layout(md, CFG)
    n = md.mall.graph.n
    assert np.allclose(lay.assoc.sum(1), 1.0) and (lay.assoc >= 0).all()
    assert lay.assoc.shape == (n, len(lay.ap_node))
    floors = np.array(md.mall.node_floor)
    assert (lay.ap_floor[lay.primary] == floors).all()  # primary AP is on the node's own floor
    assert (lay.ap_floor[lay.second] == floors).all()
    assert lay.cover.sum() == n and lay.hop_primary.min() >= 0
    for f in set(floors.tolist()):  # every floor has at least one AP
        assert (lay.ap_floor == f).any()


def test_density_controls_ap_count(ds):
    md = ds.malls[0]
    counts = [len(make_layout(md, WifiConfig(nodes_per_ap=k)).ap_node) for k in (4, 8, 15)]
    assert counts[0] > counts[1] > counts[2] >= 1


def test_layout_deterministic(ds):
    md = ds.malls[0]
    a, b = make_layout(md, CFG), make_layout(md, CFG)
    assert np.array_equal(a.ap_node, b.ap_node) and np.array_equal(a.assoc, b.assoc)


def test_floor_leak_only_when_adjacent_floor_exists(ds):
    one = next((md for md in ds.malls if md.mall.floors == 1), None)
    if one is not None:
        lay = make_layout(one, WifiConfig(floor_leak=0.3))
        assert np.allclose(lay.assoc.sum(1), 1.0) and (lay.ap_floor == 0).all()
    md = ds.malls[_multi_floor(ds)]
    lay = make_layout(md, WifiConfig(floor_leak=0.3, mis_assign=0.0))
    floors = np.array(md.mall.node_floor)
    leaked = lay.assoc[np.arange(len(floors)), :] * (lay.ap_floor[None, :] != floors[:, None])
    assert leaked.sum() > 0


def test_readings_deterministic_and_nan_only_for_silent(ds):
    s = ds.splits["train"][3]
    md = ds.malls[s.mall_idx]
    lay = make_layout(md, CFG)
    cfg = WifiConfig(p_silent=0.3)
    a, b = readings(md.mall.seed, s, lay, cfg), readings(md.mall.seed, s, lay, cfg)
    assert np.array_equal(a, b, equal_nan=True)
    sil = silent_mask(md.mall.seed, s, lay, cfg)
    assert np.array_equal(np.isnan(a), sil)
    assert (a[~sil] >= 0).all() and np.allclose(a[~sil], np.round(a[~sil]))  # integer counts


def test_silent_set_persists_across_hours(ds):
    md = ds.malls[0]
    lay = make_layout(md, CFG)
    cfg = WifiConfig(p_silent=0.3)
    ss = [s for s in ds.splits["train"] if s.mall_idx == 0 and s.scenario == "lunch_peak"]
    masks = [silent_mask(md.mall.seed, s, lay, cfg) for s in ss]
    assert len(masks) > 1 and all(np.array_equal(masks[0], m) for m in masks)


def test_counts_scale_with_p_and_cover_the_crowd(ds):
    """With one AP per node and no leakage the total count tracks p x (people), up to Poisson noise."""
    md = ds.malls[0]
    ideal = WifiConfig(nodes_per_ap=1, mis_assign=0.0, floor_leak=0.0, p_silent=0.0)
    lay = make_layout(md, ideal)
    tot = {}
    for p in (0.2, 0.8):
        cfg = WifiConfig(nodes_per_ap=1, p_device=p, mis_assign=0.0, floor_leak=0.0, p_silent=0.0)
        got = [readings(md.mall.seed, s, lay, cfg).sum() for s in ds.splits["train"] if s.mall_idx == 0]
        want = [p * CFG.scale * s.node_load.sum() for s in ds.splits["train"] if s.mall_idx == 0]
        assert abs(sum(got) / sum(want) - 1.0) < 0.05
        tot[p] = sum(got)
    assert 3.5 < tot[0.8] / tot[0.2] < 4.5


def test_features_shape_and_no_event_leak(ds):
    s = ds.splits["train"][5]
    md = ds.malls[s.mall_idx]
    lay = make_layout(md, CFG)
    f = wifi_edge_features(md, s, lay, CFG)
    assert f.shape == (len(s.y), N_WIFI_COLS)
    s2 = type(s)(**{**s.__dict__, "event": s.event * 0 + 7.0})
    assert np.array_equal(f, wifi_edge_features(md, s2, lay, CFG), equal_nan=True)


def test_all_silent_does_not_crash(ds):
    s = ds.splits["train"][2]
    md = ds.malls[s.mall_idx]
    cfg = WifiConfig(p_silent=1.0)
    f = wifi_edge_features(md, s, make_layout(md, cfg), cfg)
    assert f.shape[1] == N_WIFI_COLS and np.isnan(f[:, 0]).all()


def test_wifi_model_fits_and_eval_cfg_changes_inputs(ds):
    m = WifiFeatureModel(GBDT(seed=0, max_iter=20), "w", CFG).fit(ds)
    s = ds.splits["test_seen"][0]
    base = m.predict_sample(ds, s)
    assert base.shape == s.y.shape and np.isfinite(base).all()
    m.eval_cfg = WifiConfig(p_device=0.1)
    assert not np.allclose(m.predict_sample(ds, s), base)
