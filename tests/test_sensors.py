import numpy as np
import pytest

from app.routing.dataset import build_dataset
from app.routing.sensors import N_SENSOR_COLS, feature_table, make_layout, place_sensors, readings, sensor_edge_features


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=5, variants=1, seed=0)


def test_samples_carry_observables(ds):
    s = ds.splits["train"][0]
    n = ds.malls[s.mall_idx].mall.graph.n
    assert s.node_load.shape == (n,) and s.util.shape == s.y.shape


def test_placement_budget_and_priority(ds):
    md = ds.malls[0]
    n = md.mall.graph.n
    for frac in (0.05, 0.10, 0.20):
        nodes = place_sensors(md, frac)
        assert len(nodes) == max(1, round(frac * n)) and len(set(nodes.tolist())) == len(nodes)
    small, big = set(place_sensors(md, 0.05).tolist()), set(place_sensors(md, 0.20).tolist())
    assert small <= big  # a larger budget only adds sensors
    entrances = {v for v in range(n) if md.mall.node_type[v] == "entrance"}
    assert entrances <= big


def test_layout_nearest_sensor_is_itself_for_sensor_nodes(ds):
    md = ds.malls[0]
    lay = make_layout(md, 0.10)
    for v in lay.nodes[:10]:
        assert lay.near_hop[v, 0] == 0
        assert lay.nodes[lay.near_idx[v, 0]] == v


def test_readings_deterministic_and_noisy(ds):
    s, md = ds.splits["train"][3], ds.malls[ds.splits["train"][3].mall_idx]
    lay = make_layout(md, 0.10)
    a, b = readings(md.mall.seed, s, lay), readings(md.mall.seed, s, lay)
    assert np.array_equal(a, b)
    true = s.node_load[lay.nodes]
    assert not np.allclose(a, true) and np.allclose(a, true, rtol=0.5)


def test_features_shape_and_no_event_leak(ds):
    s = ds.splits["train"][5]
    md = ds.malls[s.mall_idx]
    lay = make_layout(md, 0.10)
    f = sensor_edge_features(md, s, lay)
    assert f.shape == (len(s.y), N_SENSOR_COLS)
    s2 = type(s)(**{**s.__dict__, "event": s.event * 0 + 7.0})  # changing events must not change sensor-only inputs
    assert np.array_equal(
        np.nan_to_num(feature_table(md, s, lay, use_events=False)),
        np.nan_to_num(feature_table(md, s2, lay, use_events=False)),
    )
    assert feature_table(md, s, lay, use_events=True).shape[1] == feature_table(md, s, lay, use_events=False).shape[1] + 2
