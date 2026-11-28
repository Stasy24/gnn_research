import copy

import numpy as np
import pytest

from app.routing.dyn_dataset import HORIZONS, ORIGINS, build_dyn_dataset, day_obs
from app.routing.stgnn import STGNN


@pytest.fixture(scope="module")
def ds():
    return build_dyn_dataset(n_malls=6, days_train=1, days_test=1, seed=0)


def test_val_split_exists_and_is_disjoint(ds):
    val, tr = {d.mall_idx for d in ds.splits["val"]}, {d.mall_idx for d in ds.splits["train"]}
    assert val and not (val & tr)


def test_dead_sensors_are_a_fixed_subset(ds):
    day = ds.splits["test_seen"][0]
    _, a0 = day_obs(ds, day, 0.10, 0.0)
    _, a1 = day_obs(ds, day, 0.10, 0.3)
    _, a2 = day_obs(ds, day, 0.10, 0.3)
    assert a0.all() and np.array_equal(a1, a2) and 0 < (~a1).sum() < len(a1) and a1.any()


def test_train_predict_shapes_and_no_future_leak(ds):
    m = STGNN(layers=2, hidden=8, seed=0)
    m.fit(ds, epochs=2, batch=8)
    day, t = ds.splits["test_seen"][0], 40
    p = m.predict_origin(ds, day, t)
    e = len(ds.malls[day.mall_idx].free_time)
    assert p.shape == (e, len(HORIZONS)) and np.isfinite(p).all() and (p > 0).all()
    day2 = copy.copy(day)
    day2.run = copy.copy(day.run)
    day2.run.load = day.run.load.copy()
    day2.run.load[t + 1:] *= 10  # change the future: the forecast must not move
    day2._feat = {}
    assert np.allclose(m.predict_origin(ds, day2, t), p)


def test_zero_layers_control_and_dead_mask_changes_input(ds):
    m = STGNN(layers=0, hidden=8, seed=0)
    m.fit(ds, epochs=1, batch=8)
    day = ds.splits["test_seen"][0]
    a, b = m.predict_origin(ds, day, 40), m.predict_origin(ds, day, 40, sensor_dead=0.5)
    assert a.shape == b.shape and not np.allclose(a, b)
