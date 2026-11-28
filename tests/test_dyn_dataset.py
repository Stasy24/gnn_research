import numpy as np
import pytest

from app.routing.dyn_dataset import (
    HORIZONS, N_EXTRA, N_OBS_COLS, ORIGINS, build_dyn_dataset, origin_block, target, train_rows,
)
from app.routing.dynamic import N_STEPS, SEEN_KINDS, UNSEEN_KINDS
from app.routing.forecast import GBDTForecast, TableForecast


@pytest.fixture(scope="module")
def ds():
    return build_dyn_dataset(n_malls=6, days_train=1, days_test=1, seed=0)


def test_origins_and_horizons_fit_the_day():
    assert max(ORIGINS) + max(HORIZONS) < N_STEPS and min(ORIGINS) >= 6


def test_split_by_mall_and_event_kind(ds):
    tr = {d.mall_idx for d in ds.splits["train"]}
    te = {d.mall_idx for d in ds.splits["test_seen"]} | {d.mall_idx for d in ds.splits["test_unseen"]}
    assert tr and te and not (tr & te)
    assert {d.mall_idx for d in ds.splits["test_seen"]} == {d.mall_idx for d in ds.splits["test_unseen"]}
    for d in ds.splits["train"] + ds.splits["test_seen"]:
        assert all(e.kind in SEEN_KINDS for e in d.day.events)
    for d in ds.splits["test_unseen"]:
        assert all(e.kind in UNSEEN_KINDS for e in d.day.events)


def test_block_shape_and_no_future_leak(ds):
    day = ds.splits["train"][0]
    t, h = 30, 6
    b = origin_block(ds, day, t, h)
    assert b.shape == (len(ds.malls[day.mall_idx].free_time), ds.n_static + N_EXTRA + N_OBS_COLS)
    # inputs may depend on the horizon only through the h and target-hour columns, never on future readings
    b0 = origin_block(ds, day, t, 0)
    keep = np.ones(b.shape[1], dtype=bool)
    keep[ds.n_static: ds.n_static + N_EXTRA] = False
    assert np.array_equal(b[:, keep], b0[:, keep], equal_nan=True)
    # a change after the origin does not change the block
    import copy
    day2 = copy.copy(day)
    day2.run = copy.copy(day.run)
    day2.run.load = day.run.load.copy()
    day2.run.load[t + 1:] *= 10
    day2._feat = {}
    assert np.array_equal(origin_block(ds, day2, t, h), b, equal_nan=True)


def test_targets_masks(ds):
    day = ds.splits["test_seen"][0]
    y, clean, cl, hot, aff = target(ds, day, 40, 6)
    assert not (hot & cl).any() and not (aff & cl).any()
    assert (clean[~cl] > 0).all() and np.all(np.isfinite(y))


def test_models_fit_and_predict(ds):
    X, y, ft = train_rows(ds, origins=ORIGINS[::4], horizons=(0, 6))
    assert X.shape[0] == len(y) == len(ft) and np.isfinite(y).all()
    t = TableForecast(ds.n_static).fit(X, y, ft)
    g = GBDTForecast(0, 20).fit(X, y, ft)
    assert t.predict(X[:50], ft[:50]).shape == (50,) and np.isfinite(g.predict(X[:50], ft[:50])).all()
