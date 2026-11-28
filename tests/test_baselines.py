import numpy as np
import pytest

from app.routing.baselines import GBDT, FreeFlow, TypeHourTable
from app.routing.dataset import build_dataset, query_pairs, tabular, tabular_meta
from app.routing.evaluation import bootstrap_by_group, mae, predict_sample, routing_regret, sample_regret
from app.routing.scenarios import CLOSED_COST


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=10, variants=2, seed=1)


@pytest.fixture(scope="module")
def fitted(ds):
    X, y, ft = tabular(ds, "train")
    return {m.name: m.fit(X, y, ft) for m in (FreeFlow(), TypeHourTable(), GBDT(max_iter=80))}


def test_tabular_meta_aligned(ds):
    X, y, ft = tabular(ds, "test_unseen")
    mall, scen = tabular_meta(ds, "test_unseen")
    assert len(mall) == len(scen) == len(y)
    assert set(scen) <= {"atrium_event", "wing_closure"}


def test_free_flow_is_identity(fitted, ds):
    X, y, ft = tabular(ds, "val")
    assert np.array_equal(fitted["free_flow"].predict(X, ft), ft)


def test_models_improve_on_free_flow_on_seen_scenarios(fitted, ds):
    X, y, ft = tabular(ds, "test_seen")
    err = {k: mae(m.predict(X, ft), y) for k, m in fitted.items()}
    assert err["type_hour_table"] < err["free_flow"]
    assert err["gbdt"] < err["free_flow"]
    assert np.isfinite(list(err.values())).all()


def test_predictions_positive_and_finite(fitted, ds):
    X, y, ft = tabular(ds, "test_unseen")
    for m in fitted.values():
        p = m.predict(X, ft)
        assert np.isfinite(p).all() and (p > 0).all()


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(0)
    err = rng.exponential(1.0, 2000)
    groups = rng.integers(0, 8, 2000)
    m, lo, hi = bootstrap_by_group(err, groups, n_boot=200)
    assert lo <= m <= hi and hi - lo < 0.5


def test_closed_edges_fixed_in_predictions(fitted, ds):
    s = next(s for s in ds.splits["train"] if s.closed.any())
    t = predict_sample(fitted["free_flow"], ds, s)
    assert (t[s.closed] == CLOSED_COST).all() and (t[~s.closed] < CLOSED_COST).all()


def test_regret_zero_for_perfect_prediction_and_nonnegative_otherwise(fitted, ds):
    s = next(s for s in ds.splits["test_seen"] if s.scenario == "friday_evening" and s.hour == 19)
    mall = ds.malls[s.mall_idx].mall
    pairs = query_pairs(mall, k=25, seed=0)
    perfect = np.where(s.closed, CLOSED_COST, s.y).astype(np.float64)
    assert max(routing_regret(ds, s, perfect, pairs)) == pytest.approx(0.0, abs=1e-9)
    rg = routing_regret(ds, s, predict_sample(fitted["free_flow"], ds, s), pairs)
    assert min(rg) >= -1e-9 and max(rg) > 0  # ignoring crowding must cost something at the evening peak


def test_sample_regret_runs(fitted, ds):
    rows = sample_regret(ds, fitted["gbdt"], "test_unseen", every=12, pairs_per_sample=5)
    assert rows and all(r[0] >= -1e-9 for r in rows)


def test_oracle_predictor_is_the_floor(ds, fitted):
    from app.routing.evaluation import OraclePredictor

    o = OraclePredictor()
    X, y, ft = tabular(ds, "test_seen")
    p = o.predict_split(ds, "test_seen")
    assert p.shape == y.shape
    assert mae(p, y) < mae(fitted["gbdt"].predict(X, ft), y)
    rows = sample_regret(ds, o, "test_seen", every=12, pairs_per_sample=10)
    base = sample_regret(ds, fitted["free_flow"], "test_seen", every=12, pairs_per_sample=10)
    assert np.mean([r[0] for r in rows]) < np.mean([r[0] for r in base])
