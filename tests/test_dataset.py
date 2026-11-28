import numpy as np
import pytest

from app.routing.dataset import SEEN_SCENARIOS, UNSEEN_SCENARIOS, build_dataset, query_pairs, tabular
from app.routing.features import edge_static, node_static
from app.routing.mall import generate_mall
from app.routing.scenarios import CLOSED_COST, HOURS


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=10, variants=2, seed=1)


def mall_ids(ds, split):
    return {s.mall_idx for s in ds.splits[split]}


def test_split_is_by_mall(ds):
    tr, va, te = (set(ds.mall_split[k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(len(ds.malls)))
    assert mall_ids(ds, "train") <= tr and mall_ids(ds, "val") <= va
    assert mall_ids(ds, "test_seen") <= te and mall_ids(ds, "test_unseen") <= te
    seeds = [m.mall.seed for m in ds.malls]
    assert len(set(seeds)) == len(seeds)


def test_split_is_by_scenario(ds):
    assert not set(SEEN_SCENARIOS) & set(UNSEEN_SCENARIOS)
    names = lambda k: {s.scenario for s in ds.splits[k]}  # noqa: E731
    assert names("train") <= set(SEEN_SCENARIOS) and names("val") <= set(SEEN_SCENARIOS)
    assert names("test_seen") <= set(SEEN_SCENARIOS)
    assert names("test_unseen") <= set(UNSEEN_SCENARIOS) and names("test_unseen")
    assert not names("train") & names("test_unseen")


def test_samples_are_consistent(ds):
    for split, samples in ds.splits.items():
        assert samples, split
        for s in samples[:: max(1, len(samples) // 40)]:
            md = ds.malls[s.mall_idx]
            E, N = len(md.mall.graph.edges), md.mall.graph.n
            assert s.y.shape == s.closed.shape == (E,) and s.event.shape == (N,)
            assert s.hour in HOURS
            assert np.isfinite(s.y).all() and (s.y > 0).all()
            assert (s.y[s.closed] > 0.5 * CLOSED_COST).all()
            assert (s.y[~s.closed] < CLOSED_COST).all()


def test_events_are_exogenous_only(ds):
    normal = next(s for s in ds.splits["train"] if s.scenario == "normal")
    assert not normal.event.any()
    lunch = next(s for s in ds.splits["train"] if s.scenario == "lunch_peak" and s.hour == 13)
    n_src = int((lunch.event > 0).sum())
    assert 0 < n_src < 0.2 * len(lunch.event)  # sparse: spill-over is not given to the model


def test_features_finite_and_shapes(ds):
    for md in ds.malls:
        assert np.isfinite(md.edge_static).all() and np.isfinite(md.node_static).all()
        assert md.edge_static.shape[0] == md.edge_index.shape[1]
        assert md.node_static.shape[0] == md.mall.graph.n
    m = generate_mall(3, floors=2)
    assert edge_static(m).shape[1] == edge_static(generate_mall(4, floors=1)).shape[1]
    assert node_static(m).shape[1] == node_static(generate_mall(4, floors=1)).shape[1]


def test_tabular(ds):
    X, y, ft = tabular(ds, "train")
    assert X.shape[0] == y.shape[0] == ft.shape[0] == ds.n_edge_rows("train")
    assert np.isfinite(X).all()
    assert (y > 0.3 * ft).all()  # noise is multiplicative: never far below free-flow time


def test_deterministic():
    a, b = build_dataset(n_malls=5, variants=1, seed=7), build_dataset(n_malls=5, variants=1, seed=7)
    assert [m.mall.seed for m in a.malls] == [m.mall.seed for m in b.malls]
    sa, sb = a.splits["train"][0], b.splits["train"][0]
    assert np.array_equal(sa.y, sb.y)


def test_query_pairs_avoid_closed_nodes():
    m = generate_mall(2, floors=2)
    closed = frozenset(range(0, 10))
    pairs = query_pairs(m, closed, k=50, seed=1)
    assert len(pairs) == 50 and all(s != t and s not in closed and t not in closed for s, t in pairs)
