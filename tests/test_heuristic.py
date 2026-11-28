import random

import numpy as np
import pytest

from app.routing.dataset import build_dataset
from app.routing.heuristic import (
    UNIT, HeuristicModel, certify_scale, euclid_scale, h_array, open_graph,
)
from app.routing.search import ALT, astar, dijkstra, euclid_heuristic, sssp


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=8, variants=1, seed=3)


@pytest.fixture(scope="module")
def model(ds):
    return HeuristicModel(hidden=16, layers=2, k=8, seed=0, n_sources=6).fit(ds, epochs=3)


def sample_with_closure(ds):
    return next(s for s in ds.splits["train"] if s.closed.any())


def test_open_graph_drops_only_closed_edges(ds):
    s = sample_with_closure(ds)
    md = ds.malls[s.mall_idx]
    g, costs, keep = open_graph(md, s.y, s.closed)
    assert len(g.edges) == len(costs) == int((~s.closed).sum())
    assert sum(len(a) for a in g.adj) == 2 * len(g.edges)


def test_certificate_makes_random_embeddings_admissible_and_consistent(ds):
    """The guarantee must hold for ANY embedding, trained or not."""
    rng = np.random.default_rng(0)
    s = ds.splits["train"][5]
    md = ds.malls[s.mall_idx]
    g, costs, keep = open_graph(md, s.y, s.closed)
    eu, ev = md.edge_index[:, keep]
    for scale in (0.5, 3.0, 50.0):  # wildly wrong embeddings
        Z = rng.normal(size=(g.n, 6)) * scale
        a = certify_scale(Z, eu, ev, costs)
        assert ((a > 0) & (a <= 1)).all()
        for t in rng.choice(g.n, 4, replace=False):
            h = h_array(Z, int(t), a)
            d = np.array(sssp(g, int(t)))
            ok = np.isfinite(d)
            assert (h[ok] <= d[ok] + 1e-6).all()  # admissible
            assert (np.abs(h[eu] - h[ev]) <= costs + 1e-6).all()  # consistent on every edge


def test_euclid_scale_is_admissible(ds):
    s = ds.splits["train"][7]
    md = ds.malls[s.mall_idx]
    g, costs, _ = open_graph(md, s.y, s.closed)
    k = euclid_scale(g, costs)
    rng = random.Random(0)
    alive = [v for v in range(g.n) if g.adj[v]]
    for _ in range(15):
        a, b = rng.choice(alive), rng.choice(alive)
        assert astar(g, a, b, euclid_heuristic(g, b, k)).cost == pytest.approx(dijkstra(g, a, b).cost)


def test_alt_selection_still_exact_after_speedup(ds):
    s = ds.splits["train"][3]
    g, _, _ = open_graph(ds.malls[s.mall_idx], s.y, s.closed)
    alt = ALT.farthest(g, 4, seed_node=next(v for v in range(g.n) if g.adj[v]))
    a, b = [v for v in range(g.n) if g.adj[v]][:2]
    assert astar(g, a, b, alt.heuristic(b)).cost == pytest.approx(dijkstra(g, a, b).cost)


def test_trained_certified_heuristic_gives_optimal_paths(ds, model):
    for s in ds.splits["test_unseen"][:: max(1, len(ds.splits["test_unseen"]) // 6)]:
        g, Z, costs, alpha = model.embed(ds, s, s.y)
        assert ((alpha > 0) & (alpha <= 1)).all()
        alive = [v for v in range(g.n) if g.adj[v]]
        rng = random.Random(1)
        for _ in range(6):
            a, b = rng.choice(alive), rng.choice(alive)
            h = h_array(Z, b, alpha).tolist()
            assert astar(g, a, b, lambda v: h[v]).cost == pytest.approx(dijkstra(g, a, b).cost)


def test_training_improves_over_untrained(ds):
    m = HeuristicModel(hidden=16, layers=2, k=8, seed=1, n_sources=6)
    logs = []
    m.fit(ds, epochs=4, log=logs.append)
    first, last = float(logs[0].split()[-1]), float(logs[-1].split()[-1])
    assert last < first and m.best_val <= first
