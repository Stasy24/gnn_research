import numpy as np
import pytest
import torch

from app.routing.dataset import build_dataset, tabular
from app.routing.evaluation import mae, predict_sample
from app.routing.gnn import EdgeGNN, GNNPredictor
from app.routing.scenarios import CLOSED_COST


@pytest.fixture(scope="module")
def ds():
    return build_dataset(n_malls=8, variants=1, seed=2)


def test_edge_output_is_permutation_equivariant():
    torch.manual_seed(0)
    net = EdgeGNN(6, 5, hidden=16, layers=3).eval()
    n, E = 12, 20
    x, ef = torch.randn(n, 6), torch.randn(E, 5)
    ei = torch.stack([torch.randint(0, n, (E,)), torch.randint(0, n, (E,))])
    deg = torch.zeros(n).index_add_(0, ei[0], torch.ones(E)).index_add_(0, ei[1], torch.ones(E))
    inv = 1 / deg.clamp(min=1)
    out = net(x, ef, ei, inv)
    perm = torch.randperm(n)  # new id of old node i is perm[i]
    out2 = net(x[torch.argsort(perm)], ef, perm[ei], inv[torch.argsort(perm)])
    assert torch.allclose(out, out2, atol=1e-5)
    # swapping the two endpoints of every edge must not change the output (undirected graph)
    assert torch.allclose(out, net(x, ef, ei.flip(0), inv), atol=1e-5)


def test_layers_zero_has_no_message_passing():
    net = EdgeGNN(4, 3, hidden=8, layers=0)
    assert len(net.layers) == 0


def test_fit_reduces_validation_loss_and_aligns_with_tabular(ds):
    logs = []
    g = GNNPredictor(layers=2, hidden=16, seed=0).fit(ds, epochs=4, log=logs.append)
    assert g.best_val < 0.05  # started far above; the mean slowdown alone gives ~0.04 here, so this checks sanity
    p = g.predict_split(ds, "test_seen")
    X, y, ft = tabular(ds, "test_seen")
    assert p.shape == y.shape and np.isfinite(p).all() and (p > 0).all()
    # not worse than ignoring crowding
    assert mae(p, y) < mae(ft, y)


def test_predict_sample_fixes_closed_edges(ds):
    g = GNNPredictor(layers=1, hidden=8, seed=0).fit(ds, epochs=1)
    s = next(s for s in ds.splits["train"] if s.closed.any())
    t = predict_sample(g, ds, s)
    assert (t[s.closed] == CLOSED_COST).all() and (t[~s.closed] < CLOSED_COST).all()


def test_noevent_variant_ignores_events(ds):
    g = GNNPredictor(layers=1, hidden=8, use_event=False, seed=0).fit(ds, epochs=1)
    s = next(s for s in ds.splits["train"] if s.scenario == "lunch_peak" and s.hour == 13)
    s2 = type(s)(**{**s.__dict__, "event": np.zeros_like(s.event)})
    assert np.allclose(g.predict_sample(ds, s), g.predict_sample(ds, s2))
