"""Metrics for edge-time models and for routing with predicted weights."""
import random

import numpy as np

from .dataset import Dataset, Sample, sample_table
from .scenarios import CLOSED_COST
from .search import dijkstra


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(pred - y).mean())


def bootstrap_by_group(
    err: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean error and a 95% CI from resampling whole groups (malls), not rows: rows of one mall are correlated."""
    ids = np.unique(groups)
    sums = np.array([err[groups == g].sum() for g in ids])
    cnt = np.array([(groups == g).sum() for g in ids])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        boots.append(sums[pick].sum() / cnt[pick].sum())
    return float(err.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def predict_sample(model, ds: Dataset, s: Sample) -> np.ndarray:
    """Predicted times for all edges of a sample. Closed edges are known to the operator: fixed to CLOSED_COST."""
    md = ds.malls[s.mall_idx]
    if hasattr(model, "predict_sample"):  # graph models need the whole sample, not a flat table
        t = model.predict_sample(ds, s).astype(np.float64)
    else:
        t = model.predict(sample_table(md, s), md.free_time).astype(np.float64)
    t[s.closed] = CLOSED_COST
    return t


def routing_regret(ds: Dataset, s: Sample, pred_times: np.ndarray, pairs: list[tuple[int, int]]) -> list[float]:
    """Relative extra true cost of the route found with predicted weights: cost_true(path_pred)/opt - 1.

    True weights = the sample's labels (closed edges at CLOSED_COST). Pairs whose optimum is infeasible are skipped.
    """
    g = ds.malls[s.mall_idx].mall.graph
    true = [float(x) if not c else CLOSED_COST for x, c in zip(s.y, s.closed)]
    gt, gp = g.with_edge_costs(true), g.with_edge_costs(pred_times.tolist())
    eid = {}
    for i, (u, v, _) in enumerate(g.edges):
        eid[(u, v)] = eid[(v, u)] = i
    out = []
    for a, b in pairs:
        opt = dijkstra(gt, a, b)
        if opt.cost >= CLOSED_COST:
            continue
        path = dijkstra(gp, a, b).path
        cost = sum(true[eid[(x, y)]] for x, y in zip(path, path[1:]))
        out.append(cost / opt.cost - 1.0)
    return out


def sample_regret(ds: Dataset, model, split: str, every: int = 6, pairs_per_sample: int = 20, seed: int = 0):
    """Mean routing regret per (mall, scenario) over a subsample of the split. Returns arrays (regret, mall, scenario)."""
    from .dataset import query_pairs

    rows = []
    for k, s in enumerate(ds.splits[split]):
        if k % every:
            continue
        mall = ds.malls[s.mall_idx].mall
        closed_nodes = frozenset(
            v for v in range(mall.graph.n)
            if mall.graph.adj[v] and all(s.closed[i] for i, (a, b, _) in enumerate(mall.graph.edges) if v in (a, b))
        )
        pairs = query_pairs(mall, closed_nodes, pairs_per_sample, seed=random.Random(f"{seed}/{k}").randrange(10**9))
        rg = routing_regret(ds, s, predict_sample(model, ds, s), pairs)
        if rg:
            rows.append((float(np.mean(rg)), s.mall_idx, s.scenario))
    return rows


def clean_slowdown(ds: Dataset, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free simulator time and noise-free slowdown (time / free flow) per row of `tabular(ds, split)`.

    Used only for evaluation: the noiseless time gives the oracle MAE floor, and the slowdown picks "hot" edges.
    """
    from .scenarios import build_scenario, simulate

    times, slow = [], []
    for s in ds.splits[split]:
        md = ds.malls[s.mall_idx]
        snap = simulate(md.mall, build_scenario(md.mall, s.scenario, s.variant), s.hour)
        k = ~s.closed
        t = np.array(snap.times, dtype=np.float32)[k]
        times.append(t)
        slow.append(t / md.free_time[k])
    return np.concatenate(times), np.concatenate(slow)


class OraclePredictor:
    """Knows the noise-free simulator times: the best any predictor can do against noisy labels (floor)."""

    name = "oracle"

    def predict_sample(self, ds: Dataset, s: Sample) -> np.ndarray:
        from .scenarios import build_scenario, simulate

        m = ds.malls[s.mall_idx].mall
        return np.array(simulate(m, build_scenario(m, s.scenario, s.variant), s.hour).times)

    def predict_split(self, ds: Dataset, split: str) -> np.ndarray:
        return np.concatenate([self.predict_sample(ds, s)[~s.closed] for s in ds.splits[split]])
