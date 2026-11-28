"""Sparse sensor layer: what a mall operator could observe, and the model inputs built from it.

A sensor is a camera at a graph node that reports the crowd density of that node with multiplicative
lognormal noise. Placement is fixed and rule-based (see PRIORITY): entrances and vertical connectors first,
then gathering places, then the remaining nodes by degree. The budget is a fraction of all nodes.
This is a model of a monitoring system, not a measurement of a real one (see RESEARCH_LOG E10).
"""
import zlib
from collections import deque
from dataclasses import dataclass

import numpy as np

from .dataset import Dataset, MallData, Sample
from .features import NODE_TYPES

PRIORITY = (
    "entrance", "escalator_node", "lift_node", "stairs_node", "atrium", "food_court", "cinema", "anchor",
)
K_NEAR = 3
SENSOR_NOISE = 0.10
N_SENSOR_COLS = 8


def place_sensors(md: MallData, frac: float) -> np.ndarray:
    """Sorted node ids of the sensors: first by type priority, then by degree (desc), then by id."""
    m = md.mall
    rank = {t: i for i, t in enumerate(PRIORITY)}
    deg = [len(a) for a in m.graph.adj]
    order = sorted(range(m.graph.n), key=lambda v: (rank.get(m.node_type[v], len(PRIORITY)), -deg[v], v))
    k = max(1, round(frac * m.graph.n))
    return np.array(sorted(order[:k]), dtype=np.int64)


def _hops_from(adj, src: int, n: int) -> np.ndarray:
    d = np.full(n, 10**6, dtype=np.int64)
    d[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if d[v] > d[u] + 1:
                d[v] = d[u] + 1
                q.append(v)
    return d


@dataclass
class Layout:
    nodes: np.ndarray  # (k,) sensor node ids
    near_idx: np.ndarray  # (N, K) indices into `nodes` of the K nearest sensors (by hops)
    near_hop: np.ndarray  # (N, K) their hop distances
    is_sensor: np.ndarray  # (N,) bool


def make_layout(md: MallData, frac: float) -> Layout:
    g = md.mall.graph
    nodes = place_sensors(md, frac)
    hops = np.stack([_hops_from(g.adj, int(s), g.n) for s in nodes])  # (k, N)
    k = min(K_NEAR, len(nodes))
    idx = np.argsort(hops, axis=0, kind="stable")[:k].T  # (N, k)
    near_hop = np.take_along_axis(hops.T, idx, axis=1)
    if k < K_NEAR:  # pad so shapes are fixed (only for tiny malls)
        idx = np.pad(idx, ((0, 0), (0, K_NEAR - k)), mode="edge")
        near_hop = np.pad(near_hop, ((0, 0), (0, K_NEAR - k)), mode="edge")
    is_sensor = np.zeros(g.n, dtype=bool)
    is_sensor[nodes] = True
    return Layout(nodes, idx, near_hop.astype(np.float32), is_sensor)


def readings(mall_seed: int, s: Sample, lay: Layout) -> np.ndarray:
    """Noisy node-load readings at the sensor nodes, deterministic in (mall, scenario, variant, hour)."""
    rng = np.random.default_rng(zlib.crc32(f"sens/{mall_seed}/{s.scenario}/{s.variant}/{s.hour}".encode()))
    return s.node_load[lay.nodes] * np.exp(rng.normal(0.0, SENSOR_NOISE, len(lay.nodes)))


def sensor_edge_features(md: MallData, s: Sample, lay: Layout) -> np.ndarray:
    """(E, N_SENSOR_COLS) per-edge features from sensor readings only (no event information)."""
    return edge_features_from_obs(md, readings(md.mall.seed, s, lay), lay)


def edge_features_from_obs(md: MallData, obs: np.ndarray, lay: Layout) -> np.ndarray:
    """(E, N_SENSOR_COLS) per-edge features from one vector of readings at the sensor nodes."""
    w = 1.0 / (1.0 + lay.near_hop)  # (N, K)
    idw = (w * obs[lay.near_idx]).sum(1) / w.sum(1)  # (N,)
    nearest = obs[lay.near_idx[:, 0]]
    hop0 = lay.near_hop[:, 0]
    seen = np.full(len(idw), np.nan, dtype=np.float32)
    seen[lay.nodes] = obs
    u, v = md.edge_index
    ne = len(u)
    glob_mean, glob_max = float(obs.mean()), float(obs.max())
    return np.stack(
        [
            np.maximum(idw[u], idw[v]), (idw[u] + idw[v]) / 2, np.maximum(nearest[u], nearest[v]),
            np.minimum(hop0[u], hop0[v]), np.fmax(seen[u], seen[v]),
            np.full(ne, glob_mean), np.full(ne, glob_max), np.minimum(idw[u], idw[v]),
        ],
        axis=1,
    ).astype(np.float32)


def feature_table(md: MallData, s: Sample, lay: Layout | None, use_events: bool) -> np.ndarray:
    """(E, F): static edge features + hour [+ event intensity at endpoints] [+ sensor features]."""
    u, v = md.edge_index
    cols = [md.edge_static, np.full((len(u), 1), s.hour, dtype=np.float32)]
    if use_events:
        ev_u, ev_v = s.event[u], s.event[v]
        cols.append(np.stack([np.maximum(ev_u, ev_v), ev_u + ev_v], axis=1))
    if lay is not None:
        cols.append(sensor_edge_features(md, s, lay))
    return np.concatenate(cols, axis=1)


class FeatureModel:
    """Wraps a flat model (fit/predict on (X, ft)) with a fixed feature recipe; usable by evaluation.routing_regret."""

    def __init__(self, base, name: str, frac: float | None, use_events: bool):
        self.base, self.name, self.frac, self.use_events = base, name, frac, use_events
        self._lay: dict[int, Layout] = {}

    def _layout(self, ds: Dataset, i: int) -> Layout | None:
        if self.frac is None:
            return None
        if i not in self._lay:
            self._lay[i] = make_layout(ds.malls[i], self.frac)
        return self._lay[i]

    def table(self, ds: Dataset, s: Sample) -> np.ndarray:
        return feature_table(ds.malls[s.mall_idx], s, self._layout(ds, s.mall_idx), self.use_events)

    def fit(self, ds: Dataset, split: str = "train") -> "FeatureModel":
        xs, ys, fts = [], [], []
        for s in ds.splits[split]:
            keep = ~s.closed
            xs.append(self.table(ds, s)[keep])
            ys.append(s.y[keep])
            fts.append(ds.malls[s.mall_idx].free_time[keep])
        self.base.fit(np.concatenate(xs), np.concatenate(ys), np.concatenate(fts))
        return self

    def predict_sample(self, ds: Dataset, s: Sample) -> np.ndarray:
        return self.base.predict(self.table(ds, s), ds.malls[s.mall_idx].free_time)

    def predict_split(self, ds: Dataset, split: str) -> np.ndarray:
        return np.concatenate([self.predict_sample(ds, s)[~s.closed] for s in ds.splits[split]])
