"""Simulated Wi-Fi access-point (AP) logs: what a mall operator already has instead of cameras everywhere.

A real Wi-Fi infrastructure reports how many devices are associated with each AP. One AP covers several graph
nodes, only a share `p` of visitors carries a connected device, some devices attach to a neighbouring AP (also on
the next floor), and some APs are silent. So the observation is coarser, biased and noisier than the node-level
camera of `sensors.py`. This is a model of such a system, not a measurement of a real one (see RESEARCH_LOG E12).

Pipeline: node_load (truth) -> people per node -> associate to APs (matrix M) -> thin by p -> Poisson -> silent APs.
The estimator sees only AP readings, the AP layout, static edge features and the hour (never the events).
"""
import math
import warnings
import zlib
from dataclasses import dataclass

import numpy as np

from .dataset import Dataset, MallData, Sample
from .sensors import FeatureModel, _hops_from

N_WIFI_COLS = 10


@dataclass(frozen=True)
class WifiConfig:
    nodes_per_ap: float = 8.0  # AP density: graph nodes per access point (per floor)
    p_device: float = 0.5  # share of visitors with a connected device
    mis_assign: float = 0.10  # share attaching to the second-nearest AP on the same floor
    floor_leak: float = 0.05  # share attaching to the nearest AP on an adjacent floor
    p_silent: float = 0.05  # share of APs that are down for a whole scenario
    scale: float = 30.0  # people per unit of simulator crowd density (an assumption, density is unitless)

    @property
    def key(self) -> str:
        return f"{self.nodes_per_ap}/{self.p_device}/{self.mis_assign}/{self.floor_leak}/{self.p_silent}/{self.scale}"


@dataclass
class WifiLayout:
    ap_node: np.ndarray  # (A,) graph node each AP is mounted above
    ap_floor: np.ndarray  # (A,)
    assoc: np.ndarray  # (N, A) probability that a person at node v attaches to AP a (rows sum to 1)
    primary: np.ndarray  # (N,) nearest AP on the node's floor
    second: np.ndarray  # (N,) second nearest AP on the node's floor (== primary if the floor has one AP)
    cover: np.ndarray  # (A,) number of nodes whose primary AP is a
    hop_primary: np.ndarray  # (N,) graph hops from the node to its primary AP's node
    node_floor: np.ndarray  # (N,)


def _farthest_points(xy: np.ndarray, deg: np.ndarray, ids: np.ndarray, k: int) -> list[int]:
    """Deterministic farthest-point sampling over `ids`: start at the highest-degree node, then maximise spread."""
    first = int(ids[np.lexsort((ids, -deg[ids]))[0]])
    chosen = [first]
    dist = np.linalg.norm(xy[ids] - xy[first], axis=1)
    while len(chosen) < k:
        j = int(np.argmax(dist))  # ties resolve to the lowest position, i.e. the lowest id
        if dist[j] == 0:
            break
        chosen.append(int(ids[j]))
        dist = np.minimum(dist, np.linalg.norm(xy[ids] - xy[ids[j]], axis=1))
    return chosen


def make_layout(md: MallData, cfg: WifiConfig) -> WifiLayout:
    m = md.mall
    g = m.graph
    n = g.n
    xy = np.array(g.coords, dtype=np.float64)
    floor = np.array(m.node_floor, dtype=np.int64)
    deg = np.array([len(a) for a in g.adj], dtype=np.int64)
    ap_nodes: list[int] = []
    for f in sorted(set(floor.tolist())):
        ids = np.flatnonzero(floor == f)
        k = max(1, math.ceil(len(ids) / cfg.nodes_per_ap))
        ap_nodes += sorted(_farthest_points(xy, deg, ids, min(k, len(ids))))
    ap_node = np.array(ap_nodes, dtype=np.int64)
    a_n = len(ap_node)
    ap_floor = floor[ap_node]
    d = np.linalg.norm(xy[:, None, :] - xy[ap_node][None, :, :], axis=2)  # (N, A)
    same = floor[:, None] == ap_floor[None, :]
    adj_floor = np.abs(floor[:, None] - ap_floor[None, :]) == 1
    d_same = np.where(same, d, np.inf)
    order = np.argsort(d_same, axis=1, kind="stable")
    primary = order[:, 0]
    if a_n > 1:
        cand = order[:, 1]
        second = np.where(np.isfinite(d_same[np.arange(n), cand]), cand, primary)
    else:
        second = primary.copy()
    d_adj = np.where(adj_floor, d, np.inf)
    leak_ap = np.argmin(d_adj, axis=1)
    has_leak = np.isfinite(d_adj[np.arange(n), leak_ap])

    assoc = np.zeros((n, a_n), dtype=np.float64)
    w_leak = np.where(has_leak, cfg.floor_leak, 0.0)
    w_mis = np.where(second != primary, cfg.mis_assign, 0.0)
    assoc[np.arange(n), primary] += 1.0 - w_leak - w_mis
    assoc[np.arange(n), second] += w_mis
    assoc[np.arange(n)[has_leak], leak_ap[has_leak]] += w_leak[has_leak]

    cover = np.bincount(primary, minlength=a_n).astype(np.float64)
    hops = np.stack([_hops_from(g.adj, int(a), n) for a in ap_node])  # (A, N)
    hop_primary = hops[primary, np.arange(n)].astype(np.float32)
    return WifiLayout(ap_node, ap_floor, assoc, primary, second, cover, hop_primary, floor)


def silent_mask(mall_seed: int, s: Sample, lay: WifiLayout, cfg: WifiConfig) -> np.ndarray:
    """APs that are down; fixed for a whole (mall, scenario, variant), not re-drawn every hour."""
    rng = np.random.default_rng(zlib.crc32(f"wifisil/{mall_seed}/{s.scenario}/{s.variant}/{cfg.key}".encode()))
    return rng.random(len(lay.ap_node)) < cfg.p_silent


def readings(mall_seed: int, s: Sample, lay: WifiLayout, cfg: WifiConfig) -> np.ndarray:
    """(A,) device counts per AP for one snapshot, NaN for silent APs. Deterministic in (mall, scenario, variant, hour)."""
    people = s.node_load.astype(np.float64) * cfg.scale
    mean = cfg.p_device * (people @ lay.assoc)
    rng = np.random.default_rng(zlib.crc32(f"wifi/{mall_seed}/{s.scenario}/{s.variant}/{s.hour}/{cfg.key}".encode()))
    obs = rng.poisson(mean).astype(np.float64)
    obs[silent_mask(mall_seed, s, lay, cfg)] = np.nan
    return obs


def wifi_edge_features(md: MallData, s: Sample, lay: WifiLayout, cfg: WifiConfig) -> np.ndarray:
    """(E, N_WIFI_COLS) per-edge features from AP readings and the layout only (no event information)."""
    obs = readings(md.mall.seed, s, lay, cfg)
    share = obs / np.maximum(lay.cover, 1.0)  # readings per covered node
    ps, ss = share[lay.primary], share[lay.second]  # (N,) NaN where the AP is silent
    raw = obs[lay.primary]
    u, v = md.edge_index
    ne = len(u)
    seen = ~np.isnan(share)
    glob_mean = float(np.nanmean(share)) if seen.any() else np.nan
    glob_max = float(np.nanmax(share)) if seen.any() else np.nan
    floor_mean = np.full(int(lay.node_floor.max()) + 1, np.nan)
    for f in range(len(floor_mean)):
        sel = seen[lay.primary] & (lay.node_floor == f)
        if sel.any():
            floor_mean[f] = ps[sel].mean()
    fu, fv = floor_mean[lay.node_floor[u]], floor_mean[lay.node_floor[v]]
    both = np.stack([ps[u], ps[v]])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nanmean/nanmax of all-NaN slices (silent APs) are intended
        cols = [
            np.fmax(ps[u], ps[v]), np.nanmean(both, axis=0), np.fmin(ps[u], ps[v]),
            np.fmax(ss[u], ss[v]), np.fmax(raw[u], raw[v]),
            np.minimum(lay.hop_primary[u], lay.hop_primary[v]),
            (np.isnan(ps[u]) | np.isnan(ps[v])).astype(np.float64),
            np.full(ne, glob_mean), np.full(ne, glob_max), np.fmax(fu, fv),
        ]
    return np.stack(cols, axis=1).astype(np.float32)


class WifiFeatureModel(FeatureModel):
    """Flat model on static edge features + hour + Wi-Fi features. `eval_cfg` lets a model trained under one
    configuration be evaluated under another (readings change, the layout geometry stays the training one)."""

    def __init__(self, base, name: str, cfg: WifiConfig, eval_cfg: WifiConfig | None = None):
        super().__init__(base, name, None, False)
        self.cfg, self.eval_cfg = cfg, eval_cfg
        self._wlay: dict[int, WifiLayout] = {}

    def _layout(self, ds: Dataset, i: int) -> WifiLayout:
        if i not in self._wlay:
            self._wlay[i] = make_layout(ds.malls[i], self.cfg)
        return self._wlay[i]

    def table(self, ds: Dataset, s: Sample) -> np.ndarray:
        md = ds.malls[s.mall_idx]
        cfg = self.eval_cfg or self.cfg
        hour = np.full((md.edge_index.shape[1], 1), s.hour, dtype=np.float32)
        return np.concatenate([md.edge_static, hour, wifi_edge_features(md, s, self._layout(ds, s.mall_idx), cfg)], axis=1)
