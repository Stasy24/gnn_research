"""Dataset of simulated edge times with a split by mall AND by scenario type.

Splits (see CLAUDE.md, decision 6):
  train        train malls x seen scenarios
  val          val malls   x seen scenarios        (model selection)
  test_seen    test malls  x seen scenarios        (new malls, scenario types seen in training)
  test_unseen  test malls  x unseen scenarios     (new malls AND scenario types never seen)
Malls are split by seed, never by random edges. Labels are the simulator's noisy edge times; the noise is the
irreducible error floor for every model. This is a model of crowding, not measurements.
"""
import random
from dataclasses import dataclass, field

import numpy as np

from .features import closed_mask, edge_index, edge_static, event_intensity, free_flow_time, node_static
from .mall import Mall, generate_mall
from .scenarios import HOURS, build_scenario, simulate

SEEN_SCENARIOS = ("normal", "lunch_peak", "friday_evening", "sale", "vertical_outage")
UNSEEN_SCENARIOS = ("atrium_event", "wing_closure")
NOISE = 0.08


@dataclass
class MallData:
    mall: Mall
    edge_index: np.ndarray  # (2, E)
    edge_static: np.ndarray  # (E, Fe)
    node_static: np.ndarray  # (N, Fn)
    free_time: np.ndarray  # (E,)


@dataclass
class Sample:
    mall_idx: int
    scenario: str
    variant: int
    hour: int
    event: np.ndarray  # (N,) known event intensity
    y: np.ndarray  # (E,) noisy edge times, seconds
    closed: np.ndarray  # (E,) bool; closed edges are excluded from training and metrics
    node_load: np.ndarray | None = None  # (N,) crowd density per node: what a camera could observe
    util: np.ndarray | None = None  # (E,) edge utilisation


@dataclass
class Dataset:
    malls: list[MallData]
    splits: dict[str, list[Sample]]
    mall_split: dict[str, list[int]] = field(default_factory=dict)  # split -> mall indices

    def n_edge_rows(self, split: str) -> int:
        return sum(int((~s.closed).sum()) for s in self.splits[split])


def build_dataset(
    n_malls: int = 30, variants: int = 2, seed: int = 0, frac: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> Dataset:
    rng = random.Random(seed)
    # distinct mall seeds, shuffled, then split: a mall belongs to exactly one split
    seeds = rng.sample(range(10_000), n_malls)
    n_train, n_val = round(frac[0] * n_malls), round(frac[1] * n_malls)
    groups = {
        "train": list(range(0, n_train)),
        "val": list(range(n_train, n_train + n_val)),
        "test": list(range(n_train + n_val, n_malls)),
    }
    malls: list[MallData] = []
    for s in seeds:
        m = generate_mall(s)
        malls.append(MallData(m, edge_index(m), edge_static(m), node_static(m), free_flow_time(m)))

    def make(idx: int, scenarios: tuple[str, ...]) -> list[Sample]:
        m = malls[idx].mall
        out = []
        for name in scenarios:
            for variant in range(1 if name == "normal" else variants):
                try:
                    inst = build_scenario(m, name, variant)
                except ValueError:  # scenario not applicable to this mall (e.g. no connectors on 1 floor)
                    break
                cm = closed_mask(m, inst)
                for h in HOURS:
                    r = random.Random(f"{m.seed}/{name}/{variant}/{h}")
                    snap = simulate(m, inst, h, r, NOISE)
                    out.append(Sample(
                        idx, name, variant, h, event_intensity(m, inst, h),
                        np.array(snap.times, dtype=np.float32), cm,
                        np.array(snap.node_load, dtype=np.float32), np.array(snap.utilisation, dtype=np.float32),
                    ))
        return out

    splits = {
        "train": [s for i in groups["train"] for s in make(i, SEEN_SCENARIOS)],
        "val": [s for i in groups["val"] for s in make(i, SEEN_SCENARIOS)],
        "test_seen": [s for i in groups["test"] for s in make(i, SEEN_SCENARIOS)],
        "test_unseen": [s for i in groups["test"] for s in make(i, UNSEEN_SCENARIOS)],
    }
    return Dataset(malls, splits, groups)


N_TYPE_COLS = 8  # first columns of the edge feature table are the edge-type one-hot
# columns appended by sample_table: hour, max event at endpoints, sum of events at endpoints
HOUR_COL, EVMAX_COL, EVSUM_COL = -3, -2, -1


def sample_table(md: MallData, s: Sample) -> np.ndarray:
    """(E, F) per-edge input table for one sample, all edges (closed ones included).

    F = static edge features + hour + event intensity at the endpoints (max and sum). No neighbour
    information beyond the endpoints: aggregating further is the GNN's job (and an explicit ablation).
    """
    u, v = md.edge_index
    ev_u, ev_v = s.event[u], s.event[v]
    dyn = np.stack([np.full(len(u), s.hour, dtype=np.float32), np.maximum(ev_u, ev_v), ev_u + ev_v], axis=1)
    return np.concatenate([md.edge_static, dyn], axis=1)


def tabular(ds: Dataset, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat per-edge table for non-graph baselines: (X, y, free_time), closed edges dropped."""
    xs, ys, fts = [], [], []
    for s in ds.splits[split]:
        md = ds.malls[s.mall_idx]
        keep = ~s.closed
        xs.append(sample_table(md, s)[keep])
        ys.append(s.y[keep])
        fts.append(md.free_time[keep])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(fts)


def tabular_meta(ds: Dataset, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Mall index and scenario name per row of `tabular(ds, split)`, same order."""
    malls, scen = [], []
    for s in ds.splits[split]:
        n = int((~s.closed).sum())
        malls.append(np.full(n, s.mall_idx))
        scen.append(np.full(n, s.scenario, dtype=object))
    return np.concatenate(malls), np.concatenate(scen)


def query_pairs(mall: Mall, closed_nodes: frozenset[int] = frozenset(), k: int = 100, seed: int = 0):
    """k random (start, goal) pairs of distinct nodes that are not inside a closed region."""
    rng = random.Random(seed)
    alive = [v for v in range(mall.graph.n) if v not in closed_nodes]
    pairs = []
    while len(pairs) < k:
        s, t = rng.choice(alive), rng.choice(alive)
        if s != t:
            pairs.append((s, t))
    return pairs
