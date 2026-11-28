"""Dataset for the forecasting task of RESEARCH_LOG E13: days of the dynamic simulator, split by mall AND event type.

Splits: train (train malls, seen event kinds), test_seen (test malls, seen kinds), test_unseen (test malls, kinds never
seen in training). A row is (origin step t, horizon h, edge e): inputs are static edge features, the hour of the origin
and of the target, h, and sparse-sensor readings at steps t, t-5, t-15, t-30 min (+ trend); the target is the edge time
at t+h. Closures are known to the operator for the whole horizon, so closed target edges are excluded.
"""
import random
import zlib
from dataclasses import dataclass, field

import numpy as np

from .dataset import MallData
from .dynamic import N_STEPS, SEEN_KINDS, START_H, STEP_H, UNSEEN_KINDS, Day, DayRun, sample_day, simulate_day
from .features import edge_index, edge_static, free_flow_time, node_static
from .mall import generate_mall
from .scenarios import CLOSED_COST
from .sensors import N_SENSOR_COLS, SENSOR_NOISE, Layout, edge_features_from_obs, make_layout

HORIZONS = (0, 3, 6, 9)  # steps of 5 min: 0, 15, 30, 45 min
LAGS = (0, 1, 3, 6)  # steps back from the origin
ORIGINS = tuple(range(6, 133, 6))  # every 30 min, t + 9 <= 141 < N_STEPS
HOT = 1.3
N_OBS_COLS = N_SENSOR_COLS * len(LAGS) + 4  # lagged sensor features + trends
N_EXTRA = 3  # columns after the static ones: h (min), origin hour, target hour


@dataclass
class DayData:
    mall_idx: int
    day_id: int
    day: Day
    run: DayRun
    base_clean: np.ndarray  # (T, E) same mall with no events: what a type x hour table can know
    _feat: dict = field(default_factory=dict)


@dataclass
class DynDataset:
    malls: list[MallData]
    splits: dict[str, list[DayData]]
    mall_split: dict[str, list[int]]
    _layouts: dict = field(default_factory=dict)

    @property
    def n_static(self) -> int:
        return self.malls[0].edge_static.shape[1]

    def layout(self, mall_idx: int, frac: float) -> Layout:
        k = (mall_idx, frac)
        if k not in self._layouts:
            self._layouts[k] = make_layout(self.malls[mall_idx], frac)
        return self._layouts[k]


def build_dyn_dataset(
    n_malls: int = 30, days_train: int = 5, days_test: int = 4, seed: int = 0,
    frac: tuple[float, float, float] = (0.6, 0.2, 0.2), days_unseen: int | None = None,
) -> DynDataset:
    rng = random.Random(seed)
    seeds = rng.sample(range(10_000), n_malls)
    n_train, n_val = round(frac[0] * n_malls), round(frac[1] * n_malls)
    groups = {
        "train": list(range(0, n_train)),
        "val": list(range(n_train, n_train + n_val)),
        "test": list(range(n_train + n_val, n_malls)),
    }
    malls = []
    for s in seeds:
        m = generate_mall(s)
        malls.append(MallData(m, edge_index(m), edge_static(m), node_static(m), free_flow_time(m)))
    base = {}

    def make(idx: int, kinds: tuple[str, ...], n_days: int, offset: int) -> list[DayData]:
        m = malls[idx].mall
        if idx not in base:
            base[idx] = simulate_day(m, Day(()), 0).times_clean
        out = []
        for d in range(n_days):
            day = sample_day(m, seed * 1000 + offset + d, kinds)
            out.append(DayData(idx, offset + d, day, simulate_day(m, day, seed * 1000 + offset + d), base[idx]))
        return out

    splits = {
        "train": [x for i in groups["train"] for x in make(i, SEEN_KINDS, days_train, 0)],
        "val": [x for i in groups["val"] for x in make(i, SEEN_KINDS, 2, 300)],
        "test_seen": [x for i in groups["test"] for x in make(i, SEEN_KINDS, days_test, 100)],
        "test_unseen": [x for i in groups["test"] for x in make(i, UNSEEN_KINDS, days_test if days_unseen is None else days_unseen, 200)],
    }
    return DynDataset(malls, splits, groups)


def day_obs(ds: DynDataset, day: DayData, frac: float, sensor_dead: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(T, k) noisy sensor readings of one day and the (k,) bool mask of sensors that are alive.

    Dead sensors (a fixed random subset for the whole day, share `sensor_dead`) have unknown readings; the raw
    values returned for them must not be used by a model (callers mask or impute them).
    """
    md = ds.malls[day.mall_idx]
    lay = ds.layout(day.mall_idx, frac)
    rng = np.random.default_rng(zlib.crc32(f"dynobs/{md.mall.seed}/{day.day_id}".encode()))
    noise = np.exp(rng.normal(0.0, SENSOR_NOISE, (N_STEPS, len(lay.nodes))))
    obs = day.run.load[:, lay.nodes] * noise
    alive = np.ones(len(lay.nodes), dtype=bool)
    if sensor_dead > 0:
        dead = np.random.default_rng(zlib.crc32(f"dyndead/{md.mall.seed}/{day.day_id}".encode())).random(
            len(lay.nodes)) < sensor_dead
        if dead.all():
            dead[0] = False
        alive = ~dead
    return obs, alive


def _day_features(ds: DynDataset, day: DayData, frac: float, sensor_dead: float = 0.0) -> np.ndarray:
    """(T, E, N_SENSOR_COLS) sensor-only edge features for every step of the day (cached); dead sensors are mean-imputed."""
    key = (frac, sensor_dead)
    if key not in day._feat:
        md = ds.malls[day.mall_idx]
        lay = ds.layout(day.mall_idx, frac)
        obs, alive = day_obs(ds, day, frac, sensor_dead)
        if not alive.all():
            obs = obs.copy()
            obs[:, ~alive] = obs[:, alive].mean(1, keepdims=True)
        day._feat[key] = np.stack([edge_features_from_obs(md, obs[t], lay) for t in range(N_STEPS)])
    return day._feat[key]


def origin_block(ds: DynDataset, day: DayData, t: int, h: int, frac: float = 0.10, sensor_dead: float = 0.0) -> np.ndarray:
    """(E, n_static + N_EXTRA + N_OBS_COLS) model input for origin step t and horizon h steps."""
    md = ds.malls[day.mall_idx]
    F = _day_features(ds, day, frac, sensor_dead)
    ne = len(md.free_time)
    lagged = [F[max(0, t - lag)] for lag in LAGS]
    trend = [lagged[0][:, c] - lagged[2][:, c] for c in (0, 1)] + [lagged[0][:, c] - lagged[3][:, c] for c in (0, 1)]
    extra = np.stack([
        np.full(ne, 5.0 * h), np.full(ne, START_H + t * STEP_H), np.full(ne, START_H + (t + h) * STEP_H),
    ], axis=1).astype(np.float32)
    return np.concatenate([md.edge_static, extra, *lagged, np.stack(trend, axis=1)], axis=1).astype(np.float32)


def target(ds: DynDataset, day: DayData, t: int, h: int):
    """Truth at step t+h: (noisy labels, clean times, closed mask, hot mask, event-affected mask)."""
    md = ds.malls[day.mall_idx]
    k = t + h
    cl = day.run.closed[k]
    clean = day.run.times_clean[k].astype(np.float64)
    openm = ~cl
    hot = openm & (clean / md.free_time > HOT)
    affected = openm & (clean / np.maximum(day.base_clean[k], 1e-9) > HOT)
    return day.run.times_noisy[k], clean, cl, hot, affected


def train_rows(ds: DynDataset, split: str = "train", frac: float = 0.10, horizons=HORIZONS, origins=ORIGINS):
    """Flat training table: X, y (noisy), free-flow time, over open target edges."""
    xs, ys, fts = [], [], []
    for day in ds.splits[split]:
        md = ds.malls[day.mall_idx]
        for t in origins:
            for h in horizons:
                y, _, cl, _, _ = target(ds, day, t, h)
                keep = ~cl
                xs.append(origin_block(ds, day, t, h, frac)[keep])
                ys.append(y[keep])
                fts.append(md.free_time[keep])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(fts)
