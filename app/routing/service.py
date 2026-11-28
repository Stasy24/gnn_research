"""Routing service core: learned edge weights + exact search, with a fallback to the classic mode.

One query = (mall, simulated day, moment of the day, start, goal, model). Steps:
  1. the weight provider (table / GBDT with lagged sensors / spatio-temporal GNN) predicts the time of every edge
     at the current 5-minute step from what an operator observes: sparse sensors (10% of nodes) up to now;
  2. the prediction is validated (shape, finite, > 0) and bounded from below by the free-flow time (the crowd can
     only slow people down; this also keeps the landmark heuristic admissible) and from above by R_MAX x free flow;
  3. known closures are applied (CLOSED_COST) and, for an accessible route, stairs and escalators are removed;
  4. exact A* with the ALT heuristic whose landmark distances are computed once per mall on free-flow times.
     Any weights >= free flow keep it admissible, so the route is optimal for the predicted weights.
If the model is missing, fails, exceeds the time budget or returns invalid weights, the query is answered in the
classic mode (free-flow times + known closures) and the response says why. The network never replaces the search.

The "live" world is the dynamic simulator of RESEARCH_LOG E13 (`dynamic.py`): the service reads only the sensor
feed up to the current step, while the simulator's noiseless times are used for evaluation (true cost, regret).
These numbers describe the model of a mall, not a real one.
"""
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

import numpy as np

from .dataset import MallData
from .dyn_dataset import DayData, DynDataset, _day_features, day_obs
from .dynamic import N_STEPS, SEEN_KINDS, START_H, STEP_H, UNSEEN_KINDS, Day, sample_day, simulate_day
from .features import edge_index, edge_static, free_flow_time, node_static
from .graph import Graph
from .mall import Mall, generate_mall
from .scenarios import CLOSED_COST, SPEED
from .search import ALT, astar, euclid_heuristic

SENSOR_FRAC = 0.10
R_MAX = 50.0  # predicted time is capped at R_MAX x free flow
N_LANDMARKS = 8
DEFAULT_BUDGET_MS = float(os.environ.get("ROUTE_MODEL_BUDGET_MS", "500"))
EVENT_SETS = {"seen": SEEN_KINDS, "unseen": UNSEEN_KINDS}
ALGORITHMS = ("alt", "astar", "dijkstra")
CLASSIC = "classic"


class NoRoute(Exception):
    pass


class ProviderUnavailable(Exception):
    pass


class InvalidWeights(Exception):
    pass


def step_of(hhmm: str) -> int:
    """'13:07' -> index of the 5-minute step that contains it (10:00 is step 0)."""
    try:
        h, m = (int(x) for x in hhmm.split(":"))
    except ValueError:
        raise ValueError(f"time must be HH:MM, got {hhmm!r}") from None
    t = int(math.floor(((h + m / 60.0) - START_H) / STEP_H + 1e-9))
    if not 0 <= t < N_STEPS or not 0 <= m < 60:
        raise ValueError(f"time must be within opening hours 10:00-21:55, got {hhmm!r}")
    return t


def time_of(step: int) -> str:
    minutes = round((START_H + step * STEP_H) * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def sanitize(pred, free_time: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Validated weights and the number of values raised to free flow / capped at R_MAX x free flow."""
    w = np.asarray(pred, dtype=np.float64)
    if w.shape != free_time.shape:
        raise InvalidWeights(f"expected {free_time.shape[0]} edge weights, got shape {w.shape}")
    if not np.isfinite(w).all():
        raise InvalidWeights("non-finite edge weights")
    if (w <= 0).any():
        raise InvalidWeights("non-positive edge weights")
    lo, hi = free_time.astype(np.float64), free_time.astype(np.float64) * R_MAX
    n_low, n_high = int((w < lo).sum()), int((w > hi).sum())
    return np.clip(w, lo, hi), n_low, n_high


@dataclass
class MallState:
    idx: int  # index in Live.ds.malls
    md: MallData
    alt: ALT  # landmarks on free-flow times
    edge_id: dict  # (u, v) -> edge index, both directions
    inaccessible: np.ndarray  # (E,) bool
    base_clean: np.ndarray  # (T, E) the same mall with no events
    sensors: np.ndarray  # sensor node ids

    @property
    def mall(self) -> Mall:
        return self.md.mall


class Live:
    """Simulated live feed: a DynDataset that grows with every mall and day the service is asked about.

    Reusing DynDataset/DayData keeps the service on exactly the code path the models were evaluated on (E13/E14).
    """

    def __init__(self):
        self.ds = DynDataset([], {"live": []}, {})
        self._malls: dict[int, MallState] = {}
        self._days: dict[tuple, DayData] = {}
        self._lock = threading.RLock()

    def mall(self, seed: int) -> MallState:
        with self._lock:
            if seed not in self._malls:
                m = generate_mall(seed)
                md = MallData(m, edge_index(m), edge_static(m), node_static(m), free_flow_time(m))
                self.ds.malls.append(md)
                idx = len(self.ds.malls) - 1
                ff = m.graph.with_edge_costs(md.free_time.astype(np.float64).tolist())
                eid = {}
                for i, (u, v, _) in enumerate(m.graph.edges):
                    eid[(u, v)] = eid[(v, u)] = i
                self._malls[seed] = MallState(
                    idx, md, ALT.farthest(ff, N_LANDMARKS), eid, ~np.array(m.edge_accessible),
                    simulate_day(m, Day(()), 0).times_clean, self.ds.layout(idx, SENSOR_FRAC).nodes,
                )
            return self._malls[seed]

    def day(self, seed: int, day_seed: int, events: str = "seen") -> DayData:
        if events not in EVENT_SETS:
            raise ValueError(f"events must be one of {sorted(EVENT_SETS)}")
        key = (seed, day_seed, events)
        with self._lock:
            if key not in self._days:
                ms = self.mall(seed)
                day = sample_day(ms.mall, day_seed, EVENT_SETS[events])
                run = simulate_day(ms.mall, day, day_seed)
                dd = DayData(ms.idx, day_seed, day, run, ms.base_clean)
                # the sensor feed is processed as it arrives in a real system: do it now, outside the model budget
                _day_features(self.ds, dd, SENSOR_FRAC)
                dd._feat[("obs", SENSOR_FRAC, 0.0)] = day_obs(self.ds, dd, SENSOR_FRAC, 0.0)
                self.ds.splits["live"].append(dd)
                self._days[key] = dd
            return self._days[key]


@dataclass
class RouteQuery:
    mall_seed: int
    day_seed: int
    step: int
    source: int
    target: int
    model: str = "gbdt"
    events: str = "seen"
    accessible: bool = False
    algorithm: str = "alt"
    use_cache: bool = True
    inject_fault: str | None = None  # demonstration of the fallback: "error" | "nan" | "timeout"


@dataclass
class RouteResult:
    path: list[int]
    cost_s: float  # cost of the route under the weights used for the search
    model_requested: str
    mode_used: str  # the model whose weights were used, or "classic"
    fallback_reason: str | None
    fallback_detail: str | None
    expanded: int
    inference_ms: float  # 0 if the weights came from the cache
    search_ms: float
    total_ms: float
    weights_cached: bool
    raised_to_free_flow: int
    capped: int
    true_cost_s: float  # evaluation against the simulator's noiseless times (available only in simulation)
    optimal_cost_s: float
    regret: float
    timings: dict = field(default_factory=dict)


class RouteService:
    def __init__(self, providers: dict, budget_ms: float = DEFAULT_BUDGET_MS, load_errors: dict | None = None,
                 cache_size: int = 512):
        from .providers import FreeFlowProvider

        self.providers = dict(providers)
        self.providers[CLASSIC] = FreeFlowProvider()
        self.load_errors = dict(load_errors or {})
        self.budget_ms = budget_ms
        self.live = Live()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="weights")
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()

    # ---- weights ----
    def models(self) -> dict:
        """Status of every known model name: available or why not."""
        out = {name: {"available": True} for name in self.providers}
        for name, err in self.load_errors.items():
            out.setdefault(name, {"available": False, "error": err})
        return out

    def _predict(self, name: str, ms: MallState, day: DayData, t: int, fault: str | None) -> np.ndarray:
        prov = self.providers.get(name)
        if prov is None:
            raise ProviderUnavailable(self.load_errors.get(name, f"unknown model {name!r}"))

        def run():
            if fault == "error":
                raise RuntimeError("injected model failure")
            if fault == "timeout":
                time.sleep(self.budget_ms / 1000.0 + 0.2)
            pred = prov.predict(self.live.ds, day, t)
            if fault == "nan":
                pred = np.array(pred, dtype=np.float64)
                pred[0] = np.nan
            return pred

        fut = self._pool.submit(run)
        try:
            pred = fut.result(timeout=self.budget_ms / 1000.0)
        except FutureTimeout:
            raise TimeoutError(f"model exceeded the {self.budget_ms:.0f} ms budget") from None
        return pred

    def weights(self, name: str, ms: MallState, day: DayData, t: int, use_cache: bool = True,
                fault: str | None = None) -> dict:
        """Validated predicted weights (before closures) with the fallback applied. Keys: w, mode, reason, ..."""
        key = (ms.mall.seed, id(day), t, name)
        if use_cache and fault is None:
            with self._cache_lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    return {**hit, "cached": True, "inference_ms": 0.0}
        t0 = time.perf_counter()
        reason = detail = None
        n_low = n_high = 0
        try:
            w, n_low, n_high = sanitize(self._predict(name, ms, day, t, fault), ms.md.free_time)
            mode = name
        except ProviderUnavailable as e:
            reason, detail = "model_unavailable", str(e)
        except TimeoutError as e:
            reason, detail = "timeout", str(e)
        except InvalidWeights as e:
            reason, detail = "invalid_output", str(e)
        except Exception as e:  # noqa: BLE001 - any model failure must end in the classic mode, not an error
            reason, detail = "model_error", f"{type(e).__name__}: {e}"
        if reason is not None:
            w, mode = ms.md.free_time.astype(np.float64), CLASSIC
        out = {"w": w, "mode": mode, "reason": reason, "detail": detail, "raised": n_low, "capped": n_high,
               "inference_ms": (time.perf_counter() - t0) * 1000.0, "cached": False}
        if use_cache and reason is None and fault is None:
            with self._cache_lock:
                self._cache[key] = out
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return out

    # ---- search ----
    @staticmethod
    def _apply_known(w: np.ndarray, ms: MallState, day: DayData, t: int, accessible: bool) -> np.ndarray:
        w = w.copy()
        w[day.run.closed[t]] = CLOSED_COST
        if accessible:
            w[ms.inaccessible] = math.inf
        return w

    def _search(self, g: Graph, ms: MallState, s: int, goal: int, algorithm: str):
        if algorithm == "alt":
            h = ms.alt.heuristic(goal)
        elif algorithm == "astar":
            h = euclid_heuristic(g, goal, 1.0 / max(SPEED.values()))  # admissible on times >= free flow
        else:
            h = None
        try:
            return astar(g, s, goal, h)
        except ValueError:
            raise NoRoute(f"no route {s} -> {goal}") from None

    def _path_cost(self, ms: MallState, path: list[int], w: np.ndarray) -> float:
        return float(sum(w[ms.edge_id[(a, b)]] for a, b in zip(path, path[1:])))

    def route(self, q: RouteQuery) -> RouteResult:
        if q.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if not 0 <= q.step < N_STEPS:
            raise ValueError(f"step must be in 0..{N_STEPS - 1}")
        t_start = time.perf_counter()
        ms = self.live.mall(q.mall_seed)
        n = ms.mall.graph.n
        if not (0 <= q.source < n and 0 <= q.target < n):
            raise ValueError(f"node ids must be in 0..{n - 1}")
        day = self.live.day(q.mall_seed, q.day_seed, q.events)
        t_ready = time.perf_counter()
        wr = self.weights(q.model, ms, day, q.step, q.use_cache, q.inject_fault)
        w = self._apply_known(wr["w"], ms, day, q.step, q.accessible)
        g = ms.mall.graph.with_edge_costs(w.tolist())
        t_s = time.perf_counter()
        res = self._search(g, ms, q.source, q.target, q.algorithm)
        t_end = time.perf_counter()
        if res.cost >= CLOSED_COST:
            raise NoRoute("every route passes a closed area")

        truth = self._apply_known(day.run.times_clean[q.step].astype(np.float64), ms, day, q.step, q.accessible)
        opt = astar(ms.mall.graph.with_edge_costs(truth.tolist()), q.source, q.target).cost  # plain Dijkstra
        true_cost = self._path_cost(ms, res.path, truth)
        return RouteResult(
            path=res.path, cost_s=res.cost, model_requested=q.model, mode_used=wr["mode"],
            fallback_reason=wr["reason"], fallback_detail=wr["detail"], expanded=res.expanded,
            inference_ms=wr["inference_ms"], search_ms=(t_end - t_s) * 1000.0,
            total_ms=(t_end - t_ready) * 1000.0, weights_cached=wr["cached"],
            raised_to_free_flow=wr["raised"], capped=wr["capped"],
            true_cost_s=true_cost, optimal_cost_s=opt, regret=(true_cost / opt - 1.0) if opt > 0 else 0.0,
            timings={"world_ms": (t_ready - t_start) * 1000.0},
        )


def default_service(models_dir: str | None = None, budget_ms: float = DEFAULT_BUDGET_MS) -> RouteService:
    from .providers import load_providers

    providers, errors = load_providers(models_dir or os.environ.get("ROUTE_MODELS_DIR", _default_models_dir()))
    return RouteService(providers, budget_ms, errors)


def _default_models_dir() -> str:
    from pathlib import Path

    return str(Path(__file__).resolve().parents[2] / "models")
