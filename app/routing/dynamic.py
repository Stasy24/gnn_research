"""Dynamic crowd simulator: 5-minute steps, queue memory, randomly timed events (see RESEARCH_LOG E13).

Differences from the static model in `scenarios.py`:
  * the state x_t(v) has memory: it relaxes towards the demand with a ~20 min time constant, so a crowd builds up
    after an event starts and lingers after it ends;
  * crowding spreads to neighbours once per step, so the front moves about one edge per 5 minutes;
  * events start at a random time with a random duration, so a type x hour table cannot know about them.
The edge-time formula is the same as in the static model. Every constant is an assumption, none is calibrated
against a real mall (see E13 limitations); the constants were fixed before any result was looked at.
"""
import random
import zlib
from dataclasses import dataclass

import numpy as np

from .mall import Mall
from .scenarios import (
    ALPHA, ATTRACT, CLOSED_COST, FLOW_SCALE, SPEED, WAIT, _alive_connected, build_scenario,
)
from .traffic import daily_profile

STEP_MIN = 5
STEP_H = STEP_MIN / 60.0
START_H = 10.0
N_STEPS = 144  # 10:00 .. 21:55
RELAX = 0.25  # weight of the current demand per step (time constant ~ 4 steps = 20 min)
DIFFUSE = 0.30  # weight of the neighbour average per step
RAMP_H = 10.0 / 60.0  # event ramp up / down
NOISE = 0.08

SEEN_KINDS = ("lunch_peak", "friday_evening", "sale", "vertical_outage")
UNSEEN_KINDS = ("atrium_event", "wing_closure")
CROWD_KINDS = ("lunch_peak", "friday_evening", "sale", "atrium_event")
CLOSURE_KINDS = ("vertical_outage", "wing_closure")
ONSET_RANGE = (10.5, 19.5)
DURATION = {"closure": (1.0, 3.0), "crowd": (0.75, 2.5)}


@dataclass(frozen=True)
class Event:
    kind: str
    sources: dict  # node -> amplitude (crowd density units), empty for closures
    closed_nodes: frozenset
    closed_edges: frozenset
    onset: float  # hour of day
    duration: float  # hours

    def amp(self, hour: float) -> float:
        """Trapezoid in [0, 1]: linear ramp up and down over RAMP_H, plateau in between."""
        t = hour - self.onset
        if t < 0 or t > self.duration + RAMP_H:
            return 0.0
        return min(1.0, t / RAMP_H, (self.duration + RAMP_H - t) / RAMP_H)

    def closed_at(self, hour: float) -> bool:
        return bool(self.closed_edges) and self.onset <= hour < self.onset + self.duration


@dataclass(frozen=True)
class Day:
    events: tuple[Event, ...]


@dataclass
class DayRun:
    hours: np.ndarray  # (T,)
    load: np.ndarray  # (T, N) crowd density per node (what a sensor could observe)
    util: np.ndarray  # (T, E)
    times_clean: np.ndarray  # (T, E) noiseless seconds, closed edges at CLOSED_COST
    times_noisy: np.ndarray  # (T, E) training labels
    closed: np.ndarray  # (T, E) bool, known to the operator


def sample_day(mall: Mall, seed: int, kinds: tuple[str, ...] = SEEN_KINDS) -> Day:
    """1-3 events of distinct kinds with random onset and duration. Deterministic in (mall.seed, seed, kinds)."""
    rng = random.Random(f"{mall.seed}/day/{seed}/{','.join(kinds)}")
    avail = []
    for k in kinds:
        try:
            build_scenario(mall, k, 0)
            avail.append(k)
        except ValueError:  # not applicable to this mall
            pass
    if not avail:
        return Day(())
    n_ev = rng.randint(1, min(3, len(avail)))
    events: list[Event] = []
    closed_nodes: frozenset = frozenset()
    closed_edges: frozenset = frozenset()
    for k in rng.sample(avail, n_ev):
        inst = build_scenario(mall, k, rng.randrange(10**6))
        cn, ce = closed_nodes | inst.closed_nodes, closed_edges | inst.closed_edges
        if (inst.closed_edges or inst.closed_nodes) and not _alive_connected(mall, cn, ce):
            continue  # the union of closures would split the mall
        closed_nodes, closed_edges = cn, ce
        lo, hi = DURATION["closure" if k in CLOSURE_KINDS else "crowd"]
        events.append(Event(
            k, dict(inst.sources), inst.closed_nodes, inst.closed_edges,
            rng.uniform(*ONSET_RANGE), rng.uniform(lo, hi),
        ))
    return Day(tuple(events))


def _edge_consts(mall: Mall):
    g = mall.graph
    u = np.array([e[0] for e in g.edges])
    v = np.array([e[1] for e in g.edges])
    t0 = np.array([e[2] / SPEED[mall.edge_type[i]] + WAIT.get(mall.edge_type[i], 0.0) for i, e in enumerate(g.edges)])
    cap = np.array(mall.edge_capacity, dtype=np.float64)
    return u, v, t0, cap


class _Sim:
    """Per-mall constants of the dynamics; one `step` = one 5-minute update of the crowd state."""

    def __init__(self, mall: Mall):
        n = mall.graph.n
        self.u, self.v, self.t0, self.cap = _edge_consts(mall)
        self.n = n
        self.deg = np.maximum(np.bincount(np.concatenate([self.u, self.v]), minlength=n), 1).astype(np.float64)
        self.attract = np.array([ATTRACT.get(t, 0.3) for t in mall.node_type], dtype=np.float64)

    def demand(self, hour: float, events, amp_hour: float | None = None) -> np.ndarray:
        """Node demand at `hour`; event intensities are read at `amp_hour` instead if given (frozen events)."""
        d = self.attract * daily_profile(hour)
        for e in events:
            if e.sources:
                d[np.fromiter(e.sources.keys(), np.int64)] += (
                    np.fromiter(e.sources.values(), np.float64) * e.amp(hour if amp_hour is None else amp_hour))
        return d

    def step(self, x, d):
        x = d.copy() if x is None else (1 - RELAX) * x + RELAX * d
        nb = np.zeros(self.n)
        np.add.at(nb, self.u, x[self.v])
        np.add.at(nb, self.v, x[self.u])
        return (1 - DIFFUSE) * x + DIFFUSE * nb / self.deg

    def times(self, x):
        ue = 0.5 * (x[self.u] + x[self.v]) * FLOW_SCALE / self.cap
        return ue, self.t0 * (1.0 + ALPHA * ue**2)


def simulate_day(mall: Mall, day: Day, seed: int = 0, noise: float = NOISE) -> DayRun:
    sim = _Sim(mall)
    ne = len(sim.u)
    rng = np.random.default_rng(zlib.crc32(f"dynnoise/{mall.seed}/{seed}".encode()))
    hours = START_H + STEP_H * np.arange(N_STEPS)
    load = np.zeros((N_STEPS, sim.n), dtype=np.float32)
    util = np.zeros((N_STEPS, ne), dtype=np.float32)
    tc = np.zeros((N_STEPS, ne), dtype=np.float32)
    closed = np.zeros((N_STEPS, ne), dtype=bool)
    x = None
    for t, h in enumerate(hours):
        x = sim.step(x, sim.demand(float(h), day.events))
        ue, tt = sim.times(x)
        cl = np.zeros(ne, dtype=bool)
        for e in day.events:
            if e.closed_at(float(h)):
                cl[list(e.closed_edges)] = True
        tt = np.where(cl, CLOSED_COST, tt)
        load[t], util[t], tc[t], closed[t] = x, np.where(cl, 0.0, ue), tt, cl
    tn = np.where(closed, CLOSED_COST, tc * np.exp(rng.normal(0.0, noise, tc.shape)))
    return DayRun(hours, load, util, tc, tn.astype(np.float32), closed)


def rollout(mall: Mall, x0: np.ndarray, start: int, n_steps: int, events, freeze: bool = False) -> np.ndarray:
    """(n_steps, E) noiseless open-edge times at steps start+1 .. start+n_steps, rolling the dynamics forward from
    the state x0 observed at step `start` with demand from `events` only (diagnostic bounds of RESEARCH_LOG E14).

    freeze=True keeps every event at its intensity at step `start` (perfect knowledge of the current sources, none
    of their future). Closures are not applied: callers mask them, as closures are known to the operator.
    """
    sim = _Sim(mall)
    x = np.asarray(x0, dtype=np.float64)
    h0 = START_H + STEP_H * start
    out = np.zeros((n_steps, len(sim.u)))
    for k in range(n_steps):
        h = START_H + STEP_H * (start + k + 1)
        x = sim.step(x, sim.demand(h, events, h0 if freeze else None))
        out[k] = sim.times(x)[1]
    return out
