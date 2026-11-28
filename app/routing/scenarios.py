"""Crowd scenarios and the edge-time model for a generated mall.

Pipeline for one (mall, scenario, hour):
  1. node demand = base attractiveness(node type) * daily profile(hour) + scenario sources * time window(hour);
  2. the demand is smoothed over the graph a few steps (crowding spills over to neighbours, including
     across floors through the connectors) - this is the queue/spill-over effect;
  3. edge density -> utilisation = density * FLOW_SCALE / capacity;
  4. edge time = free-flow time * (1 + ALPHA * utilisation^2), then optional multiplicative noise.
Closed edges (outage, wing closure) get CLOSED_COST seconds so edge indices stay stable for learning;
a path whose cost reaches CLOSED_COST is infeasible.

This is a *model*, not measurements: every constant below is an assumption (see TZ, section 4.3).
Time is discrete (whole hours, HOURS).
"""
import math
import random
from dataclasses import dataclass, field

from .mall import (
    ANCHOR, ATRIUM, CINEMA, CORRIDOR, E_CORRIDOR, E_DOOR, E_ENTRANCE, E_ESCALATOR, E_LIFT, E_LINK,
    E_SPOKE, E_STAIRS, ENTRANCE, ESCALATOR_N, FOOD_COURT, LIFT_N, RESTROOM, STAIRS_N, STORE, Mall,
)
from .traffic import daily_profile

HOURS = tuple(range(10, 22))  # opening hours 10:00-21:00
CLOSED_COST = 1.0e5  # seconds
FLOW_SCALE = 150.0  # persons/min per unit of crowd density
ALPHA = 0.8  # congestion sensitivity
SPREAD_STEPS, SPREAD_BETA = 3, 0.5

SPEED = {  # m/s along the edge
    E_CORRIDOR: 1.3, E_SPOKE: 1.3, E_DOOR: 1.0, E_LINK: 1.0, E_ENTRANCE: 1.2,
    E_ESCALATOR: 0.7, E_STAIRS: 0.6, E_LIFT: 0.5,
}
WAIT = {E_ESCALATOR: 5.0, E_LIFT: 15.0}  # s, boarding / waiting for the car

ATTRACT = {
    CORRIDOR: 0.2, ATRIUM: 0.8, STORE: 0.4, ANCHOR: 1.2, FOOD_COURT: 1.5, CINEMA: 1.0, RESTROOM: 0.3,
    ENTRANCE: 1.0, ESCALATOR_N: 0.5, LIFT_N: 0.4, STAIRS_N: 0.3,
}


@dataclass(frozen=True)
class ScenarioInstance:
    name: str
    sources: dict[int, float] = field(default_factory=dict)  # node -> amplitude (crowd density units)
    centre: float = 13.0  # hour of the peak
    sigma: float = 1.5  # width of the peak in hours
    closed_nodes: frozenset[int] = frozenset()
    closed_edges: frozenset[int] = frozenset()

    def window(self, hour: float) -> float:
        return math.exp(-((hour - self.centre) ** 2) / (2 * self.sigma**2))


@dataclass
class Snapshot:
    times: list[float]  # seconds per edge (indexed like mall.graph.edges)
    utilisation: list[float]  # per edge, before congestion scaling is applied to time
    node_load: list[float]  # smoothed crowd density per node
    closed: list[bool]  # per edge


def _vertical_chain(mall: Mall, kind: str, rng: random.Random) -> frozenset[int]:
    """All vertical edges of one connector chain (they share their 2D position)."""
    idx = mall.edges_of(kind)
    if not idx:
        return frozenset()
    g = mall.graph
    pick = g.coords[g.edges[rng.choice(idx)][0]]
    return frozenset(i for i in idx if g.coords[g.edges[i][0]] == pick)


def _alive_connected(mall: Mall, closed_nodes: frozenset[int], closed_edges: frozenset[int]) -> bool:
    g = mall.graph
    alive = [v for v in range(g.n) if v not in closed_nodes]
    if not alive:
        return False
    seen, stack = {alive[0]}, [alive[0]]
    nbr: list[list[int]] = [[] for _ in range(g.n)]
    for i, (u, v, _) in enumerate(g.edges):
        if i not in closed_edges:
            nbr[u].append(v)
            nbr[v].append(u)
    while stack:
        for v in nbr[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return all(v in seen for v in alive)


def applicable(mall: Mall, name: str) -> bool:
    try:
        build_scenario(mall, name, seed=0)
    except ValueError:
        return False
    return True


SCENARIO_NAMES = (
    "normal", "lunch_peak", "friday_evening", "sale", "atrium_event", "vertical_outage", "wing_closure",
)


def build_scenario(mall: Mall, name: str, seed: int = 0) -> ScenarioInstance:
    """Pick the concrete nodes/edges of a scenario for this mall. Deterministic in (mall.seed, name, seed)."""
    rng = random.Random(f"{mall.seed}/{name}/{seed}")
    g = mall.graph
    if name == "normal":
        return ScenarioInstance(name)
    if name == "lunch_peak":
        fc = mall.nodes_of(FOOD_COURT)
        if not fc:
            raise ValueError("no food court")
        src = {v: 5.0 for v in fc}
        for f in {mall.node_floor[v] for v in fc}:
            src.update({a: 1.0 for a in mall.nodes_of(ATRIUM, floor=f)})
        return ScenarioInstance(name, src, centre=13.0, sigma=1.0)
    if name == "friday_evening":
        src = {v: 3.0 for v in mall.nodes_of(CINEMA)}
        src.update({v: 2.0 for v in mall.nodes_of(ENTRANCE)})
        src.update({v: 1.5 for v in mall.nodes_of(ESCALATOR_N)})
        if not src:
            raise ValueError("no cinema")
        return ScenarioInstance(name, src, centre=19.0, sigma=1.5)
    if name == "sale":
        anchors = mall.nodes_of(ANCHOR)
        if not anchors:
            raise ValueError("no anchor store")
        v = rng.choice(anchors)
        src = {v: 3.5}
        near = [u for u, _ in g.adj[v]]
        src.update({u: 1.5 for u in near})
        return ScenarioInstance(name, src, centre=12.5, sigma=2.5)
    if name == "atrium_event":
        f = rng.randrange(mall.floors)
        return ScenarioInstance(name, {a: 4.0 for a in mall.nodes_of(ATRIUM, floor=f)}, centre=16.5, sigma=1.0)
    if name == "vertical_outage":
        kinds = [k for k in (E_ESCALATOR, E_LIFT) if mall.edges_of(k)]
        if not kinds:
            raise ValueError("no vertical connectors")
        kind = rng.choice(kinds)
        return ScenarioInstance(name, closed_edges=_vertical_chain(mall, kind, rng), centre=13.0, sigma=100.0)
    if name == "wing_closure":
        ring = [v for v in range(g.n) if mall.node_type[v] == CORRIDOR and mall.node_floor[v] == 0]
        w = mall.meta["width"]
        for radius_frac in (0.25, 0.18, 0.12, 0.08):
            for _ in range(15):
                cx, cy = g.coords[rng.choice(ring)]
                r = radius_frac * w
                nodes = frozenset(
                    v for v in range(g.n)
                    if math.hypot(g.coords[v][0] - cx, g.coords[v][1] - cy) <= r
                    and mall.node_type[v] not in (ENTRANCE, ATRIUM)
                )
                edges = frozenset(i for i, (u, v, _) in enumerate(g.edges) if u in nodes or v in nodes)
                if nodes and _alive_connected(mall, nodes, edges):
                    return ScenarioInstance(name, closed_nodes=nodes, closed_edges=edges, centre=13.0, sigma=100.0)
        raise ValueError("no closable wing")
    raise ValueError(f"unknown scenario {name!r}")


def simulate(
    mall: Mall, inst: ScenarioInstance, hour: float, rng: random.Random | None = None, noise: float = 0.08
) -> Snapshot:
    g = mall.graph
    prof = daily_profile(hour)
    win = inst.window(hour)
    x = [ATTRACT.get(mall.node_type[v], 0.3) * prof for v in range(g.n)]
    for v, amp in inst.sources.items():
        x[v] += amp * win
    for _ in range(SPREAD_STEPS):
        nxt = []
        for v in range(g.n):
            nb = g.adj[v]
            avg = sum(x[u] for u, _ in nb) / len(nb) if nb else x[v]
            nxt.append((1 - SPREAD_BETA) * x[v] + SPREAD_BETA * avg)
        x = nxt
    times, util, closed = [], [], []
    for i, (u, v, length) in enumerate(g.edges):
        t = mall.edge_type[i]
        if i in inst.closed_edges:
            times.append(CLOSED_COST)
            util.append(0.0)
            closed.append(True)
            continue
        u_e = 0.5 * (x[u] + x[v]) * FLOW_SCALE / mall.edge_capacity[i]
        t0 = length / SPEED[t] + WAIT.get(t, 0.0)
        tt = t0 * (1.0 + ALPHA * u_e**2)
        if rng is not None and noise:
            tt *= math.exp(rng.gauss(0.0, noise))
        times.append(tt)
        util.append(u_e)
        closed.append(False)
    return Snapshot(times, util, x, closed)
