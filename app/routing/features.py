"""Model inputs derived from a Mall and a scenario instance.

What a predictor is allowed to see (kept identical for every model so the comparison is fair):
- static: edge type, length, width, capacity, accessibility, floor, free-flow time, endpoint node types/degrees;
- dynamic, exogenous: the hour and the *event intensity* per node (scheduled/known sources: sale, event,
  food-court rush, closures) = source amplitude * time window. This is what an operator could know in advance.
It does NOT see the smoothed crowd load, utilisation or the scenario name: the spill-over and queueing that
turn events into edge times are exactly what the models have to learn from the graph structure.
"""
import numpy as np

from .mall import Mall
from .scenarios import SPEED, WAIT, ScenarioInstance

NODE_TYPES = (
    "corridor", "atrium", "store", "anchor", "food_court", "cinema", "restroom", "entrance",
    "escalator_node", "lift_node", "stairs_node",
)
EDGE_TYPES = ("corridor", "spoke", "door", "link", "escalator", "lift", "stairs", "entrance")


def edge_index(mall: Mall) -> np.ndarray:
    """(2, E) int array of edge endpoints, indexed like mall.graph.edges."""
    return np.array([(u, v) for u, v, _ in mall.graph.edges], dtype=np.int64).T


def free_flow_time(mall: Mall) -> np.ndarray:
    """Seconds with no crowd: length / speed + boarding wait. Known physics, not a learned quantity."""
    return np.array(
        [length / SPEED[t] + WAIT.get(t, 0.0) for (_, _, length), t in zip(mall.graph.edges, mall.edge_type)],
        dtype=np.float32,
    )


def node_static(mall: Mall) -> np.ndarray:
    """(N, F) node features: type one-hot, floor/(floors-1), degree, normalised x, y."""
    g = mall.graph
    onehot = np.zeros((g.n, len(NODE_TYPES)), dtype=np.float32)
    for v, t in enumerate(mall.node_type):
        onehot[v, NODE_TYPES.index(t)] = 1.0
    floor = np.array(mall.node_floor, dtype=np.float32) / max(1, mall.floors - 1)
    deg = np.array([len(a) for a in g.adj], dtype=np.float32) / 4.0
    xy = np.array(g.coords, dtype=np.float32)
    xy = xy / np.array([mall.meta["width"], mall.meta["height"]], dtype=np.float32)
    return np.concatenate([onehot, floor[:, None], deg[:, None], xy], axis=1)


def edge_static(mall: Mall) -> np.ndarray:
    """(E, F) edge features: type one-hot, length, width, log capacity, accessible, mean floor, free-flow time."""
    g = mall.graph
    E = len(g.edges)
    onehot = np.zeros((E, len(EDGE_TYPES)), dtype=np.float32)
    for i, t in enumerate(mall.edge_type):
        onehot[i, EDGE_TYPES.index(t)] = 1.0
    length = np.array([l for _, _, l in g.edges], dtype=np.float32)
    width = np.array(mall.edge_width, dtype=np.float32)
    cap = np.log(np.array(mall.edge_capacity, dtype=np.float32))
    acc = np.array(mall.edge_accessible, dtype=np.float32)
    fl = np.array(
        [(mall.node_floor[u] + mall.node_floor[v]) / 2 for u, v, _ in g.edges], dtype=np.float32
    ) / max(1, mall.floors - 1)
    t0 = free_flow_time(mall)
    return np.concatenate(
        [onehot, length[:, None], width[:, None], cap[:, None], acc[:, None], fl[:, None], t0[:, None]], axis=1
    )


def event_intensity(mall: Mall, inst: ScenarioInstance, hour: float) -> np.ndarray:
    """(N,) known event intensity per node at this hour (zero for nodes with no scheduled source)."""
    ev = np.zeros(mall.graph.n, dtype=np.float32)
    w = inst.window(hour)
    for v, amp in inst.sources.items():
        ev[v] = amp * w
    return ev


def closed_mask(mall: Mall, inst: ScenarioInstance) -> np.ndarray:
    m = np.zeros(len(mall.graph.edges), dtype=bool)
    for i in inst.closed_edges:
        m[i] = True
    return m
