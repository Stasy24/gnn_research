import math
import random

import pytest

from app.routing.mall import generate_mall
from app.routing.search import astar, dijkstra, euclid_heuristic

SEEDS = range(12)


def reachable(g, s=0):
    seen, stack = {s}, [s]
    while stack:
        for v, _ in g.adj[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


@pytest.mark.parametrize("seed", SEEDS)
def test_connected_and_consistent(seed):
    m = generate_mall(seed)
    g = m.graph
    assert len(reachable(g)) == g.n
    assert sum(len(a) for a in g.adj) == 2 * len(g.edges)
    n_e = len(g.edges)
    assert len(m.edge_type) == len(m.edge_width) == len(m.edge_capacity) == len(m.edge_accessible) == n_e
    assert len(m.node_type) == len(m.node_floor) == g.n
    assert all(l > 0 for _, _, l in g.edges)
    assert all(c > 0 for c in m.edge_capacity)


def test_deterministic():
    a, b = generate_mall(5, floors=3), generate_mall(5, floors=3)
    assert a.graph.coords == b.graph.coords and a.graph.edges == b.graph.edges
    assert generate_mall(5, floors=3).graph.edges != generate_mall(6, floors=3).graph.edges


@pytest.mark.parametrize("floors", [1, 2, 3, 4])
@pytest.mark.parametrize("shape", ["rect", "L", "U"])
def test_floors_and_shapes(floors, shape):
    m = generate_mall(1, floors=floors, shape=shape)
    assert m.floors == floors
    assert set(m.node_floor) == set(range(floors))
    assert len(reachable(m.graph)) == m.graph.n
    vertical = m.edges_of("escalator", "lift", "stairs")
    assert bool(vertical) == (floors > 1)


def test_vertical_connectors_have_all_three_kinds_and_attributes():
    m = generate_mall(2, floors=3)
    for kind in ("escalator", "lift", "stairs"):
        assert m.edges_of(kind)
    for i in m.edges_of("lift"):
        assert m.edge_accessible[i]
    for i in m.edges_of("escalator", "stairs"):
        assert not m.edge_accessible[i]
    # capacities differ by type
    assert len({m.edge_capacity[i] for i in m.edges_of("escalator", "lift", "stairs")}) >= 3


def test_special_nodes_present():
    m = generate_mall(3, floors=3)
    assert m.nodes_of("entrance") and all(m.node_floor[v] == 0 for v in m.nodes_of("entrance"))
    assert m.nodes_of("cinema") and all(m.node_floor[v] == 2 for v in m.nodes_of("cinema"))
    assert m.nodes_of("food_court") and m.nodes_of("anchor") and m.nodes_of("restroom")
    assert all(m.nodes_of("atrium", floor=f) for f in range(3))


def test_every_floor_reachable_from_entrance_and_via_lift_only():
    m = generate_mall(4, floors=4)
    g = m.graph
    start = m.nodes_of("entrance")[0]
    top_store = next(v for v in m.nodes_of("store", "cinema", "anchor") if m.node_floor[v] == 3)
    assert dijkstra(g, start, top_store).cost > 0
    # accessible subgraph (lifts only) must still connect the floors
    costs = [l if m.edge_accessible[i] else 1e9 for i, (_, _, l) in enumerate(g.edges)]
    r = dijkstra(g.with_edge_costs(costs), start, top_store)
    assert r.cost < 1e8


def test_euclid_heuristic_admissible_and_exact():
    m = generate_mall(7, floors=3)
    g = m.graph
    rng = random.Random(0)
    for _ in range(25):
        s, t = rng.randrange(g.n), rng.randrange(g.n)
        d = dijkstra(g, s, t)
        a = astar(g, s, t, euclid_heuristic(g, t))
        assert a.cost == pytest.approx(d.cost)
        assert math.dist(g.coords[s], g.coords[t]) <= d.cost + 1e-9


def test_floors_validation():
    with pytest.raises(ValueError):
        generate_mall(0, floors=5)
