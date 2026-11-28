import random

import pytest

from app.routing.search import ALT, astar, dijkstra, euclid_heuristic
from app.routing.synth import grid_graph
from app.routing.traffic import edge_times, hub_weights


@pytest.fixture(scope="module")
def g():
    return grid_graph(20, 20, drop=0.15, seed=3)


def pairs(g, k=30, seed=1):
    rng = random.Random(seed)
    return [(rng.randrange(g.n), rng.randrange(g.n)) for _ in range(k)]


def test_graph_is_connected_and_edges_consistent(g):
    reach = {0}
    stack = [0]
    while stack:
        for v, _ in g.adj[stack.pop()]:
            if v not in reach:
                reach.add(v)
                stack.append(v)
    assert len(reach) == g.n
    assert sum(len(a) for a in g.adj) == 2 * len(g.edges)


def test_astar_euclid_matches_dijkstra_and_expands_less(g):
    total_d = total_a = 0
    for s, t in pairs(g):
        d = dijkstra(g, s, t)
        a = astar(g, s, t, euclid_heuristic(g, t))
        assert a.cost == pytest.approx(d.cost)
        total_d += d.expanded
        total_a += a.expanded
    assert total_a < total_d


def test_alt_is_exact(g):
    alt = ALT.farthest(g, 8)
    for s, t in pairs(g):
        assert astar(g, s, t, alt.heuristic(t)).cost == pytest.approx(dijkstra(g, s, t).cost)


def test_path_is_valid(g):
    s, t = pairs(g, 1)[0]
    r = dijkstra(g, s, t)
    assert r.path[0] == s and r.path[-1] == t
    cost = sum(next(w for v, w in g.adj[u] if v == nxt) for u, nxt in zip(r.path, r.path[1:]))
    assert cost == pytest.approx(r.cost)


def test_unreachable_raises():
    from app.routing.graph import Graph

    iso = Graph([(0, 0), (1, 0)], [[], []], [])
    with pytest.raises(ValueError):
        dijkstra(iso, 0, 1)


def test_rush_hour_is_slower_than_night(g):
    hubs = hub_weights(g, 4, seed=0)
    night = sum(edge_times(g, 3.0, hubs))
    rush = sum(edge_times(g, 18.5, hubs))
    assert rush > 1.2 * night


def test_edge_times_deterministic_with_seed(g):
    hubs = hub_weights(g, 4, seed=0)
    a = edge_times(g, 13.0, hubs, random.Random(5))
    b = edge_times(g, 13.0, hubs, random.Random(5))
    assert a == b


def test_time_weights_can_change_the_route(g):
    hubs = hub_weights(g, 4, seed=0)
    gt = g.with_edge_costs(edge_times(g, 18.5, hubs))
    changed = sum(dijkstra(g, s, t).path != dijkstra(gt, s, t).path for s, t in pairs(g, 40))
    assert changed > 0
