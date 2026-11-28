import random

import pytest

from app.routing.mall import generate_mall
from app.routing.scenarios import (
    CLOSED_COST, HOURS, SCENARIO_NAMES, applicable, build_scenario, simulate,
)
from app.routing.search import dijkstra


@pytest.fixture(scope="module")
def mall():
    return generate_mall(2, floors=3, shape="rect")


@pytest.mark.parametrize("name", SCENARIO_NAMES)
@pytest.mark.parametrize("seed", [0, 1])
def test_all_scenarios_build_and_simulate(mall, name, seed):
    inst = build_scenario(mall, name, seed)
    for h in HOURS:
        s = simulate(mall, inst, h)
        assert len(s.times) == len(mall.graph.edges) == len(s.utilisation) == len(s.closed)
        assert len(s.node_load) == mall.graph.n
        assert all(t > 0 for t in s.times)
        assert [i for i, c in enumerate(s.closed) if c] == sorted(inst.closed_edges)
        assert all(s.times[i] == CLOSED_COST for i in inst.closed_edges)


def test_deterministic_and_seed_changes_targets(mall):
    assert build_scenario(mall, "sale", 3) == build_scenario(mall, "sale", 3)
    a = simulate(mall, build_scenario(mall, "normal"), 13, random.Random(1)).times
    b = simulate(mall, build_scenario(mall, "normal"), 13, random.Random(1)).times
    c = simulate(mall, build_scenario(mall, "normal"), 13, random.Random(2)).times
    assert a == b and a != c


def test_lunch_peak_slows_food_court_edges_and_spills_over(mall):
    base = simulate(mall, build_scenario(mall, "normal"), 13)
    inst = build_scenario(mall, "lunch_peak")
    lunch = simulate(mall, inst, 13)
    g = mall.graph
    fc = next(iter(mall.nodes_of("food_court")))
    adj_edges = [i for i, (u, v, _) in enumerate(g.edges) if fc in (u, v)]
    assert all(lunch.times[i] > 1.3 * base.times[i] for i in adj_edges)
    # spill-over: edges one hop further are slowed too, but less than the adjacent ones
    nb = {u for u, _ in g.adj[fc]}
    second = [i for i, (u, v, _) in enumerate(g.edges) if (u in nb or v in nb) and i not in adj_edges]
    ratio_adj = max(lunch.times[i] / base.times[i] for i in adj_edges)
    ratio_second = max(lunch.times[i] / base.times[i] for i in second)
    assert 1.0 < ratio_second < ratio_adj
    # and the peak is local in time
    assert simulate(mall, inst, 21).times[adj_edges[0]] < lunch.times[adj_edges[0]]


def test_friday_evening_queues_at_escalators(mall):
    inst = build_scenario(mall, "friday_evening")
    esc = mall.edges_of("escalator")
    peak = simulate(mall, inst, 19)
    morning = simulate(mall, inst, 10)
    assert sum(peak.times[i] for i in esc) > 1.5 * sum(morning.times[i] for i in esc)


def test_vertical_outage_closes_a_chain_and_route_avoids_it(mall):
    inst = build_scenario(mall, "vertical_outage", 0)
    assert inst.closed_edges
    kinds = {mall.edge_type[i] for i in inst.closed_edges}
    assert len(kinds) == 1 and kinds <= {"escalator", "lift"}
    # other connectors of the same mall remain, so the mall stays connected
    snap = simulate(mall, inst, 13)
    g = mall.graph.with_edge_costs(snap.times)
    start = mall.nodes_of("entrance")[0]
    top = mall.nodes_of("cinema")[0]
    r = dijkstra(g, start, top)
    assert r.cost < CLOSED_COST
    path_edges = set(zip(r.path, r.path[1:]))
    closed = {(mall.graph.edges[i][0], mall.graph.edges[i][1]) for i in inst.closed_edges}
    assert not path_edges & (closed | {(b, a) for a, b in closed})


def test_wing_closure_keeps_the_rest_connected(mall):
    inst = build_scenario(mall, "wing_closure", 0)
    assert inst.closed_nodes and inst.closed_edges
    g = mall.graph
    assert all(g.edges[i][0] in inst.closed_nodes or g.edges[i][1] in inst.closed_nodes for i in inst.closed_edges)
    assert not any(mall.node_type[v] in ("entrance", "atrium") for v in inst.closed_nodes)
    snap = simulate(mall, inst, 13)
    alive = [v for v in range(g.n) if v not in inst.closed_nodes]
    gt = g.with_edge_costs(snap.times)
    rng = random.Random(0)
    for _ in range(20):
        s, t = rng.choice(alive), rng.choice(alive)
        assert dijkstra(gt, s, t).cost < CLOSED_COST


def test_not_applicable_on_single_floor_without_connectors():
    m = generate_mall(1, floors=1)
    assert not applicable(m, "vertical_outage")
    assert applicable(m, "lunch_peak") or not m.nodes_of("food_court")


def test_scenarios_change_the_routes(mall):
    g = mall.graph
    rng = random.Random(4)
    pairs = [(rng.randrange(g.n), rng.randrange(g.n)) for _ in range(60)]
    alive_pairs = pairs
    base = g.with_edge_costs(simulate(mall, build_scenario(mall, "normal"), 13).times)
    changed = 0
    for name in ("lunch_peak", "friday_evening", "vertical_outage"):
        inst = build_scenario(mall, name)
        gt = g.with_edge_costs(simulate(mall, inst, 13 if name != "friday_evening" else 19).times)
        changed += sum(dijkstra(base, s, t).path != dijkstra(gt, s, t).path for s, t in alive_pairs)
    assert changed > 0


def test_unknown_scenario():
    with pytest.raises(ValueError):
        build_scenario(generate_mall(0), "nope")
