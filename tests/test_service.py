import math
from pathlib import Path

import numpy as np
import pytest

from app.routing.mall import E_ESCALATOR, E_STAIRS
from app.routing.providers import load_providers
from app.routing.scenarios import CLOSED_COST
from app.routing.search import dijkstra
from app.routing.service import (
    InvalidWeights, NoRoute, RouteQuery, RouteService, sanitize, step_of, time_of,
)

MALL = 7  # 2+ floors, has vertical connectors
MODELS = Path(__file__).resolve().parents[1] / "models"


class Oracle:
    """Knows the simulator's noiseless times: the service must then find the true optimum."""

    name = "oracle"

    def predict(self, ds, day, t):
        return day.run.times_clean[t].astype(np.float64)


class Broken:
    def __init__(self, kind):
        self.kind = kind

    def predict(self, ds, day, t):
        ft = ds.malls[day.mall_idx].free_time
        if self.kind == "raise":
            raise RuntimeError("boom")
        if self.kind == "shape":
            return np.ones(3)
        if self.kind == "negative":
            return -ft
        if self.kind == "inf":
            return np.full(ft.shape, np.inf)
        raise AssertionError


@pytest.fixture(scope="module")
def svc():
    return RouteService({"oracle": Oracle(), **{f"broken_{k}": Broken(k) for k in ("raise", "shape", "negative", "inf")}},
                        budget_ms=300)


def pairs(svc, k=12, seed=0):
    rng = np.random.default_rng(seed)
    n = svc.live.mall(MALL).mall.graph.n
    return [tuple(int(x) for x in rng.choice(n, 2, replace=False)) for _ in range(k)]


def test_time_conversion():
    assert step_of("10:00") == 0 and step_of("10:04") == 0 and step_of("10:05") == 1 and step_of("21:55") == 143
    assert time_of(step_of("13:35")) == "13:35"
    for bad in ("9:55", "22:00", "13:60", "noon"):
        with pytest.raises(ValueError):
            step_of(bad)


def test_sanitize_bounds_and_rejects():
    ft = np.array([10.0, 10.0, 10.0])
    w, low, high = sanitize([5.0, 20.0, 1e4], ft)
    assert w.tolist() == [10.0, 20.0, 500.0] and (low, high) == (1, 1)
    for bad in ([1.0, np.nan, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0]):
        with pytest.raises(InvalidWeights):
            sanitize(bad, ft)


def test_classic_mode_equals_dijkstra_on_free_flow(svc):
    ms = svc.live.mall(MALL)
    g = ms.mall.graph.with_edge_costs(ms.md.free_time.astype(float).tolist())
    for s, t in pairs(svc):
        r = svc.route(RouteQuery(MALL, 1, 0, s, t, model="classic"))
        assert r.mode_used == "classic" and r.fallback_reason is None
        assert r.cost_s == pytest.approx(dijkstra(g, s, t).cost)


def test_all_algorithms_exact_and_alt_expands_less(svc):
    exp = {"dijkstra": 0, "alt": 0}
    for s, t in pairs(svc):
        res = {a: svc.route(RouteQuery(MALL, 1, 40, s, t, model="oracle", algorithm=a)) for a in ("alt", "astar", "dijkstra")}
        assert res["alt"].cost_s == pytest.approx(res["dijkstra"].cost_s)
        assert res["astar"].cost_s == pytest.approx(res["dijkstra"].cost_s)
        exp["dijkstra"] += res["dijkstra"].expanded
        exp["alt"] += res["alt"].expanded
    assert exp["alt"] < exp["dijkstra"]


def test_oracle_weights_give_zero_regret(svc):
    for step in (20, 60, 100):
        for s, t in pairs(svc, 6, step):
            r = svc.route(RouteQuery(MALL, 2, step, s, t, model="oracle"))
            assert r.mode_used == "oracle" and r.regret == pytest.approx(0.0, abs=1e-9)
            assert r.true_cost_s == pytest.approx(r.optimal_cost_s)


@pytest.mark.parametrize("model,reason", [
    ("not_trained", "model_unavailable"), ("broken_raise", "model_error"), ("broken_shape", "invalid_output"),
    ("broken_negative", "invalid_output"), ("broken_inf", "invalid_output"),
])
def test_fallback_to_classic(svc, model, reason):
    s, t = pairs(svc, 1)[0]
    r = svc.route(RouteQuery(MALL, 1, 30, s, t, model=model))
    classic = svc.route(RouteQuery(MALL, 1, 30, s, t, model="classic"))
    assert r.mode_used == "classic" and r.fallback_reason == reason and r.fallback_detail
    assert r.path == classic.path


@pytest.mark.parametrize("fault,reason", [("error", "model_error"), ("nan", "invalid_output"), ("timeout", "timeout")])
def test_injected_faults_fall_back(svc, fault, reason):
    s, t = pairs(svc, 1)[0]
    r = svc.route(RouteQuery(MALL, 1, 30, s, t, model="oracle", inject_fault=fault))
    assert r.mode_used == "classic" and r.fallback_reason == reason
    ok = svc.route(RouteQuery(MALL, 1, 30, s, t, model="oracle"))  # a fault is not cached
    assert ok.mode_used == "oracle"


def test_weights_are_cached_per_step(svc):
    s, t = pairs(svc, 1)[0]
    a = svc.route(RouteQuery(MALL, 3, 50, s, t, model="oracle"))
    b = svc.route(RouteQuery(MALL, 3, 50, s, t, model="oracle"))
    c = svc.route(RouteQuery(MALL, 3, 50, s, t, model="oracle", use_cache=False))
    assert not a.weights_cached and b.weights_cached and not c.weights_cached
    assert a.path == b.path == c.path and b.inference_ms == 0.0


def test_accessible_route_avoids_stairs_and_escalators(svc):
    ms = svc.live.mall(MALL)
    bad = {i for i, e in enumerate(ms.mall.edge_type) if e in (E_ESCALATOR, E_STAIRS)}
    assert bad
    floors = ms.mall.node_floor
    for s, t in pairs(svc, 30, 5):
        if floors[s] == floors[t]:
            continue
        r = svc.route(RouteQuery(MALL, 1, 30, s, t, model="oracle", accessible=True))
        used = {ms.edge_id[(a, b)] for a, b in zip(r.path, r.path[1:])}
        assert not used & bad and math.isfinite(r.cost_s)


def test_known_closures_are_avoided(svc):
    ms = svc.live.mall(MALL)
    for day_seed in range(40):
        day = svc.live.day(MALL, day_seed, "seen")
        steps = np.flatnonzero(day.run.closed.any(1))
        if len(steps):
            break
    else:
        pytest.skip("no closure in the sampled days")
    step = int(steps[len(steps) // 2])
    closed = set(np.flatnonzero(day.run.closed[step]).tolist())
    for s, t in pairs(svc, 20, 9):
        try:
            r = svc.route(RouteQuery(MALL, day_seed, step, s, t, model="classic"))
        except NoRoute:
            continue
        assert not {ms.edge_id[(a, b)] for a, b in zip(r.path, r.path[1:])} & closed
        assert r.cost_s < CLOSED_COST


def test_bad_queries_rejected(svc):
    with pytest.raises(ValueError):
        svc.route(RouteQuery(MALL, 1, 200, 0, 1))
    with pytest.raises(ValueError):
        svc.route(RouteQuery(MALL, 1, 0, 0, 10**6))
    with pytest.raises(ValueError):
        svc.route(RouteQuery(MALL, 1, 0, 0, 1, algorithm="bfs"))
    with pytest.raises(ValueError):
        svc.route(RouteQuery(MALL, 1, 0, 0, 1, events="all"))


def test_missing_models_reported_and_service_still_answers(tmp_path):
    providers, errors = load_providers(tmp_path)
    assert providers == {} and set(errors) == {"table", "gbdt", "gnn"}
    svc = RouteService(providers, load_errors=errors)
    assert svc.models()["gbdt"]["available"] is False and svc.models()["classic"]["available"]
    r = svc.route(RouteQuery(MALL, 1, 30, 0, 5, model="gbdt"))
    assert r.mode_used == "classic" and r.fallback_reason == "model_unavailable"


@pytest.mark.skipif(not (MODELS / "gbdt_lags.pkl").exists(), reason="service models not trained")
def test_trained_models_end_to_end():
    pytest.importorskip("sklearn")
    providers, errors = load_providers(MODELS)
    svc = RouteService(providers, budget_ms=5000, load_errors=errors)
    for name in ("table", "gbdt", "gnn"):
        if name not in providers:
            continue
        r = svc.route(RouteQuery(MALL, 1, 60, 0, svc.live.mall(MALL).mall.graph.n - 1, model=name))
        assert r.mode_used == name and r.regret >= -1e-9 and r.true_cost_s >= r.optimal_cost_s - 1e-6
