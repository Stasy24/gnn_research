"""REST API of the routing service (`/api/...`) used by the 2D web demo (`/demo`).

Malls and days are simulated (procedural mall + dynamic crowd simulator); the route is computed from what an operator
observes (sparse sensors), and every response also carries an evaluation against the simulator's noiseless times.
"""
import json
import threading
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from .routing.dynamic import N_STEPS, STEP_H
from .routing.service import (
    ALGORITHMS, NoRoute, RouteQuery, RouteService, _default_models_dir, default_service, step_of, time_of,
)

router = APIRouter(prefix="/api", tags=["routing-service"])

_service: RouteService | None = None
_lock = threading.Lock()
FALLBACK_DEMO_MALLS = [7, 101, 2024, 3141, 5000, 8080]
MAX_SEED = 9999

EVENT_LABELS = {
    "lunch_peak": "Обідній пік біля фудкорту",
    "friday_evening": "Наплив до кінотеатру та входів",
    "sale": "Розпродаж у магазині-якорі",
    "vertical_outage": "Аварія ескалатора або ліфта",
    "atrium_event": "Подія в атріумі",
    "wing_closure": "Закриття крила",
}
POI_LABELS = {
    "store": "Магазин", "anchor": "Магазин-якір", "food_court": "Фудкорт", "cinema": "Кінотеатр",
    "restroom": "Вбиральня", "entrance": "Вхід", "atrium": "Атріум",
}


def get_service() -> RouteService:
    global _service
    with _lock:
        if _service is None:
            _service = default_service()
        return _service


def demo_malls() -> list[int]:
    """Test malls of the training dataset: the models have never seen them."""
    meta = Path(_default_models_dir()) / "meta.json"
    try:
        return json.loads(meta.read_text(encoding="utf-8"))["mall_seeds"]["test"]
    except (OSError, KeyError, ValueError):
        return FALLBACK_DEMO_MALLS


def _seed(seed: int) -> int:
    if not 0 <= seed <= MAX_SEED:
        raise HTTPException(422, f"mall seed must be in 0..{MAX_SEED}")
    return seed


def _step(time: str) -> int:
    try:
        return step_of(time)
    except ValueError as e:
        raise HTTPException(422, str(e))


Model = Literal["classic", "table", "gbdt", "gnn"]
Events = Literal["seen", "unseen"]


class RouteRequest(BaseModel):
    mall_seed: int = Field(ge=0, le=MAX_SEED)
    day: int = Field(0, ge=0, le=10**6, description="seed of the simulated day")
    events: Events = Field("seen", description="event kinds of the day: seen in training or never seen")
    time: str = Field("13:00", description="HH:MM, 10:00-21:55")
    source: int = Field(ge=0)
    target: int = Field(ge=0)
    model: Model = "gbdt"
    accessible: bool = False
    algorithm: Literal["alt", "astar", "dijkstra"] = "alt"
    inject_fault: Literal["error", "nan", "timeout"] | None = Field(
        None, description="demonstration only: make the model fail to show the fallback")


class PathNode(BaseModel):
    id: int
    x: float
    y: float
    floor: int
    type: str


class RouteResponse(BaseModel):
    path: list[PathNode]
    edges: list[int]
    model_requested: str
    mode_used: str
    fallback_reason: str | None
    fallback_detail: str | None
    estimated_time_s: float = Field(description="route time under the weights used for the search")
    expanded_nodes: int
    inference_ms: float
    search_ms: float
    total_ms: float
    weights_cached: bool
    raised_to_free_flow: int
    capped: int
    simulated_true_time_s: float = Field(description="simulation only: time of this route under the true state")
    simulated_optimal_time_s: float = Field(description="simulation only: best possible route under the true state")
    regret: float = Field(description="simulated_true_time / simulated_optimal_time - 1")


@router.get("/status")
def status(svc: RouteService = Depends(get_service)):
    return {"models": svc.models(), "budget_ms": svc.budget_ms, "algorithms": list(ALGORITHMS),
            "steps": N_STEPS, "step_minutes": round(STEP_H * 60), "first": time_of(0), "last": time_of(N_STEPS - 1)}


@router.get("/malls")
def malls(svc: RouteService = Depends(get_service)):
    out = []
    for s in demo_malls():
        m = svc.live.mall(s).mall
        out.append({"seed": s, "floors": m.floors, "shape": m.shape, "nodes": m.graph.n, "edges": len(m.graph.edges)})
    return out


@router.get("/malls/{seed}")
def mall_geometry(seed: int, svc: RouteService = Depends(get_service)):
    ms = svc.live.mall(_seed(seed))
    m, md = ms.mall, ms.md
    counters: dict[str, int] = {}
    nodes = []
    for v, ((x, y), t, f) in enumerate(zip(m.graph.coords, m.node_type, m.node_floor)):
        label = None
        if t in POI_LABELS:
            counters[t] = counters.get(t, 0) + 1
            label = f"{POI_LABELS[t]} {counters[t]}" if t in ("store", "restroom", "entrance") else POI_LABELS[t]
        nodes.append({"id": v, "x": round(x, 2), "y": round(y, 2), "floor": f, "type": t, "label": label})
    edges = [
        {"id": i, "u": u, "v": v, "type": m.edge_type[i], "accessible": m.edge_accessible[i],
         "length": round(length, 2), "free_time": round(float(md.free_time[i]), 2)}
        for i, (u, v, length) in enumerate(m.graph.edges)
    ]
    return {"seed": seed, "floors": m.floors, "shape": m.shape, "width": round(m.meta["width"], 2),
            "height": round(m.meta["height"], 2), "nodes": nodes, "edges": edges,
            "sensors": ms.sensors.tolist(), "landmarks": ms.alt.landmarks}


@router.get("/malls/{seed}/day")
def day_events(seed: int, day: int = Query(0, ge=0, le=10**6), events: Events = "seen",
               svc: RouteService = Depends(get_service)):
    """Events of the simulated day. Ground truth of the simulator: the models do not see this list."""
    dd = svc.live.day(_seed(seed), day, events)
    out = []
    for e in dd.day.events:
        start = int(round((e.onset - 10.0) / STEP_H))
        out.append({
            "kind": e.kind, "label": EVENT_LABELS.get(e.kind, e.kind),
            "start": time_of(max(0, min(N_STEPS - 1, start))),
            "end": time_of(max(0, min(N_STEPS - 1, int(round((e.onset + e.duration - 10.0) / STEP_H))))),
            "duration_min": round(e.duration * 60), "nodes": sorted(int(v) for v in (*e.sources, *e.closed_nodes)),
            "closed_edges": sorted(int(i) for i in e.closed_edges),
        })
    return {"seed": seed, "day": day, "events_set": events, "events": out}


@router.get("/malls/{seed}/state")
def state(seed: int, day: int = Query(0, ge=0, le=10**6), events: Events = "seen", time: str = "13:00",
          model: Model = "gbdt", svc: RouteService = Depends(get_service)):
    """Per-edge slowdown (time / free flow) at one moment: simulator truth and the model's estimate."""
    ms = svc.live.mall(_seed(seed))
    dd = svc.live.day(seed, day, events)
    t = _step(time)
    wr = svc.weights(model, ms, dd, t)
    ft = ms.md.free_time.astype(np.float64)
    closed = dd.run.closed[t]
    true = np.where(closed, 0.0, dd.run.times_clean[t] / ft)
    pred = np.where(closed, 0.0, wr["w"] / ft)
    sens = dd._feat[("obs", 0.10, 0.0)][0][t]
    return {
        "time": time_of(t), "model_requested": model, "mode_used": wr["mode"], "fallback_reason": wr["reason"],
        "true_slowdown": np.round(true, 3).tolist(), "pred_slowdown": np.round(pred, 3).tolist(),
        "closed": np.flatnonzero(closed).tolist(), "sensor_readings": np.round(sens, 3).tolist(),
    }


@router.post("/route", response_model=RouteResponse)
def route(req: RouteRequest, svc: RouteService = Depends(get_service)):
    q = RouteQuery(req.mall_seed, req.day, _step(req.time), req.source, req.target, req.model, req.events,
                   req.accessible, req.algorithm, inject_fault=req.inject_fault)
    try:
        r = svc.route(q)
    except NoRoute as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    ms = svc.live.mall(req.mall_seed)
    m = ms.mall
    return RouteResponse(
        path=[PathNode(id=v, x=m.graph.coords[v][0], y=m.graph.coords[v][1], floor=m.node_floor[v], type=m.node_type[v])
              for v in r.path],
        edges=[ms.edge_id[(a, b)] for a, b in zip(r.path, r.path[1:])],
        model_requested=r.model_requested, mode_used=r.mode_used, fallback_reason=r.fallback_reason,
        fallback_detail=r.fallback_detail, estimated_time_s=round(r.cost_s, 2), expanded_nodes=r.expanded,
        inference_ms=round(r.inference_ms, 2), search_ms=round(r.search_ms, 2), total_ms=round(r.total_ms, 2),
        weights_cached=r.weights_cached, raised_to_free_flow=r.raised_to_free_flow, capped=r.capped,
        simulated_true_time_s=round(r.true_cost_s, 2), simulated_optimal_time_s=round(r.optimal_cost_s, 2),
        regret=r.regret,
    )
