"""E15: end-to-end check of the routing service (learned weights -> ALT, fallback, latency). See RESEARCH_LOG E15.

Every query goes through `RouteService.route` exactly as the API does. Truth = the simulator's noiseless times at the
query moment. Groups for the bootstrap = (mall, event set, day).

Usage (from backend/, models from scripts/train_service_models.py):
  OMP_NUM_THREADS=4 PYTHONPATH=. uv run --group ml python scripts/bench_e2e.py [--days 4] [--pairs 15]
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

from app.routing.dataset import query_pairs
from app.routing.dyn_dataset import ORIGINS
from app.routing.evaluation import bootstrap_by_group
from app.routing.service import NoRoute, RouteQuery, default_service

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=int, default=4)
ap.add_argument("--day-offset", type=int, default=500)
ap.add_argument("--pairs", type=int, default=15)
ap.add_argument("--faults", type=int, default=50)
ap.add_argument("--models-dir", default="models")
ap.add_argument("--out", default="results/e2e")
ap.add_argument("--malls", type=int, default=None, help="limit the number of test malls (smoke runs)")
args = ap.parse_args()

MODELS = ("classic", "table", "gbdt", "gnn")
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "bench_e2e.log", "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


svc = default_service(args.models_dir)
missing = [m for m in MODELS if m not in svc.providers]
if missing:
    raise SystemExit(f"models not loaded: {missing}: {svc.load_errors}")
meta = json.loads((Path(args.models_dir) / "meta.json").read_text())
malls = meta["mall_seeds"]["test"][: args.malls]
log(f"E15 bench: malls {malls}, days {args.days}/set, origins {len(ORIGINS)}, pairs {args.pairs}, budget {svc.budget_ms} ms")

def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


log(f"cpu: {cpu_name()}, python {platform.python_version()}")

rows = {sp: {m: [] for m in MODELS} for sp in ("seen", "unseen")}  # regret per query
groups = {sp: [] for sp in rows}
lat = {m: {"cold": [], "warm": [], "inference_cold": []} for m in MODELS}
exact = {"alt_eq_dijkstra": 0, "n": 0, "alt_expanded": [], "dijkstra_expanded": [], "astar_expanded": [],
         "alt_search_ms": [], "dijkstra_search_ms": []}
fault_pool = []
t0 = time.time()
for s in malls:
    ms = svc.live.mall(s)
    for sp in ("seen", "unseen"):
        for d in range(args.day_offset, args.day_offset + args.days):
            day = svc.live.day(s, d, sp)
            gid = f"{s}/{sp}/{d}"
            for t in ORIGINS:
                closed_now = day.run.closed[t]
                closed_nodes = frozenset(
                    v for v in range(ms.mall.graph.n)
                    if ms.mall.graph.adj[v] and all(closed_now[ms.edge_id[(v, u)]] for u, _ in ms.mall.graph.adj[v]))
                pairs = query_pairs(ms.mall, closed_nodes, args.pairs, seed=random.Random(gid + f"/{t}").randrange(10**9))
                for k, (a, b) in enumerate(pairs):
                    res = {}
                    try:
                        for m in MODELS:
                            r = svc.route(RouteQuery(s, d, t, a, b, m, sp, use_cache=(k > 0)))
                            assert r.mode_used == m, (m, r.fallback_reason, r.fallback_detail)
                            res[m] = r
                            lat[m]["warm" if r.weights_cached else "cold"].append(r.total_ms)
                            if not r.weights_cached:
                                lat[m]["inference_cold"].append(r.inference_ms)
                    except NoRoute:
                        continue
                    for m in MODELS:
                        rows[sp][m].append(res[m].regret)
                    groups[sp].append(gid)
                    if sp == "seen":
                        dj = svc.route(RouteQuery(s, d, t, a, b, "gbdt", sp, algorithm="dijkstra"))
                        st = svc.route(RouteQuery(s, d, t, a, b, "gbdt", sp, algorithm="astar"))
                        exact["n"] += 1
                        exact["alt_eq_dijkstra"] += int(abs(dj.cost_s - res["gbdt"].cost_s) <= 1e-6 * max(1.0, dj.cost_s))
                        exact["alt_expanded"].append(res["gbdt"].expanded)
                        exact["dijkstra_expanded"].append(dj.expanded)
                        exact["astar_expanded"].append(st.expanded)
                        if res["gbdt"].weights_cached:
                            exact["alt_search_ms"].append(res["gbdt"].search_ms)
                            exact["dijkstra_search_ms"].append(dj.search_ms)
                        fault_pool.append((s, d, t, a, b, sp))
        log(f"mall {s} {sp}: {len(rows[sp]['gbdt'])} queries so far, {time.time() - t0:.0f}s")

# ---- C5: fallback under injected faults ----
rng = random.Random(0)
faults = {}
for fault, reason in (("error", "model_error"), ("nan", "invalid_output"), ("timeout", "timeout")):
    ok = 0
    errors = 0
    for s, d, t, a, b, sp in rng.sample(fault_pool, args.faults):
        try:
            r = svc.route(RouteQuery(s, d, t, a, b, "gbdt", sp, inject_fault=fault))
            c = svc.route(RouteQuery(s, d, t, a, b, "classic", sp))
            ok += int(r.mode_used == "classic" and r.fallback_reason == reason and r.path == c.path)
        except Exception:  # noqa: BLE001
            errors += 1
    faults[fault] = {"n": args.faults, "ok": ok, "errors": errors}
    log(f"fault {fault}: {ok}/{args.faults} correct fallbacks, {errors} errors")


# ---- summary ----
def ci(x, g):
    m, lo, hi = bootstrap_by_group(np.asarray(x, dtype=np.float64), np.asarray(g))
    return {"mean": m, "lo": lo, "hi": hi}


summary = {"config": vars(args) | {"malls_used": malls, "budget_ms": svc.budget_ms, "cpu": cpu_name()},
           "regret": {}, "diff": {}, "latency_ms": {}, "exact": {}, "faults": faults}
for sp in rows:
    g = groups[sp]
    summary["regret"][sp] = {m: ci(rows[sp][m], g) | {
        "share_gt_1pct": float(np.mean(np.asarray(rows[sp][m]) > 0.01)),
        "n": len(rows[sp][m])} for m in MODELS}
    a = {m: np.asarray(rows[sp][m]) for m in MODELS}
    summary["diff"][sp] = {
        "gbdt-classic": ci(a["gbdt"] - a["classic"], g), "gbdt-table": ci(a["gbdt"] - a["table"], g),
        "gnn-gbdt": ci(a["gnn"] - a["gbdt"], g), "gnn-classic": ci(a["gnn"] - a["classic"], g),
    }
for m in MODELS:
    summary["latency_ms"][m] = {
        k: {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))} for k, v in lat[m].items() if v}
summary["exact"] = {
    "alt_eq_dijkstra_share": exact["alt_eq_dijkstra"] / max(1, exact["n"]), "n": exact["n"],
    **{f"median_{k}": float(np.median(v)) for k, v in exact.items() if isinstance(v, list) and v},
    **{f"mean_{k}": float(np.mean(v)) for k, v in exact.items() if isinstance(v, list) and v},
}
c = summary
crit = {
    "C1_seen": c["diff"]["seen"]["gbdt-classic"]["hi"] < 0 and c["diff"]["seen"]["gbdt-table"]["hi"] < 0,
    "C1_unseen": c["diff"]["unseen"]["gbdt-classic"]["hi"] < 0 and c["diff"]["unseen"]["gbdt-table"]["hi"] < 0,
    "C3": all(c["latency_ms"][m]["cold"]["p95"] < 100 for m in ("gbdt", "gnn"))
          and all(c["latency_ms"][m]["warm"]["p95"] < 10 for m in ("gbdt", "gnn")),
    "C4": c["exact"]["alt_eq_dijkstra_share"] == 1.0
          and c["exact"]["median_alt_expanded"] < c["exact"]["median_dijkstra_expanded"],
    "C5": all(f["ok"] == f["n"] and f["errors"] == 0 for f in faults.values()),
}
summary["criteria"] = crit
(out_dir / "bench_e2e.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

for sp in rows:
    log(f"\nregret, test_{sp} (mean %, 95% CI by mall-day; share of queries > 1%)")
    for m in MODELS:
        r = c["regret"][sp][m]
        log(f"  {m:8s} {100 * r['mean']:.3f} [{100 * r['lo']:.3f}, {100 * r['hi']:.3f}]  >1%: {100 * r['share_gt_1pct']:.1f}%  n={r['n']}")
    for k, v in c["diff"][sp].items():
        log(f"  diff {k:12s} {100 * v['mean']:+.3f} pp [{100 * v['lo']:+.3f}, {100 * v['hi']:+.3f}]")
log("\nlatency, ms (median / p95)")
for m in MODELS:
    log("  " + m.ljust(8) + "  ".join(f"{k}: {v['median']:.2f} / {v['p95']:.2f} (n={v['n']})" for k, v in c["latency_ms"][m].items()))
log(f"\nexactness: ALT == Dijkstra in {100 * c['exact']['alt_eq_dijkstra_share']:.2f}% of {c['exact']['n']} queries; "
    f"median expanded ALT {c['exact']['median_alt_expanded']:.0f}, A* {c['exact']['median_astar_expanded']:.0f}, "
    f"Dijkstra {c['exact']['median_dijkstra_expanded']:.0f}; search ms (warm) ALT {c['exact']['median_alt_search_ms']:.2f}, "
    f"Dijkstra {c['exact']['median_dijkstra_search_ms']:.2f}")
log(f"\ncriteria: {crit}\ntotal {time.time() - t0:.0f}s")
