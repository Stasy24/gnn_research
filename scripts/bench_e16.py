"""E16: replication of E01 with several graph seeds and CIs, plus mall graphs with time weights (RESEARCH_LOG E16).

Usage (from backend/): PYTHONPATH=. uv run python scripts/bench_e16.py [--seeds 5] [--queries 100]
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from app.routing.dynamic import Day, sample_day, simulate_day
from app.routing.features import free_flow_time
from app.routing.mall import generate_mall
from app.routing.scenarios import CLOSED_COST, SPEED
from app.routing.search import ALT, astar, euclid_heuristic
from app.routing.synth import grid_graph

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--queries", type=int, default=100)
ap.add_argument("--grid-sides", type=int, nargs="+", default=[10, 30, 100])
ap.add_argument("--mall-sizes", type=float, nargs="+", default=[1, 2, 4])
ap.add_argument("--landmarks", type=int, default=8)
ap.add_argument("--step", type=int, default=108, help="5-min step of the day for mall weights (108 = 19:00)")
ap.add_argument("--out", default="results/e16")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
PERF = time.perf_counter


def run_graph(g, methods, pairs):
    """{method: {'exp': [...], 'ms': [...]}} and the number of queries whose cost differs from Dijkstra."""
    res = {m: {"exp": [], "ms": []} for m in methods}
    mismatch = 0
    for a, b in pairs:
        ref = None
        for m, hf in methods.items():
            t = PERF()
            r = astar(g, a, b, hf(b) if hf else None)
            res[m]["ms"].append((PERF() - t) * 1e3)
            res[m]["exp"].append(r.expanded)
            if ref is None:
                ref = r.cost
            elif abs(r.cost - ref) > 1e-6 * max(1.0, ref):
                mismatch += 1
    return res, mismatch


def ratio_ci(per_graph_a, per_graph_b, n_boot=2000, seed=0):
    """Ratio of mean expanded nodes a / b over graphs, 95% CI by resampling graphs."""
    a, b = np.asarray(per_graph_a), np.asarray(per_graph_b)
    rng = np.random.default_rng(seed)
    boots = [a[i].sum() / b[i].sum() for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return {"ratio": float(a.sum() / b.sum()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "min": float((a / b).min()), "max": float((a / b).max())}


results = {"grid": {}, "mall": {}, "config": vars(args)}
t_all = PERF()

for side in args.grid_sides:
    per = {}
    nodes, prep, mism = [], [], 0
    for s in range(args.seeds):
        g = grid_graph(side, side, drop=0.1, seed=s)
        t = PERF()
        alt = ALT.farthest(g, args.landmarks)
        prep.append((PERF() - t) * 1e3)
        rng = random.Random(1000 + s)
        pairs = [(rng.randrange(g.n), rng.randrange(g.n)) for _ in range(args.queries)]
        methods = {"dijkstra": None, "astar_euclid": lambda b, g=g: euclid_heuristic(g, b), "alt_exact": alt.heuristic}
        r, mm = run_graph(g, methods, pairs)
        mism += mm
        nodes.append(g.n)
        for m, v in r.items():
            per.setdefault(m, {"exp": [], "ms": []})
            per[m]["exp"].append(float(np.mean(v["exp"])))
            per[m]["ms"].append(float(np.mean(v["ms"])))
    results["grid"][side] = {
        "nodes": float(np.mean(nodes)), "alt_prep_ms": float(np.mean(prep)), "mismatch": mism,
        "per_graph": per,
        "alt_vs_astar": ratio_ci(per["alt_exact"]["exp"], per["astar_euclid"]["exp"]),
        "alt_vs_dijkstra": ratio_ci(per["alt_exact"]["exp"], per["dijkstra"]["exp"]),
        "astar_vs_dijkstra": ratio_ci(per["astar_euclid"]["exp"], per["dijkstra"]["exp"]),
    }
    print(f"grid {side}x{side}: {np.mean(nodes):.0f} nodes, mismatch {mism}, {PERF() - t_all:.0f}s", flush=True)

for size in args.mall_sizes:
    per = {}
    nodes, prep_exact, prep_ff, mism = [], [], [], 0
    for s in range(args.seeds):
        m = generate_mall(s, floors=4, size=size)
        ft = free_flow_time(m).astype(np.float64)
        day = sample_day(m, s)
        run = simulate_day(m, day, s)
        w = run.times_clean[args.step].astype(np.float64)
        w = np.maximum(w, ft)  # float32 rounding: keep times >= free flow (the admissibility premise)
        w[run.closed[args.step]] = CLOSED_COST
        g = m.graph.with_edge_costs(w.tolist())
        gff = m.graph.with_edge_costs(ft.tolist())
        t = PERF()
        alt_exact = ALT.farthest(g, args.landmarks)
        prep_exact.append((PERF() - t) * 1e3)
        t = PERF()
        alt_ff = ALT.farthest(gff, args.landmarks)
        prep_ff.append((PERF() - t) * 1e3)
        closed_nodes = {v for v in range(g.n) if g.adj[v] and all(c >= CLOSED_COST for _, c in g.adj[v])}
        alive = [v for v in range(g.n) if v not in closed_nodes]
        rng = random.Random(2000 + s)
        pairs = []
        while len(pairs) < args.queries:
            a, b = rng.choice(alive), rng.choice(alive)
            if a != b:
                pairs.append((a, b))
        scale = 1.0 / max(SPEED.values())
        methods = {"dijkstra": None, "astar_euclid": lambda b, g=g: euclid_heuristic(g, b, scale),
                   "alt_ff": alt_ff.heuristic, "alt_exact": alt_exact.heuristic}
        r, mm = run_graph(g, methods, pairs)
        mism += mm
        nodes.append(g.n)
        for k, v in r.items():
            per.setdefault(k, {"exp": [], "ms": []})
            per[k]["exp"].append(float(np.mean(v["exp"])))
            per[k]["ms"].append(float(np.mean(v["ms"])))
    results["mall"][size] = {
        "nodes": float(np.mean(nodes)), "alt_exact_prep_ms": float(np.mean(prep_exact)),
        "alt_ff_prep_ms": float(np.mean(prep_ff)), "mismatch": mism, "per_graph": per,
        "altff_vs_astar": ratio_ci(per["alt_ff"]["exp"], per["astar_euclid"]["exp"]),
        "altff_vs_altexact": ratio_ci(per["alt_ff"]["exp"], per["alt_exact"]["exp"]),
        "altff_vs_dijkstra": ratio_ci(per["alt_ff"]["exp"], per["dijkstra"]["exp"]),
        "astar_vs_dijkstra": ratio_ci(per["astar_euclid"]["exp"], per["dijkstra"]["exp"]),
    }
    print(f"mall size {size}: {np.mean(nodes):.0f} nodes, mismatch {mism}, {PERF() - t_all:.0f}s", flush=True)

big = [s for s in args.grid_sides if s >= 30]
crit = {
    "R1": all(results["grid"][s]["alt_vs_astar"]["hi"] < 1 for s in big),
    "R2": all(results["mall"][z]["altff_vs_astar"]["hi"] < 1 for z in args.mall_sizes),
    "R3": all(v["mismatch"] == 0 for part in ("grid", "mall") for v in results[part].values() if isinstance(v, dict) and "mismatch" in v),
}
results["criteria"] = crit
(out / "bench_e16.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

lines = ["", "GRID (weights = length)", f"{'nodes':>7} | {'Dijkstra':>9} {'A*-eucl':>9} {'ALT':>9} | ALT/A* [95% CI]        | ms: Dij / A* / ALT | ALT prep ms"]
for side, r in results["grid"].items():
    p = r["per_graph"]
    q = r["alt_vs_astar"]
    lines.append(f"{r['nodes']:7.0f} | {np.mean(p['dijkstra']['exp']):9.0f} {np.mean(p['astar_euclid']['exp']):9.0f} {np.mean(p['alt_exact']['exp']):9.0f} | "
                 f"{q['ratio']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}] | {np.mean(p['dijkstra']['ms']):.2f} / {np.mean(p['astar_euclid']['ms']):.2f} / {np.mean(p['alt_exact']['ms']):.2f} | {r['alt_prep_ms']:.0f}")
lines += ["", "MALL (weights = simulated time at 19:00, 4 floors)",
          f"{'nodes':>7} | {'Dijkstra':>9} {'A*-eucl':>9} {'ALT-ff':>9} {'ALT-ex':>9} | ALT-ff/A* [95% CI]     | ALT-ff/ALT-ex          | ms: Dij / A* / ALT-ff / ALT-ex"]
for size, r in results["mall"].items():
    p = r["per_graph"]
    q, e = r["altff_vs_astar"], r["altff_vs_altexact"]
    lines.append(f"{r['nodes']:7.0f} | {np.mean(p['dijkstra']['exp']):9.0f} {np.mean(p['astar_euclid']['exp']):9.0f} {np.mean(p['alt_ff']['exp']):9.0f} {np.mean(p['alt_exact']['exp']):9.0f} | "
                 f"{q['ratio']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}] | {e['ratio']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}] | "
                 + " / ".join(f"{np.mean(p[k]['ms']):.2f}" for k in ("dijkstra", "astar_euclid", "alt_ff", "alt_exact")))
lines.append(f"\ncriteria: {crit}; total {PERF() - t_all:.0f}s")
text = "\n".join(lines)
print(text)
(out / "bench_e16.log").write_text(text, encoding="utf-8")
