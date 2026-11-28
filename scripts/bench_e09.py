"""E09: is there a niche for the learned heuristic? (RESEARCH_LOG.md, E09)

Fair ALT variants (landmarks chosen ONCE per mall on free-flow times; only the distances are recomputed):
  alt_recompute : 8 SSSP on the snapshot weights every snapshot (exact, strongest, costs setup per snapshot)
  alt_static    : landmark distances computed once per mall on free-flow weights; per snapshot only a scale
                  beta = min(1, min_e w_e / w_free_e) over open edges, h = beta * ALT_free (admissible, consistent)
Hybrids: max(ALT variant, learned certified). Paired differences use the same queries for every method.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from app.routing.dataset import build_dataset, query_pairs
from app.routing.evaluation import bootstrap_by_group
from app.routing.heuristic import HeuristicModel, euclid_scale, h_array, open_graph
from app.routing.search import ALT, astar, sssp
from app.routing.graph import Graph

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--queries", type=int, default=20)
ap.add_argument("--out", default="results/bench_e09.json")
args = ap.parse_args()
torch.set_num_threads(1)
PERF, Q = time.perf_counter, args.queries
SPLITS = ("test_seen", "test_unseen")
METHODS = ["dijkstra", "euclid", "alt_recompute", "alt_static", "learned_cert", "hybrid_recompute", "hybrid_static"]
rec = {sp: {m: {"exp": [], "q": [], "grp": [], "setup": []} for m in METHODS} for sp in SPLITS}
mall_once = {}  # mall-level, one-off precomputation times (ms) for alt_static
t0 = time.time()


def alt_arrays(g, landmarks):
    return np.array([sssp(g, l) for l in landmarks])


def alt_h(D, t):
    """max over landmarks of |d(l,t) - d(l,v)|; pairs where either distance is infinite (unreachable) contribute 0.

    (An earlier version let inf - inf = NaN through when a landmark fell into a closed region; the exactness
    assertion in the query loop caught it.)"""
    dt = D[:, t : t + 1]
    ok = np.isfinite(D) & np.isfinite(dt)
    return np.where(ok, np.abs(np.where(ok, D, 0.0) - np.where(ok, dt, 0.0)), 0.0).max(axis=0)


for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    path = f"results/heur_seed{seed}.pt"
    if os.path.exists(path):
        model = HeuristicModel.load(path)
    else:
        model = HeuristicModel(seed=seed, mu=10.0, mu_max=2.0).fit(ds, epochs=args.epochs)
        model.save(path)
    print(f"seed {seed}: model ready {time.time() - t0:.0f}s", flush=True)
    free_cache = {}
    for sp in SPLITS:
        for k, s in enumerate(ds.splits[sp]):
            if k % args.every:
                continue
            md = ds.malls[s.mall_idx]
            # ---- mall-level, once: landmarks + free-flow distances ----
            key = (seed, s.mall_idx)
            if key not in free_cache:
                ts = PERF()
                g_free = Graph(md.mall.graph.coords, [[] for _ in range(md.mall.graph.n)], list(md.mall.graph.edges))
                for (u, v, _), c in zip(g_free.edges, md.free_time):
                    g_free.adj[u].append((v, float(c))); g_free.adj[v].append((u, float(c)))
                lms = ALT.farthest(g_free, 8, seed_node=0).landmarks
                D_free = alt_arrays(g_free, lms)
                free_cache[key] = (lms, D_free)
                mall_once[key] = (PERF() - ts) * 1e3
            lms, D_free = free_cache[key]
            g, costs, keep = open_graph(md, s.y, s.closed)
            coords = np.array(g.coords)
            alive = [v for v in range(g.n) if g.adj[v]]
            # ---- per-snapshot setup ----
            ts = PERF(); gg, Z, _, alpha = model.embed(ds, s, s.y); su_learned = (PERF() - ts) * 1e3
            ts = PERF(); kappa = euclid_scale(g, costs); su_euclid = (PERF() - ts) * 1e3
            ts = PERF(); D_rec = alt_arrays(g, lms); su_rec = (PERF() - ts) * 1e3
            ts = PERF(); beta = min(1.0, float((costs / md.free_time[keep]).min())); su_static = (PERF() - ts) * 1e3
            setups = {"dijkstra": 0.0, "euclid": su_euclid, "alt_recompute": su_rec, "alt_static": su_static,
                      "learned_cert": su_learned, "hybrid_recompute": su_learned + su_rec, "hybrid_static": su_learned + su_static}
            closed_nodes = frozenset(v for v in range(g.n) if not g.adj[v])
            pairs = query_pairs(md.mall, closed_nodes, args.queries, seed=k)

            def hfun(name, t):
                if name == "euclid":
                    return kappa * np.linalg.norm(coords - coords[t], axis=1)
                if name == "alt_recompute":
                    return alt_h(D_rec, t)
                if name == "alt_static":
                    return beta * alt_h(D_free, t)
                lrn = h_array(Z, t, alpha)
                if name == "learned_cert":
                    return lrn
                if name == "hybrid_recompute":
                    return np.maximum(lrn, alt_h(D_rec, t))
                if name == "hybrid_static":
                    return np.maximum(lrn, beta * alt_h(D_free, t))

            for a, b in pairs:
                opt = None
                for name in METHODS:
                    tq = PERF()
                    if name == "dijkstra":
                        r = astar(g, a, b, None)
                        opt = r.cost
                    else:
                        harr = hfun(name, b).tolist()
                        r = astar(g, a, b, lambda v: harr[v])
                    qms = (PERF() - tq) * 1e3
                    assert abs(r.cost - opt) < 1e-6 * max(1.0, opt), (name, r.cost, opt)  # all variants must be exact
                    d = rec[sp][name]
                    d["exp"].append(r.expanded); d["q"].append(qms); d["grp"].append(seed * 1000 + s.mall_idx)
                    d["setup"].append(setups[name] if len(d["exp"]) % 1 == 0 else 0)
    print(f"seed {seed} evaluated {time.time() - t0:.0f}s", flush=True)

out = {"mall_once_ms_mean": float(np.mean(list(mall_once.values())))}
print(f"\none-off per mall (alt_static: landmarks + free-flow distances): {out['mall_once_ms_mean']:.1f} ms")
for sp in SPLITS:
    grp = np.array(rec[sp]["dijkstra"]["grp"])
    print(f"\n== {sp} ==")
    print(f"{'method':18s} {'expanded [95% CI]':24s} {'setup ms':>9s} {'query ms':>9s} {'ms/q @Q=1':>10s} {'@Q=20':>7s} {'@Q=100':>7s}")
    out[sp] = {}
    for m in METHODS:
        d = rec[sp][m]
        e = bootstrap_by_group(np.array(d["exp"], float), grp)
        su, q = float(np.mean(d["setup"])), float(np.mean(d["q"]))
        # setup was logged once per query row; mean over rows equals mean over snapshots
        print(f"{m:18s} {e[0]:7.1f} [{e[1]:6.1f},{e[2]:6.1f}]   {su:9.2f} {q:9.3f} {q + su:10.3f} {q + su / 20:7.3f} {q + su / 100:7.3f}")
        out[sp][m] = {"expanded": e, "setup_ms": su, "query_ms": q}
    print("paired differences in expanded nodes (A - B), negative = A better, 95% CI by mall")
    for a, b in [("hybrid_recompute", "alt_recompute"), ("hybrid_static", "alt_static"), ("learned_cert", "alt_static"), ("alt_static", "alt_recompute"), ("hybrid_static", "alt_recompute")]:
        diff = np.array(rec[sp][a]["exp"], float) - np.array(rec[sp][b]["exp"], float)
        r = bootstrap_by_group(diff, grp)
        print(f"  {a} - {b}: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
        out[sp][f"{a} - {b}"] = r
json.dump(out, open(args.out, "w"), indent=1)
