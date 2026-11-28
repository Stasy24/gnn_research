"""Experiment: A* heuristics on time-weighted mall graphs.

Weights = the simulator's edge times of the sample (so this isolates the heuristic from the weight model);
closed edges are removed from the search graph. Compared: Dijkstra, scaled Euclid, ALT (8 landmarks, recomputed
for every snapshot because weights change with hour/scenario), learned heuristic (certified, certified + Euclid,
and uncertified/scaled variants for the Pareto front). Reported: expanded nodes, deviation from the optimum,
setup time per snapshot and time per query (inference included), amortised time for Q queries per snapshot.
"""
import argparse
import json
import time

import numpy as np
import torch

from app.routing.dataset import build_dataset, query_pairs
from app.routing.evaluation import bootstrap_by_group
from app.routing.heuristic import HeuristicModel, euclid_scale, h_array
from app.routing.search import ALT, astar

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--every", type=int, default=8, help="use every k-th test sample")
ap.add_argument("--queries", type=int, default=20)
ap.add_argument("--out", default="results/bench_heuristic.json")
args = ap.parse_args()
torch.set_num_threads(1)  # tiny network: single thread keeps timing comparable with the pure-Python search

SPLITS = ("test_seen", "test_unseen")
PERF = time.perf_counter
rec = {sp: {} for sp in SPLITS}  # split -> method -> lists
t0 = time.time()


def slot(sp, method):
    return rec[sp].setdefault(method, {"exp": [], "dev": [], "q": [], "setup": [], "grp": [], "tight": [], "sgrp": []})


def add(sp, method, seed, mall, exp, dev, qms, setup_ms, tight):
    d = slot(sp, method)
    d["exp"].append(exp); d["dev"].append(dev); d["q"].append(qms); d["grp"].append(seed * 1000 + mall)
    d["tight"].append(tight)


def add_setup(sp, method, seed, mall, ms):
    d = slot(sp, method)
    d["setup"].append(ms); d["sgrp"].append(seed * 1000 + mall)


for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    model = HeuristicModel(seed=seed, mu=10.0, mu_max=2.0).fit(ds, epochs=args.epochs)
    print(f"seed {seed}: heuristic trained, best val {model.best_val:.4f}, {time.time() - t0:.0f}s", flush=True)
    alphas = []
    for sp in SPLITS:
        for k, s in enumerate(ds.splits[sp]):
            if k % args.every:
                continue
            # ---- setup per snapshot ----
            ts = PERF()
            g, Z, costs, alpha = model.embed(ds, s, s.y)
            setup_learned = (PERF() - ts) * 1e3
            alphas.append(float(alpha.mean()))
            ts = PERF()
            kappa = euclid_scale(g, costs)
            setup_euclid = (PERF() - ts) * 1e3
            alive = [v for v in range(g.n) if g.adj[v]]
            ts = PERF()
            alt = ALT.farthest(g, 8, seed_node=alive[0])
            setup_alt = (PERF() - ts) * 1e3
            coords = np.array(g.coords)
            closed_nodes = frozenset(v for v in range(g.n) if not g.adj[v])
            pairs = query_pairs(ds.malls[s.mall_idx].mall, closed_nodes, args.queries, seed=k)

            def eu_arr(t):
                return kappa * np.linalg.norm(coords - coords[t], axis=1)

            methods = {  # name -> (setup_ms, function t -> h array or None)
                "dijkstra": (0.0, lambda t: None),
                "euclid": (setup_euclid, lambda t: eu_arr(t)),
                "alt8": (setup_alt, None),  # handled separately: callable heuristic
                "learned_cert": (setup_learned, lambda t: h_array(Z, t, alpha)),
                "learned_cert+euclid": (setup_learned + setup_euclid, lambda t: np.maximum(h_array(Z, t, alpha), eu_arr(t))),
            }
            for c in (1.0, 1.25, 1.5, 2.0):
                methods[f"learned_raw_x{c}"] = (setup_learned, lambda t, c=c: c * h_array(Z, t, 1.0))
            for c in (1.25, 1.5, 2.0):
                methods[f"euclid_x{c}"] = (setup_euclid, lambda t, c=c: c * eu_arr(t))
            for name, (su, _) in methods.items():
                add_setup(sp, name, seed, s.mall_idx, su)
            for a, b in pairs:
                opt = astar(g, a, b, None)
                for name, (su, fn) in methods.items():
                    tq = PERF()
                    if name == "alt8":
                        h = alt.heuristic(b)
                        r = astar(g, a, b, h)
                        tight = h(a) / opt.cost if opt.cost > 0 else 1.0
                    elif name == "dijkstra":
                        r = astar(g, a, b, None)
                        tight = 0.0
                    else:
                        harr = fn(b).tolist()
                        r = astar(g, a, b, lambda v: harr[v])
                        tight = harr[a] / opt.cost if opt.cost > 0 else 1.0
                    qms = (PERF() - tq) * 1e3
                    add(sp, name, seed, s.mall_idx, r.expanded, r.cost / opt.cost - 1.0, qms, su, tight)
            # ALT x c and (alt8) variants need the callable heuristic scaled
            for c in (1.25, 1.5, 2.0):
                name = f"alt8_x{c}"
                add_setup(sp, name, seed, s.mall_idx, setup_alt)
                for a, b in pairs:
                    opt = astar(g, a, b, None)
                    h0 = alt.heuristic(b)
                    tq = PERF()
                    r = astar(g, a, b, lambda v: c * h0(v))
                    add(sp, name, seed, s.mall_idx, r.expanded, r.cost / opt.cost - 1.0, (PERF() - tq) * 1e3, setup_alt, c * h0(a) / opt.cost)
    print(f"seed {seed}: evaluated, mean alpha {np.mean(alphas):.3f}, alpha<1 in {np.mean(np.array(alphas) < 0.999) * 100:.0f}% of snapshots, {time.time() - t0:.0f}s", flush=True)

out = {}
Q = args.queries
for sp in SPLITS:
    print(f"\n== {sp} ==")
    print(f"{'method':22s} {'expanded [95% CI]':24s} {'deviation, % (mean / worst)':26s} {'h(s)/d':>7s} {'setup ms':>9s} {'query ms':>9s} {'ms/query @Q=%d' % Q:>14s}")
    out[sp] = {}
    for name, d in rec[sp].items():
        grp = np.array(d["grp"])
        e = bootstrap_by_group(np.array(d["exp"], dtype=float), grp)
        dev = np.array(d["dev"]) * 100
        q = float(np.mean(d["q"]))
        su = float(np.mean(d["setup"]))
        tight = float(np.mean(d["tight"]))
        print(f"{name:22s} {e[0]:7.1f} [{e[1]:6.1f},{e[2]:6.1f}]   {dev.mean():8.3f} / {dev.max():7.2f}      {tight:7.3f} {su:9.2f} {q:9.3f} {q + su / Q:14.3f}")
        out[sp][name] = {
            "expanded": e, "dev_mean_pct": float(dev.mean()), "dev_max_pct": float(dev.max()),
            "frac_suboptimal": float((np.array(d["dev"]) > 1e-9).mean()), "tightness": tight,
            "setup_ms": su, "query_ms": q, "amortised_ms": q + su / Q,
        }
json.dump(out, open(args.out, "w"), indent=1)
