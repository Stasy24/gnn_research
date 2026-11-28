"""E11: how sensitive is the chosen route to errors in edge weights? (see RESEARCH_LOG E11 for hypotheses/criteria)

Truth = noiseless simulator times. Predictors: free flow, table, GBDTs, oracle, and synthetic lognormal
perturbations of the truth (error -> regret curve).
"""
import argparse
import json
import random
import time
import zlib

import numpy as np

from app.routing.baselines import GBDT, TypeHourTable
from app.routing.dataset import build_dataset, query_pairs, sample_table, tabular
from app.routing.evaluation import bootstrap_by_group
from app.routing.scenarios import CLOSED_COST, build_scenario, simulate
from app.routing.search import dijkstra
from app.routing.sensors import FeatureModel

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--every", type=int, default=6)
ap.add_argument("--pairs", type=int, default=40)
ap.add_argument("--gap-every", type=int, default=4, help="compute detour gaps on every n-th used sample")
ap.add_argument("--out", default="results/bench_sensitivity.json")
args = ap.parse_args()

SIGMAS = (0.1, 0.25, 0.5, 1.0)
SPLITS = ("test_seen", "test_unseen")


class TableModel(FeatureModel):
    def table(self, ds, s):
        return sample_table(ds.malls[s.mall_idx], s)

    def fit(self, ds, split="train"):
        X, y, ft = tabular(ds, split)
        self.base.fit(X, y, ft)
        return self


def path_cost(path, true, eid):
    return sum(true[eid[(a, b)]] for a, b in zip(path, path[1:]))


recs = []  # one dict per (query): arrays filled per model
gaps = []  # (group, stratum, gap or inf)
err_acc = {}  # model -> [sum |ln pred/clean|, sum |pred-clean|, count]
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    models = {
        "table": TableModel(TypeHourTable(), "table", None, False),
        "gbdt_static": FeatureModel(GBDT(seed=seed), "gbdt_static", None, False),
        "gbdt_events(known)": FeatureModel(GBDT(seed=seed), "gbdt_events", None, True),
        "gbdt_sensors_10%": FeatureModel(GBDT(seed=seed), "gbdt_sensors_10", 0.10, False),
    }
    for m in models.values():
        m.fit(ds)
    print(f"seed {seed} fitted, {time.time() - t0:.0f}s", flush=True)
    for sp in SPLITS:
        used = 0
        for k, s in enumerate(ds.splits[sp]):
            if k % args.every:
                continue
            md = ds.malls[s.mall_idx]
            mall, g = md.mall, md.mall.graph
            clean = np.array(simulate(mall, build_scenario(mall, s.scenario, s.variant), s.hour).times)
            opn = ~s.closed
            preds = {"free_flow": md.free_time.astype(np.float64).copy(), "oracle": clean.copy()}
            for name, m in models.items():
                preds[name] = m.predict_sample(ds, s).astype(np.float64)
            rng = np.random.default_rng(zlib.crc32(f"pert/{seed}/{sp}/{k}".encode()))
            for sg in SIGMAS:
                preds[f"noise_{sg}"] = clean * np.exp(rng.normal(0.0, sg, len(clean)))
            for name, p in preds.items():
                p[s.closed] = CLOSED_COST
                e = err_acc.setdefault(name, [0.0, 0.0, 0])
                e[0] += float(np.abs(np.log(p[opn] / clean[opn])).sum())
                e[1] += float(np.abs(p[opn] - clean[opn]).sum())
                e[2] += int(opn.sum())
            closed_nodes = frozenset(
                v for v in range(g.n)
                if g.adj[v] and all(s.closed[i] for i, (a, b, _) in enumerate(g.edges) if v in (a, b))
            )
            pairs = query_pairs(mall, closed_nodes, args.pairs, seed=random.Random(f"{seed}/{sp}/{k}").randrange(10**9))
            tl = clean.tolist()
            gt = g.with_edge_costs(tl)
            gp = {n: g.with_edge_costs(p.tolist()) for n, p in preds.items()}
            eid = {}
            for i, (u, v, _) in enumerate(g.edges):
                eid[(u, v)] = eid[(v, u)] = i
            used += 1
            do_gap = used % args.gap_every == 0
            for qi, (a, b) in enumerate(pairs):
                opt = dijkstra(gt, a, b)
                if opt.cost >= CLOSED_COST:
                    continue
                row = {"group": seed * 1000 + s.mall_idx, "split": sp, "scen": s.scenario,
                       "stratum": "same_floor" if mall.node_floor[a] == mall.node_floor[b] else "cross_floor",
                       "hops": len(opt.path) - 1, "reg": {}}
                for name, graph in gp.items():
                    pth = dijkstra(graph, a, b).path
                    row["reg"][name] = path_cost(pth, tl, eid) / opt.cost - 1.0
                recs.append(row)
                if do_gap and qi < 8:
                    best = np.inf
                    for u, v in zip(opt.path, opt.path[1:]):
                        c2 = list(tl)
                        c2[eid[(u, v)]] = CLOSED_COST
                        r = dijkstra(g.with_edge_costs(c2), a, b)
                        if r.cost < CLOSED_COST:
                            best = min(best, r.cost / opt.cost - 1.0)
                    gaps.append((row["group"], row["stratum"], best))
    print(f"seed {seed} done, {time.time() - t0:.0f}s, queries so far {len(recs)}", flush=True)

names = list(recs[0]["reg"])
grp = np.array([r["group"] for r in recs])
strat = np.array([r["stratum"] for r in recs])
scen = np.array([r["scen"] for r in recs])
split = np.array([r["split"] for r in recs])
R = {n: np.array([r["reg"][n] for r in recs]) * 100 for n in names}
out = {"n_queries": len(recs)}


def ci(v, g):
    m, lo, hi = bootstrap_by_group(v, g)
    return m, lo, hi


print(f"\nqueries: {len(recs)}; same-floor share {np.mean(strat == 'same_floor') * 100:.1f}%; mean hops {np.mean([r['hops'] for r in recs]):.1f}")
print(f"\n{'predictor':20s} {'mean |ln p/c|':>13s} {'regret all %':>22s} {'same floor':>12s} {'cross floor':>12s} {'optimal share %':>16s}")
out["models"] = {}
for n in names:
    e = err_acc[n]
    a, c, o = R[n], R[n][strat == "same_floor"], R[n][strat == "cross_floor"]
    m, lo, hi = ci(a, grp)
    opt = float((R[n] < 1e-7).mean() * 100)
    print(f"{n:20s} {e[0] / e[2]:13.3f} {m:7.3f} [{lo:6.3f},{hi:6.3f}] {c.mean():12.3f} {o.mean():12.3f} {opt:16.1f}")
    out["models"][n] = {"mean_abs_log": e[0] / e[2], "mae_clean_s": e[1] / e[2], "regret_pct": [m, lo, hi],
                        "regret_same_floor": float(c.mean()), "regret_cross_floor": float(o.mean()), "optimal_share_pct": opt}

print("\nPaired differences of regret vs truth, % points (A - B, negative = A better), 95% CI by mall:")
out["paired"] = {}
for a_, b_ in [("free_flow", "table"), ("table", "gbdt_events(known)"), ("table", "gbdt_sensors_10%"),
               ("free_flow", "gbdt_sensors_10%"), ("free_flow", "oracle")]:
    d = R[a_] - R[b_]
    m, lo, hi = ci(d, grp)
    print(f"  {a_} - {b_}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out["paired"][f"{a_}-{b_}"] = [m, lo, hi]

print("\nFree-flow regret by scenario (%):")
out["free_flow_by_scenario"] = {}
for sc in sorted(set(scen)):
    mk = scen == sc
    v = R["free_flow"][mk]
    print(f"  {sc:16s} n={mk.sum():5d} regret {v.mean():.3f}  optimal share {(v < 1e-7).mean() * 100:5.1f}%  cross-floor share {(strat[mk] == 'cross_floor').mean() * 100:4.1f}%")
    out["free_flow_by_scenario"][sc] = {"n": int(mk.sum()), "regret": float(v.mean()), "optimal_pct": float((v < 1e-7).mean() * 100)}

gv = np.array([g[2] for g in gaps])
gs = np.array([g[1] for g in gaps])
print(f"\nDetour gap (best path avoiding any edge of the optimum), {len(gv)} queries:")
out["detour"] = {}
for st in ("same_floor", "cross_floor", "all"):
    v = gv if st == "all" else gv[gs == st]
    fin = v[np.isfinite(v)]
    r = {"n": int(len(v)), "no_alternative_pct": float((~np.isfinite(v)).mean() * 100),
         "gap_lt_1pct": float((v < 0.01).mean() * 100), "gap_lt_5pct": float((v < 0.05).mean() * 100),
         "median_gap_pct": float(np.median(fin) * 100) if len(fin) else None}
    print(f"  {st:12s} n={r['n']:4d}  no alternative {r['no_alternative_pct']:5.1f}%  gap<1% {r['gap_lt_1pct']:5.1f}%  gap<5% {r['gap_lt_5pct']:5.1f}%  median gap {r['median_gap_pct']}")
    out["detour"][st] = r
json.dump(out, open(args.out, "w"), indent=1)
