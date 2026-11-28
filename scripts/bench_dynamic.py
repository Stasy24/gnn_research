"""E13 stage 2: forecasting edge times on the dynamic simulator; gate P1 (is there anything to improve?).

Models: type x hour table, persistence (nowcast reused for every horizon), persist_true (true current times),
GBDT with lagged sparse-sensor features and the horizon, oracle. Truth = noiseless simulator times at t+h.
Criteria are fixed in RESEARCH_LOG E13 (incl. the stage-2 clarifications). GNN is not trained here.
"""
import argparse
import json
import random
import time

import numpy as np

from app.routing.dataset import query_pairs
from app.routing.dyn_dataset import HORIZONS, ORIGINS, build_dyn_dataset, origin_block, target, train_rows
from app.routing.evaluation import bootstrap_by_group
from app.routing.forecast import GBDTForecast, TableForecast
from app.routing.scenarios import CLOSED_COST
from app.routing.search import dijkstra

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--days-train", type=int, default=5)
ap.add_argument("--days-test", type=int, default=4)
ap.add_argument("--pairs", type=int, default=15)
ap.add_argument("--max-iter", type=int, default=300)
ap.add_argument("--out", default="results/bench_dynamic.json")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
MODELS = ("table", "persistence", "persist_true", "gbdt_lags", "oracle")
H_MIN = {h: 5 * h for h in HORIZONS}


def path_cost(path, true, eid):
    return sum(true[eid[(a, b)]] for a, b in zip(path, path[1:]))


def new_acc():
    return {"hot": {m: [] for m in MODELS}, "aff": {m: [] for m in MODELS}, "ghot": [], "gaff": [],
            "reg": {m: [] for m in MODELS}, "greg": []}


acc = {sp: {h: new_acc() for h in HORIZONS} for sp in SPLITS}
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dyn_dataset(args.malls, args.days_train, args.days_test, seed)
    X, y, ft = train_rows(ds)
    print(f"seed {seed}: {len(y)} train rows, built in {time.time() - t0:.0f}s", flush=True)
    ns = ds.n_static
    table = TableForecast(ns).fit(X, y, ft)
    lags = GBDTForecast(seed, args.max_iter).fit(X, y, ft)
    h0 = X[:, ns] == 0
    now = GBDTForecast(seed, args.max_iter).fit(X[h0], y[h0], ft[h0])
    del X, y, ft
    print(f"seed {seed} fitted, {time.time() - t0:.0f}s", flush=True)
    for sp in SPLITS:
        for day in ds.splits[sp]:
            md = ds.malls[day.mall_idx]
            g = md.mall.graph
            gid = seed * 1000 + day.mall_idx
            eid = {}
            for i, (u, v, _) in enumerate(g.edges):
                eid[(u, v)] = eid[(v, u)] = i
            for oi, t in enumerate(ORIGINS):
                blocks = {h: origin_block(ds, day, t, h) for h in HORIZONS}
                now_pred = now.predict(blocks[0], md.free_time)
                # edges closed at t carry CLOSED_COST; they may reopen by t+h, so use free flow for them
                cur_true = np.where(day.run.closed[t], md.free_time, day.run.times_clean[t]).astype(np.float64)
                pairs = None
                for h in HORIZONS:
                    _, clean, cl, hot, aff = target(ds, day, t, h)
                    preds = {
                        "table": table.predict(blocks[h], md.free_time),
                        "persistence": now_pred.copy(),
                        "persist_true": cur_true.copy(),
                        "gbdt_lags": lags.predict(blocks[h], md.free_time),
                        "oracle": clean.copy(),
                    }
                    a = acc[sp][h]
                    for m, p in preds.items():
                        a["hot"][m].append(np.abs(p - clean)[hot])
                        a["aff"][m].append(np.abs(p - clean)[aff])
                    a["ghot"].append(np.full(int(hot.sum()), gid))
                    a["gaff"].append(np.full(int(aff.sum()), gid))
                    if oi % 2:
                        continue
                    if pairs is None:
                        pairs = query_pairs(md.mall, frozenset(), args.pairs, seed=random.Random(f"{seed}/{sp}/{day.day_id}/{day.mall_idx}/{t}").randrange(10**9))
                    tl = clean.tolist()
                    gt = g.with_edge_costs(tl)
                    gp = {}
                    for m, p in preds.items():
                        if m != "oracle":
                            q = p.copy()
                            q[cl] = CLOSED_COST
                            gp[m] = g.with_edge_costs(q.tolist())
                    for s_, t_ in pairs:
                        opt = dijkstra(gt, s_, t_)
                        if opt.cost >= CLOSED_COST:
                            continue
                        for m, graph in gp.items():
                            a["reg"][m].append(path_cost(dijkstra(graph, s_, t_).path, tl, eid) / opt.cost - 1.0)
                        a["reg"]["oracle"].append(0.0)
                        a["greg"].append(gid)
    print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)

out = {}
for sp in SPLITS:
    out[sp] = {}
    for h in HORIZONS:
        a = acc[sp][h]
        gh, ga, gr = np.concatenate(a["ghot"]), np.concatenate(a["gaff"]), np.array(a["greg"])
        print(f"\n== {sp}, horizon {H_MIN[h]} min: {len(gh) and sum(len(x) for x in a['hot']['table'])} hot rows, "
              f"{sum(len(x) for x in a['aff']['table'])} event-affected rows, {len(gr)} queries ==")
        print(f"{'model':14s} {'hot MAE, s [CI]':24s} {'event-affected MAE, s [CI]':30s} {'regret % [CI]':24s}")
        out[sp][H_MIN[h]] = {}
        for m in MODELS:
            hv, av, rv = np.concatenate(a["hot"][m]), np.concatenate(a["aff"][m]), np.array(a["reg"][m]) * 100
            hm, hlo, hhi = bootstrap_by_group(hv, gh)
            am, alo, ahi = bootstrap_by_group(av, ga) if len(av) else (float("nan"),) * 3
            rm, rlo, rhi = bootstrap_by_group(rv, gr)
            print(f"{m:14s} {hm:6.2f} [{hlo:6.2f},{hhi:6.2f}]   {am:8.2f} [{alo:7.2f},{ahi:7.2f}]   {rm:7.4f} [{rlo:7.4f},{rhi:7.4f}]")
            out[sp][H_MIN[h]][m] = {"hot_mae": [hm, hlo, hhi], "aff_mae": [am, alo, ahi], "regret_pct": [rm, rlo, rhi]}

print("\n== P1 (RESEARCH_LOG E13, interpretation fixed before the run) at 30 min ==")
p1 = {}
for sp in SPLITS:
    r = out[sp][30]
    base = ("table", "persistence", "gbdt_lags")
    a_ = r["table"]["regret_pct"][0] >= 2 * r["gbdt_lags"]["regret_pct"][0] and \
        r["persistence"]["regret_pct"][0] >= 2 * r["gbdt_lags"]["regret_pct"][0]
    best = min(base, key=lambda m: r[m]["regret_pct"][0])
    b_ = r[best]["regret_pct"][1] > 0.05
    p1[sp] = {"a_table_and_persistence_ge_2x_gbdt_lags": bool(a_), "best_baseline": best,
              "b_best_baseline_regret_ci_low_gt_0.05": bool(b_), "P1": bool(a_ or b_)}
    print(f"  {sp}: (a) {a_}  (b) {b_} (best baseline {best}, regret lower CI {r[best]['regret_pct'][1]:.4f}%) -> P1 {a_ or b_}")
out["P1"] = p1
json.dump(out, open(args.out, "w"), indent=1, default=float)
