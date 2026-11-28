"""E13 stage 3: spatio-temporal GNN vs the baselines of stage 2; criteria P2-P4 fixed in RESEARCH_LOG E13.

Run one process per seed (`--seed S`, writes results/stgnn_seed{S}.pkl), then `--aggregate` to print the tables and
the verdicts. Truth = noiseless simulator times at t+h; paired differences use the same rows for every model.
"""
import argparse
import glob
import json
import pickle
import random
import time

import numpy as np

from app.routing.dataset import query_pairs
from app.routing.dyn_dataset import HORIZONS, ORIGINS, build_dyn_dataset, origin_block, target, train_rows
from app.routing.evaluation import bootstrap_by_group
from app.routing.forecast import GBDTForecast, TableForecast
from app.routing.scenarios import CLOSED_COST
from app.routing.search import dijkstra
from app.routing.stgnn import STGNN

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--aggregate", action="store_true")
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--days-train", type=int, default=5)
ap.add_argument("--days-test", type=int, default=4)
ap.add_argument("--pairs", type=int, default=15)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--layers", type=int, nargs="+", default=[6, 3, 0])
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--max-iter", type=int, default=300)
ap.add_argument("--dead", type=float, default=0.3)
ap.add_argument("--out-dir", default="results")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
H_MIN = {h: 5 * h for h in HORIZONS}
BASELINES = ("table", "persistence", "gbdt_lags")
MAIN = f"gnn_L{args.layers[0]}"
ALL = ("table", "persistence", "persist_true", "gbdt_lags", *[f"gnn_L{n}" for n in args.layers], "oracle")


def path_cost(path, true, eid):
    return sum(true[eid[(a, b)]] for a, b in zip(path, path[1:]))


def evaluate(ds, models, seed, splits, dead, with_regret):
    table, now, lags, gnns = models
    acc = {sp: {h: {"hot": {m: [] for m in ALL}, "aff": {m: [] for m in ALL}, "ghot": [], "gaff": [],
                    "reg": {m: [] for m in ALL}, "greg": []} for h in HORIZONS} for sp in splits}
    for sp in splits:
        for day in ds.splits[sp]:
            md = ds.malls[day.mall_idx]
            g = md.mall.graph
            gid = seed * 1000 + day.mall_idx
            eid = {}
            for i, (u, v, _) in enumerate(g.edges):
                eid[(u, v)] = eid[(v, u)] = i
            for oi, t in enumerate(ORIGINS):
                blocks = {h: origin_block(ds, day, t, h, sensor_dead=dead) for h in HORIZONS}
                now_pred = now.predict(blocks[0], md.free_time)
                cur_true = np.where(day.run.closed[t], md.free_time, day.run.times_clean[t]).astype(np.float64)
                gp = {n: m.predict_origin(ds, day, t, dead) for n, m in gnns.items()}
                pairs = None
                for hi, h in enumerate(HORIZONS):
                    _, clean, cl, hot, aff = target(ds, day, t, h)
                    preds = {"table": table.predict(blocks[h], md.free_time), "persistence": now_pred.copy(),
                             "persist_true": cur_true.copy(), "gbdt_lags": lags.predict(blocks[h], md.free_time),
                             "oracle": clean.copy()}
                    for n in gnns:
                        preds[n] = gp[n][:, hi]
                    a = acc[sp][h]
                    for m in ALL:
                        a["hot"][m].append(np.abs(preds[m] - clean)[hot])
                        a["aff"][m].append(np.abs(preds[m] - clean)[aff])
                    a["ghot"].append(np.full(int(hot.sum()), gid))
                    a["gaff"].append(np.full(int(aff.sum()), gid))
                    if not with_regret or oi % 2:
                        continue
                    if pairs is None:
                        pairs = query_pairs(md.mall, frozenset(), args.pairs,
                                            seed=random.Random(f"{seed}/{sp}/{day.day_id}/{day.mall_idx}/{t}").randrange(10**9))
                    tl = clean.tolist()
                    gt = g.with_edge_costs(tl)
                    gps = {}
                    for m in ALL:
                        if m != "oracle":
                            q = preds[m].copy()
                            q[cl] = CLOSED_COST
                            gps[m] = g.with_edge_costs(q.tolist())
                    for s_, t_ in pairs:
                        opt = dijkstra(gt, s_, t_)
                        if opt.cost >= CLOSED_COST:
                            continue
                        for m, graph in gps.items():
                            a["reg"][m].append(path_cost(dijkstra(graph, s_, t_).path, tl, eid) / opt.cost - 1.0)
                        a["reg"]["oracle"].append(0.0)
                        a["greg"].append(gid)
    for sp in splits:  # concatenate to compact arrays for pickling
        for h in HORIZONS:
            a = acc[sp][h]
            for k in ("hot", "aff", "reg"):
                a[k] = {m: np.concatenate(v) if len(v) and isinstance(v[0], np.ndarray) else np.array(v) for m, v in a[k].items()}
            a["ghot"], a["gaff"], a["greg"] = np.concatenate(a["ghot"]), np.concatenate(a["gaff"]), np.array(a["greg"])
    return acc


def run_seed(seed):
    t0 = time.time()
    ds = build_dyn_dataset(args.malls, args.days_train, args.days_test, seed)
    X, y, ft = train_rows(ds)
    ns = ds.n_static
    table = TableForecast(ns).fit(X, y, ft)
    lags = GBDTForecast(seed, args.max_iter).fit(X, y, ft)
    h0 = X[:, ns] == 0
    now = GBDTForecast(seed, args.max_iter).fit(X[h0], y[h0], ft[h0])
    del X, y, ft
    print(f"seed {seed}: baselines fitted, {time.time() - t0:.0f}s", flush=True)
    gnns = {}
    for n in args.layers:
        gnns[f"gnn_L{n}"] = STGNN(layers=n, seed=seed, threads=args.threads).fit(ds, epochs=args.epochs, log=lambda s: print(s, flush=True) if "epoch" in s and int(s.split("epoch")[1].split()[0]) % 5 == 0 else None)
        print(f"seed {seed}: {n}-layer GNN fitted (best val log-MSE {gnns[f'gnn_L{n}'].best_val:.5f}), {time.time() - t0:.0f}s", flush=True)
    models = (table, now, lags, gnns)
    out = {"main": evaluate(ds, models, seed, SPLITS, 0.0, True)}
    print(f"seed {seed}: main evaluation done, {time.time() - t0:.0f}s", flush=True)
    out["dead"] = evaluate(ds, models, seed, ("test_seen",), args.dead, False)
    out["val_loss"] = {n: m.best_val for n, m in gnns.items()}
    pickle.dump(out, open(f"{args.out_dir}/stgnn_seed{seed}.pkl", "wb"))
    print(f"seed {seed}: done, {time.time() - t0:.0f}s", flush=True)


def merge(runs, key, sp, h):
    a = {k: [r[key][sp][h][k] for r in runs] for k in ("ghot", "gaff", "greg")}
    out = {k: np.concatenate(v) for k, v in a.items()}
    for k in ("hot", "aff", "reg"):
        out[k] = {m: np.concatenate([r[key][sp][h][k][m] for r in runs]) for m in ALL}
    return out


def aggregate():
    runs = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{args.out_dir}/stgnn_seed*.pkl"))]
    print(f"{len(runs)} seeds; validation log-MSE per model: "
          + ", ".join(f"{n} {np.mean([r['val_loss'][n] for r in runs]):.5f}" for n in runs[0]["val_loss"]))
    out = {}
    for sp in SPLITS:
        out[sp] = {}
        for h in HORIZONS:
            a = merge(runs, "main", sp, h)
            gh, ga, gr = a["ghot"], a["gaff"], a["greg"]
            print(f"\n== {sp}, horizon {H_MIN[h]} min: {len(gh)} hot rows, {len(ga)} event-affected rows, {len(gr)} queries ==")
            print(f"{'model':14s} {'hot MAE, s [CI]':24s} {'event-affected MAE [CI]':28s} {'regret % [CI]':24s}")
            r_ = out[sp][H_MIN[h]] = {}
            for m in ALL:
                hm, hlo, hhi = bootstrap_by_group(a["hot"][m], gh)
                am, alo, ahi = bootstrap_by_group(a["aff"][m], ga) if len(ga) else (float("nan"),) * 3
                rm, rlo, rhi = bootstrap_by_group(a["reg"][m] * 100, gr)
                print(f"{m:14s} {hm:6.2f} [{hlo:6.2f},{hhi:6.2f}]   {am:7.2f} [{alo:6.2f},{ahi:6.2f}]   {rm:7.4f} [{rlo:7.4f},{rhi:7.4f}]")
                r_[m] = {"hot_mae": [hm, hlo, hhi], "aff_mae": [am, alo, ahi], "regret_pct": [rm, rlo, rhi]}
            best = min(BASELINES, key=lambda m: a["hot"][m].mean())
            r_["best_baseline_hot"] = best
            for m in [x for x in ALL if x.startswith("gnn")]:
                d = bootstrap_by_group(a["hot"][m] - a["hot"][best], gh)
                ratio = a["hot"][m].mean() / a["hot"][best].mean()
                print(f"  paired {m} - {best} (hot MAE): {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], ratio {ratio:.3f}")
                r_[f"paired_hot_{m}"] = {"diff": list(d), "ratio": float(ratio), "best": best}
    verdict = {}
    ok = []
    for sp in SPLITS:
        for h in (3, 6, 9):
            r = out[sp][H_MIN[h]][f"paired_hot_{MAIN}"]
            ok.append(r["ratio"] <= 0.85 and r["diff"][2] < 0)
    verdict["P2_all_six"] = bool(all(ok))
    verdict["P2_each"] = [bool(x) for x in ok]
    a = merge(runs, "main", "test_seen", 6)
    best_r = min(BASELINES, key=lambda m: a["reg"][m].mean())
    d = bootstrap_by_group((a["reg"][MAIN] - a["reg"][best_r]) * 100, a["greg"])
    verdict["P3"] = {"best_regret_baseline": best_r, "paired_regret_diff_pct": list(d), "pass": bool(d[2] < 0)}
    ad = merge(runs, "dead", "test_seen", 6)
    best_d = min(BASELINES, key=lambda m: ad["hot"][m].mean())
    dd = bootstrap_by_group(ad["hot"][MAIN] - ad["hot"][best_d], ad["ghot"])
    ratio = ad["hot"][MAIN].mean() / ad["hot"][best_d].mean()
    verdict["P4"] = {"dead_share": args.dead, "best_baseline": best_d, "ratio": float(ratio), "diff": list(dd),
                     "pass": bool(ratio <= 0.85 and dd[2] < 0)}
    print(f"\n== P4: {int(args.dead * 100)}% dead sensors, test_seen 30 min: hot MAE")
    for m in ALL:
        print(f"  {m:14s} {ad['hot'][m].mean():7.2f}")
    print("\n== Criteria (RESEARCH_LOG E13) ==")
    print(json.dumps(verdict, indent=1))
    out["verdict"] = verdict
    json.dump(out, open(f"{args.out_dir}/bench_stgnn.json", "w"), indent=1, default=float)


if args.aggregate:
    aggregate()
else:
    run_seed(args.seed)
