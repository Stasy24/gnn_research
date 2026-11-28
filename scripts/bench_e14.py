"""E14 (RESEARCH_LOG): (a) confirm on fresh dataset seeds the post hoc E13 finding that the 6-layer GNN beats GBDT
with lags on event-affected edges; (b) split the remaining regret with two diagnostic bounds rolled forward from the
true simulator state (`bound_known`: events already started are known; `bound_frozen`: current event intensities frozen).

Setup equals E13 stage 3 except: GNN 6 and 0 layers only, more test_unseen days, no dead-sensor run.
Run one process per seed (`--seed S`, writes {out}/e14_seed{S}.pkl), then `--aggregate`.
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
from app.routing.dynamic import START_H, STEP_H, rollout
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
ap.add_argument("--days-unseen", type=int, default=12)
ap.add_argument("--pairs", type=int, default=15)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--layers", type=int, nargs="+", default=[6, 0])
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--max-iter", type=int, default=300)
ap.add_argument("--out-dir", default="results/e14")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
H_MIN = {h: 5 * h for h in HORIZONS}
MAIN, CTRL = f"gnn_L{args.layers[0]}", f"gnn_L{args.layers[-1]}"
ALL = ("table", "persistence", "persist_true", "gbdt_lags", *[f"gnn_L{n}" for n in args.layers],
       "bound_frozen", "bound_known", "oracle")


def path_cost(path, true, eid):
    return sum(true[eid[(a, b)]] for a, b in zip(path, path[1:]))


def bounds(ds, day, t):
    """(H, E) predictions of both diagnostic bounds for every horizon (h = 0 is the known current state)."""
    mall = ds.malls[day.mall_idx].mall
    x0 = day.run.load[t]
    started = tuple(e for e in day.day.events if e.onset <= START_H + STEP_H * t)
    n = max(HORIZONS)
    known = rollout(mall, x0, t, n, started)
    frozen = rollout(mall, x0, t, n, started, freeze=True)
    now = day.run.times_clean[t].astype(np.float64)
    pick = lambda r, h: now.copy() if h == 0 else r[h - 1]  # noqa: E731
    return {h: (pick(known, h), pick(frozen, h)) for h in HORIZONS}


def evaluate(ds, models, seed):
    table, now, lags, gnns = models
    acc = {sp: {h: {"hot": {m: [] for m in ALL}, "aff": {m: [] for m in ALL}, "ghot": [], "gaff": [],
                    "reg": {m: [] for m in ALL}, "greg": []} for h in HORIZONS} for sp in SPLITS}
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
                cur_true = np.where(day.run.closed[t], md.free_time, day.run.times_clean[t]).astype(np.float64)
                gp = {n: m.predict_origin(ds, day, t) for n, m in gnns.items()}
                bd = bounds(ds, day, t)
                pairs = None
                for hi, h in enumerate(HORIZONS):
                    _, clean, cl, hot, aff = target(ds, day, t, h)
                    preds = {"table": table.predict(blocks[h], md.free_time), "persistence": now_pred.copy(),
                             "persist_true": cur_true.copy(), "gbdt_lags": lags.predict(blocks[h], md.free_time),
                             "bound_known": bd[h][0], "bound_frozen": bd[h][1], "oracle": clean.copy()}
                    for n in gnns:
                        preds[n] = gp[n][:, hi]
                    a = acc[sp][h]
                    for m in ALL:
                        a["hot"][m].append(np.abs(preds[m] - clean)[hot])
                        a["aff"][m].append(np.abs(preds[m] - clean)[aff])
                    a["ghot"].append(np.full(int(hot.sum()), gid))
                    a["gaff"].append(np.full(int(aff.sum()), gid))
                    if oi % 2:
                        continue
                    if pairs is None:
                        pairs = query_pairs(md.mall, frozenset(), args.pairs,
                                            seed=random.Random(f"{seed}/{sp}/{day.day_id}/{day.mall_idx}/{t}").randrange(10**9))
                    tl = clean.tolist()
                    gt = g.with_edge_costs(tl)
                    gps = {}
                    for m in ALL:
                        if m != "oracle":
                            q = np.asarray(preds[m], dtype=np.float64).copy()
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
    for sp in SPLITS:
        for h in HORIZONS:
            a = acc[sp][h]
            for k in ("hot", "aff", "reg"):
                a[k] = {m: np.concatenate(v) if len(v) and isinstance(v[0], np.ndarray) else np.array(v) for m, v in a[k].items()}
            a["ghot"], a["gaff"], a["greg"] = np.concatenate(a["ghot"]), np.concatenate(a["gaff"]), np.array(a["greg"])
    return acc


def run_seed(seed):
    t0 = time.time()
    ds = build_dyn_dataset(args.malls, args.days_train, args.days_test, seed, days_unseen=args.days_unseen)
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
        gnns[f"gnn_L{n}"] = STGNN(layers=n, seed=seed, threads=args.threads).fit(
            ds, epochs=args.epochs,
            log=lambda s: print(s, flush=True) if "epoch" in s and int(s.split("epoch")[1].split()[0]) % 5 == 0 else None)
        print(f"seed {seed}: {n}-layer GNN fitted (best val log-MSE {gnns[f'gnn_L{n}'].best_val:.5f}), {time.time() - t0:.0f}s", flush=True)
    out = {"main": evaluate(ds, (table, now, lags, gnns), seed), "val_loss": {n: m.best_val for n, m in gnns.items()}}
    pickle.dump(out, open(f"{args.out_dir}/e14_seed{seed}.pkl", "wb"))
    print(f"seed {seed}: done, {time.time() - t0:.0f}s", flush=True)


def merge(runs, sp, h):
    out = {k: np.concatenate([r["main"][sp][h][k] for r in runs]) for k in ("ghot", "gaff", "greg")}
    for k in ("hot", "aff", "reg"):
        out[k] = {m: np.concatenate([r["main"][sp][h][k][m] for r in runs]) for m in ALL}
    return out


def paired(a, k, m1, m2, scale=1.0):
    g = {"hot": "ghot", "aff": "gaff", "reg": "greg"}[k]
    return list(bootstrap_by_group((a[k][m1] - a[k][m2]) * scale, a[g]))


def aggregate():
    files = sorted(glob.glob(f"{args.out_dir}/e14_seed*.pkl"))
    runs = [pickle.load(open(f, "rb")) for f in files]
    print(f"{len(runs)} seeds ({', '.join(f.split('seed')[-1][:-4] for f in files)}); validation log-MSE: "
          + ", ".join(f"{n} {np.mean([r['val_loss'][n] for r in runs]):.5f}" for n in runs[0]["val_loss"]))
    out = {}
    for sp in SPLITS:
        out[sp] = {}
        for h in HORIZONS:
            a = merge(runs, sp, h)
            print(f"\n== {sp}, horizon {H_MIN[h]} min: {len(a['ghot'])} hot rows, {len(a['gaff'])} event-affected rows, "
                  f"{len(a['greg'])} queries ==")
            print(f"{'model':14s} {'hot MAE, s [CI]':24s} {'event-affected MAE [CI]':28s} {'regret % [CI]':24s}")
            r_ = out[sp][H_MIN[h]] = {}
            for m in ALL:
                hm = bootstrap_by_group(a["hot"][m], a["ghot"])
                am = bootstrap_by_group(a["aff"][m], a["gaff"]) if len(a["gaff"]) else (float("nan"),) * 3
                rm = bootstrap_by_group(a["reg"][m] * 100, a["greg"])
                print(f"{m:14s} {hm[0]:6.2f} [{hm[1]:6.2f},{hm[2]:6.2f}]   {am[0]:7.2f} [{am[1]:6.2f},{am[2]:6.2f}]   "
                      f"{rm[0]:7.4f} [{rm[1]:7.4f},{rm[2]:7.4f}]")
                r_[m] = {"hot_mae": list(hm), "aff_mae": list(am), "regret_pct": list(rm)}
            if len(a["gaff"]):
                r_["aff_main_minus_gbdt"] = paired(a, "aff", MAIN, "gbdt_lags")
                r_["aff_main_minus_ctrl"] = paired(a, "aff", MAIN, CTRL)
            r_["hot_main_minus_gbdt"] = paired(a, "hot", MAIN, "gbdt_lags")
            r_["reg_main_minus_gbdt_pp"] = paired(a, "reg", MAIN, "gbdt_lags", 100)
            r_["reg_gbdt_minus_frozen_pp"] = paired(a, "reg", "gbdt_lags", "bound_frozen", 100)
            r_["reg_gbdt_minus_known_pp"] = paired(a, "reg", "gbdt_lags", "bound_known", 100)
            for k in ("aff_main_minus_gbdt", "aff_main_minus_ctrl", "hot_main_minus_gbdt", "reg_main_minus_gbdt_pp",
                      "reg_gbdt_minus_frozen_pp", "reg_gbdt_minus_known_pp"):
                if k in r_:
                    d = r_[k]
                    print(f"  paired {k:28s} {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
    s15, s30 = out["test_seen"][15], out["test_seen"][30]
    reg_g = s30["gbdt_lags"]["regret_pct"][0]
    delta = s30["reg_gbdt_minus_frozen_pp"]
    verdict = {
        "A1_confirmed": bool(s15["aff_main_minus_gbdt"][2] < 0 and s30["aff_main_minus_gbdt"][2] < 0),
        "A1_diffs": {"15": s15["aff_main_minus_gbdt"], "30": s30["aff_main_minus_gbdt"]},
        "A2_graph_mechanism": bool(s30["aff_main_minus_ctrl"][2] < 0),
        "A2_diff": s30["aff_main_minus_ctrl"],
        "B1_headroom": bool(delta[1] > 0 and delta[0] >= 0.5 * reg_g),
        "B1_delta_pp": delta,
        "B1_gbdt_regret_pct": reg_g,
        "irreducible_share": s30["bound_known"]["regret_pct"][0] / reg_g if reg_g > 0 else float("nan"),
        "frozen_share": s30["bound_frozen"]["regret_pct"][0] / reg_g if reg_g > 0 else float("nan"),
    }
    print("\n== Criteria (RESEARCH_LOG E14, fixed before the run) ==")
    print(json.dumps(verdict, indent=1, default=float))
    out["verdict"] = verdict
    json.dump(out, open(f"{args.out_dir}/bench_e14.json", "w"), indent=1, default=float)


if args.aggregate:
    aggregate()
else:
    run_seed(args.seed)
