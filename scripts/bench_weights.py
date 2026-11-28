"""Experiment: edge-time prediction baselines (free flow, type x hour table, GBDT) on the mall dataset.

Dataset seeds differ in which malls are generated and how they are split, so pooling over seeds and
bootstrapping over (seed, mall) groups gives intervals that reflect mall-to-mall variation.
"""
import argparse
import json
import time

import numpy as np

from app.routing.baselines import GBDT, FreeFlow, TypeHourTable
from app.routing.dataset import build_dataset, tabular, tabular_meta
from app.routing.evaluation import bootstrap_by_group, clean_slowdown, sample_regret

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--regret-every", type=int, default=6)
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
HOT = 1.3  # noise-free slowdown above which an edge counts as 'hot'
rows = {sp: {} for sp in SPLITS}  # split -> model -> {err, group, scen}
floor = {sp: {'err': [], 'group': [], 'hot': []} for sp in SPLITS}
regret = {sp: {} for sp in SPLITS}
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    X, y, ft = tabular(ds, "train")
    models = [FreeFlow(), TypeHourTable(), GBDT(seed=seed)]
    for m in models:
        m.fit(X, y, ft)
    for sp in SPLITS:
        Xt, yt, ftt = tabular(ds, sp)
        mall, scen = tabular_meta(ds, sp)
        clean, slow = clean_slowdown(ds, sp)
        floor[sp]['err'].append(np.abs(clean - yt))
        floor[sp]['group'].append(seed * 1000 + mall)
        floor[sp]['hot'].append(slow > HOT)
        for m in models:
            d = rows[sp].setdefault(m.name, {"err": [], "group": [], "scen": [], "hot": []})
            d["hot"].append(slow > HOT)
            d["err"].append(np.abs(m.predict(Xt, ftt) - yt))
            d["group"].append(seed * 1000 + mall)
            d["scen"].append(scen)
            rg = sample_regret(ds, m, sp, every=args.regret_every)
            r = regret[sp].setdefault(m.name, {"v": [], "g": []})
            r["v"] += [x[0] for x in rg]
            r["g"] += [seed * 1000 + x[1] for x in rg]
    print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)

out = {}
for sp in SPLITS:
    print(f"\n== {sp} ==")
    print(f"{'model':16s} {'MAE, s [95% CI by mall]':28s} {'routing regret, % [95% CI]':28s}")
    out[sp] = {}
    fe, fg, fh = (np.concatenate(floor[sp][k]) for k in ("err", "group", "hot"))
    print(f"{'oracle (noiseless)':16s} {fe.mean():6.2f} [{bootstrap_by_group(fe, fg)[1]:5.2f}, {bootstrap_by_group(fe, fg)[2]:5.2f}]         "
          f"{'-':>6s}                    hot-edge MAE {fe[fh].mean():6.2f}   (share of hot edges {fh.mean() * 100:.1f}%)")
    out[sp]["oracle"] = {"mae": float(fe.mean()), "mae_hot": float(fe[fh].mean()), "hot_share": float(fh.mean())}
    for name, d in list(rows[sp].items()):
        err, grp, scen = (np.concatenate(d[k]) for k in ("err", "group", "scen"))
        m, lo, hi = bootstrap_by_group(err, grp)
        rv, rg = np.array(regret[sp][name]["v"]) * 100, np.array(regret[sp][name]["g"])
        rm, rlo, rhi = bootstrap_by_group(rv, rg)
        hot = np.concatenate(d["hot"])
        hm, hlo, hhi = bootstrap_by_group(err[hot], grp[hot])
        print(f"{name:16s} {m:6.2f} [{lo:5.2f}, {hi:5.2f}]         {rm:6.2f} [{rlo:5.2f}, {rhi:5.2f}]    hot-edge MAE {hm:6.2f} [{hlo:5.2f}, {hhi:5.2f}]")
        per = {s: float(err[scen == s].mean()) for s in sorted(set(scen))}
        out[sp][name] = {"mae": [m, lo, hi], "mae_hot": [hm, hlo, hhi], "regret_pct": [rm, rlo, rhi], "mae_by_scenario": per}
    for name in rows[sp]:
        print("   ", name, {k: round(v, 2) for k, v in out[sp][name]["mae_by_scenario"].items()})
json.dump(out, open("results/bench_weights.json", "w"), indent=1)
