"""Experiment: GNN for edge times vs baselines, with ablations (message-passing depth, no event input).

Per dataset seed: fit baselines and every GNN config on that seed's train split, evaluate on test_seen and
test_unseen. Pool over seeds; 95% CIs are bootstrapped over (seed, mall) groups.
"""
import argparse
import json
import time

import numpy as np

from app.routing.baselines import GBDT, FreeFlow, TypeHourTable
from app.routing.dataset import build_dataset, tabular, tabular_meta
from app.routing.evaluation import bootstrap_by_group, clean_slowdown, sample_regret
from app.routing.gnn import GNNPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--regret-every", type=int, default=6)
ap.add_argument("--out", default="results/bench_gnn.json")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
HOT = 1.3
acc = {sp: {} for sp in SPLITS}  # split -> model -> lists
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    X, y, ft = tabular(ds, "train")
    models = [FreeFlow(), TypeHourTable(), GBDT(seed=seed)]
    for m in models:
        m.fit(X, y, ft)
    configs = [dict(layers=L) for L in (0, 1, 2, 3, 4)] + [dict(layers=3, use_event=False)]
    for cfg in configs:
        g = GNNPredictor(hidden=64, seed=seed, **cfg).fit(ds, epochs=args.epochs)
        models.append(g)
        print(f"seed {seed} {g.name} trained, best val {g.best_val:.5f}, {time.time() - t0:.0f}s", flush=True)
    for sp in SPLITS:
        Xt, yt, ftt = tabular(ds, sp)
        mall, scen = tabular_meta(ds, sp)
        _, slow = clean_slowdown(ds, sp)
        for m in models:
            p = m.predict_split(ds, sp) if hasattr(m, "predict_split") else m.predict(Xt, ftt)
            d = acc[sp].setdefault(m.name, {"err": [], "group": [], "scen": [], "hot": [], "rv": [], "rg": []})
            d["err"].append(np.abs(p - yt)); d["group"].append(seed * 1000 + mall)
            d["scen"].append(scen); d["hot"].append(slow > HOT)
            for r in sample_regret(ds, m, sp, every=args.regret_every):
                d["rv"].append(r[0]); d["rg"].append(seed * 1000 + r[1])
    print(f"seed {seed} evaluated, {time.time() - t0:.0f}s", flush=True)

out = {}
for sp in SPLITS:
    print(f"\n== {sp} ==")
    print(f"{'model':16s} {'MAE, s':22s} {'hot-edge MAE, s':24s} {'routing regret, %':22s}")
    out[sp] = {}
    for name, d in acc[sp].items():
        err, grp, scen, hot = (np.concatenate(d[k]) for k in ("err", "group", "scen", "hot"))
        m = bootstrap_by_group(err, grp)
        h = bootstrap_by_group(err[hot], grp[hot])
        r = bootstrap_by_group(np.array(d["rv"]) * 100, np.array(d["rg"]))
        f = lambda t: f"{t[0]:6.2f} [{t[1]:5.2f},{t[2]:5.2f}]"  # noqa: E731
        print(f"{name:16s} {f(m):22s} {f(h):24s} {f(r):22s}")
        out[sp][name] = {
            "mae": m, "mae_hot": h, "regret_pct": r,
            "mae_by_scenario": {s: float(err[scen == s].mean()) for s in sorted(set(scen))},
        }
json.dump(out, open(args.out, "w"), indent=1)
