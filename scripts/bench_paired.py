"""Checks on the GNN result: oracle routing regret (noise floor) and paired bootstrap differences.

Paired: for every row/pair the same data are scored by two models, so the difference is resampled by mall group.
Negative difference = first model better (lower error).
"""
import argparse
import json
import time

import numpy as np

from app.routing.baselines import GBDT, FreeFlow, TypeHourTable
from app.routing.dataset import build_dataset, tabular, tabular_meta
from app.routing.evaluation import OraclePredictor, bootstrap_by_group, clean_slowdown, sample_regret
from app.routing.gnn import GNNPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--regret-every", type=int, default=6)
ap.add_argument("--out", default="results/bench_paired.json")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
acc = {sp: {} for sp in SPLITS}
grp = {sp: {"row": [], "hot": [], "rg": None} for sp in SPLITS}
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    X, y, ft = tabular(ds, "train")
    models = [FreeFlow(), TypeHourTable(), GBDT(seed=seed), OraclePredictor()]
    for m in models[:3]:
        m.fit(X, y, ft)
    for L in (0, 3):
        models.append(GNNPredictor(layers=L, hidden=64, seed=seed).fit(ds, epochs=args.epochs))
    print(f"seed {seed} trained {time.time() - t0:.0f}s", flush=True)
    for sp in SPLITS:
        Xt, yt, ftt = tabular(ds, sp)
        mall, _ = tabular_meta(ds, sp)
        _, slow = clean_slowdown(ds, sp)
        grp[sp]["row"].append(seed * 1000 + mall)
        grp[sp]["hot"].append(slow > 1.3)
        for m in models:
            p = m.predict_split(ds, sp) if hasattr(m, "predict_split") else m.predict(Xt, ftt)
            d = acc[sp].setdefault(m.name, {"err": [], "rv": [], "rg": []})
            d["err"].append(np.abs(p - yt))
            rg = sample_regret(ds, m, sp, every=args.regret_every)
            d["rv"] += [r[0] for r in rg]
            d["rg"] += [seed * 1000 + r[1] for r in rg]
    print(f"seed {seed} evaluated {time.time() - t0:.0f}s", flush=True)

PAIRS = [("gnn_L3", "gbdt"), ("gnn_L3", "type_hour_table"), ("gnn_L3", "gnn_L0"), ("gbdt", "type_hour_table")]
out = {}
for sp in SPLITS:
    g = np.concatenate(grp[sp]["row"])
    hot = np.concatenate(grp[sp]["hot"])
    err = {n: np.concatenate(d["err"]) for n, d in acc[sp].items()}
    rv = {n: np.array(d["rv"]) * 100 for n, d in acc[sp].items()}
    rgrp = np.array(acc[sp]["gbdt"]["rg"])
    out[sp] = {"regret_pct": {n: bootstrap_by_group(v, rgrp) for n, v in rv.items()}, "paired": {}}
    print(f"\n== {sp} ==\nrouting regret, % [95% CI by mall]")
    for n, v in out[sp]["regret_pct"].items():
        print(f"  {n:16s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    print("paired differences (A - B), negative = A better")
    for a, b in PAIRS:
        res = {
            "mae_all": bootstrap_by_group(err[a] - err[b], g),
            "mae_hot": bootstrap_by_group((err[a] - err[b])[hot], g[hot]),
            "regret_pct": bootstrap_by_group(rv[a] - rv[b], rgrp),
        }
        out[sp]["paired"][f"{a} - {b}"] = res
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"  # noqa: E731
        print(f"  {a} - {b}: all {f(res['mae_all'])} | hot {f(res['mae_hot'])} | regret {f(res['regret_pct'])}")
json.dump(out, open(args.out, "w"), indent=1)
