"""E10: space check for the "sensors instead of known events" regime (no GNN training).

Compares a type x hour table, GBDT without events/sensors, GBDT with sparse sensors (5/10/20% of nodes),
GBDT with known events (old regime, for reference) and the noiseless oracle. See RESEARCH_LOG E10 for the
success criteria fixed before running.
"""
import argparse
import json
import time

import numpy as np

from app.routing.baselines import GBDT, TypeHourTable
from app.routing.dataset import build_dataset, sample_table, tabular, tabular_meta
from app.routing.evaluation import OraclePredictor, bootstrap_by_group, clean_slowdown, sample_regret
from app.routing.sensors import FeatureModel

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--regret-every", type=int, default=6)
ap.add_argument("--fracs", type=float, nargs="+", default=[0.05, 0.10, 0.20])
ap.add_argument("--out", default="results/bench_sensors.json")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
HOT = 1.3


class TableModel(FeatureModel):
    """type x hour table; ignores everything except edge type and hour."""

    def table(self, ds, s):
        return sample_table(ds.malls[s.mall_idx], s)

    def fit(self, ds, split="train"):
        X, y, ft = tabular(ds, split)
        self.base.fit(X, y, ft)
        return self


rows = {sp: {} for sp in SPLITS}
regret = {sp: {} for sp in SPLITS}
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    models = [
        TableModel(TypeHourTable(), "table_type_hour", None, False),
        FeatureModel(GBDT(seed=seed), "gbdt_static", None, False),
        FeatureModel(GBDT(seed=seed), "gbdt_events(known)", None, True),
    ] + [FeatureModel(GBDT(seed=seed), f"gbdt_sensors_{round(f * 100)}%", f, False) for f in args.fracs]
    for m in models:
        m.fit(ds)
    print(f"seed {seed} fitted, {time.time() - t0:.0f}s", flush=True)
    oracle = OraclePredictor()
    for sp in SPLITS:
        _, yt, _ = tabular(ds, sp)
        mall, _ = tabular_meta(ds, sp)
        clean, slow = clean_slowdown(ds, sp)
        for m in [oracle] + models:
            pred = m.predict_split(ds, sp)
            d = rows[sp].setdefault(m.name, {"err": [], "group": [], "hot": []})
            d["err"].append(np.abs(pred - yt))
            d["group"].append(seed * 1000 + mall)
            d["hot"].append(slow > HOT)
            rg = sample_regret(ds, m, sp, every=args.regret_every)
            r = regret[sp].setdefault(m.name, {"v": [], "g": []})
            r["v"] += [x[0] for x in rg]
            r["g"] += [seed * 1000 + x[1] for x in rg]
    print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)

out = {}
for sp in SPLITS:
    print(f"\n== {sp} ==")
    print(f"{'model':22s} {'MAE, s [95% CI]':22s} {'hot-edge MAE [95% CI]':26s} {'regret, % [95% CI]':22s}")
    out[sp] = {}
    for name, d in rows[sp].items():
        err, grp, hot = (np.concatenate(d[k]) for k in ("err", "group", "hot"))
        m, lo, hi = bootstrap_by_group(err, grp)
        hm, hlo, hhi = bootstrap_by_group(err[hot], grp[hot])
        rv, rg = np.array(regret[sp][name]["v"]) * 100, np.array(regret[sp][name]["g"])
        rm, rlo, rhi = bootstrap_by_group(rv, rg)
        print(f"{name:22s} {m:5.2f} [{lo:5.2f},{hi:5.2f}]    {hm:6.2f} [{hlo:6.2f},{hhi:6.2f}]    {rm:5.3f} [{rlo:5.3f},{rhi:5.3f}]")
        out[sp][name] = {"mae": [m, lo, hi], "mae_hot": [hm, hlo, hhi], "regret_pct": [rm, rlo, rhi]}
json.dump(out, open(args.out, "w"), indent=1)
