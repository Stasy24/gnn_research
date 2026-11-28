"""E14 post hoc: GNN-6 minus GBDT-lags per dataset seed (E13 seeds 0-2 + E14 seeds 3-7), test_seen, and the pooled 8-seed paired difference.

Run from backend/: PYTHONPATH=. uv run python scripts/e14_per_seed.py
"""
import pickle, glob, numpy as np
from app.routing.evaluation import bootstrap_by_group
files = sorted(glob.glob("results/stgnn_seed*.pkl")) + sorted(glob.glob("results/e14/e14_seed*.pkl"))
print("test_seen; GNN-6 minus GBDT-lags per seed (mean over rows); hot MAE / event-affected MAE / regret pp")
pool = {h: {"hot": [], "ghot": [], "aff": [], "gaff": []} for h in (3, 6)}
for f in files:
    r = pickle.load(open(f, "rb"))["main"]["test_seen"]
    row = []
    for h in (3, 6):
        a = r[h]
        dh = a["hot"]["gnn_L6"] - a["hot"]["gbdt_lags"]; da = a["aff"]["gnn_L6"] - a["aff"]["gbdt_lags"]
        dr = (a["reg"]["gnn_L6"] - a["reg"]["gbdt_lags"]) * 100
        row.append(f"h={5*h}: {dh.mean():+.2f} / {da.mean():+.2f} / {dr.mean():+.4f}")
        pool[h]["hot"].append(dh); pool[h]["ghot"].append(a["ghot"]); pool[h]["aff"].append(da); pool[h]["gaff"].append(a["gaff"])
    print(f.split("/")[-1], " | ".join(row))
print("\nPOST HOC pooled 8 seeds (bootstrap by mall):")
for h in (3, 6):
    p = {k: np.concatenate(v) for k, v in pool[h].items()}
    print(f"h={5*h}: hot {bootstrap_by_group(p['hot'], p['ghot'])}, aff {bootstrap_by_group(p['aff'], p['gaff'])}")
