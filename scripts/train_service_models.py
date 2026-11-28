"""Train and save the edge-weight models used by the routing service (`app/routing/service.py`).

Same recipe as RESEARCH_LOG E13/E14 (dynamic simulator, 10% sensors, split by mall and event kind), one training seed:
  table.pkl      TableForecast (edge type x hour of the target time)
  gbdt_lags.pkl  GBDTForecast (static features + lagged sparse-sensor features), the default AI model
  stgnn_L6.pkl   STGNN, 6 message-passing layers
  meta.json      dataset seed, mall seeds per split (test malls = demo malls the models never saw), timings

Usage (from backend/):
  PYTHONPATH=. uv run --group ml python scripts/train_service_models.py [--seed 0] [--out models] [--no-gnn]
"""
import argparse
import json
import pickle
import time
from pathlib import Path

from app.routing.dyn_dataset import build_dyn_dataset, train_rows
from app.routing.forecast import GBDTForecast, TableForecast

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="models")
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--days-train", type=int, default=5)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--no-gnn", action="store_true")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
ds = build_dyn_dataset(args.malls, args.days_train, 1, args.seed)
X, y, ft = train_rows(ds)
ns = ds.n_static
table = TableForecast(ns).fit(X, y, ft)
gbdt = GBDTForecast(args.seed).fit(X, y, ft)
pickle.dump(table, open(out / "table.pkl", "wb"))
pickle.dump(gbdt, open(out / "gbdt_lags.pkl", "wb"))
del X, y, ft
meta = {
    "dataset_seed": args.seed,
    "n_malls": args.malls,
    "days_train": args.days_train,
    "sensor_frac": 0.10,
    "mall_seeds": {k: [ds.malls[i].mall.seed for i in v] for k, v in ds.mall_split.items()},
    "fit_seconds": {"table+gbdt": round(time.time() - t0, 1)},
}
print(f"table + gbdt fitted, {time.time() - t0:.0f}s", flush=True)

if not args.no_gnn:
    from app.routing.stgnn import STGNN

    t1 = time.time()
    gnn = STGNN(layers=args.layers, seed=args.seed, threads=args.threads).fit(
        ds, epochs=args.epochs, log=lambda s: print(s, flush=True))
    gnn._mall_t = {}  # per-mall tensor cache of the training malls: not part of the model
    pickle.dump(gnn, open(out / f"stgnn_L{args.layers}.pkl", "wb"))
    meta["fit_seconds"][f"stgnn_L{args.layers}"] = round(time.time() - t1, 1)
    meta["stgnn_best_val_log_mse"] = gnn.best_val
    print(f"stgnn fitted, {time.time() - t1:.0f}s", flush=True)

(out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta, indent=2))
