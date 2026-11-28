"""E12: Wi-Fi (access-point counts) as the information source. Criteria W1-W4 are fixed in RESEARCH_LOG E12.

Truth = noiseless simulator times (as in E11). For every model: MAE on hot edges (clean slowdown > 1.3), overall MAE,
route regret vs the truth, and paired differences against the type x hour table (95% CI by mall).
"""
import argparse
import copy
import json
import random
import time

import numpy as np

from app.routing.baselines import GBDT, TypeHourTable
from app.routing.dataset import build_dataset, query_pairs, sample_table, tabular
from app.routing.evaluation import bootstrap_by_group
from app.routing.scenarios import CLOSED_COST, build_scenario, simulate
from app.routing.search import dijkstra
from app.routing.sensors import FeatureModel
from app.routing.wifi import WifiConfig, WifiFeatureModel

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--malls", type=int, default=30)
ap.add_argument("--every", type=int, default=6, help="regret on every n-th sample")
ap.add_argument("--pairs", type=int, default=30)
ap.add_argument("--out", default="results/bench_wifi.json")
args = ap.parse_args()

SPLITS = ("test_seen", "test_unseen")
HOT = 1.3
DEFAULT = WifiConfig()
SWEEP = {
    "wifi_npa4": WifiConfig(nodes_per_ap=4),
    "wifi_default": DEFAULT,  # nodes_per_ap=8, p=0.5
    "wifi_npa15": WifiConfig(nodes_per_ap=15),
    "wifi_p0.2": WifiConfig(p_device=0.2),
    "wifi_p0.8": WifiConfig(p_device=0.8),
}
MISMATCH = {"wifi_default@p0.2": WifiConfig(p_device=0.2), "wifi_default@p0.8": WifiConfig(p_device=0.8)}


class TableModel(FeatureModel):
    def table(self, ds, s):
        return sample_table(ds.malls[s.mall_idx], s)

    def fit(self, ds, split="train"):
        X, y, ft = tabular(ds, split)
        self.base.fit(X, y, ft)
        return self


def path_cost(path, true, eid):
    return sum(true[eid[(a, b)]] for a, b in zip(path, path[1:]))


err_hot = {sp: {} for sp in SPLITS}  # split -> model -> list of arrays |pred - clean| on hot edges
err_all = {sp: {} for sp in SPLITS}
grp_hot = {sp: [] for sp in SPLITS}
grp_all = {sp: [] for sp in SPLITS}
reg = {sp: {} for sp in SPLITS}  # split -> model -> list of per-query regrets (fraction)
grp_reg = {sp: [] for sp in SPLITS}
n_ap = []
t0 = time.time()
for seed in range(args.seeds):
    ds = build_dataset(args.malls, 2, seed)
    models = {
        "table": TableModel(TypeHourTable(), "table", None, False),
        "gbdt_static": FeatureModel(GBDT(seed=seed), "gbdt_static", None, False),
        "gbdt_cameras_10%": FeatureModel(GBDT(seed=seed), "gbdt_cameras_10%", 0.10, False),
    }
    for name, cfg in SWEEP.items():
        models[name] = WifiFeatureModel(GBDT(seed=seed), name, cfg)
    for m in models.values():
        m.fit(ds)
    for name, cfg in MISMATCH.items():  # same fitted model, different readings at evaluation time
        mm = copy.copy(models["wifi_default"])
        mm.name, mm.eval_cfg = name, cfg
        models[name] = mm
    from app.routing.wifi import make_layout

    n_ap.append(np.mean([len(make_layout(ds.malls[i], DEFAULT).ap_node) / ds.malls[i].mall.graph.n for i in range(len(ds.malls))]))
    print(f"seed {seed} fitted, {time.time() - t0:.0f}s", flush=True)
    for sp in SPLITS:
        for k, s in enumerate(ds.splits[sp]):
            md = ds.malls[s.mall_idx]
            mall, g = md.mall, md.mall.graph
            clean = np.array(simulate(mall, build_scenario(mall, s.scenario, s.variant), s.hour).times)
            opn = ~s.closed
            hot = opn & (clean / md.free_time > HOT)
            gid = seed * 1000 + s.mall_idx
            preds = {n: m.predict_sample(ds, s).astype(np.float64) for n, m in models.items()}
            preds["oracle"] = clean.copy()
            preds["free_flow"] = md.free_time.astype(np.float64).copy()
            for n, p in preds.items():
                err_hot[sp].setdefault(n, []).append(np.abs(p - clean)[hot])
                err_all[sp].setdefault(n, []).append(np.abs(p - clean)[opn])
            grp_hot[sp].append(np.full(int(hot.sum()), gid))
            grp_all[sp].append(np.full(int(opn.sum()), gid))
            if k % args.every:
                continue
            closed_nodes = frozenset(
                v for v in range(g.n)
                if g.adj[v] and all(s.closed[i] for i, (a, b, _) in enumerate(g.edges) if v in (a, b))
            )
            pairs = query_pairs(mall, closed_nodes, args.pairs, seed=random.Random(f"{seed}/{sp}/{k}").randrange(10**9))
            tl = clean.tolist()
            gt = g.with_edge_costs(tl)
            eid = {}
            for i, (u, v, _) in enumerate(g.edges):
                eid[(u, v)] = eid[(v, u)] = i
            gp = {}
            for n, p in preds.items():
                p = p.copy()
                p[s.closed] = CLOSED_COST
                gp[n] = g.with_edge_costs(p.tolist())
            for a, b in pairs:
                opt = dijkstra(gt, a, b)
                if opt.cost >= CLOSED_COST:
                    continue
                for n, graph in gp.items():
                    reg[sp].setdefault(n, []).append(path_cost(dijkstra(graph, a, b).path, tl, eid) / opt.cost - 1.0)
                grp_reg[sp].append(gid)
    print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)


def ci(v, g):
    return bootstrap_by_group(v, g)


out = {"ap_per_node_default": float(np.mean(n_ap))}
names = list(err_hot[SPLITS[0]])
verdict = {}
for sp in SPLITS:
    gh, ga, gr = np.concatenate(grp_hot[sp]), np.concatenate(grp_all[sp]), np.array(grp_reg[sp])
    H = {n: np.concatenate(err_hot[sp][n]) for n in names}
    A = {n: np.concatenate(err_all[sp][n]) for n in names}
    R = {n: np.array(reg[sp][n]) * 100 for n in names}
    print(f"\n== {sp}: {len(gh)} hot rows, {len(ga)} rows, {len(gr)} queries ==")
    print(f"{'model':20s} {'hot MAE, s [CI]':24s} {'MAE all, s':>10s} {'regret % [CI]':24s} {'hot/table':>9s}")
    out[sp] = {}
    for n in names:
        hm, hlo, hhi = ci(H[n], gh)
        rm, rlo, rhi = ci(R[n], gr)
        print(f"{n:20s} {hm:6.3f} [{hlo:6.3f},{hhi:6.3f}]   {A[n].mean():10.4f} {rm:7.4f} [{rlo:7.4f},{rhi:7.4f}]   {hm / H['table'].mean():9.3f}")
        out[sp][n] = {"hot_mae": [hm, hlo, hhi], "mae_all": float(A[n].mean()), "regret_pct": [rm, rlo, rhi],
                      "hot_ratio_to_table": hm / float(H["table"].mean())}
    print("paired vs table (A - table; negative = A better), 95% CI by mall")
    out[sp]["paired_vs_table"] = {}
    for n in names:
        if n in ("table", "oracle", "free_flow"):
            continue
        dh = ci(H[n] - H["table"], gh)
        dr = ci(R[n] - R["table"], gr)
        print(f"  {n:20s} hot MAE {dh[0]:+7.3f} [{dh[1]:+7.3f},{dh[2]:+7.3f}]   regret {dr[0]:+8.4f} [{dr[1]:+8.4f},{dr[2]:+8.4f}]")
        out[sp]["paired_vs_table"][n] = {"hot_mae": list(dh), "regret_pct": list(dr)}


def w1(n, sp):
    d = out[sp]["paired_vs_table"][n]["hot_mae"]
    return out[sp][n]["hot_ratio_to_table"] <= 0.85 and d[2] < 0


def w2(n, sp):
    return out[sp]["paired_vs_table"][n]["regret_pct"][2] < 0


print("\n== Criteria (RESEARCH_LOG E12) ==")
res = {}
res["W1_default"] = all(w1("wifi_default", sp) for sp in SPLITS)
res["W2_default"] = all(w2("wifi_default", sp) for sp in SPLITS)
res["W1_by_config"] = {n: {sp: bool(w1(n, sp)) for sp in SPLITS} for n in SWEEP}
res["W4_mismatch_p0.2"] = all(out[sp]["wifi_default@p0.2"]["hot_ratio_to_table"] <= 1.0 for sp in SPLITS)
res["W4_mismatch_p0.8"] = all(out[sp]["wifi_default@p0.8"]["hot_ratio_to_table"] <= 1.0 for sp in SPLITS)
for k, v in res.items():
    print(f"  {k}: {v}")
out["criteria"] = res
json.dump(out, open(args.out, "w"), indent=1, default=float)
