"""E09-3: how do setup costs scale with graph size? (timing only; the learned model is NOT trained at these sizes)

ALT recompute: 8 single-source Dijkstra runs per weight snapshot (pure Python, heapq).
Learned heuristic: one GNN forward pass (PyTorch CPU, one thread) + O(E) certificate, untrained weights
(forward cost does not depend on the weights). Feature building is not included for the network.
CAVEAT: the search is pure Python while the network runs in compiled kernels, so absolute times and the
crossover point depend on the implementation; expanded nodes are implementation independent.
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from app.routing.features import edge_static, node_static
from app.routing.heuristic import HeuristicNet, certify_scale
from app.routing.mall import generate_mall
from app.routing.search import ALT, astar, sssp

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=float, nargs="+", default=[1, 2, 4, 6, 8, 12])
ap.add_argument("--malls", type=int, default=3)
ap.add_argument("--out", default="results/bench_scaling.json")
args = ap.parse_args()
torch.set_num_threads(1)
PERF = time.perf_counter


def med(f, n=5):
    ts = []
    for _ in range(n):
        t = PERF(); f(); ts.append((PERF() - t) * 1e3)
    return float(np.median(ts))


rows = []
print(f"{'size':>5s} {'nodes':>6s} {'edges':>6s} | {'ALT 8xSSSP ms':>14s} {'NN fwd ms':>10s} {'cert ms':>8s} | {'Dijkstra exp':>12s} {'ALT exp':>8s} {'Dij ms':>7s} {'ALT ms':>7s} | NN/ALT setup")
for size in args.sizes:
    acc = {k: [] for k in ("n", "e", "alt", "nn", "cert", "dexp", "aexp", "dms", "ams")}
    for seed in range(args.malls):
        m = generate_mall(seed, floors=4, shape="rect", size=size)
        g = m.graph
        rng = np.random.default_rng(seed)
        crowd = 1.0 + rng.uniform(0, 1.0, len(g.edges))
        from app.routing.features import free_flow_time
        costs = free_flow_time(m).astype(np.float64) * crowd
        gw = g.with_edge_costs(costs.tolist())
        lms = ALT.farthest(gw, 8, seed_node=0).landmarks
        alt_ms = med(lambda: [sssp(gw, l) for l in lms], 3)
        D = np.array([sssp(gw, l) for l in lms])
        ei = torch.from_numpy(np.array([(u, v) for u, v, _ in g.edges]).T)
        x = torch.randn(g.n, node_static(m).shape[1] + 7)
        ef = torch.randn(len(g.edges), edge_static(m).shape[1] + 2)
        one = torch.ones(ei.shape[1])
        inv = 1.0 / torch.zeros(g.n).index_add_(0, ei[0], one).index_add_(0, ei[1], one).clamp(min=1)
        net = HeuristicNet(x.shape[1], ef.shape[1], 64, 4, 16).eval()

        def fwd():
            with torch.no_grad():
                return net(x, ef, ei, inv).numpy()

        nn_ms = med(fwd, 5)
        Z = fwd()
        cert_ms = med(lambda: certify_scale(Z, ei[0].numpy(), ei[1].numpy(), costs), 5)
        r = random.Random(seed)
        pairs = [(r.randrange(g.n), r.randrange(g.n)) for _ in range(30)]
        de, ae, dt, at = [], [], [], []
        for a, b in pairs:
            t = PERF(); d = astar(gw, a, b, None); dt.append((PERF() - t) * 1e3); de.append(d.expanded)
            t = PERF(); h = np.abs(D - D[:, b : b + 1]).max(axis=0).tolist(); res = astar(gw, a, b, lambda v: h[v]); at.append((PERF() - t) * 1e3); ae.append(res.expanded)
            assert abs(res.cost - d.cost) < 1e-6 * max(1, d.cost)
        for k, v in zip(acc, (g.n, len(g.edges), alt_ms, nn_ms, cert_ms, np.mean(de), np.mean(ae), np.mean(dt), np.mean(at))):
            acc[k].append(float(v))
    row = {k: float(np.mean(v)) for k, v in acc.items()}
    row["size"] = size
    rows.append(row)
    print(f"{size:5.1f} {row['n']:6.0f} {row['e']:6.0f} | {row['alt']:14.1f} {row['nn']:10.1f} {row['cert']:8.2f} | {row['dexp']:12.0f} {row['aexp']:8.0f} {row['dms']:7.2f} {row['ams']:7.2f} | {(row['nn'] + row['cert']) / row['alt']:.2f}", flush=True)
json.dump(rows, open(args.out, "w"), indent=1)
