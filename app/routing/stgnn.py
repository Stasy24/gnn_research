"""Spatio-temporal GNN for the forecasting task of RESEARCH_LOG E13 (stage 3).

One forward pass per origin step t predicts the log-slowdown of every edge for all horizons at once. Node inputs:
static features, the hour of the origin, and the readings of the sparse sensors at steps t, t-5, t-15, t-30 min
(0 plus a mask for nodes without a live sensor). The temporal window is encoded as input channels, the spatial part
is message passing (`gnn.EdgeGNN`); `layers=0` is the non-graph control with the same inputs.
"""
import math
import random

import numpy as np
import torch

from .dyn_dataset import HORIZONS, LAGS, ORIGINS, DayData, DynDataset, day_obs, target
from .dynamic import START_H, STEP_H
from .gnn import EdgeGNN


class STGNN:
    def __init__(self, layers: int = 6, hidden: int = 64, seed: int = 0, frac: float = 0.10, threads: int = 8,
                 tag: str | None = None):
        self.layers, self.hidden, self.seed, self.frac, self.threads = layers, hidden, seed, frac, threads
        self.name = tag or f"gnn_L{layers}"
        self.net: EdgeGNN | None = None
        self._mall_t: dict[int, dict] = {}

    # ---- data ----
    def _mall(self, ds: DynDataset, i: int) -> dict:
        if i not in self._mall_t:
            md = ds.malls[i]
            ei = torch.from_numpy(md.edge_index)
            n = md.node_static.shape[0]
            deg = torch.zeros(n).index_add_(0, ei[0], torch.ones(ei.shape[1])).index_add_(0, ei[1], torch.ones(ei.shape[1]))
            self._mall_t[i] = {"ei": ei, "inv_deg": 1.0 / deg.clamp(min=1.0), "e": torch.from_numpy(md.edge_static),
                               "ft": torch.from_numpy(md.free_time), "ns": torch.from_numpy(md.node_static)}
        return self._mall_t[i]

    def _prep(self, ds: DynDataset, day: DayData, t: int, sensor_dead: float = 0.0, with_target: bool = True) -> dict:
        m = self._mall(ds, day.mall_idx)
        n = m["ns"].shape[0]
        key = ("obs", self.frac, sensor_dead)
        if key not in day._feat:
            day._feat[key] = day_obs(ds, day, self.frac, sensor_dead)
        obs, alive = day._feat[key]
        nodes = ds.layout(day.mall_idx, self.frac).nodes[alive]
        xo = np.zeros((n, len(LAGS)), dtype=np.float32)
        for j, lag in enumerate(LAGS):
            xo[nodes, j] = obs[max(0, t - lag)][alive]
        mk = np.zeros(n, dtype=np.float32)
        mk[nodes] = 1.0
        hour = START_H + t * STEP_H
        hf = torch.tensor([(hour - START_H) / 12.0, math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24)])
        d = {"xs": torch.cat([m["ns"], hf.repeat(n, 1)], 1), "xo": torch.from_numpy(xo), "mk": torch.from_numpy(mk),
             "e": m["e"], "ei": m["ei"], "inv_deg": m["inv_deg"], "ft": m["ft"]}
        if with_target:
            ys, ms = [], []
            for h in HORIZONS:
                y, _, cl, _, _ = target(ds, day, t, h)
                ys.append(np.log(y / ds.malls[day.mall_idx].free_time))
                ms.append(~cl)
            d["target"] = torch.from_numpy(np.stack(ys, 1).astype(np.float32))
            d["tmask"] = torch.from_numpy(np.stack(ms, 1))
        return d

    def _x(self, d: dict) -> torch.Tensor:
        xs = (d["xs"] - self.xs_mu) / self.xs_sd
        xo = (d["xo"] - self.o_mu) / self.o_sd * d["mk"][:, None]
        return torch.cat([xs, xo, d["mk"][:, None]], 1)

    def _collate(self, items: list[dict]) -> dict:
        off, xs, es, eis, invs, tg, tm, ft = 0, [], [], [], [], [], [], []
        for d in items:
            xs.append(self._x(d)); es.append((d["e"] - self.e_mu) / self.e_sd); eis.append(d["ei"] + off)
            invs.append(d["inv_deg"]); ft.append(d["ft"])
            if "target" in d:
                tg.append(d["target"]); tm.append(d["tmask"])
            off += d["xs"].shape[0]
        out = {"x": torch.cat(xs), "e": torch.cat(es), "ei": torch.cat(eis, 1), "inv_deg": torch.cat(invs), "ft": torch.cat(ft)}
        if tg:
            out["target"], out["tmask"] = torch.cat(tg), torch.cat(tm)
        return out

    # ---- training ----
    def fit(self, ds: DynDataset, epochs: int = 25, batch: int = 16, lr: float = 2e-3, log=None) -> "STGNN":
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        train = [self._prep(ds, d, t) for d in ds.splits["train"] for t in ORIGINS]
        val = [self._prep(ds, d, t) for d in ds.splits["val"] for t in ORIGINS[::2]]
        xs = torch.cat([d["xs"] for d in train])
        self.xs_mu, self.xs_sd = xs.mean(0), xs.std(0).clamp(min=1e-6)
        ov = torch.cat([d["xo"][d["mk"] > 0] for d in train]).flatten()
        self.o_mu, self.o_sd = ov.mean(), ov.std().clamp(min=1e-6)
        es = torch.cat([self._mall(ds, i)["e"] for i in ds.mall_split["train"]])
        self.e_mu, self.e_sd = es.mean(0), es.std(0).clamp(min=1e-6)
        b0 = self._collate(train[:2])
        self.net = EdgeGNN(b0["x"].shape[1], b0["e"].shape[1], self.hidden, self.layers, out_dim=len(HORIZONS))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = math.inf, None
        for ep in range(epochs):
            self.net.train()
            rng.shuffle(train)
            for i in range(0, len(train), batch):
                b = self._collate(train[i: i + batch])
                pred = self.net(b["x"], b["e"], b["ei"], b["inv_deg"])
                loss = ((pred - b["target"])[b["tmask"]] ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            v = self._val_loss(val)
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in self.net.state_dict().items()}
            if log:
                log(f"  [{self.name}] epoch {ep + 1:2d} val log-MSE {v:.5f}")
        self.net.load_state_dict(best_state)
        self.best_val = best
        return self

    @torch.no_grad()
    def _val_loss(self, val: list[dict]) -> float:
        self.net.eval()
        tot = cnt = 0.0
        for i in range(0, len(val), 32):
            b = self._collate(val[i: i + 32])
            pred = self.net(b["x"], b["e"], b["ei"], b["inv_deg"])
            m = b["tmask"]
            tot += float(((pred - b["target"])[m] ** 2).sum()); cnt += int(m.sum())
        return tot / cnt

    # ---- inference ----
    @torch.no_grad()
    def predict_origin(self, ds: DynDataset, day: DayData, t: int, sensor_dead: float = 0.0) -> np.ndarray:
        """(E, len(HORIZONS)) predicted times in seconds (closed edges are fixed by the caller)."""
        self.net.eval()
        b = self._collate([self._prep(ds, day, t, sensor_dead, with_target=False)])
        return (torch.exp(self.net(b["x"], b["e"], b["ei"], b["inv_deg"])) * b["ft"][:, None]).numpy().astype(np.float64)
