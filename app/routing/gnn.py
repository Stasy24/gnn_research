"""Message-passing GNN that predicts the edge-time slowdown of a mall graph.

Input per sample: node features (static + known event intensity + hour), edge static features.
Output: log(time / free-flow time) per edge; time = exp(output) * free-flow time, same target as the GBDT baseline.
`layers=0` removes message passing (endpoint-only MLP), which makes it the non-graph control for the ablation.
Undirected graph: each edge sends a message in both directions; aggregation is the mean over incident edges.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn

from .dataset import Dataset, Sample
from .scenarios import HOURS


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class _Layer(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.msg = _mlp(3 * h, h, h)
        self.upd = _mlp(2 * h, h, h)
        self.norm = nn.LayerNorm(h)

    def forward(self, h, e, ei, inv_deg):
        src, dst = ei
        m_fwd = self.msg(torch.cat([h[src], h[dst], e], 1))  # src -> dst
        m_bwd = self.msg(torch.cat([h[dst], h[src], e], 1))  # dst -> src
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m_fwd)
        agg.index_add_(0, src, m_bwd)
        agg = agg * inv_deg[:, None]
        return self.norm(h + self.upd(torch.cat([h, agg], 1)))


class EdgeGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 64, layers: int = 3, out_dim: int = 1):
        super().__init__()
        self.out_dim = out_dim
        self.node_in = _mlp(node_dim, hidden, hidden)
        self.edge_in = _mlp(edge_dim, hidden, hidden)
        self.layers = nn.ModuleList(_Layer(hidden) for _ in range(layers))
        self.out = _mlp(4 * hidden, hidden, out_dim)

    def forward(self, x, ef, ei, inv_deg):
        h, e = self.node_in(x), self.edge_in(ef)
        for layer in self.layers:
            h = layer(h, e, ei, inv_deg)
        hu, hv = h[ei[0]], h[ei[1]]
        # symmetric in the two endpoints: the graph is undirected
        y = self.out(torch.cat([hu + hv, (hu - hv).abs(), hu * hv, e], 1))
        return y.squeeze(1) if self.out_dim == 1 else y


def _hour_feats(hour: int) -> np.ndarray:
    a = 2 * math.pi * hour / 24.0
    return np.array([(hour - HOURS[0]) / (HOURS[-1] - HOURS[0]), math.sin(a), math.cos(a)], dtype=np.float32)


class GNNPredictor:
    """Trainable wrapper: owns normalisation statistics, the network and batching."""

    name = "gnn"

    def __init__(self, layers: int = 3, hidden: int = 64, use_event: bool = True, seed: int = 0, tag: str | None = None):
        self.layers, self.hidden, self.use_event, self.seed = layers, hidden, use_event, seed
        self.name = tag or f"gnn_L{layers}" + ("" if use_event else "_noevent")
        self.net: EdgeGNN | None = None

    # ---- data ----
    def _prep(self, ds: Dataset, s: Sample) -> dict:
        md = ds.malls[s.mall_idx]
        n = md.node_static.shape[0]
        ev = s.event[:, None] if self.use_event else np.zeros((n, 1), dtype=np.float32)
        hf = np.tile(_hour_feats(s.hour), (n, 1))
        x = np.concatenate([md.node_static, ev, hf], axis=1)
        ei = torch.from_numpy(md.edge_index)
        deg = torch.zeros(n).index_add_(0, ei[0], torch.ones(ei.shape[1])).index_add_(0, ei[1], torch.ones(ei.shape[1]))
        return {
            "x": torch.from_numpy(x), "e": torch.from_numpy(md.edge_static), "ei": ei,
            "inv_deg": 1.0 / deg.clamp(min=1.0),
            "target": torch.from_numpy(np.log(s.y / md.free_time)), "ft": torch.from_numpy(md.free_time),
            "mask": torch.from_numpy(~s.closed),
        }

    def _norm(self, d: dict) -> dict:
        d = dict(d)
        d["x"] = (d["x"] - self.x_mu) / self.x_sd
        d["e"] = (d["e"] - self.e_mu) / self.e_sd
        return d

    @staticmethod
    def _collate(items: list[dict]) -> dict:
        off, xs, es, eis, invs, tg, ft, mk = 0, [], [], [], [], [], [], []
        for d in items:
            xs.append(d["x"]); es.append(d["e"]); eis.append(d["ei"] + off); invs.append(d["inv_deg"])
            tg.append(d["target"]); ft.append(d["ft"]); mk.append(d["mask"])
            off += d["x"].shape[0]
        return {
            "x": torch.cat(xs), "e": torch.cat(es), "ei": torch.cat(eis, 1), "inv_deg": torch.cat(invs),
            "target": torch.cat(tg), "ft": torch.cat(ft), "mask": torch.cat(mk),
        }

    # ---- training ----
    def fit(self, ds: Dataset, epochs: int = 30, batch: int = 16, lr: float = 2e-3, log=None) -> "GNNPredictor":
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        train = [self._prep(ds, s) for s in ds.splits["train"]]
        val = [self._prep(ds, s) for s in ds.splits["val"]]
        xs = torch.cat([d["x"] for d in train])
        es = torch.cat([d["e"] for d in train])
        self.x_mu, self.x_sd = xs.mean(0), xs.std(0).clamp(min=1e-6)
        self.e_mu, self.e_sd = es.mean(0), es.std(0).clamp(min=1e-6)
        train, val = [self._norm(d) for d in train], [self._norm(d) for d in val]
        self.net = EdgeGNN(xs.shape[1], es.shape[1], self.hidden, self.layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = math.inf, None
        for ep in range(epochs):
            self.net.train()
            rng.shuffle(train)
            for i in range(0, len(train), batch):
                b = self._collate(train[i : i + batch])
                pred = self.net(b["x"], b["e"], b["ei"], b["inv_deg"])
                loss = ((pred - b["target"])[b["mask"]] ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            v = self._val_loss(val)
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in self.net.state_dict().items()}
            if log:
                log(f"  epoch {ep + 1:3d} val log-MSE {v:.5f}")
        self.net.load_state_dict(best_state)
        self.best_val = best
        return self

    @torch.no_grad()
    def _val_loss(self, val: list[dict]) -> float:
        self.net.eval()
        tot = cnt = 0.0
        for i in range(0, len(val), 32):
            b = self._collate(val[i : i + 32])
            pred = self.net(b["x"], b["e"], b["ei"], b["inv_deg"])
            m = b["mask"]
            tot += float(((pred - b["target"])[m] ** 2).sum()); cnt += int(m.sum())
        return tot / cnt

    # ---- inference ----
    @torch.no_grad()
    def predict_sample(self, ds: Dataset, s: Sample) -> np.ndarray:
        """Predicted time for every edge of the sample (closed edges included; callers fix them)."""
        self.net.eval()
        d = self._collate([self._norm(self._prep(ds, s))])
        out = self.net(d["x"], d["e"], d["ei"], d["inv_deg"])
        return (torch.exp(out) * d["ft"]).numpy()

    def predict_split(self, ds: Dataset, split: str) -> np.ndarray:
        """Predictions for non-closed rows, in the row order of `dataset.tabular(ds, split)`."""
        return np.concatenate([self.predict_sample(ds, s)[~s.closed] for s in ds.splits[split]])
