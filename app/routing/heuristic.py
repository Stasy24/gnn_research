"""Learned A* heuristic ("neural ALT"): a GNN embeds every node of the current weighted graph into R^k and
h(v, t) = max_i alpha_i * |z_i(v) - z_i(t)|  (L-infinity norm, the same form as ALT where z_i = distance to landmark i).

Why this form. Each coordinate is trained so that |z_i(u) - z_i(v)| <= w(u, v) on every edge (soft penalty) and
max_i |z_i(s) - z_i(t)| ~ d(s, t) on sampled pairs. At query time the constraint is *checked on the actual weights*
in O(E): alpha_i = min(1, min_e w_e / |z_i(u) - z_i(v)|), per coordinate. Along any path the triangle inequality
then gives h(s, t) <= d(s, t) (admissible) and |h(u) - h(v)| <= w(u, v) (consistent), whatever the network outputs.
So A* with the certified heuristic returns an optimal path; the learned part only decides how tight h is.
(An L2 embedding with the same constraint cannot follow rectilinear corridors and stays loose, see PROGRESS.)
max(h_learned, scaled Euclid) is again admissible and consistent. Uncertified variants (alpha = 1, or scaled up)
trade optimality for fewer expanded nodes and are measured separately (Pareto).

The search graph contains only open edges (closures are known to the operator).
"""
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .dataset import Dataset, MallData, Sample
from .gnn import _hour_feats, _Layer, _mlp
from .graph import Graph
from .search import sssp

UNIT = 100.0  # seconds per embedding unit


def open_graph(md: MallData, times: np.ndarray, closed: np.ndarray) -> tuple[Graph, np.ndarray, np.ndarray]:
    """Search graph without closed edges. Returns (graph, costs of open edges, open-edge mask)."""
    keep = ~closed
    g0 = md.mall.graph
    edges = [e for e, k in zip(g0.edges, keep) if k]
    costs = np.asarray(times, dtype=np.float64)[keep]
    adj: list[list[tuple[int, float]]] = [[] for _ in range(g0.n)]
    for (u, v, _), c in zip(edges, costs):
        adj[u].append((v, float(c)))
        adj[v].append((u, float(c)))
    return Graph(g0.coords, adj, edges), costs, keep


def euclid_scale(g: Graph, costs: np.ndarray) -> float:
    """Largest safe seconds-per-metre factor: min over edges of cost / length (2D distance <= edge length)."""
    return float(min(c / l for (_, _, l), c in zip(g.edges, costs) if l > 0))


def certify_scale(Z: np.ndarray, eu: np.ndarray, ev: np.ndarray, w: np.ndarray) -> np.ndarray:
    """alpha_i in (0, 1] per coordinate such that alpha_i * UNIT * |z_i(u) - z_i(v)| <= w on every open edge."""
    d = UNIT * np.abs(Z[eu] - Z[ev])  # (E, k)
    if len(d) == 0:
        return np.ones(Z.shape[1])
    ratio = np.where(d > 0, w[:, None] / np.maximum(d, 1e-12), np.inf)
    return np.minimum(1.0, ratio.min(axis=0))


def h_array(Z: np.ndarray, target: int, alpha: np.ndarray | float = 1.0) -> np.ndarray:
    """h(v, target) for all v: max over coordinates of alpha_i * UNIT * |z_i(v) - z_i(target)|."""
    return (np.abs(Z - Z[target]) * np.asarray(alpha)).max(axis=1) * UNIT


class HeuristicNet(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 64, layers: int = 4, k: int = 16):
        super().__init__()
        self.node_in = _mlp(node_dim, hidden, hidden)
        self.edge_in = _mlp(edge_dim, hidden, hidden)
        self.layers = nn.ModuleList(_Layer(hidden) for _ in range(layers))
        self.out = _mlp(hidden, hidden, k)

    def forward(self, x, ef, ei, inv_deg):
        h, e = self.node_in(x), self.edge_in(ef)
        for layer in self.layers:
            h = layer(h, e, ei, inv_deg)
        return self.out(h)


@dataclass
class _Snap:
    x: torch.Tensor
    e: torch.Tensor
    ei: torch.Tensor
    inv_deg: torch.Tensor
    w: torch.Tensor  # open-edge costs, seconds
    ps: torch.Tensor  # pair sources / targets (local node ids) and distances
    pt: torch.Tensor
    pd: torch.Tensor


class HeuristicModel:
    name = "learned"

    def __init__(
        self, hidden: int = 64, layers: int = 4, k: int = 16, seed: int = 0, n_sources: int = 16,
        mu: float = 5.0, mu_max: float = 0.0, margin: float = 1.0,
    ):
        self.hidden, self.layers, self.k, self.seed, self.n_sources = hidden, layers, k, seed, n_sources
        # edge-constraint weights: mean violation, worst violation in the batch, and target margin (<1 = slack)
        self.mu, self.mu_max, self.margin = mu, mu_max, margin
        self.net: HeuristicNet | None = None

    # ---- inputs ----
    def _inputs(self, md: MallData, s: Sample, times: np.ndarray):
        g, costs, keep = open_graph(md, times, s.closed)
        n = g.n
        xy_m = np.array(md.mall.graph.coords, dtype=np.float32) / UNIT
        wh = np.tile(np.array([md.mall.meta["width"], md.mall.meta["height"]], dtype=np.float32) / UNIT, (n, 1))
        x = np.concatenate([md.node_static, xy_m, wh, np.tile(_hour_feats(s.hour), (n, 1))], axis=1)
        ft = md.free_time[keep]
        e = np.concatenate(
            [md.edge_static[keep], np.log(costs)[:, None].astype(np.float32),
             np.log(costs / ft)[:, None].astype(np.float32)], axis=1,
        )
        ei = torch.from_numpy(md.edge_index[:, keep])
        one = torch.ones(ei.shape[1])
        deg = torch.zeros(n).index_add_(0, ei[0], one).index_add_(0, ei[1], one)
        return g, costs, torch.from_numpy(x), torch.from_numpy(e.astype(np.float32)), ei, 1.0 / deg.clamp(min=1.0)

    def _snap(self, ds: Dataset, s: Sample, rng: random.Random) -> _Snap:
        md = ds.malls[s.mall_idx]
        g, costs, x, e, ei, inv = self._inputs(md, s, s.y)
        alive = [v for v in range(g.n) if g.adj[v]]
        srcs = rng.sample(alive, min(self.n_sources, len(alive)))
        ps, pt, pd = [], [], []
        for a in srcs:
            d = np.array(sssp(g, a))
            ok = np.isfinite(d)
            ok[a] = False
            idx = np.nonzero(ok)[0]
            ps.append(np.full(len(idx), a)); pt.append(idx); pd.append(d[idx])
        return _Snap(
            x, e, ei, inv, torch.from_numpy(costs.astype(np.float32)),
            torch.from_numpy(np.concatenate(ps)), torch.from_numpy(np.concatenate(pt)),
            torch.from_numpy(np.concatenate(pd).astype(np.float32)),
        )

    def _norm(self, sn: _Snap) -> _Snap:
        return _Snap((sn.x - self.x_mu) / self.x_sd, (sn.e - self.e_mu) / self.e_sd, sn.ei, sn.inv_deg, sn.w, sn.ps, sn.pt, sn.pd)

    @staticmethod
    def _collate(items: list[_Snap]) -> dict:
        off, out = 0, {k: [] for k in ("x", "e", "ei", "inv", "w", "ps", "pt", "pd")}
        for s in items:
            out["x"].append(s.x); out["e"].append(s.e); out["ei"].append(s.ei + off); out["inv"].append(s.inv_deg)
            out["w"].append(s.w); out["ps"].append(s.ps + off); out["pt"].append(s.pt + off); out["pd"].append(s.pd)
            off += s.x.shape[0]
        return {k: (torch.cat(v, 1) if k == "ei" else torch.cat(v)) for k, v in out.items()}

    def _loss(self, b: dict, lam: float = 1.5) -> torch.Tensor:
        z = self.net(b["x"], b["e"], b["ei"], b["inv"])
        pred = (z[b["ps"]] - z[b["pt"]]).abs().max(dim=1).values
        err = pred - b["pd"] / UNIT
        pair = torch.where(err > 0, lam * err, -err).mean()
        ed = (z[b["ei"][0]] - z[b["ei"][1]]).abs()  # (E, k): every coordinate must be 1-Lipschitz
        viol = torch.relu(ed - self.margin * b["w"][:, None] / UNIT)
        return pair + self.mu * viol.mean() + self.mu_max * viol.max()

    # ---- training ----
    def fit(self, ds: Dataset, epochs: int = 30, batch: int = 8, lr: float = 2e-3, log=None) -> "HeuristicModel":
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        train = [self._snap(ds, s, rng) for s in ds.splits["train"]]
        val = [self._snap(ds, s, rng) for s in ds.splits["val"]]
        xs, es = torch.cat([t.x for t in train]), torch.cat([t.e for t in train])
        self.x_mu, self.x_sd = xs.mean(0), xs.std(0).clamp(min=1e-6)
        self.e_mu, self.e_sd = es.mean(0), es.std(0).clamp(min=1e-6)
        train, val = [self._norm(t) for t in train], [self._norm(t) for t in val]
        self.net = HeuristicNet(xs.shape[1], es.shape[1], self.hidden, self.layers, self.k)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = math.inf, None
        for ep in range(epochs):
            self.net.train()
            rng.shuffle(train)
            for i in range(0, len(train), batch):
                loss = self._loss(self._collate(train[i : i + batch]))
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            self.net.eval()
            with torch.no_grad():
                v = float(np.mean([float(self._loss(self._collate(val[i : i + 16]))) for i in range(0, len(val), 16)]))
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in self.net.state_dict().items()}
            if log:
                log(f"  epoch {ep + 1:3d} val loss {v:.5f}")
        self.net.load_state_dict(best_state)
        self.best_val = best
        return self

    # ---- inference ----
    @torch.no_grad()
    def embed(self, ds: Dataset, s: Sample, times: np.ndarray) -> tuple[Graph, np.ndarray, np.ndarray, np.ndarray]:
        """Per-snapshot setup: embeddings Z (N, k) for the open graph with these weights, and the alpha certificate.

        Returns (graph, Z, costs of open edges, alpha vector of length k).
        """
        md = ds.malls[s.mall_idx]
        g, costs, x, e, ei, inv = self._inputs(md, s, times)
        self.net.eval()
        Z = self.net((x - self.x_mu) / self.x_sd, (e - self.e_mu) / self.e_sd, ei, inv).numpy().astype(np.float64)
        alpha = certify_scale(Z, ei[0].numpy(), ei[1].numpy(), costs)
        return g, Z, costs, alpha

    # ---- persistence ----
    def save(self, path: str) -> None:
        torch.save({
            "cfg": dict(hidden=self.hidden, layers=self.layers, k=self.k, seed=self.seed),
            "state": self.net.state_dict(), "x_mu": self.x_mu, "x_sd": self.x_sd, "e_mu": self.e_mu, "e_sd": self.e_sd,
            "node_dim": self.x_mu.shape[0], "edge_dim": self.e_mu.shape[0],
        }, path)

    @classmethod
    def load(cls, path: str) -> "HeuristicModel":
        d = torch.load(path, weights_only=True)
        m = cls(**d["cfg"])
        m.x_mu, m.x_sd, m.e_mu, m.e_sd = d["x_mu"], d["x_sd"], d["e_mu"], d["e_sd"]
        m.net = HeuristicNet(d["node_dim"], d["edge_dim"], m.hidden, m.layers, m.k)
        m.net.load_state_dict(d["state"])
        m.net.eval()
        return m
