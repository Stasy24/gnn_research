from dataclasses import dataclass

import numpy as np
from PIL import Image

from .embedder import Embedder
from .index import VectorIndex


@dataclass
class LocalizationResult:
    x: float
    y: float
    floor: int
    confidence: float  # 0..1
    top_similarity: float
    spread_m: float  # how far apart the agreeing neighbours are (smaller = more consistent)


class Locator:
    def __init__(self, embedder: Embedder, index: VectorIndex, k: int = 5,
                 min_similarity: float = 0.3, max_spread_m: float = 8.0,
                 neighbour_margin: float = 0.1):
        self.embedder, self.index, self.k = embedder, index, k
        self.min_similarity, self.max_spread_m = min_similarity, max_spread_m
        self.neighbour_margin = neighbour_margin  # only near-best matches vote on position

    def locate(self, image: Image.Image) -> LocalizationResult | None:
        hits = self.index.search(self.embedder.embed(image), self.k)
        if not hits or hits[0][0] < self.min_similarity:
            return None
        floor = hits[0][1].floor
        top = hits[0][0]
        # never mix floors; ignore matches clearly worse than the best one
        hits = [(s, e) for s, e in hits if e.floor == floor and s >= top - self.neighbour_margin]
        sims = np.array([s for s, _ in hits])
        xy = np.array([[e.x, e.y] for _, e in hits])
        w = np.clip(sims, 1e-6, None) ** 4  # sharpen: best match dominates
        pos = (xy * w[:, None]).sum(0) / w.sum()
        spread = float(np.linalg.norm(xy - pos, axis=1).max())
        # confidence: similarity of best match, discounted when neighbours disagree on position
        conf = float(np.clip(sims[0], 0, 1) * max(0.0, 1 - spread / self.max_spread_m))
        return LocalizationResult(float(pos[0]), float(pos[1]), floor, conf, float(sims[0]), spread)


def aggregate_sweep(results: list[LocalizationResult | None], cluster_radius_m: float = 3.0,
                    min_agree: int = 2) -> tuple[LocalizationResult, int, int] | None:
    """Combine per-frame results from a 360° sweep into one position.

    Each recognised frame votes for a place. We pick the cluster (same floor, within
    cluster_radius_m of a seed frame) with the largest total confidence, so isolated wrong
    matches are outvoted. Returns (result, n_agree, n_recognised) or None if no cluster has at
    least `min_agree` frames (a single recognised frame is accepted only if it is the only
    frame sent).
    """
    rec = [r for r in results if r is not None]
    if not rec:
        return None
    need = min(min_agree, len(results))
    best: list[LocalizationResult] = []
    best_score = -1.0
    for seed in rec:
        cluster = [r for r in rec if r.floor == seed.floor
                   and np.hypot(r.x - seed.x, r.y - seed.y) <= cluster_radius_m]
        score = sum(r.confidence for r in cluster)
        if score > best_score:
            best, best_score = cluster, score
    if len(best) < need:
        return None
    w = np.array([max(r.confidence, 1e-6) for r in best])
    xy = np.array([[r.x, r.y] for r in best])
    pos = (xy * w[:, None]).sum(0) / w.sum()
    support = len(best) / len(rec)  # share of recognised frames that agree
    conf = float(np.mean([r.confidence for r in best]) * support)
    spread = float(np.linalg.norm(xy - pos, axis=1).max())
    merged = LocalizationResult(float(pos[0]), float(pos[1]), best[0].floor, conf,
                                max(r.top_similarity for r in best), spread)
    return merged, len(best), len(rec)
