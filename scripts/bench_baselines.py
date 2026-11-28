"""Experiment 8.1: expanded nodes and time for Dijkstra, A* (Euclid), ALT on growing synthetic graphs.

Usage: uv run python scripts/bench_baselines.py [--sizes 10 30 100 300] [--queries 100] [--seed 0]
Sizes are grid side lengths (graph has ~side^2 nodes).
"""
import argparse
import random
import statistics
import time

from app.routing.search import ALT, astar, dijkstra, euclid_heuristic
from app.routing.synth import grid_graph


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 100, 300])
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--landmarks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"{'nodes':>8} {'method':<10} {'expanded':>10} {'ms/query':>10}")
    for side in a.sizes:
        g = grid_graph(side, side, drop=0.1, seed=a.seed)
        rng = random.Random(a.seed + 1)
        qs = [(rng.randrange(g.n), rng.randrange(g.n)) for _ in range(a.queries)]
        alt = ALT.farthest(g, a.landmarks)
        methods = {
            "dijkstra": lambda s, t: dijkstra(g, s, t),
            "astar-euc": lambda s, t: astar(g, s, t, euclid_heuristic(g, t)),
            "alt": lambda s, t: astar(g, s, t, alt.heuristic(t)),
        }
        for name, fn in methods.items():
            exp, t0 = [], time.perf_counter()
            for s, t in qs:
                exp.append(fn(s, t).expanded)
            ms = (time.perf_counter() - t0) / len(qs) * 1000
            print(f"{g.n:>8} {name:<10} {statistics.mean(exp):>10.0f} {ms:>10.2f}")


if __name__ == "__main__":
    main()
