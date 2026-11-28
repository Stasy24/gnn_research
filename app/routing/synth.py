"""Synthetic graph generators."""
import math
import random

from .graph import Graph


def grid_graph(w: int, h: int, drop: float = 0.1, spacing: float = 1.0, seed: int = 0) -> Graph:
    """w*h lattice, a fraction `drop` of edges removed, positions jittered; largest component kept.

    Edge cost = Euclidean length, so the Euclidean heuristic is admissible and consistent.
    """
    rng = random.Random(seed)
    idx = lambda x, y: y * w + x  # noqa: E731
    coords = [
        (x * spacing + rng.uniform(-0.2, 0.2) * spacing, y * spacing + rng.uniform(-0.2, 0.2) * spacing)
        for y in range(h)
        for x in range(w)
    ]
    raw: list[tuple[int, int]] = []
    for y in range(h):
        for x in range(w):
            if x + 1 < w and rng.random() >= drop:
                raw.append((idx(x, y), idx(x + 1, y)))
            if y + 1 < h and rng.random() >= drop:
                raw.append((idx(x, y), idx(x, y + 1)))
    return _largest_component(coords, raw)


def _largest_component(coords: list[tuple[float, float]], raw: list[tuple[int, int]]) -> Graph:
    n = len(coords)
    nbr: list[list[int]] = [[] for _ in range(n)]
    for u, v in raw:
        nbr[u].append(v)
        nbr[v].append(u)
    comp = [-1] * n
    best: list[int] = []
    for s in range(n):
        if comp[s] != -1:
            continue
        stack, members = [s], [s]
        comp[s] = s
        while stack:
            u = stack.pop()
            for v in nbr[u]:
                if comp[v] == -1:
                    comp[v] = s
                    stack.append(v)
                    members.append(v)
        if len(members) > len(best):
            best = members
    remap = {old: new for new, old in enumerate(sorted(best))}
    new_coords = [coords[old] for old in sorted(best)]
    edges, adj = [], [[] for _ in new_coords]
    for u, v in raw:
        if u in remap and v in remap:
            a, b = remap[u], remap[v]
            length = math.hypot(new_coords[a][0] - new_coords[b][0], new_coords[a][1] - new_coords[b][1])
            edges.append((a, b, length))
            adj[a].append((b, length))
            adj[b].append((a, length))
    return Graph(new_coords, adj, edges)
