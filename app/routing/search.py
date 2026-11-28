"""Classical shortest-path algorithms with an expanded-node counter (baselines for the NN methods)."""
import heapq
import math
from dataclasses import dataclass
from typing import Callable

from .graph import Graph

Heuristic = Callable[[int], float]


@dataclass
class SearchResult:
    cost: float
    path: list[int]
    expanded: int  # nodes popped from the open list and expanded


def astar(g: Graph, start: int, goal: int, h: Heuristic | None = None) -> SearchResult:
    """A* with lazy deletion. h=None gives Dijkstra. Raises ValueError if goal unreachable."""
    h = h or (lambda _v: 0.0)
    dist = {start: 0.0}
    prev: dict[int, int] = {}
    closed: set[int] = set()
    heap = [(h(start), 0.0, start)]
    expanded = 0
    while heap:
        _, d, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            break
        for v, w in g.adj[u]:
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd + h(v), nd, v))
    if goal not in closed:
        raise ValueError(f"no path {start} -> {goal}")
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return SearchResult(dist[goal], path[::-1], expanded)


def dijkstra(g: Graph, start: int, goal: int) -> SearchResult:
    return astar(g, start, goal, None)


def sssp(g: Graph, src: int) -> list[float]:
    """Single-source distances to every node (inf if unreachable)."""
    dist = [math.inf] * g.n
    dist[src] = 0.0
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in g.adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


def euclid_heuristic(g: Graph, goal: int, scale: float = 1.0) -> Heuristic:
    """Straight-line distance times `scale`. Admissible iff scale <= cost per metre of the cheapest edge."""
    gx, gy = g.coords[goal]
    coords = g.coords
    return lambda v: scale * math.hypot(coords[v][0] - gx, coords[v][1] - gy)


class ALT:
    """Landmark heuristic: h(v) = max_l |d(l, goal) - d(l, v)|. Admissible and consistent on undirected graphs."""

    def __init__(self, g: Graph, landmarks: list[int]):
        self.landmarks = landmarks
        self.dist = [sssp(g, l) for l in landmarks]

    @classmethod
    def farthest(cls, g: Graph, k: int, seed_node: int = 0) -> "ALT":
        """Pick k landmarks greedily: each one farthest from those already chosen."""
        d0 = sssp(g, seed_node)  # computed once: recomputing it per candidate made landmark selection O(n) SSSPs
        chosen = [max(range(g.n), key=lambda v: _finite(d0[v]))]
        min_d = sssp(g, chosen[0])
        while len(chosen) < k:
            nxt = max(range(g.n), key=lambda v: _finite(min_d[v]))
            chosen.append(nxt)
            d = sssp(g, nxt)
            min_d = [min(a, b) for a, b in zip(min_d, d)]
        return cls(g, chosen)

    def heuristic(self, goal: int) -> Heuristic:
        dg = [d[goal] for d in self.dist]

        def h(v: int) -> float:
            best = 0.0
            for d, gd in zip(self.dist, dg):
                if d[v] != math.inf and gd != math.inf:
                    best = max(best, abs(gd - d[v]))
            return best

        return h


def _finite(x: float) -> float:
    return -1.0 if x == math.inf else x
