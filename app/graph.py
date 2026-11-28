import heapq
import math

from .models import Edge, Node, Position

FLOOR_CHANGE_COST = 15.0  # metres-equivalent penalty for changing floor


class NoRoute(Exception):
    pass


class MallGraph:
    def __init__(self, nodes: list[Node], edges: list[Edge]):
        self.nodes = {n.id: n for n in nodes}
        self.adj: dict[str, list[tuple[str, float, bool]]] = {n.id: [] for n in nodes}
        for e in edges:
            if e.a not in self.nodes or e.b not in self.nodes:
                raise ValueError(f"Edge references unknown node: {e.a} - {e.b}")
            cost = e.cost if e.cost is not None else self._default_cost(e.a, e.b)
            self.adj[e.a].append((e.b, cost, e.accessible))
            self.adj[e.b].append((e.a, cost, e.accessible))

    def _default_cost(self, a: str, b: str) -> float:
        na, nb = self.nodes[a], self.nodes[b]
        if na.floor != nb.floor:
            return FLOOR_CHANGE_COST
        return math.hypot(na.x - nb.x, na.y - nb.y)

    def nearest_node(self, pos: Position) -> str:
        candidates = [n for n in self.nodes.values() if n.floor == pos.floor]
        if not candidates:
            raise NoRoute(f"No nodes on floor {pos.floor}")
        return min(candidates, key=lambda n: math.hypot(n.x - pos.x, n.y - pos.y)).id

    def shortest_path(self, start: str, goal: str, accessible: bool = False) -> tuple[float, list[str]]:
        if start not in self.nodes or goal not in self.nodes:
            raise NoRoute("Unknown start or goal node")
        dist = {start: 0.0}
        prev: dict[str, str] = {}
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if u == goal:
                break
            if d > dist.get(u, math.inf):
                continue
            for v, cost, ok in self.adj[u]:
                if accessible and not ok:
                    continue
                nd = d + cost
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if goal not in dist:
            raise NoRoute(f"No route from {start} to {goal}")
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return dist[goal], path[::-1]
