"""Plain graph container used by the routing experiments (separate from the mall API graph)."""
from dataclasses import dataclass, field


@dataclass
class Graph:
    coords: list[tuple[float, float]]
    # adj[u] = list of (v, cost); undirected graphs store both directions
    adj: list[list[tuple[int, float]]]
    # one record per undirected edge: (u, v, length). Index in this list = edge id.
    edges: list[tuple[int, int, float]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.coords)

    def with_edge_costs(self, costs: list[float]) -> "Graph":
        """Same topology, new per-edge costs (indexed like `edges`)."""
        if len(costs) != len(self.edges):
            raise ValueError("costs must have one value per edge")
        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        for (u, v, _), c in zip(self.edges, costs):
            adj[u].append((v, c))
            adj[v].append((u, c))
        return Graph(self.coords, adj, self.edges)
