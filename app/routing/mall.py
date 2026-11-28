"""Procedural multi-floor shopping-mall generator (1-4 floors).

Produces a `Mall`: the plain routing `Graph` (2D coordinates, edge length in metres) plus node and edge
attributes needed by the scenario simulator and the learning models.

Layout of one floor: a rectilinear corridor ring (rectangle, L or U footprint) with 2-4 spoke corridors
that meet in the central atrium node; shops hang off corridor nodes through door edges. Vertical connectors
(escalators, lifts, stairs) are chains of nodes that share their (x, y) across floors, each linked to the
corridor of its floor by a short link edge.

Simplifications (stated as limits of the model, not of reality):
- all floors share one footprint; the atrium is a single node, not a void;
- every edge is undirected (an escalator pair is one edge with the capacity of both);
- capacities, widths and speeds are model parameters, not measurements.

Euclidean distance between 2D coordinates never exceeds an edge length (vertical edges have equal 2D
endpoints, link edges are >= 0), so the Euclidean heuristic stays admissible on `graph` weighted by length.
"""
import math
import random
from dataclasses import dataclass, field

from .graph import Graph

# node types
CORRIDOR, ATRIUM, STORE, ANCHOR, FOOD_COURT, CINEMA, RESTROOM, ENTRANCE = (
    "corridor", "atrium", "store", "anchor", "food_court", "cinema", "restroom", "entrance",
)
ESCALATOR_N, LIFT_N, STAIRS_N = "escalator_node", "lift_node", "stairs_node"
# edge types
E_CORRIDOR, E_SPOKE, E_DOOR, E_LINK, E_ESCALATOR, E_LIFT, E_STAIRS, E_ENTRANCE = (
    "corridor", "spoke", "door", "link", "escalator", "lift", "stairs", "entrance",
)

FLOOR_HEIGHT = 5.0  # m
LINK_LENGTH = 3.0  # m, corridor -> connector entrance
VERTICAL_LENGTH = {E_ESCALATOR: 10.0, E_STAIRS: 8.0, E_LIFT: FLOOR_HEIGHT}
# persons per minute per metre of width (corridor/door) or per edge (vertical connectors)
FLOW_PER_M = {E_CORRIDOR: 80.0, E_SPOKE: 80.0, E_DOOR: 60.0, E_LINK: 60.0, E_ENTRANCE: 70.0}
VERTICAL_CAPACITY = {E_ESCALATOR: 100.0, E_STAIRS: 120.0, E_LIFT: 12.0}
VERTICAL_WIDTH = {E_ESCALATOR: 1.2, E_STAIRS: 3.0, E_LIFT: 2.0}
ACCESSIBLE = {E_ESCALATOR: False, E_STAIRS: False}  # everything else is accessible


@dataclass
class Mall:
    graph: Graph
    node_type: list[str]
    node_floor: list[int]
    edge_type: list[str]  # indexed like graph.edges
    edge_width: list[float]
    edge_capacity: list[float]
    edge_accessible: list[bool]
    floors: int
    shape: str
    seed: int
    meta: dict = field(default_factory=dict)

    def nodes_of(self, *types: str, floor: int | None = None) -> list[int]:
        return [
            v for v, t in enumerate(self.node_type)
            if t in types and (floor is None or self.node_floor[v] == floor)
        ]

    def edges_of(self, *types: str) -> list[int]:
        return [i for i, t in enumerate(self.edge_type) if t in types]


def _polygon(shape: str, w: float, h: float) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """Counter-clockwise rectilinear footprint and an atrium centre from which axis rays stay inside."""
    if shape == "rect":
        return [(0, 0), (w, 0), (w, h), (0, h)], (w / 2, h / 2)
    if shape == "L":
        a, b = 0.55 * w, 0.55 * h
        return [(0, 0), (w, 0), (w, b), (a, b), (a, h), (0, h)], (0.3 * w, 0.4 * h)
    if shape == "U":
        b = 0.5 * h
        return (
            [(0, 0), (w, 0), (w, h), (0.65 * w, h), (0.65 * w, b), (0.35 * w, b), (0.35 * w, h), (0, h)],
            (0.5 * w, 0.3 * h),
        )
    raise ValueError(f"unknown shape {shape!r}")


def _ray_hit(poly, c, d):
    """First boundary point hit by the axis-parallel ray from c in direction d, and the edge index."""
    best = None
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if d[0] != 0 and x1 == x2:  # horizontal ray vs vertical edge
            t = (x1 - c[0]) / d[0]
            if t > 1e-9 and min(y1, y2) - 1e-9 <= c[1] <= max(y1, y2) + 1e-9 and (best is None or t < best[0]):
                best = (t, (x1, c[1]), i)
        elif d[1] != 0 and y1 == y2:  # vertical ray vs horizontal edge
            t = (y1 - c[1]) / d[1]
            if t > 1e-9 and min(x1, x2) - 1e-9 <= c[0] <= max(x1, x2) + 1e-9 and (best is None or t < best[0]):
                best = (t, (c[0], y1), i)
    assert best is not None, "ray left the footprint"
    return best[1], best[2]


def _skeleton(rng: random.Random, shape: str, w: float, h: float, spacing: float):
    """Corridor skeleton shared by all floors: points, edges (i, j, type, width), atrium index, ring ids."""
    poly, centre = _polygon(shape, w, h)
    dirs = [(-1, 0), (1, 0)] + ([(0, -1), (0, 1)] if rng.random() < 0.6 else [])
    hits = [_ray_hit(poly, centre, d) for d in dirs]
    # insert spoke end points into the ring polygon
    ring = [list(p) for p in poly]
    inserts: dict[int, list[tuple[float, float]]] = {}
    for p, ei in hits:
        inserts.setdefault(ei, []).append(p)
    ring_pts: list[tuple[float, float]] = []
    for i, p in enumerate(poly):
        ring_pts.append(p)
        q = poly[(i + 1) % len(poly)]
        for hp in sorted(inserts.get(i, []), key=lambda r: math.hypot(r[0] - p[0], r[1] - p[1])):
            if hp != p and hp != q:
                ring_pts.append(hp)

    pts: list[tuple[float, float]] = []
    index: dict[tuple[float, float], int] = {}

    def pid(p):
        key = (round(p[0], 3), round(p[1], 3))
        if key not in index:
            index[key] = len(pts)
            pts.append(key)
        return index[key]

    edges: list[tuple[int, int, str, float]] = []
    ring_width = rng.uniform(5.0, 7.0)
    spoke_width = rng.uniform(7.0, 10.0)

    def sample(a, b, etype, width):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, round(length / spacing))
        prev = pid(a)
        for s in range(1, k + 1):
            cur = pid((a[0] + (b[0] - a[0]) * s / k, a[1] + (b[1] - a[1]) * s / k))
            edges.append((prev, cur, etype, width))
            prev = cur

    for i, p in enumerate(ring_pts):
        sample(p, ring_pts[(i + 1) % len(ring_pts)], E_CORRIDOR, ring_width)
    n_ring = len(pts)
    atrium = pid(centre)
    for p, _ in hits:
        sample(centre, p, E_SPOKE, spoke_width)
    return pts, edges, atrium, n_ring


def generate_mall(
    seed: int = 0,
    floors: int | None = None,
    shape: str | None = None,
    spacing: float = 10.0,
    store_prob: float = 0.75,
    size: float = 1.0,
) -> Mall:
    rng = random.Random(seed)
    floors = floors if floors is not None else rng.randint(1, 4)
    if not 1 <= floors <= 4:
        raise ValueError("floors must be in 1..4")
    shape = shape or rng.choice(["rect", "L", "U"])
    w, h = rng.uniform(90, 160) * size, rng.uniform(60, 100) * size  # size > 1: larger mall (scaling tests)
    pts, sk_edges, atrium, n_ring = _skeleton(rng, shape, w, h, spacing)

    coords: list[tuple[float, float]] = []
    ntype: list[str] = []
    nfloor: list[int] = []
    edges: list[tuple[int, int, float]] = []
    etype: list[str] = []
    ewidth: list[float] = []

    def add_node(xy, t, f):
        coords.append(xy)
        ntype.append(t)
        nfloor.append(f)
        return len(coords) - 1

    def add_edge(u, v, t, width, length=None):
        if length is None:
            length = math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])
        edges.append((u, v, length))
        etype.append(t)
        ewidth.append(width)

    # corridor skeleton on every floor
    base: list[list[int]] = []  # base[f][skeleton point] -> global node id
    for f in range(floors):
        ids = [add_node(p, ATRIUM if i == atrium else CORRIDOR, f) for i, p in enumerate(pts)]
        base.append(ids)
        for i, j, t, wd in sk_edges:
            add_edge(ids[i], ids[j], t, wd)

    deg = [0] * len(pts)
    for i, j, *_ in sk_edges:
        deg[i] += 1
        deg[j] += 1
    nbrs: list[list[int]] = [[] for _ in pts]
    for i, j, *_ in sk_edges:
        nbrs[i].append(j)
        nbrs[j].append(i)

    # shops on both sides of straight corridor nodes
    depth = 8.0
    shops_by_floor: list[list[int]] = [[] for _ in range(floors)]
    for f in range(floors):
        for i, p in enumerate(pts):
            if deg[i] != 2 or i == atrium:
                continue
            a, b = pts[nbrs[i][0]], pts[nbrs[i][1]]
            tx, ty = b[0] - a[0], b[1] - a[1]
            norm = math.hypot(tx, ty)
            if norm == 0:
                continue
            tx, ty = tx / norm, ty / norm
            if abs(tx) > 1e-6 and abs(ty) > 1e-6:  # corner: skip
                continue
            for sx, sy in ((-ty, tx), (ty, -tx)):
                if rng.random() < store_prob:
                    s = add_node((p[0] + sx * depth, p[1] + sy * depth), STORE, f)
                    add_edge(base[f][i], s, E_DOOR, rng.uniform(2.5, 4.5))
                    shops_by_floor[f].append(s)

    # special nodes: retype existing shops, ensure the mall has what the scenarios need
    top = floors - 1

    def retype(f, t, k):
        pool = [s for s in shops_by_floor[f] if ntype[s] == STORE]
        rng.shuffle(pool)
        for s in pool[:k]:
            ntype[s] = t

    for f in range(floors):
        retype(f, RESTROOM, 2)
    retype(0, ANCHOR, 1)
    if floors > 1:
        retype(top, ANCHOR, 1)
    retype(min(1, top), FOOD_COURT, 2)
    retype(top, CINEMA, 1)

    # entrances on the ground floor: outside the ring, attached to ring nodes
    ring_nodes = [i for i in range(n_ring) if deg[i] == 2]
    rng.shuffle(ring_nodes)
    for i in ring_nodes[: rng.randint(2, 4)]:
        a, b = pts[nbrs[i][0]], pts[nbrs[i][1]]
        tx, ty = b[0] - a[0], b[1] - a[1]
        norm = math.hypot(tx, ty) or 1.0
        # outward normal: pick the side whose probe point lies farther from the centroid
        cx, cy = pts[atrium]
        cands = [(-ty / norm, tx / norm), (ty / norm, -tx / norm)]
        nx, ny = max(cands, key=lambda c: math.hypot(pts[i][0] + c[0] * 3 - cx, pts[i][1] + c[1] * 3 - cy))
        e = add_node((pts[i][0] + nx * 6, pts[i][1] + ny * 6), ENTRANCE, 0)
        add_edge(base[0][i], e, E_ENTRANCE, rng.uniform(4.0, 8.0))

    # vertical connectors, spread along the ring by farthest-point choice
    if floors > 1:
        want = {E_ESCALATOR: rng.randint(2, 4), E_LIFT: rng.randint(2, 3), E_STAIRS: 2}
        node_kind = {E_ESCALATOR: ESCALATOR_N, E_LIFT: LIFT_N, E_STAIRS: STAIRS_N}
        chosen: list[int] = []
        candidates = [i for i in range(len(pts)) if i != atrium and deg[i] >= 2]
        rng.shuffle(candidates)
        for kind, count in want.items():
            for _ in range(count):
                free = [c for c in candidates if c not in chosen]
                if not free:
                    break
                if chosen:
                    c = max(free, key=lambda c: min(math.dist(pts[c], pts[k]) for k in chosen))
                else:
                    c = free[0]
                chosen.append(c)
                chain = []
                for f in range(floors):
                    cn = add_node(pts[c], node_kind[kind], f)
                    add_edge(base[f][c], cn, E_LINK, VERTICAL_WIDTH[kind], LINK_LENGTH)
                    chain.append(cn)
                for lo, hi in zip(chain, chain[1:]):
                    add_edge(lo, hi, kind, VERTICAL_WIDTH[kind], VERTICAL_LENGTH[kind])

    adj: list[list[tuple[int, float]]] = [[] for _ in coords]
    for u, v, length in edges:
        adj[u].append((v, length))
        adj[v].append((u, length))

    capacity = [
        VERTICAL_CAPACITY[t] if t in VERTICAL_CAPACITY else FLOW_PER_M[t] * wd
        for t, wd in zip(etype, ewidth)
    ]
    accessible = [ACCESSIBLE.get(t, True) for t in etype]
    return Mall(
        Graph(coords, adj, edges), ntype, nfloor, etype, ewidth, capacity, accessible,
        floors, shape, seed, meta={"width": w, "height": h},
    )
