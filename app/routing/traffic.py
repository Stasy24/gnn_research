"""Synthetic walking-time simulator: edge time depends on time of day and on crowding that spills over to neighbours.

This is a *model*, not measurements. Conclusions drawn from it hold for the model only (see TZ, section 4.3).
"""
import math
import random

from .graph import Graph

WALK_SPEED = 1.3  # m/s free walking speed


def daily_profile(hour: float) -> float:
    """Crowd level in [0, 1]: lunch peak ~13:00, evening peak ~18:30, near zero at night."""
    peak = lambda mu, sig: math.exp(-((hour - mu) ** 2) / (2 * sig**2))  # noqa: E731
    return min(1.0, 0.7 * peak(13.0, 1.5) + 1.0 * peak(18.5, 2.0))


def hub_weights(g: Graph, n_hubs: int, seed: int = 0) -> list[float]:
    """Static per-node attractiveness: a few hubs (food court, entrance) with a decaying halo."""
    rng = random.Random(seed)
    hubs = rng.sample(range(g.n), min(n_hubs, g.n))
    radius = 6.0
    w = [0.0] * g.n
    for h in hubs:
        hx, hy = g.coords[h]
        for v, (x, y) in enumerate(g.coords):
            w[v] = max(w[v], math.exp(-math.hypot(x - hx, y - hy) / radius))
    return w


def edge_times(
    g: Graph, hour: float, hubs: list[float], rng: random.Random | None = None, noise: float = 0.1
) -> list[float]:
    """Travel time in seconds for every edge (indexed like g.edges) at the given hour."""
    load = [hubs[v] * daily_profile(hour) for v in range(g.n)]
    # one step of spill-over: crowding on an edge depends on the neighbourhood, not only on its endpoints
    spread = []
    for v in range(g.n):
        nb = [load[u] for u, _ in g.adj[v]]
        spread.append(0.6 * load[v] + 0.4 * (sum(nb) / len(nb) if nb else 0.0))
    times = []
    for u, v, length in g.edges:
        crowd = 0.5 * (spread[u] + spread[v])
        t = length / WALK_SPEED * (1.0 + 2.0 * crowd)
        if rng is not None and noise:
            t *= math.exp(rng.gauss(0.0, noise))
        times.append(t)
    return times
