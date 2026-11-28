import numpy as np
import pytest

from app.routing.dynamic import (
    N_STEPS, SEEN_KINDS, STEP_H, UNSEEN_KINDS, Day, Event, rollout, sample_day, simulate_day,
)
from app.routing.mall import FOOD_COURT, generate_mall
from app.routing.scenarios import CLOSED_COST, _alive_connected, build_scenario


@pytest.fixture(scope="module")
def mall():
    for s in range(50):
        m = generate_mall(s)
        if m.floors > 1 and m.nodes_of(FOOD_COURT):
            return m
    raise AssertionError("no suitable mall")


def lunch(mall, onset=14.0, duration=1.0):
    inst = build_scenario(mall, "lunch_peak", 0)
    return Event("lunch_peak", dict(inst.sources), frozenset(), frozenset(), onset, duration)


def test_shapes_and_determinism(mall):
    day = sample_day(mall, 3)
    a, b = simulate_day(mall, day, 1), simulate_day(mall, day, 1)
    t, e, n = N_STEPS, len(mall.graph.edges), mall.graph.n
    assert a.load.shape == (t, n) and a.times_clean.shape == (t, e) == a.closed.shape == a.times_noisy.shape
    assert np.array_equal(a.times_noisy, b.times_noisy) and np.array_equal(a.load, b.load)
    assert not np.array_equal(a.times_noisy, simulate_day(mall, day, 2).times_noisy)  # label noise depends on seed
    assert np.array_equal(a.times_clean, simulate_day(mall, day, 2).times_clean)  # truth does not


def test_no_events_is_a_fixed_profile(mall):
    """Without events the day is identical for every seed, so a type x hour table can predict it."""
    a = simulate_day(mall, Day(()), 0).times_clean
    b = simulate_day(mall, sample_day(mall, 5, kinds=()), 9).times_clean
    assert np.array_equal(a, b)


def test_event_times_are_random_and_kinds_respected(mall):
    onsets = {round(e.onset, 3) for s in range(20) for e in sample_day(mall, s).events}
    assert len(onsets) > 10  # not scheduled
    for s in range(20):
        for e in sample_day(mall, s).events:
            assert e.kind in SEEN_KINDS and 10.5 <= e.onset <= 19.5
        for e in sample_day(mall, s, UNSEEN_KINDS).events:
            assert e.kind in UNSEEN_KINDS


def test_closures_keep_the_mall_connected(mall):
    for s in range(30):
        d = sample_day(mall, s, SEEN_KINDS + UNSEEN_KINDS)
        cn = frozenset().union(*[e.closed_nodes for e in d.events])
        ce = frozenset().union(*[e.closed_edges for e in d.events])
        assert _alive_connected(mall, cn, ce)


def test_queue_has_memory(mall):
    """The crowd builds up after the onset and lingers after the end instead of following the event instantly."""
    ev = lunch(mall, onset=14.0, duration=1.0)
    day = Day((ev,))
    run = simulate_day(mall, day, 0)
    base = simulate_day(mall, Day(()), 0)
    fc = mall.nodes_of(FOOD_COURT)[0]
    k = lambda hour: int(round((hour - 10.0) / STEP_H))  # noqa: E731
    gain = run.load[:, fc] - base.load[:, fc]
    assert gain[k(13.9)] < 1e-9  # nothing before the onset
    assert 0 < gain[k(14.25)] < gain[k(14.75)] < gain[k(15.0)]  # keeps rising during the plateau (lag)
    assert gain[k(15.25)] > 0.2 * gain[k(15.1)]  # lingers after the demand dropped


def test_crowd_spreads_with_delay(mall):
    """A neighbour two edges from the source reacts later and less than the source itself."""
    ev = lunch(mall, onset=14.0, duration=2.0)
    run = simulate_day(mall, Day((ev,)), 0)
    base = simulate_day(mall, Day(()), 0)
    g = mall.graph
    src = max(ev.sources, key=ev.sources.get)
    n1 = {u for u, _ in g.adj[src]} - set(ev.sources)
    n2 = {w for u in n1 for w, _ in g.adj[u]} - n1 - set(ev.sources) - {src}
    if not n1 or not n2:
        pytest.skip("source neighbourhood too small")
    gain = run.load - base.load
    k0 = int(round((14.0 - 10.0) / STEP_H))
    a1 = np.mean([gain[k0 + 3, v] for v in n1])
    a2 = np.mean([gain[k0 + 3, v] for v in n2])
    assert gain[k0 + 3, src] > a1 > a2 >= 0


def test_closure_window_and_cost(mall):
    inst = build_scenario(mall, "vertical_outage", 0)
    ev = Event("vertical_outage", {}, frozenset(), inst.closed_edges, 15.0, 1.0)
    run = simulate_day(mall, Day((ev,)), 0)
    e = next(iter(inst.closed_edges))
    inside, before = int((15.5 - 10.0) / STEP_H), int((14.5 - 10.0) / STEP_H)
    assert run.closed[inside, e] and run.times_clean[inside, e] == CLOSED_COST and run.times_noisy[inside, e] == CLOSED_COST
    assert not run.closed[before, e] and run.times_clean[before, e] < CLOSED_COST
    assert not run.closed[int((16.5 - 10.0) / STEP_H), e]


def test_events_slow_edges_and_noise_is_multiplicative(mall):
    run = simulate_day(mall, Day((lunch(mall),)), 0)
    base = simulate_day(mall, Day(()), 0)
    k = int((14.5 - 10.0) / STEP_H)
    assert (run.times_clean[k] >= base.times_clean[k] - 1e-6).all()
    assert (run.times_clean[k] > base.times_clean[k] * 1.05).any()
    ok = ~run.closed
    ratio = run.times_noisy[ok] / run.times_clean[ok]
    assert abs(np.log(ratio).mean()) < 0.01 and 0.05 < np.log(ratio).std() < 0.11


def test_rollout_from_true_state_reproduces_truth(mall):
    """E14 bounds: rolling the dynamics forward from the stored state with all events gives the simulated times."""
    day = Day((lunch(mall, onset=13.0, duration=1.5),))
    run = simulate_day(mall, day, 0)
    for t in (20, 40, 70):
        ro = rollout(mall, run.load[t], t, 9, day.events)
        assert np.allclose(ro, run.times_clean[t + 1:t + 10], rtol=1e-4)


def test_rollout_without_future_event_and_frozen(mall):
    ev = lunch(mall, onset=14.0, duration=1.0)
    run = simulate_day(mall, Day((ev,)), 0)
    t = int(round((13.5 - 10.0) / STEP_H))  # before the onset
    blind = rollout(mall, run.load[t], t, 9, ())  # the event has not started: unknown
    assert np.allclose(blind[-1], simulate_day(mall, Day(()), 0).times_clean[t + 9], rtol=1e-4)
    assert (run.times_clean[t + 9] > blind[-1] * 1.05).any()
    t = int(round((14.5 - 10.0) / STEP_H))  # plateau ends at 15:00, ramp down until 15:10
    frozen = rollout(mall, run.load[t], t, 9, (ev,), freeze=True)
    assert (frozen[-1] > run.times_clean[t + 9] * 1.02).any()  # frozen at plateau: misses the end of the event
