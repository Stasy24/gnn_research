import pytest
import math

from app.localization.evaluate import Sample, compute_report


def test_report_metrics():
    samples = [
        Sample("a", 0, 0, 1, 0.3, 0.0, 1, 0.9),    # 0.3 m
        Sample("b", 0, 0, 1, 0.0, 1.5, 1, 0.8),    # 1.5 m
        Sample("c", 0, 0, 1, 10.0, 0.0, 1, 0.4),   # 10 m
        Sample("d", 0, 0, 1, 0.0, 0.0, 2, 0.9),    # wrong floor -> failure
        Sample("e", 0, 0, 1),                      # rejected
    ]
    r = compute_report(samples)
    assert r.n == 5
    assert r.rejected_rate == pytest.approx(0.2)
    assert r.floor_accuracy == 0.75
    assert r.median_error_m == 1.5
    assert r.recall[0.5] == 0.2 and r.recall[1.0] == 0.2 and r.recall[2.0] == 0.4
    assert math.isinf(samples[3].error_m)


def test_all_rejected():
    r = compute_report([Sample("a", 0, 0, 1)])
    assert r.median_error_m is None and r.recall[2.0] == 0
    assert "n/a" in r.format()
