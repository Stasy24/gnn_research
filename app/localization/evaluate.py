import math
from dataclasses import dataclass, field

import numpy as np

THRESHOLDS_M = (0.5, 1.0, 2.0)


@dataclass
class Sample:
    name: str
    true_x: float
    true_y: float
    true_floor: int
    pred_x: float | None = None  # None = rejected / not recognised
    pred_y: float | None = None
    pred_floor: int | None = None
    confidence: float | None = None

    @property
    def recognised(self) -> bool:
        return self.pred_x is not None

    @property
    def floor_ok(self) -> bool:
        return self.recognised and self.pred_floor == self.true_floor

    @property
    def error_m(self) -> float:
        """Euclidean error; infinite if rejected or wrong floor (a wrong-floor answer is a failure)."""
        if not self.floor_ok:
            return math.inf
        return math.hypot(self.pred_x - self.true_x, self.pred_y - self.true_y)


@dataclass
class Report:
    n: int
    rejected_rate: float
    floor_accuracy: float  # among recognised
    median_error_m: float | None  # among correct-floor answers
    p90_error_m: float | None
    recall: dict[float, float] = field(default_factory=dict)  # share of ALL queries within threshold

    def format(self) -> str:
        med = "n/a" if self.median_error_m is None else f"{self.median_error_m:.2f} m"
        p90 = "n/a" if self.p90_error_m is None else f"{self.p90_error_m:.2f} m"
        lines = [
            f"queries:            {self.n}",
            f"rejected:           {self.rejected_rate:.1%}",
            f"floor accuracy:     {self.floor_accuracy:.1%}  (of recognised)",
            f"median error:       {med}  (correct floor only)",
            f"90th pct error:     {p90}",
        ]
        lines += [f"within {t:>3} m:      {r:.1%}  (of all queries)" for t, r in self.recall.items()]
        return "\n".join(lines)


def compute_report(samples: list[Sample]) -> Report:
    n = len(samples)
    if n == 0:
        raise ValueError("No samples")
    recognised = [s for s in samples if s.recognised]
    errors = np.array([s.error_m for s in samples if s.floor_ok])
    return Report(
        n=n,
        rejected_rate=1 - len(recognised) / n,
        floor_accuracy=(sum(s.floor_ok for s in recognised) / len(recognised)) if recognised else 0.0,
        median_error_m=float(np.median(errors)) if errors.size else None,
        p90_error_m=float(np.percentile(errors, 90)) if errors.size else None,
        recall={t: sum(s.error_m <= t for s in samples) / n for t in THRESHOLDS_M},
    )
