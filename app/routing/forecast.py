"""Forecast models for E13. Every model predicts the slowdown time / free-flow time at step t+h.

TableForecast: mean slowdown per (edge type, hour of the target time) - knows the daily profile, not events.
GBDTForecast : gradient boosting on static features + horizon + lagged sparse-sensor features.
Persistence  : a nowcast (h = 0 model) reused for every horizon; PersistTrue reuses the true current times.
"""
import numpy as np

from .baselines import GBDT
from .features import EDGE_TYPES

N_TYPES = len(EDGE_TYPES)


class TableForecast:
    name = "table"

    def __init__(self, n_static: int):
        self.col_hour = n_static + 2  # target hour column

    def _keys(self, X):
        return X[:, :N_TYPES].argmax(1), X[:, self.col_hour].astype(int)

    def fit(self, X, y, ft):
        typ, hour = self._keys(X)
        ratio = y / ft
        self.table = {}
        for k in set(zip(typ.tolist(), hour.tolist())):
            m = (typ == k[0]) & (hour == k[1])
            self.table[k] = float(ratio[m].mean())
        self.type_mean = {t: float(ratio[typ == t].mean()) for t in set(typ.tolist())}
        self.global_mean = float(ratio.mean())
        return self

    def predict(self, X, ft):
        typ, hour = self._keys(X)
        r = [self.table.get((t, h), self.type_mean.get(t, self.global_mean)) for t, h in zip(typ.tolist(), hour.tolist())]
        return np.array(r, dtype=np.float64) * ft


class GBDTForecast:
    name = "gbdt_lags"

    def __init__(self, seed: int = 0, max_iter: int = 300):
        self.model = GBDT(seed=seed, max_iter=max_iter)

    def fit(self, X, y, ft):
        self.model.fit(X, y, ft)
        return self

    def predict(self, X, ft):
        return self.model.predict(X, ft).astype(np.float64)
