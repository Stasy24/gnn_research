"""Non-graph baselines for predicting edge times.

All predict the multiplicative slowdown r = time / free_flow_time, so predicted time = r * free_flow_time.
They see the same inputs as the GNN except that they have no access to neighbouring edges.
"""
import numpy as np

from .dataset import HOUR_COL, N_TYPE_COLS


class FreeFlow:
    """B0, "length / speed": ignores crowding entirely."""

    name = "free_flow"

    def fit(self, X: np.ndarray, y: np.ndarray, ft: np.ndarray) -> "FreeFlow":
        return self

    def predict(self, X: np.ndarray, ft: np.ndarray) -> np.ndarray:
        return ft.copy()


class TypeHourTable:
    """B1: mean slowdown per (edge type, hour) from the training set. Knows the daily profile, not events."""

    name = "type_hour_table"

    def fit(self, X, y, ft):
        typ = X[:, :N_TYPE_COLS].argmax(1)
        hour = X[:, HOUR_COL].astype(int)
        ratio = y / ft
        self.table: dict[tuple[int, int], float] = {}
        for k in set(zip(typ.tolist(), hour.tolist())):
            m = (typ == k[0]) & (hour == k[1])
            self.table[k] = float(ratio[m].mean())
        self.type_mean = {t: float(ratio[typ == t].mean()) for t in set(typ.tolist())}
        self.global_mean = float(ratio.mean())
        return self

    def predict(self, X, ft):
        typ = X[:, :N_TYPE_COLS].argmax(1).tolist()
        hour = X[:, HOUR_COL].astype(int).tolist()
        r = [
            self.table.get((t, h), self.type_mean.get(t, self.global_mean)) for t, h in zip(typ, hour)
        ]
        return np.array(r, dtype=np.float32) * ft


class GBDT:
    """B2: gradient boosting (histogram) on the per-edge table, target log(slowdown)."""

    name = "gbdt"

    def __init__(self, seed: int = 0, max_iter: int = 300):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
        )

    def fit(self, X, y, ft):
        self.model.fit(X, np.log(y / ft))
        return self

    def predict(self, X, ft):
        return np.exp(self.model.predict(X)).astype(np.float32) * ft
