"""Edge-weight providers of the routing service. Each returns predicted edge times (seconds, shape (E,)) for the
current step of a live day, using only the sensor feed up to that step (h = 0, nowcast).

Models are trained by `scripts/train_service_models.py`. The ML libraries are imported lazily: if a model file or a
library is missing, the provider is reported as unavailable and the service answers in the classic mode.
"""
import pickle
from pathlib import Path

import numpy as np

from .dyn_dataset import DayData, DynDataset, origin_block

SENSOR_FRAC = 0.10
MODEL_FILES = {"table": "table.pkl", "gbdt": "gbdt_lags.pkl", "gnn": "stgnn_L6.pkl"}


class FreeFlowProvider:
    """Classic mode: length / speed + boarding wait. No model, never fails."""

    name = "classic"

    def predict(self, ds: DynDataset, day: DayData, t: int) -> np.ndarray:
        return ds.malls[day.mall_idx].free_time.astype(np.float64)


class TabularProvider:
    """Table or GBDT forecast on the per-edge feature table of E13 (static features + lagged sensors)."""

    def __init__(self, model, name: str):
        self.model, self.name = model, name

    def predict(self, ds: DynDataset, day: DayData, t: int) -> np.ndarray:
        X = origin_block(ds, day, t, 0, SENSOR_FRAC)
        return np.asarray(self.model.predict(X, ds.malls[day.mall_idx].free_time), dtype=np.float64)


class GNNProvider:
    """Spatio-temporal GNN of E13 (all horizons in one pass; the service uses h = 0)."""

    name = "gnn"

    def __init__(self, model, threads: int = 4):
        import torch

        torch.set_num_threads(threads)
        self.model = model
        if abs(model.frac - SENSOR_FRAC) > 1e-9:
            raise ValueError(f"GNN was trained with {model.frac:.0%} sensors, the service uses {SENSOR_FRAC:.0%}")

    def predict(self, ds: DynDataset, day: DayData, t: int) -> np.ndarray:
        return self.model.predict_origin(ds, day, t)[:, 0]


def load_providers(models_dir: str | Path) -> tuple[dict, dict]:
    """({name: provider}, {name: error}) for every model in MODEL_FILES."""
    d = Path(models_dir)
    providers, errors = {}, {}
    for name, fname in MODEL_FILES.items():
        path = d / fname
        if not path.exists():
            errors[name] = f"model file not found: {path} (run scripts/train_service_models.py)"
            continue
        try:
            with open(path, "rb") as f:
                model = pickle.load(f)
            providers[name] = GNNProvider(model) if name == "gnn" else TabularProvider(model, name)
        except Exception as e:  # noqa: BLE001 - e.g. torch or scikit-learn not installed
            errors[name] = f"{type(e).__name__}: {e}"
    return providers, errors
