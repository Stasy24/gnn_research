"""Image -> embedding. Swappable: the index and locator only see numpy vectors."""
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    def embed(self, image: Image.Image) -> np.ndarray: ...


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class ThumbnailEmbedder:
    """Baseline without ML: grayscale thumbnail, mean-centred. Used in tests and as a lower bound
    in the experiments chapter."""

    def __init__(self, size: int = 24):
        self.size = size

    def embed(self, image: Image.Image) -> np.ndarray:
        a = np.asarray(image.convert("L").resize((self.size, self.size)), dtype=np.float32)
        return _unit(a - a.mean())


class DinoV2Embedder:
    """DINOv2 global descriptor (CLS token). Requires optional deps: `uv sync --group ml`."""

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def embed(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        return _unit(out.last_hidden_state[:, 0].cpu().numpy())
