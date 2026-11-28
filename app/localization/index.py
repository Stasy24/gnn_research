from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MapEntry:
    x: float
    y: float
    floor: int
    heading: float | None = None  # degrees, optional
    source: str = ""  # frame file name, for debugging


class VectorIndex:
    """Brute-force cosine search over unit vectors. Fine for tens of thousands of frames;
    swap for pgvector/Qdrant behind the same interface when needed."""

    def __init__(self, vectors: np.ndarray | None = None, entries: list[MapEntry] | None = None):
        self.vectors = vectors if vectors is not None else np.zeros((0, 0), dtype=np.float32)
        self.entries = entries or []

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, vector: np.ndarray, entry: MapEntry) -> None:
        v = vector.astype(np.float32)[None, :]
        self.vectors = v if len(self) == 0 else np.vstack([self.vectors, v])
        self.entries.append(entry)

    def search(self, query: np.ndarray, k: int = 5) -> list[tuple[float, MapEntry]]:
        if len(self) == 0:
            return []
        sims = self.vectors @ query.astype(np.float32)
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.entries[i]) for i in top]

    def save(self, path: Path) -> None:
        meta = np.array(
            [(e.x, e.y, e.floor, np.nan if e.heading is None else e.heading) for e in self.entries],
            dtype=np.float64,
        )
        np.savez_compressed(path, vectors=self.vectors, meta=meta,
                            sources=np.array([e.source for e in self.entries]))

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        d = np.load(path, allow_pickle=False)
        entries = [
            MapEntry(x=m[0], y=m[1], floor=int(m[2]), heading=None if np.isnan(m[3]) else float(m[3]), source=str(s))
            for m, s in zip(d["meta"], d["sources"])
        ]
        return cls(d["vectors"], entries)
