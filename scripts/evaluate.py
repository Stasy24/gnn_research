"""Evaluate localization accuracy against ground-truth poses.

CSV columns: filename,x,y,floor   (same format as build_map.py, but for HELD-OUT query frames:
use frames the map was not built from, ideally from a different pass / time of day).

Usage: uv run python scripts/evaluate.py MAP.npz QUERY_DIR QUERY_CSV [--embedder dino|thumb] [--k 5]
       [--dump errors.csv]  # per-query results, for plots in the thesis
"""
import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.localization.embedder import DinoV2Embedder, ThumbnailEmbedder  # noqa: E402
from app.localization.evaluate import Sample, compute_report  # noqa: E402
from app.localization.index import VectorIndex  # noqa: E402
from app.localization.locator import Locator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", type=Path)
    ap.add_argument("query_dir", type=Path)
    ap.add_argument("query_csv", type=Path)
    ap.add_argument("--embedder", choices=["dino", "thumb"], default="dino")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dump", type=Path)
    a = ap.parse_args()

    emb = DinoV2Embedder() if a.embedder == "dino" else ThumbnailEmbedder()
    locator = Locator(emb, VectorIndex.load(a.map), k=a.k)
    samples = []
    with a.query_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = Sample(row["filename"], float(row["x"]), float(row["y"]), int(row["floor"]))
            res = locator.locate(Image.open(a.query_dir / row["filename"]))
            if res:
                s.pred_x, s.pred_y, s.pred_floor, s.confidence = res.x, res.y, res.floor, res.confidence
            samples.append(s)

    print(compute_report(samples).format())
    if a.dump:
        with a.dump.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "error_m", "confidence", "recognised", "floor_ok"])
            for s in samples:
                w.writerow([s.name, s.error_m, s.confidence, s.recognised, s.floor_ok])
        print(f"per-query results: {a.dump}")


if __name__ == "__main__":
    main()
