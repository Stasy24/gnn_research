"""Build a visual map index from a folder of frames and a poses CSV.

CSV columns: filename,x,y,floor[,heading]   (x,y in the mall's metric coordinate system)
Usage: uv run python scripts/build_map.py FRAMES_DIR POSES_CSV OUT.npz [--embedder dino|thumb]
"""
import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.localization.embedder import DinoV2Embedder, ThumbnailEmbedder  # noqa: E402
from app.localization.index import MapEntry, VectorIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("poses_csv", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--embedder", choices=["dino", "thumb"], default="dino")
    a = ap.parse_args()
    emb = DinoV2Embedder() if a.embedder == "dino" else ThumbnailEmbedder()
    index = VectorIndex()
    with a.poses_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = Image.open(a.frames_dir / row["filename"])
            heading = float(row["heading"]) if row.get("heading") else None
            index.add(emb.embed(img), MapEntry(float(row["x"]), float(row["y"]), int(row["floor"]),
                                               heading, row["filename"]))
    index.save(a.out)
    print(f"Saved {len(index)} frames to {a.out}")


if __name__ == "__main__":
    main()
