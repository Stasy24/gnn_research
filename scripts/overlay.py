"""Draw localization results on the 2D plan: true position -> predicted position for each query.

Usage: uv run --group ml python scripts/overlay.py PLAN.npz MAP.npz QUERY_DIR QUERY_CSV OUT.png [--embedder dino|thumb]
Colours: green = true position, line colour = error (yellow <=0.5 m, orange <=1 m, red >1 m),
blue dots = frames stored in the map.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.localization.embedder import DinoV2Embedder, ThumbnailEmbedder  # noqa: E402
from app.localization.index import VectorIndex  # noqa: E402
from app.localization.locator import Locator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("map", type=Path)
    ap.add_argument("query_dir", type=Path)
    ap.add_argument("query_csv", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--embedder", choices=["dino", "thumb"], default="dino")
    a = ap.parse_args()

    p = np.load(a.plan)
    occ, x0, z0, cell = p["occupied"], float(p["x0"]), float(p["z0"]), float(p["cell"])
    H, W = occ.shape
    scale = max(1, 900 // max(W, H))
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    img[occ] = (190, 190, 190)  # light plan so the arrows stand out
    im = Image.fromarray(img).resize((W * scale, H * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)

    def px(x, z):
        return ((x - x0) / cell * scale, (z - z0) / cell * scale)

    index = VectorIndex.load(a.map)
    for e in index.entries:
        cx, cy = px(e.x, e.y)
        dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(90, 130, 230))

    emb = DinoV2Embedder() if a.embedder == "dino" else ThumbnailEmbedder()
    loc = Locator(emb, index)
    errs = []
    with a.query_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            tx, ty = float(row["x"]), float(row["y"])
            res = loc.locate(Image.open(a.query_dir / row["filename"]))
            if res is None:
                continue
            err = float(np.hypot(res.x - tx, res.y - ty))
            errs.append(err)
            col = (230, 200, 0) if err <= 0.5 else (240, 130, 0) if err <= 1 else (220, 30, 30)
            (ax, ay), (bx, by) = px(tx, ty), px(res.x, res.y)
            dr.line([ax, ay, bx, by], fill=col, width=2)
            dr.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=(30, 170, 60))
    # scale bar: 1 m
    dr.line([20, H * scale - 20, 20 + 1 / cell * scale, H * scale - 20], fill=(0, 0, 0), width=3)
    dr.text((20, H * scale - 38), "1 m", fill=(0, 0, 0))
    im.save(a.out)
    e = np.array(errs)
    print(f"{len(e)} queries, median error {np.median(e):.2f} m, >1 m: {(e > 1).sum()} -> {a.out}")


if __name__ == "__main__":
    main()
