"""Compare retrieval-only localization with retrieval + geometric refinement (LightGlue + PnP).

Usage: uv run --group ml python scripts/evaluate_refined.py REC_DIR OUT_DIR [--k 5] [--limit N]
OUT_DIR holds frames/, map.npz, query.csv produced by convert_stray.py / build_map.py.
The map must have been built from the SAME recording (depth and poses are read from REC_DIR).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.localization.embedder import DinoV2Embedder  # noqa: E402
from app.localization.evaluate import Sample, compute_report  # noqa: E402
from app.localization.index import VectorIndex  # noqa: E402
from app.localization.refine import GeometricRefiner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--min-inliers", type=int, default=20)
    a = ap.parse_args()

    index, emb = VectorIndex.load(a.out / "map.npz"), DinoV2Embedder()
    ref = GeometricRefiner(a.rec, a.out / "frames", min_inliers=a.min_inliers)
    rows = list(csv.DictReader((a.out / "query.csv").open(newline="")))[: a.limit]
    base, refined, hybrid, dump = [], [], [], []
    t_ref = 0.0
    for row in rows:
        tx, ty = float(row["x"]), float(row["y"])
        img = Image.open(a.out / "frames" / row["filename"])
        hits = index.search(emb.embed(img), a.k)
        top = hits[0][1]
        base.append(Sample(row["filename"], tx, ty, 1, top.x, top.y, 1))
        t0 = time.time()
        r = ref.refine(img, [e.source for _, e in hits])
        t_ref += time.time() - t0
        refined.append(Sample(row["filename"], tx, ty, 1, *( (r.x, r.z, 1) if r else (None, None, None))))
        hybrid.append(Sample(row["filename"], tx, ty, 1, *((r.x, r.z, 1) if r else (top.x, top.y, 1))))
        dump.append((row["filename"], base[-1].error_m, refined[-1].error_m if r else "", r.inliers if r else 0,
                     round(r.yaw_deg, 1) if r else ""))

    for title, s in (("RETRIEVAL ONLY (DINOv2)", base), ("REFINED ONLY (failures = rejected)", refined),
                     ("REFINED, fallback to retrieval on failure", hybrid)):
        print(f"\n== {title}\n{compute_report(s).format()}")
    print(f"\nrefinement time: {t_ref / len(rows):.2f} s/query (CPU, k={a.k})")
    with (a.out / "errors_refined.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "retrieval_err_m", "refined_err_m", "inliers", "yaw_deg"])
        w.writerows(dump)


if __name__ == "__main__":
    main()
