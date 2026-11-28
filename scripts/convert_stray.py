"""Convert a Stray Scanner recording into frames + poses CSV for build_map.py / evaluate.py.

Stray Scanner folder: rgb.mp4, odometry.csv (frame, x, y, z, qx..qw), depth/, confidence/, ...
ARKit world: y is vertical, so the floor plane is (x, z). We map ARKit (x, z) -> map (x, y).
Origin and axes are arbitrary per recording (start of the session), so only use maps and queries
from the SAME recording (or align them first).

Frames are kept every --step-m metres of travel (skips standing still), downscaled to --width.
With --split-at N (two passes in one recording), frames before N build the map and frames from N are
held-out queries: this is the honest test. With --split, kept frames alternate into map.csv / query.csv (smoke test only: neighbours of the
same pass are near-duplicates, so the numbers are optimistic).

Usage: uv run python scripts/convert_stray.py REC_DIR OUT_DIR [--step-m 0.1] [--width 640] [--split | --split-at FRAME] [--floor 1]
"""
import argparse
import csv
import math
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step-m", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--floor", type=int, default=1)
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--split-at", type=int, help="frame number: frames before it -> map, from it -> query (two-pass recordings)")
    a = ap.parse_args()

    with (a.rec / "odometry.csv").open(newline="") as f:
        poses = [(int(r["frame"]), float(r["x"]), float(r["z"]))
                 for r in csv.DictReader(f, skipinitialspace=True)]
    cap = cv2.VideoCapture(str(a.rec / "rgb.mp4"))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_video != len(poses):
        print(f"WARNING: video has {n_video} frames but odometry has {len(poses)} poses")

    frames_dir = a.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    kept, last = [], None
    for frame_id, x, z in poses:
        ok, img = cap.read()
        if not ok:
            break
        if last is not None and math.hypot(x - last[0], z - last[1]) < a.step_m:
            continue
        last = (x, z)
        h, w = img.shape[:2]
        img = cv2.resize(img, (a.width, round(h * a.width / w)), interpolation=cv2.INTER_AREA)
        name = f"{frame_id:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        kept.append((name, x, z))

    def write(name, rows):
        with (a.out / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "x", "y", "floor"])
            for fn, x, z in rows:
                w.writerow([fn, round(x, 4), round(z, 4), a.floor])

    if a.split_at is not None:
        m = [k for k in kept if int(k[0][:6]) < a.split_at]
        q = [k for k in kept if int(k[0][:6]) >= a.split_at]
        write("map.csv", m)
        write("query.csv", q)
        print(f"kept {len(kept)} frames -> map (pass 1) {len(m)}, query (pass 2) {len(q)}")
    elif a.split:
        write("map.csv", kept[0::2])
        write("query.csv", kept[1::2])
        print(f"kept {len(kept)} frames -> map {len(kept[0::2])}, query {len(kept[1::2])}")
    else:
        write("poses.csv", kept)
        print(f"kept {len(kept)} frames -> poses.csv")


if __name__ == "__main__":
    main()
