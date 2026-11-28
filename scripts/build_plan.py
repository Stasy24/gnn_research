"""Build a top-down 2D plan (occupancy image) from a Stray Scanner recording: LiDAR depth + poses.

Pipeline: depth pixel -> 3D point in camera frame -> world (pose) -> keep wall-height band ->
count points per floor cell -> threshold. ARKit world: y is up, floor plane is (x, z).

Usage: uv run python scripts/build_plan.py REC_DIR OUT.png [--cell 0.05] [--min-hits 6]
                                           [--frame-step 3] [--pixel-step 2] [--band 0.3 1.8]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_poses(rec: Path):
    with (rec / "odometry.csv").open(newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    pos = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    quat = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in rows])
    K = np.array([[float(r[k]) for k in ("fx", "fy", "cx", "cy")] for r in rows])
    return [r["frame"] for r in rows], pos, quat, K


def frame_points_cam(rec, name, K, pixel_step, conf_min=2):
    """Points in camera frame with image convention (x right, y down, z forward), metres."""
    depth = np.asarray(Image.open(rec / "depth" / f"{name}.png"), dtype=np.float32) / 1000.0
    conf = np.asarray(Image.open(rec / "confidence" / f"{name}.png"))
    h, w = depth.shape
    fx, fy, cx, cy = K * (w / 1920.0)  # intrinsics are given for the 1920x1440 video
    v, u = np.mgrid[0:h:pixel_step, 0:w:pixel_step]
    d, c = depth[v, u], conf[v, u]
    ok = (c >= conf_min) & (d > 0.2) & (d < 5.0)
    d, u, v = d[ok], u[ok], v[ok]
    return np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=1)


def to_world(pts_img, pos, quat, convention):
    # 'arkit': pose is ARKit camera (x right, y up, z backwards) -> flip y,z of image convention
    # 'opencv': pose already uses x right, y down, z forward
    p = pts_img * np.array([1, -1, -1]) if convention == "arkit" else pts_img
    return p @ quat_to_rot(quat).T + pos


def pick_convention(rec, names, pos, quat, K, step):
    """The camera should look roughly along the direction of travel: pick the convention whose
    mean viewing direction agrees most with motion."""
    score = {"arkit": 0.0, "opencv": 0.0}
    for i in range(step, len(names) - step, 40):
        move = pos[i + step] - pos[i - step]
        move[1] = 0
        if np.linalg.norm(move) < 0.02:
            continue
        move /= np.linalg.norm(move)
        pts = frame_points_cam(rec, names[i], K[i], 8)
        if len(pts) < 50:
            continue
        for conv in score:
            fwd = to_world(pts, pos[i], quat[i], conv).mean(0) - pos[i]
            fwd[1] = 0
            fwd /= max(np.linalg.norm(fwd), 1e-6)
            score[conv] += float(fwd @ move)
    return max(score, key=score.get), score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--min-hits", type=int, default=6)
    ap.add_argument("--frame-step", type=int, default=3)
    ap.add_argument("--pixel-step", type=int, default=2)
    ap.add_argument("--band", type=float, nargs=2, default=(0.3, 1.8), help="metres above the floor")
    ap.add_argument("--convention", choices=["auto", "arkit", "opencv"], default="auto")
    a = ap.parse_args()

    names, pos, quat, K = load_poses(a.rec)
    conv = a.convention
    if conv == "auto":
        conv, score = pick_convention(a.rec, names, pos, quat, K, a.frame_step)
        print(f"convention: {conv}  (agreement with motion: {score})")

    chunks = []
    for i in range(0, len(names), a.frame_step):
        chunks.append(to_world(frame_points_cam(a.rec, names[i], K[i], a.pixel_step), pos[i], quat[i], conv))
    pts = np.concatenate(chunks)
    floor_y = np.percentile(pts[:, 1], 1)  # lowest 1% of points ~ floor
    print(f"{len(pts):,} points, estimated floor y={floor_y:.2f}, camera y~{pos[:,1].mean():.2f}")
    band = pts[(pts[:, 1] > floor_y + a.band[0]) & (pts[:, 1] < floor_y + a.band[1])]

    margin = 0.5
    x0, z0 = band[:, 0].min() - margin, band[:, 2].min() - margin
    W = int((band[:, 0].max() + margin - x0) / a.cell) + 1
    H = int((band[:, 2].max() + margin - z0) / a.cell) + 1
    grid = np.zeros((H, W), dtype=np.int32)
    np.add.at(grid, (((band[:, 2] - z0) / a.cell).astype(int), ((band[:, 0] - x0) / a.cell).astype(int)), 1)
    occupied = grid >= a.min_hits

    img = np.full((H, W, 3), 255, dtype=np.uint8)
    img[occupied] = (30, 30, 30)
    scale = max(1, 900 // max(W, H))
    im = Image.fromarray(img).resize((W * scale, H * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    path = [((p[0] - x0) / a.cell * scale, (p[2] - z0) / a.cell * scale) for p in pos]
    dr.line(path, fill=(220, 40, 40), width=2)
    dr.ellipse([path[0][0] - 5, path[0][1] - 5, path[0][0] + 5, path[0][1] + 5], fill=(40, 160, 40))
    im.save(a.out)
    np.savez_compressed(a.out.with_suffix(".npz"), occupied=occupied, x0=x0, z0=z0, cell=a.cell)
    print(f"plan {W}x{H} cells = {W*a.cell:.1f} x {H*a.cell:.1f} m, occupied cells: {occupied.sum()} -> {a.out}")


if __name__ == "__main__":
    main()
