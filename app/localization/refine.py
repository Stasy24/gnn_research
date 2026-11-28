"""Geometric refinement: SuperPoint + LightGlue matches -> 3D points from map-frame depth -> PnP.

Retrieval says "this scene was seen from there". Here we compute where the QUERY camera actually
is, by matching its keypoints to a retrieved map frame whose depth and pose are known.

Map frames come from a Stray Scanner recording (depth in mm 256x192, confidence 0..2, poses in
odometry.csv; pose convention: x right, y down, z forward = OpenCV, verified by build_plan.py).
Image coordinates are those of the saved JPEGs; intrinsics are scaled from the 1920-px video.
"""
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class RefinedPose:
    x: float
    z: float
    yaw_deg: float  # viewing direction in the floor plane, atan2(x, z) of the camera forward axis
    inliers: int
    candidate: str


def _quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class GeometricRefiner:
    def __init__(self, rec_dir: Path, frames_dir: Path, device: str = "cpu", max_keypoints: int = 1024,
                 min_inliers: int = 20, reproj_px: float = 4.0):
        import torch
        from lightglue import LightGlue, SuperPoint

        self.torch, self.device = torch, device
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)
        self.rec, self.frames_dir = Path(rec_dir), Path(frames_dir)
        self.min_inliers, self.reproj_px = min_inliers, reproj_px
        self._feat_cache: dict[str, dict] = {}
        with (self.rec / "odometry.csv").open(newline="") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        self.poses = {
            r["frame"]: (np.array([float(r["x"]), float(r["y"]), float(r["z"])]),
                         _quat_to_rot([float(r[k]) for k in ("qx", "qy", "qz", "qw")]),
                         np.array([float(r[k]) for k in ("fx", "fy", "cx", "cy")]))
            for r in rows
        }

    def _features(self, image: Image.Image):
        from lightglue.utils import numpy_image_to_torch

        t = numpy_image_to_torch(np.asarray(image.convert("RGB"))).to(self.device)
        with self.torch.no_grad():
            return self.extractor.extract(t), image.size  # size = (W, H)

    def _candidate_features(self, name: str):
        if name not in self._feat_cache:
            self._feat_cache[name] = self._features(Image.open(self.frames_dir / name))
        return self._feat_cache[name]

    def _lift_to_world(self, name: str, kp: np.ndarray, size: tuple[int, int]):
        """2D keypoints of a map frame -> 3D world points (NaN rows where depth is unusable)."""
        fid = name.split(".")[0]
        pos, R, K = self.poses[fid]
        depth = np.asarray(Image.open(self.rec / "depth" / f"{fid}.png"), dtype=np.float32) / 1000.0
        conf = np.asarray(Image.open(self.rec / "confidence" / f"{fid}.png"))
        W, H = size
        h, w = depth.shape
        iu = np.clip((kp[:, 0] * w / W).round().astype(int), 0, w - 1)
        iv = np.clip((kp[:, 1] * h / H).round().astype(int), 0, h - 1)
        d, c = depth[iv, iu], conf[iv, iu]
        s = W / 1920.0
        fx, fy, cx, cy = K * s
        P = np.stack([(kp[:, 0] - cx) * d / fx, (kp[:, 1] - cy) * d / fy, d], axis=1)
        P = P @ R.T + pos
        P[~((c >= 2) & (d > 0.2) & (d < 5.0))] = np.nan
        return P

    def refine_one(self, query_feats, query_size, name: str) -> RefinedPose | None:
        cand_feats, cand_size = self._candidate_features(name)
        from lightglue.utils import rbd

        with self.torch.no_grad():
            out = self.matcher({"image0": query_feats, "image1": cand_feats})
        f0, f1, m = rbd(query_feats), rbd(cand_feats), rbd(out)["matches"]
        if len(m) < 8:
            return None
        kp0 = f0["keypoints"][m[:, 0]].cpu().numpy().astype(np.float64)
        kp1 = f1["keypoints"][m[:, 1]].cpu().numpy()
        P = self._lift_to_world(name, kp1, cand_size)
        ok = ~np.isnan(P).any(axis=1)
        if ok.sum() < 8:
            return None
        s = query_size[0] / 1920.0
        # query intrinsics: same camera as the candidate (constant for one device)
        fx, fy, cx, cy = self.poses[name.split(".")[0]][2] * s
        Kq = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        okp, rvec, tvec, inl = cv2.solvePnPRansac(
            P[ok].astype(np.float64), kp0[ok], Kq, None, iterationsCount=2000,
            reprojectionError=self.reproj_px, flags=cv2.SOLVEPNP_SQPNP)
        if not okp or inl is None or len(inl) < self.min_inliers:
            return None
        Rcw, _ = cv2.Rodrigues(rvec)
        C = (-Rcw.T @ tvec).ravel()  # camera centre in world coordinates
        fwd = Rcw.T @ np.array([0.0, 0.0, 1.0])
        return RefinedPose(float(C[0]), float(C[2]), math.degrees(math.atan2(fwd[0], fwd[2])),
                           int(len(inl)), name)

    def refine(self, image: Image.Image, candidate_names: list[str]) -> RefinedPose | None:
        qf, qsize = self._features(image)
        best = None
        for name in candidate_names:
            r = self.refine_one(qf, qsize, name)
            if r and (best is None or r.inliers > best.inliers):
                best = r
        return best
