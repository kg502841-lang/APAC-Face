"""Head pose (MediaPipe-style facial transformation matrix) computed from a 478-point mesh.

MediaPipe's FaceLandmarker returns, beside the mesh, a 4x4 matrix that places its canonical face model in the
camera's frame; Faceify reads yaw and pitch from it. The full-swap model has no MediaPipe at run time, so the
matrix is rebuilt from the model's own 3D mesh:

  1. a reference face = the mean MediaPipe mesh of the WFLW training faces, aligned in 3D (Procrustes);
  2. per face, the rotation that best aligns the reference to the predicted mesh (Umeyama, with scale);
  3. a fixed axis change + constant rotation, fitted on training faces only, maps that rotation to
     MediaPipe's convention; translation is a linear fit from the mesh's position and size (approximate:
     MediaPipe's is metric under its own virtual camera).

    python -m src.head_pose          # fit on train, report agreement with MediaPipe on test
"""
from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from .mesh_targets import load_targets
from .utils import get_logger, load_config, load_json, resolve_path, save_json

log = get_logger("head_pose")
POSE_FILE = "fullmesh_pose.json"
AXES = {"x,-y,-z": np.diag([1.0, -1.0, -1.0]), "x,-y,z": np.diag([1.0, -1.0, 1.0]),
        "x,y,-z": np.diag([1.0, 1.0, -1.0]), "x,y,z": np.eye(3)}


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Similarity (R, s, t) with dst ~ s R src + t (least squares; R a proper rotation)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    s = float((sig * np.diag(d)).sum() / a.var(0).sum())
    return r, s, mu_d - s * r @ mu_s


def reference_face(meshes: np.ndarray, iters: int = 3) -> np.ndarray:
    """Mean shape of the meshes after 3D similarity alignment, centred, unit RMS size."""
    ref = meshes[0] - meshes[0].mean(0)
    ref /= np.sqrt((ref ** 2).sum(1).mean())
    for _ in range(iters):
        aligned = []
        for m in meshes:
            r, s, t = umeyama(m, ref)
            aligned.append(s * m @ r.T + t)
        ref = np.mean(aligned, 0)
        ref -= ref.mean(0)
        ref /= np.sqrt((ref ** 2).sum(1).mean())
    return ref


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a.T @ b) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def project_rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def features(mesh: np.ndarray, width: float, height: float) -> np.ndarray:
    c = mesh[:, :2].mean(0)
    size = np.sqrt(((mesh[:, :2] - c) ** 2).sum(1).mean())
    return np.array([c[0] / width - 0.5, c[1] / height - 0.5, width / max(size, 1e-6) / 100.0, 1.0])


class PoseModel:
    def __init__(self, params: dict[str, Any]):
        self.ref = np.asarray(params["reference"], np.float64)
        self.axes = np.asarray(params["axes"], np.float64)
        self.c = np.asarray(params["c"], np.float64)
        self.w = np.asarray(params["translation"], np.float64)

    def rotation(self, mesh: np.ndarray) -> np.ndarray:
        r, _, _ = umeyama(self.ref, mesh.astype(np.float64))
        return self.axes @ r @ self.axes @ self.c

    def matrix(self, mesh: np.ndarray, width: float, height: float) -> np.ndarray:
        """4x4 like MediaPipe's: rotation in the top-left block, translation in the last column."""
        out = np.eye(4)
        out[:3, :3] = self.rotation(mesh)
        out[:3, 3] = features(mesh, width, height) @ self.w
        return out


def fit(cfg: dict[str, Any], max_faces: int = 3000) -> dict[str, Any]:
    t = load_targets(cfg, "train")
    ok = t["found"] & np.isfinite(t["pose"]).all(axis=(1, 2))
    idx = np.flatnonzero(ok)[:max_faces]
    meshes = t["mesh"][idx].astype(np.float64)
    mats = t["pose"][idx].astype(np.float64)
    ref = reference_face(meshes[:800])
    rots = [umeyama(ref, m)[0] for m in meshes]
    best = None
    for name, a in AXES.items():
        c = project_rotation(sum((a @ r @ a).T @ mp[:3, :3] for r, mp in zip(rots, mats)))
        err = np.median([rotation_angle_deg(a @ r @ a @ c, mp[:3, :3]) for r, mp in zip(rots, mats)])
        if best is None or err < best[0]:
            best = (err, name, a, c)
    err, name, a, c = best
    size = 336.0   # cached crops are square, input_size x cache_expand
    x = np.stack([features(m, size, size) for m in meshes])
    w, *_ = np.linalg.lstsq(x, mats[:, :3, 3], rcond=None)
    params = {"reference": ref.tolist(), "axes": a.tolist(), "axes_name": name, "c": c.tolist(),
              "translation": w.tolist(), "train_faces": int(len(idx)), "train_median_rotation_error_deg": float(err)}
    save_json(params, resolve_path(cfg["paths"]["checkpoints"]) / POSE_FILE)
    return params


def load_pose(cfg: dict[str, Any]) -> PoseModel:
    return PoseModel(load_json(resolve_path(cfg["paths"]["checkpoints"]) / POSE_FILE))


def check(cfg: dict[str, Any], meshes: np.ndarray, mats: np.ndarray, size: float = 336.0) -> dict[str, float]:
    """Rotation and yaw / pitch agreement with MediaPipe's own matrices."""
    pose = load_pose(cfg)
    rot, yaw, pitch = [], [], []
    for m, mp in zip(meshes, mats):
        if not (np.isfinite(m).all() and np.isfinite(mp).all()):
            continue
        r = pose.rotation(m)
        rot.append(rotation_angle_deg(r, mp[:3, :3]))
        yaw.append(abs(np.degrees(np.arcsin(np.clip(-r[2, 0], -1, 1))) - np.degrees(np.arcsin(np.clip(-mp[2, 0], -1, 1)))))
        pitch.append(abs(np.degrees(np.arctan2(r[2, 1], r[2, 2])) - np.degrees(np.arctan2(mp[2, 1], mp[2, 2]))))
    return {"faces": len(rot), "rotation_error_deg_median": float(np.median(rot)),
            "rotation_error_deg_p90": float(np.percentile(rot, 90)),
            "yaw_error_deg_median": float(np.median(yaw)), "pitch_error_deg_median": float(np.median(pitch))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit MediaPipe-style head pose from the 478-point mesh")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    p = fit(cfg)
    log.info("fitted on %d training faces (axes %s): median rotation error %.2f deg", p["train_faces"],
             p["axes_name"], p["train_median_rotation_error_deg"])
    t = load_targets(cfg, "test")
    r = check(cfg, t["mesh"], t["pose"])
    log.info("test, MediaPipe's own mesh -> our pose vs MediaPipe's matrix: %s", r)


if __name__ == "__main__":
    main()
