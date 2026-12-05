"""478-point mesh targets for the full-swap model, distilled from Google MediaPipe Face Landmarker.

No dataset has hand-placed labels for a 478-point mesh (people label 68-98 points), so the mesh, its depth and
the iris points can only be learned from MediaPipe's own output. These targets are MediaPipe predictions, NOT
ground truth: they teach the model MediaPipe's mesh topology, and they are never used to claim accuracy. The 98
key points keep their human WFLW labels (machine labels for the APAC photos, as before).

For every cached face crop (WFLW train/val/test and the APAC pseudo-label crops) this stores, in crop pixels:
    mesh   (N, 478, 3)  x, y and depth z (MediaPipe's relative depth, in the same pixel units as x)
    pose   (N, 4, 4)    MediaPipe's facial transformation matrix (used only to check our own head pose)
    found  (N,)         False where MediaPipe found no face (those samples get no mesh loss)

    python -m src.mesh_targets           # -> data/cache/mesh_targets.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .dataset import load_split
from .utils import get_logger, load_config, resolve_path

log = get_logger("mesh_targets")

MESH_POINTS = 478
IRIS = tuple(range(468, 478))
SPLITS = ("train", "val", "test", "pseudo")
TARGETS_FILE = "mesh_targets.npz"


class MediaPipeMesh:
    """MediaPipe Face Landmarker returning the full 3D mesh and the transformation matrix."""

    def __init__(self, model_path: str | Path, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_path(model_path))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=min_confidence, min_face_presence_confidence=min_confidence,
            output_facial_transformation_matrixes=True)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """((478, 3) mesh in pixels, OpenCV pixel-centre convention; (4, 4) matrix) or None."""
        h, w = image_rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        mesh = np.array([(p.x * w - 0.5, p.y * h - 0.5, p.z * w) for p in result.face_landmarks[0]], np.float32)
        mat = (np.array(result.facial_transformation_matrixes[0], np.float32).reshape(4, 4)
               if result.facial_transformation_matrixes else np.full((4, 4), np.nan, np.float32))
        return mesh, mat

    def close(self) -> None:
        self._landmarker.close()


def build(cfg: dict, splits=SPLITS, limit: int | None = None) -> Path:
    cache = resolve_path(cfg["paths"]["cache_dir"])
    mp = MediaPipeMesh(cfg["paths"]["mediapipe_model"])
    out = {}
    for split in splits:
        if not (cache / f"{split}.npz").is_file():
            log.warning("skip %s: %s.npz missing", split, split)
            continue
        files = load_split(cfg, split)["files"]
        n = len(files) if limit is None else min(limit, len(files))
        mesh = np.full((n, MESH_POINTS, 3), np.nan, np.float32)
        pose = np.full((n, 4, 4), np.nan, np.float32)
        t0 = time.time()
        for i in range(n):
            img = cv2.imread(str(cache / files[i]))
            r = mp.detect(np.ascontiguousarray(img[:, :, ::-1]))
            if r is not None:
                mesh[i], pose[i] = r
            if (i + 1) % 2000 == 0:
                log.info("%s: %d/%d (%.0fs)", split, i + 1, n, time.time() - t0)
        found = np.isfinite(mesh).all(axis=(1, 2))
        out[f"{split}_mesh"], out[f"{split}_pose"], out[f"{split}_found"] = mesh, pose, found
        log.info("%s: MediaPipe mesh for %d/%d faces", split, found.sum(), n)
    mp.close()
    path = cache / TARGETS_FILE
    np.savez_compressed(path, **out)
    return path


def load_targets(cfg: dict, split: str) -> dict[str, np.ndarray]:
    path = resolve_path(cfg["paths"]["cache_dir"]) / TARGETS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing - run: python -m src.mesh_targets")
    with np.load(path) as d:
        return {"mesh": d[f"{split}_mesh"], "pose": d[f"{split}_pose"], "found": d[f"{split}_found"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Distil MediaPipe's 478-point mesh targets for the cached crops")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    log.info("wrote %s", build(load_config(args.config), limit=args.limit))


if __name__ == "__main__":
    main()
