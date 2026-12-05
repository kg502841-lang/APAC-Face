"""Face location for the full-swap model: MediaPipe's small face detector (BlazeFace) -> our crop box.

The full-swap model replaces MediaPipe's 478-point landmark model; finding WHERE the face is still uses the
small face detector that ships inside MediaPipe's own face_landmarker.task (web/models/face_detector.tflite,
Apache-2.0). Its box is mapped to the model's training crop by a 3-number calibration (side ratio, centre
shift), fitted as the median over WFLW training faces against the hand-labelled landmark box.

    python -m src.face_box            # -> checkpoints/face_box_calibration.json
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from .dataset import load_split
from .landmarks import landmark_box
from .utils import get_logger, load_config, resolve_path, save_json

log = get_logger("face_box")
CALIB_FILE = "face_box_calibration.json"
DETECTOR = "web/models/face_detector.tflite"


class FaceDetector:
    def __init__(self, model_path: str = DETECTOR, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self._det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_path(model_path))),
            min_detection_confidence=min_confidence))

    def detect(self, image_rgb: np.ndarray) -> tuple[float, float, float, float] | None:
        """Largest face as (x, y, w, h) in pixels, or None."""
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                              data=np.ascontiguousarray(image_rgb)))
        if not res.detections:
            return None
        b = max((d.bounding_box for d in res.detections), key=lambda b: b.width * b.height)
        return float(b.origin_x), float(b.origin_y), float(b.width), float(b.height)

    def close(self) -> None:
        self._det.close()


def crop_box(det: tuple[float, float, float, float], calib: dict) -> tuple[float, float, float]:
    x, y, w, h = det
    size = max(w, h)
    return x + w / 2 + calib["dx"] * size, y + h / 2 + calib["dy"] * size, calib["side_ratio"] * size


def fit(cfg: dict, max_faces: int = 3000) -> dict:
    train = load_split(cfg, "train")
    cache = resolve_path(cfg["paths"]["cache_dir"])
    det = FaceDetector()
    box_scale = float(cfg["data"]["box_scale"])
    r, dx, dy, found = [], [], [], 0
    n = min(max_faces, len(train["files"]))
    for i in range(n):
        img = cv2.imread(str(cache / train["files"][i]))[:, :, ::-1]
        b = det.detect(img)
        if b is None:
            continue
        found += 1
        x, y, w, h = b
        size = max(w, h)
        cx, cy, side = landmark_box(train["landmarks"][i], box_scale)
        r.append(side / size); dx.append((cx - (x + w / 2)) / size); dy.append((cy - (y + h / 2)) / size)
    det.close()
    calib = {"side_ratio": float(np.median(r)), "dx": float(np.median(dx)), "dy": float(np.median(dy)),
             "faces": found, "tried": n, "detector": "MediaPipe BlazeFace (face_detector.tflite)"}
    save_json(calib, resolve_path(cfg["paths"]["checkpoints"]) / CALIB_FILE)
    return calib


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the face detector box to the model's crop")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    log.info("calibration: %s", fit(load_config(args.config)))


if __name__ == "__main__":
    main()
