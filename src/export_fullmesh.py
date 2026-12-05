"""Export the full-swap model for the browser drop-in (web/js/apac-face-landmarker.js).

Writes web/models/apac_face_mesh.onnx (outputs: 98 points and the 478-point mesh with depth) and
web/models/apac_face_mesh.json (preprocessing, face-box calibration, head-pose parameters, correction anchors).

    python -m src.export_fullmesh
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .face_box import CALIB_FILE
from .head_pose import POSE_FILE
from .landmarks import MEDIAPIPE_TO_68, WFLW_TO_68
from .model import load_inference_checkpoint
from .utils import get_logger, load_config, load_json, resolve_path, save_json

log = get_logger("export_fullmesh")
MODEL_FILE = "apac_face_mesh.onnx"


class _Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_all(x)


def export(cfg: dict, checkpoint: str = "fullmesh_fast") -> None:
    ck = resolve_path(cfg["paths"]["checkpoints"])
    web = resolve_path(cfg["paths"]["web"]) / "models"
    model, meta = load_inference_checkpoint(ck / f"{checkpoint}.pth", torch.device("cpu"))
    size = int(meta["preprocess"]["input_size"])
    dummy = torch.randn(1, 3, size, size)
    out = web / MODEL_FILE
    torch.onnx.export(_Export(model).eval(), dummy, str(out), dynamo=False, input_names=["image"],
                      output_names=["points98", "mesh"], opset_version=17)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    a, b = sess.run(None, {"image": dummy.numpy()})
    with torch.no_grad():
        ta, tb = model.forward_all(dummy)
    err = max(float(np.abs(a - ta.numpy()).max()), float(np.abs(b - tb.numpy()).max()))
    pose = load_json(ck / POSE_FILE)
    calib = load_json(ck / CALIB_FILE)
    mp_cal = load_json(ck / "mediapipe_calibration.json")
    save_json({
        "model_file": MODEL_FILE, "experiment": checkpoint, "input_name": "image",
        "output_points": "points98", "output_mesh": "mesh", "input_size": size,
        "box_scale": float(meta["preprocess"]["box_scale"]), "num_landmarks": 98, "mesh_points": 478,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "face_box_calibration": {k: calib[k] for k in ("side_ratio", "dx", "dy")},
        "redetect_every": int(cfg.get("live", {}).get("redetect_every", 15)), "image_refine_passes": 0,
        "correction": {"anchors_mesh": list(MEDIAPIPE_TO_68), "anchors_98": list(WFLW_TO_68),
                       "offset_68": mp_cal["offset_68"], "sigma": 0.35},
        "pose": {"reference": pose["reference"], "axes": pose["axes"], "c": pose["c"],
                 "translation": pose["translation"], "layout": "column-major"},
        "max_abs_diff_torch_onnx": err,
    }, web / "apac_face_mesh.json")
    log.info("wrote %s (%.1f MB), max |torch - onnx| = %.1e", out, out.stat().st_size / 1e6, err)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the full-swap model for the browser")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="fullmesh_fast", help="fullmesh_fast (deployed) or fullmesh")
    args = parser.parse_args()
    export(load_config(args.config), args.checkpoint)


if __name__ == "__main__":
    main()
