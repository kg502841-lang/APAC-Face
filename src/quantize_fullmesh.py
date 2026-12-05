"""8-bit (int8) version of the full-swap browser model, for devices without WebGPU.

Static quantization of the convolutions (weights per channel, activations calibrated on training faces only);
the soft-argmax read-out stays in float. Writes web/models/apac_face_mesh_int8.onnx. Check its accuracy with
`python -m src.full_swap --onnx web/models/apac_face_mesh_int8.onnx` before using it.

    python -m src.quantize_fullmesh
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .augmentations import crop_matrix, to_tensor, warp
from .dataset import load_split
from .landmarks import landmark_box
from .utils import get_logger, load_config, load_json, resolve_path

log = get_logger("quantize_fullmesh")
INT8_FILE = "apac_face_mesh_int8.onnx"


class _Calibration:
    """Training-set crops in the deployment crop convention (box around the landmarks)."""

    def __init__(self, cfg: dict, n: int, size: int, box_scale: float):
        train = load_split(cfg, "train")
        cache = resolve_path(cfg["paths"]["cache_dir"])
        rng = np.random.default_rng(cfg["seed"])
        self.items = []
        for i in rng.choice(len(train["files"]), n, replace=False):
            img = np.ascontiguousarray(cv2.imread(str(cache / train["files"][i]))[:, :, ::-1])
            m = crop_matrix(landmark_box(train["landmarks"][i], box_scale), size)
            self.items.append(to_tensor(warp(img, m, size)).unsqueeze(0).numpy())
        self.it = iter(self.items)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x}

    def rewind(self):
        self.it = iter(self.items)


def quantize(cfg: dict, n: int = 256) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    web = resolve_path(cfg["paths"]["web"]) / "models"
    meta = load_json(web / "apac_face_mesh.json")
    src, out = web / meta["model_file"], web / INT8_FILE
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre))
        quantize_static(str(pre), str(out), _Calibration(cfg, n, meta["input_size"], meta["box_scale"]),
                        quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"], per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
    log.info("wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="int8 version of the full-swap browser model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    quantize(load_config(args.config), args.samples)


if __name__ == "__main__":
    main()
