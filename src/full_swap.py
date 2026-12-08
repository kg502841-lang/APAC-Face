"""Full-swap inference and evaluation: APAC-Face producing MediaPipe's complete output without MediaPipe's
landmark model.

Pipeline per image:
  1. face box from MediaPipe's small face detector (src/face_box.py), mapped to the training crop;
  2. the full-swap network (src/train_mesh.py): 98 human-trained points + a 478-point mesh with depth;
  3. correction: the 68 mesh points shared with the 98-point layout are moved to the 98-point head's positions
     (converted to MediaPipe's labelling convention with the offset learned on training faces), and the rest of
     the mesh follows by a smooth (Gaussian-weighted) displacement field;
  4. head pose from the mesh (src/head_pose.py).

    python -m src.full_swap            # WFLW test: accuracy vs hand labels, agreement with MediaPipe, speed
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .augmentations import apply_affine, crop_matrix, invert_affine, to_tensor, warp
from .dataset import load_split
from .face_box import CALIB_FILE, FaceDetector, crop_box
from .head_pose import load_pose, rotation_angle_deg
from .landmarks import EYES_68, INNER_68, MEDIAPIPE_TO_68, WFLW_TO_68, landmark_box, to_68
from .mediapipe_baseline import _eye_frame, apply_offset
from .mesh_targets import load_targets
from .metrics import paired_bootstrap, per_sample_nme
from .model import load_inference_checkpoint
from .utils import get_device, get_logger, load_config, load_json, resolve_path, save_json

log = get_logger("full_swap")
MESH_EYES = (33, 263)


def remove_offset(p68: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Inverse of apply_offset: annotation-convention 68 points -> MediaPipe's convention."""
    _, rot, scale = _eye_frame(p68[None])
    return p68 - np.einsum("nij,kj->nki", rot, offset)[0] * scale[0]


def correct_mesh(mesh: np.ndarray, pts98: np.ndarray, offset: np.ndarray, sigma: float = 0.35) -> np.ndarray:
    """Move the 68 shared mesh points to the 98-point head's positions (MediaPipe convention); the other points
    follow a Gaussian-weighted displacement field (sigma in eye distances). Depth is left unchanged."""
    anchors = np.array(MEDIAPIPE_TO_68)
    target = remove_offset(to_68(pts98, "wflw"), offset)
    disp = target - mesh[anchors, :2]
    iod = np.linalg.norm(mesh[MESH_EYES[0], :2] - mesh[MESH_EYES[1], :2])
    d2 = ((mesh[:, None, :2] - mesh[None, anchors, :2]) ** 2).sum(-1) / (sigma * iod) ** 2
    w = np.exp(-0.5 * d2)
    field = (w @ disp) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    out = mesh.copy()
    out[:, :2] += field
    out[anchors, :2] = target
    return out


class FullSwapPredictor:
    def __init__(self, cfg: dict[str, Any], checkpoint: str = "fullmesh", device: str = "auto",
                 onnx: str | None = None):
        """onnx: run an exported model file (e.g. the browser's fp32 or int8 model) instead of the PyTorch one."""
        self.device = get_device(device)
        ck = resolve_path(cfg["paths"]["checkpoints"])
        self.model, meta = load_inference_checkpoint(ck / f"{checkpoint}.pth", self.device)
        self.session = None
        if onnx:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(resolve_path(onnx)), providers=["CPUExecutionProvider"])
        self.size = int(meta["preprocess"]["input_size"])
        self.box_scale = float(meta["preprocess"]["box_scale"])
        self.offset = np.asarray(load_json(ck / "mediapipe_calibration.json")["offset_68"], np.float32)
        self.calib = load_json(ck / CALIB_FILE)
        self.pose = load_pose(cfg)
        self.detector = None

    @torch.no_grad()
    def predict_box(self, image: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
        m = crop_matrix(box, self.size)
        x = to_tensor(warp(image, m, self.size)).unsqueeze(0)
        if self.session is not None:
            p98, mesh = self.session.run(None, {"image": x.numpy()})
        else:
            p98, mesh = (o.cpu().numpy() for o in self.model.forward_all(x.to(self.device)))
        inv = invert_affine(m)
        pts = apply_affine(p98[0] * self.size, inv)
        mm = mesh[0] * self.size
        out = np.empty_like(mm)
        out[:, :2] = apply_affine(mm[:, :2], inv)
        out[:, 2] = mm[:, 2] * box[2] / self.size
        return pts, out

    def predict(self, image: np.ndarray, box=None, refine: int = 0) -> dict[str, Any] | None:
        if box is None:
            if self.detector is None:
                self.detector = FaceDetector()
            det = self.detector.detect(image)
            if det is None:
                return None
            box = crop_box(det, self.calib)
        pts, mesh = self.predict_box(image, box)
        for _ in range(refine):
            pts, mesh = self.predict_box(image, landmark_box(pts, self.box_scale))
        corrected = correct_mesh(mesh, pts, self.offset)
        h, w = image.shape[:2]
        return {"points98": pts, "mesh_raw": mesh, "mesh": corrected,
                "pose": self.pose.matrix(corrected, w, h), "box": box}


def evaluate(cfg: dict[str, Any], device: str = "auto", limit: int | None = None,
             onnx: str | None = None, checkpoint: str = "fullmesh") -> dict[str, Any]:
    test, t = load_split(cfg, "test"), load_targets(cfg, "test")
    cache = resolve_path(cfg["paths"]["cache_dir"])
    pred = FullSwapPredictor(cfg, checkpoint, device=device, onnx=onnx)
    idx = np.flatnonzero(t["found"])[:limit]
    rows: dict[str, list] = {k: [] for k in ("p98", "mesh_raw", "mesh", "gt98", "mp", "pose_err", "ms", "box_found")}
    for i in idx:
        img = np.ascontiguousarray(cv2.imread(str(cache / test["files"][i]))[:, :, ::-1])
        t0 = time.perf_counter()
        r = pred.predict(img)
        rows["ms"].append((time.perf_counter() - t0) * 1000)
        if r is None:
            rows["box_found"].append(False)
            continue
        rows["box_found"].append(True)
        rows["p98"].append(r["points98"]); rows["mesh_raw"].append(r["mesh_raw"]); rows["mesh"].append(r["mesh"])
        rows["gt98"].append(test["landmarks"][i]); rows["mp"].append(t["mesh"][i])
        rows["pose_err"].append(rotation_angle_deg(r["pose"][:3, :3], t["pose"][i][:3, :3]))
    p98, gt = np.stack(rows["p98"]), np.stack(rows["gt98"])
    raw, mesh, mp = np.stack(rows["mesh_raw"]), np.stack(rows["mesh"]), np.stack(rows["mp"])
    gt68 = to_68(gt, "wflw")
    off = pred.offset

    def nme68(m):  # 68 shared points, annotation convention (MediaPipe's style offset applied to every mesh)
        return per_sample_nme(apply_offset(to_68(m[..., :2], "mediapipe"), off), gt68, outer_eyes=EYES_68)

    def inner68(m):
        return per_sample_nme(apply_offset(to_68(m[..., :2], "mediapipe"), off), gt68, outer_eyes=EYES_68,
                              points=INNER_68)

    def agree(m):  # whole-mesh distance to MediaPipe / MediaPipe's eye distance
        iod = np.linalg.norm(mp[:, MESH_EYES[0], :2] - mp[:, MESH_EYES[1], :2], axis=-1)
        return np.linalg.norm(m[..., :2] - mp[..., :2], axis=-1).mean(-1) / iod

    n_mp, n_raw, n_cor = nme68(mp), nme68(raw), nme68(mesh)
    iris_iod = np.linalg.norm(mp[:, MESH_EYES[0], :2] - mp[:, MESH_EYES[1], :2], axis=-1)
    iris = np.linalg.norm(mesh[:, 468:478, :2] - mp[:, 468:478, :2], axis=-1).mean(-1) / iris_iod
    z_corr = float(np.median([np.corrcoef(a[:, 2], b[:, 2])[0, 1] for a, b in zip(mesh, mp)]))
    report = {
        "faces": int(len(idx)), "face_found": float(np.mean(rows["box_found"])),
        "protocol": ("WFLW test crops where MediaPipe found the face; our face box from MediaPipe's face detector; "
                     "68 shared points scored against hand labels in the annotation convention (MediaPipe's "
                     "labelling-style offset, learned on training faces, applied to every mesh)."),
        "points98_nme": float(np.mean(per_sample_nme(p98, gt))),
        "nme68": {"mediapipe": float(n_mp.mean()), "ours_mesh_raw": float(n_raw.mean()),
                  "ours_mesh_corrected": float(n_cor.mean())},
        "nme68_inner": {"mediapipe": float(inner68(mp).mean()), "ours_mesh_corrected": float(inner68(mesh).mean())},
        "corrected_vs_mediapipe": paired_bootstrap(n_mp, n_cor, 2000, cfg["seed"]),
        "mesh_distance_to_mediapipe": {"raw": float(agree(raw).mean()), "corrected": float(agree(mesh).mean())},
        "iris_distance_to_mediapipe": float(iris.mean()), "depth_correlation_with_mediapipe": z_corr,
        "pose_rotation_error_deg": {"median": float(np.median(rows["pose_err"])),
                                    "p90": float(np.percentile(rows["pose_err"], 90))},
        "ms_per_face_python": float(np.median(rows["ms"])),
        "model": onnx or f"checkpoints/{checkpoint}.pth", "device": "onnxruntime-cpu" if onnx else str(pred.device),
    }
    if not onnx:
        report["benchmark"] = web_benchmark(cfg, pred, checkpoint, test, idx[np.asarray(rows["box_found"], bool)],
                                            p98, mp)
    name = (f"full_swap_eval_{Path(onnx).stem}.json" if onnx else
            "full_swap_eval.json" if checkpoint == "fullmesh" else f"full_swap_eval_{checkpoint}.json")
    save_json(report, resolve_path(cfg["paths"]["results"]) / name)
    return report


def web_benchmark(cfg: dict[str, Any], pred: FullSwapPredictor, name: str, test: dict[str, Any], kept: np.ndarray,
                  p98: np.ndarray, mp: np.ndarray) -> dict[str, Any]:
    """The web app's results section for the full-swap model, in src.mediapipe_baseline's format and scoring.

    APAC-Face is scored as the web app runs it: the face found by MediaPipe's face detector (BlazeFace), one pass,
    the 98 human-trained points mapped to 68. Also the standard WFLW protocol (ground-truth crop). MediaPipe raw and
    offset-corrected are scored on the same faces, all in original image pixels against the manual annotations.
    """
    from .dataset import ATTRIBUTES
    from .evaluate import predict_test_set
    from .mediapipe_baseline import _cache_to_original, score
    from .metrics import relative_improvement

    thr, n_boot = float(cfg["eval"]["failure_threshold"]), int(cfg["eval"]["bootstrap_samples"])
    mats = test["matrices"][kept]
    orig = lambda pts: np.stack([_cache_to_original(p, m) for p, m in zip(pts, mats)])  # noqa: E731
    gt68 = to_68(test["landmarks_orig"][kept], "wflw")
    mp68 = to_68(orig(mp[..., :2]), "mediapipe")
    with torch.no_grad():
        std98 = predict_test_set(pred.model, cfg, pred.device)[kept]
    located = f"{name}_located"
    methods = {
        "mediapipe": ("Google MediaPipe", mp68),
        "mediapipe_calibrated": ("MediaPipe (calibrated)", apply_offset(mp68, pred.offset)),
        name: (f"{cfg['experiments'][name].get('label', name)} (WFLW crop)", to_68(std98, "wflw")),
        located: (f"{cfg['experiments'][name].get('label', name)} (own face detector)", to_68(orig(p98), "wflw")),
    }
    out: dict[str, Any] = {"methods": {}, "subsets": {}, "comparison": {}, "located_key": located,
                           "faces_detected": int(len(kept)), "faces_total": int(len(test["files"])),
                           "detection_rate": float(len(kept) / len(test["files"]))}
    nmes, inners = {}, {}
    attrs = test["attributes"][kept]
    for key, (label, p68) in methods.items():
        s = score(p68, gt68, thr)
        nmes[key], inners[key] = s.pop("_nme"), s.pop("_inner")
        out["methods"][key] = {"label": label, "detected_faces": s}
        out["subsets"][key] = {}
        for j, a in enumerate(ATTRIBUTES):
            m = attrs[:, j] == 1
            ss = score(p68[m], gt68[m], thr)
            out["subsets"][key][a] = {k: ss[k] for k in ("faces", "nme", "nme_inner", "failure_rate")}
    for key in (name, located):
        for ref in ("mediapipe", "mediapipe_calibrated"):
            r, k = out["methods"][ref]["detected_faces"], out["methods"][key]["detected_faces"]
            out["comparison"][f"{key}_vs_{ref}"] = {
                "nme_reduction_pct": relative_improvement(r["nme"], k["nme"]),
                "inner_nme_reduction_pct": relative_improvement(r["nme_inner"], k["nme_inner"]),
                "bootstrap_nme_diff": paired_bootstrap(nmes[ref], nmes[key], n_boot, cfg["seed"]),
                "bootstrap_inner_nme_diff": paired_bootstrap(inners[ref], inners[key], n_boot, cfg["seed"]),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the full-swap model on WFLW test")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--onnx", default=None, help="evaluate an exported ONNX model instead of the checkpoint")
    parser.add_argument("--checkpoint", default="fullmesh", help="fullmesh or fullmesh_fast")
    args = parser.parse_args()
    r = evaluate(load_config(args.config), args.device, args.limit, args.onnx, args.checkpoint)
    for k, v in r.items():
        if k != "protocol":
            log.info("%s: %s", k, v)


if __name__ == "__main__":
    main()
