"""Train the full-swap model: the deployed 98-point heatmap model plus a 478-point mesh + depth head.

Starts from checkpoints/<init>.pth (the deployed model), so the 98-point head and backbone begin where they
are proven, and fine-tunes everything on:
    98 points  human WFLW labels (+ the machine labels of the APAC photos, as in the `pseudo` experiment)
    478 mesh   MediaPipe's mesh and depth, distilled (src/mesh_targets.py) - never claimed as ground truth
The saved epoch is the one with the lowest sum of the 98-point validation NME (MediaPipe-located crops, real
labels) and the mesh's distance to MediaPipe, so the mesh is learned without giving up 98-point accuracy.

    python -m src.mesh_targets
    python -m src.train_mesh --epochs 20       # -> checkpoints/fullmesh.pth
"""
from __future__ import annotations

import argparse
import logging
import math
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from .augmentations import AugmentationParams, LandmarkAugmenter, apply_affine, to_tensor, warp
from .dataset import ATTRIBUTES, balanced_sample_weights, canonical_cache_box, load_detector_boxes, load_split
from .landmarks import FLIP_PERMUTATION
from .mesh_targets import load_targets
from .metrics import per_sample_nme
from .model import MESH_POINTS, build_model, load_inference_checkpoint, model_config, save_inference_checkpoint
from .utils import LOG_FORMAT, auto_batch_size, get_device, get_logger, load_config, resolve_path, save_json, set_seed

log = get_logger("train_mesh")
EXPERIMENT = "fullmesh"
MESH_EYES = (33, 263)          # outer eye corners in MediaPipe's mesh (normaliser of the mesh distance)
FLIP_FILE = "mesh_flip.npy"


def mesh_flip_permutation(cfg: dict[str, Any]) -> np.ndarray:
    """Left/right index swap of the 478-point mesh, found from MediaPipe's own (symmetric) mean face shape."""
    path = resolve_path(cfg["paths"]["cache_dir"]) / FLIP_FILE
    if path.is_file():
        return np.load(path)
    t = load_targets(cfg, "train")
    mesh = t["mesh"][t["found"]].astype(np.float64)
    a, b = mesh[:, MESH_EYES[0], :2], mesh[:, MESH_EYES[1], :2]
    v = b - a
    ang = np.arctan2(v[:, 1], v[:, 0])
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)            # (N, 2, 2)
    iod = np.linalg.norm(v, axis=1)[:, None]
    xy = np.einsum("nij,nkj->nki", rot, mesh[..., :2] - (a + b)[:, None] / 2) / iod[..., None]
    z = (mesh[..., 2] - mesh[..., 2].mean(1, keepdims=True)) / iod
    mean = np.median(np.concatenate([xy, z[..., None]], -1), axis=0)          # (478, 3), eye-aligned frame
    mirrored = mean * [-1, 1, 1]
    cost = np.linalg.norm(mean[:, None] - mirrored[None], axis=-1)            # cost[i, j]: i lands on j
    perm = np.argmin((cost + cost.T) / 2, axis=1)                              # nearest mirror image
    bad = np.flatnonzero(perm[perm] != np.arange(len(perm)))
    if len(bad):                                                               # keep only mutual pairs
        for i in bad:
            perm[i] = i
        log.warning("mesh flip: %d points without a mutual mirror partner map to themselves", len(bad))
    if not np.array_equal(perm[perm], np.arange(len(perm))):
        raise RuntimeError("mesh flip permutation is not an involution")
    np.save(path, perm)
    return perm


class MeshCropDataset(Dataset):
    """Face crops with 98 human (or machine) labels and the distilled 478-point mesh, augmented together."""

    def __init__(self, cfg: dict[str, Any], split: str, augmenter: LandmarkAugmenter, mesh_flip: np.ndarray,
                 detector_boxes: np.ndarray | None = None, detector_prob: float = 0.0, limit: int | None = None):
        data, t = load_split(cfg, split), load_targets(cfg, split)
        n = len(data["files"]) if limit is None else min(limit, len(data["files"]))
        self.cache = resolve_path(cfg["paths"]["cache_dir"])
        self.files, self.lm = data["files"][:n], data["landmarks"][:n]
        self.attributes = data["attributes"][:n]
        self.groups = data["groups"][:n] if "groups" in data else None
        self.mesh, self.found = t["mesh"][:n], t["found"][:n]
        self.aug, self.flip = augmenter, mesh_flip
        self.box = canonical_cache_box(cfg)
        self.det = None if detector_boxes is None else np.asarray(detector_boxes[:n], np.float32)
        self.det_prob = detector_prob
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.files)

    def _box(self, i: int, rng: np.random.Generator):
        if self.det is not None and self.det_prob > 0 and np.isfinite(self.det[i]).all() and rng.random() < self.det_prob:
            return tuple(float(v) for v in self.det[i])
        return self.box

    def __getitem__(self, i: int):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2**63)
        rng = self._rng
        img = cv2.imread(str(self.cache / self.files[i]), cv2.IMREAD_COLOR)[:, :, ::-1]
        m, flipped = self.aug.sample_geometry(self._box(i, rng), rng)
        out = warp(img, m, self.aug.size)
        lm = apply_affine(self.lm[i], m)
        found = bool(self.found[i])
        mesh = np.zeros((MESH_POINTS, 3), np.float32)
        if found:
            mesh[:, :2] = apply_affine(self.mesh[i, :, :2], m)
            mesh[:, 2] = self.mesh[i, :, 2] * math.sqrt(abs(np.linalg.det(m[:, :2])))
        if flipped:
            lm, mesh = lm[FLIP_PERMUTATION], mesh[self.flip]
        if self.aug.enabled:
            out = self.aug.photometric(out, rng)
        size = float(self.aug.size)
        return (to_tensor(out), torch.from_numpy(lm / size).float(), torch.from_numpy(mesh / size).float(),
                torch.tensor(found))


def losses(pred98, mesh_pred, t98, t_mesh, found, beta: float):
    l98 = nn.functional.smooth_l1_loss(pred98, t98, beta=beta)
    if found.any():
        f = found
        lxy = nn.functional.smooth_l1_loss(mesh_pred[f, :, :2], t_mesh[f, :, :2], beta=beta)
        lz = nn.functional.smooth_l1_loss(mesh_pred[f, :, 2], t_mesh[f, :, 2], beta=beta)
    else:
        lxy = lz = pred98.new_zeros(())
    return l98, lxy, lz


@torch.no_grad()
def validate(model, loader, device, amp) -> tuple[float, float]:
    """(98-point NME against the labels, mesh distance to MediaPipe / mesh eye distance)."""
    model.eval()
    p98, g98, pm, gm = [], [], [], []
    for x, t98, tm, found in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            a, b = model.forward_all(x.to(device))
        p98.append(a.float().cpu().numpy()); g98.append(t98.numpy())
        if found.any():
            pm.append(b.float().cpu().numpy()[found.numpy()]); gm.append(tm.numpy()[found.numpy()])
    nme98 = float(np.mean(per_sample_nme(np.concatenate(p98), np.concatenate(g98))))
    pm, gm = np.concatenate(pm)[..., :2], np.concatenate(gm)[..., :2]
    iod = np.linalg.norm(gm[:, MESH_EYES[0]] - gm[:, MESH_EYES[1]], axis=-1)
    mesh = float(np.mean(np.linalg.norm(pm - gm, axis=-1).mean(-1) / iod))
    return nme98, mesh


def train(cfg: dict[str, Any], init: str, epochs: int, device_pref: str, smoke: bool,
          experiment: str = EXPERIMENT) -> dict[str, Any]:
    set_seed(int(cfg["seed"]))
    device = get_device(device_pref)
    amp = device.type == "cuda"
    size = int(cfg["data"]["input_size"])
    params = AugmentationParams.from_config(cfg["augmentation"])
    flip = mesh_flip_permutation(cfg)
    lim = 256 if smoke else None
    wflw = MeshCropDataset(cfg, "train", LandmarkAugmenter(params, size, True), flip,
                           load_detector_boxes(cfg, "train"), 0.5, lim)
    pseudo_data = load_split(cfg, "pseudo")
    apac = MeshCropDataset(cfg, "pseudo", LandmarkAugmenter(params, size, True), flip,
                           pseudo_data["det_boxes"], 0.5, lim)
    val = MeshCropDataset(cfg, "val", LandmarkAugmenter(params, size, False), flip,
                          load_detector_boxes(cfg, "val"), 1.0, 128 if smoke else None)

    cols = [ATTRIBUTES.index(a) for a in cfg["sampling"]["attributes"]]
    w1 = balanced_sample_weights(wflw.attributes, cols, float(cfg["sampling"]["power"]))
    _, inv, cnt = np.unique(apac.groups, return_inverse=True, return_counts=True)
    w2 = 1.0 / cnt[inv]
    frac = 0.3
    weights = np.concatenate([w1 / w1.sum() * (1 - frac), w2 / w2.sum() * frac])
    gen = torch.Generator().manual_seed(int(cfg["seed"]))
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(wflw), True, generator=gen)
    bs = auto_batch_size(int(cfg["train"]["batch_size"]), device)
    workers = int(cfg["data"]["num_workers"])
    loader = DataLoader(ConcatDataset([wflw, apac]), batch_size=bs, sampler=sampler, drop_last=True,
                        num_workers=workers, persistent_workers=workers > 0, pin_memory=amp)
    val_loader = DataLoader(val, batch_size=bs * 2, num_workers=0, pin_memory=amp)

    model = build_model(model_config(cfg, experiment)).to(device)
    base, _ = load_inference_checkpoint(resolve_path(cfg["paths"]["checkpoints"]) / f"{init}.pth", device)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("mesh_head") for k in missing), (missing, unexpected)
    log.info("initialised from %s.pth (new: %s) | %d train + %d APAC faces | batch %d", init,
             "mesh head" if missing else "nothing", len(wflw), len(apac), bs)

    opt = torch.optim.AdamW(model.parameter_groups(5e-5, 10.0), weight_decay=float(cfg["train"]["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    beta = float(cfg["train"]["smooth_l1_beta"])
    nme0, mesh0 = validate(model, val_loader, device, amp)
    log.info("start: val 98-pt NME %.4f (MediaPipe-located crops), mesh distance to MediaPipe %.4f", nme0, mesh0)
    best, hist = math.inf, []
    out_path = resolve_path(cfg["paths"]["checkpoints"]) / (f"{experiment}_smoke.pth" if smoke else f"{experiment}.pth")
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), np.zeros(3)
        for x, t98, tm, found in loader:
            x, t98, tm, found = (v.to(device, non_blocking=True) for v in (x, t98, tm, found))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                a, b = model.forward_all(x)
            l98, lxy, lz = losses(a.float(), b.float(), t98, tm, found, beta)
            loss = l98 + lxy + 0.5 * lz
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            tot += [l98.item(), lxy.item(), lz.item()]
        sched.step()
        nme, mesh = validate(model, val_loader, device, amp)
        score = nme + mesh
        hist.append({"epoch": ep, "val_nme98": nme, "val_mesh_to_mediapipe": mesh, "seconds": time.time() - t0})
        flag = score < best
        if flag:
            best = score
            save_inference_checkpoint(out_path, model, cfg, experiment,
                                      extra={"epoch": ep, "val_nme": nme, "val_mesh_to_mediapipe": mesh,
                                             "init": init, "mesh_flip": flip.tolist()})
        log.info("epoch %2d/%d  loss 98 %.5f mesh %.5f z %.5f  val 98-pt NME %.4f  mesh->MP %.4f %s %.0fs", ep,
                 epochs, *(tot / max(len(loader), 1)), nme, mesh, "*" if flag else "", time.time() - t0)
    save_json({"init": init, "start": {"val_nme98": nme0, "val_mesh_to_mediapipe": mesh0}, "epochs": hist},
              resolve_path(cfg["paths"]["results"]) / f"history_{experiment}{'_smoke' if smoke else ''}.json")
    return {"best": best, "path": str(out_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the full-swap 98-point + 478-point mesh model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--init", default=None, help="checkpoint to start from (default: inference.web_model, the 98-point model)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--experiment", default=EXPERIMENT, help="fullmesh, or fullmesh_fast (init from fullmesh)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    log_path = (resolve_path(cfg["paths"]["results"]) / "logs" /
                f"train_{args.experiment}{'_smoke' if args.smoke else ''}.log")
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    log.addHandler(handler)
    r = train(cfg, args.init or cfg["inference"]["web_model"], 2 if args.smoke else args.epochs, args.device,
              args.smoke, args.experiment)
    log.info("Done -> %s", r["path"])


if __name__ == "__main__":
    main()
