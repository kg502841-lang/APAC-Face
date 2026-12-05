import numpy as np
import torch

from src.full_swap import correct_mesh, remove_offset
from src.head_pose import rotation_angle_deg, umeyama
from src.landmarks import MEDIAPIPE_TO_68, WFLW_TO_68, to_68
from src.mediapipe_baseline import apply_offset
from src.model import MESH_POINTS, build_model


def test_mesh_model_outputs_98_points_and_478_point_mesh():
    m = build_model({"head": "heatmap_mesh", "decoder_dim": 32, "weights": None}, pretrained=False).eval()
    with torch.no_grad():
        p98, mesh = m.forward_all(torch.randn(2, 3, 224, 224))
        assert torch.allclose(m(torch.zeros(1, 3, 224, 224)), m.forward_all(torch.zeros(1, 3, 224, 224))[0])
    assert p98.shape == (2, 98, 2) and mesh.shape == (2, MESH_POINTS, 3)
    assert 0 <= float(mesh[..., :2].min()) and float(mesh[..., :2].max()) <= 1


def test_umeyama_recovers_a_known_rotation():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(478, 3))
    a = np.deg2rad(25)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    dst = 3.0 * src @ r.T + [5, -2, 1]
    r_hat, s, t = umeyama(src, dst)
    assert rotation_angle_deg(r_hat, r) < 1e-4 and abs(s - 3.0) < 1e-9 and np.allclose(t, [5, -2, 1])


def test_offset_round_trip_and_mesh_correction_hits_targets():
    rng = np.random.default_rng(1)
    pts98 = rng.uniform(80, 240, (98, 2)).astype(np.float32)
    pts98[60], pts98[72] = (110, 120), (210, 125)          # outer eye corners well apart
    offset = rng.normal(0, 0.02, (68, 2)).astype(np.float32)
    p68 = to_68(pts98, "wflw")
    back = apply_offset(remove_offset(p68, offset)[None], offset)[0]
    assert np.abs(back - p68).max() < 0.5                  # inverse up to the frame approximation
    mesh = rng.uniform(80, 240, (478, 3)).astype(np.float32)
    out = correct_mesh(mesh, pts98, offset)
    assert np.allclose(out[list(MEDIAPIPE_TO_68), :2], remove_offset(p68, offset), atol=1e-4)
    assert np.array_equal(out[:, 2], mesh[:, 2])          # depth untouched
    assert len(WFLW_TO_68) == len(MEDIAPIPE_TO_68) == 68


def test_fast_mesh_head_runs_at_half_resolution_with_same_outputs():
    m = build_model({"head": "heatmap_mesh", "decoder_dim": 32, "weights": None, "mesh_stride": 2},
                    pretrained=False).eval()
    with torch.no_grad():
        p98, mesh = m.forward_all(torch.randn(1, 3, 224, 224))
    assert m.mesh_stride == 2 and p98.shape == (1, 98, 2) and mesh.shape == (1, MESH_POINTS, 3)
    assert 0 <= float(mesh[..., :2].min()) and float(mesh[..., :2].max()) <= 1
