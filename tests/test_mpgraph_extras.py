"""The dashpal extras of mpg_measure: mouth aspect ratio and mouth width (old dashpal's 3-D definition), landmark box, IOD,
and head yaw / pitch / roll in the frame and sign convention the AIM score expects (dms_aim.h: + yaw = face toward image
right, + pitch = up, + roll = top of the head toward image right), checked against the old dashpal front end
(dms/features.py, whose estimator dms_aim's limits were set with) on the same landmarks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_ref as R  # noqa: E402

W, H = 640, 480
FIXTURE = ROOT / "tests" / "data" / "lbw_frames_200.npz"


def _rows():
    if FIXTURE.exists():
        return np.load(FIXTURE)["landmarks"].astype(np.float32)
    rgb = R.load_rgb()
    return np.array([R.image_mode(rgb, True)["lm"]], np.float32)


def test_mar_box_iod():
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    for lm in _rows()[:50]:
        m, rc = M.measure(lm, W, H, None, ln, compute_resid=False)
        p = lm.astype(np.float64) * [W, H, W]                            # MediaPipe z is in units of the width
        mar = np.linalg.norm(p[13] - p[14]) / np.linalg.norm(p[61] - p[291])
        assert m["mar"] == pytest.approx(mar, rel=1e-5)
        assert m["mouth_w"] == pytest.approx(np.linalg.norm(p[61] - p[291]) / np.linalg.norm(p[33] - p[263]), rel=1e-5)
        assert np.allclose(m["lm_box"], [lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()], atol=1e-7)
        assert m["iod_px"] == pytest.approx(np.linalg.norm(p[33, :2] - p[263, :2]), rel=1e-6)


@pytest.mark.skipif(not FIXTURE.exists(), reason="local LBW landmark fixture missing")
def test_mar_equals_old_dashpal():
    """MAR and mouth width are old dashpal's (dms/features.py: 3-D distances on the weak-3-D cloud), so the GB/T yawn
    threshold the architecture took over (MAR > 0.6) keeps its meaning, and a turned head does not inflate MAR."""
    from dms.legacy.features import extract
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    dm, dw = 0.0, 0.0
    for lm in _rows():
        m, _ = M.measure(lm, W, H, None, ln, compute_resid=False)
        x = extract(0.0, lm, W, H)
        dm = max(dm, abs(m["mar"] - x.mar) / max(x.mar, 1e-3))
        dw = max(dw, abs(m["mouth_w"] - x.mouth_w) / x.mouth_w)
    print(f"MAR max relative difference to old dashpal {dm:.2e}, mouth width {dw:.2e}")
    assert dm < 1e-4 and dw < 1e-5


def test_mar_does_not_grow_with_yaw():
    """A 3-D MAR is about constant when the same face turns; a 2-D one grows by 1 / cos(yaw)."""
    lm = R.image_mode(R.load_rgb(), True)["lm"].astype(np.float64)
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    p = lm * [W, H, W]
    c = p[:468].mean(0)
    out = []
    for yaw in (0.0, 30.0, 50.0):
        a = np.radians(yaw)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        q = (p - c) @ Ry.T + c
        m, _ = M.measure((q / [W, H, W]).astype(np.float32), W, H, None, ln, compute_resid=False)
        d2 = np.linalg.norm(q[13, :2] - q[14, :2]) / np.linalg.norm(q[61, :2] - q[291, :2])
        out.append((yaw, m["mar"], d2))
    print("yaw, MAR (3-D), 2-D ratio:", [(y, round(a, 4), round(b, 4)) for y, a, b in out])
    assert all(abs(a - out[0][1]) < 1e-4 for _, a, _ in out)
    assert out[2][2] > 1.3 * out[0][2]


@pytest.mark.skipif(not FIXTURE.exists(), reason="local LBW landmark fixture missing")
def test_head_angles_follow_old_aim_convention():
    """head_ypr_deg = euler(Rn(ray) head_R): the head rotation relative to the camera-to-face line of sight, the frame of
    the old weak-perspective estimator. On the 200 LBW rows it matches the old angles in sign and scale (the review measured
    0.68 x / 0.83 x for yaw / pitch with the camera-frame euler that T5 first shipped), so dms_aim's limits stay as they are
    (ARCHITECTURE.md section 8)."""
    from dms.legacy.features import extract
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    new, old = [], []
    for lm in _rows():
        mat, rc = M.face_geometry(lm, W, H)
        m, _ = M.measure(lm, W, H, mat, ln, compute_resid=False)
        x = extract(0.0, lm, W, H)
        new.append(m["head_ypr"])
        old.append([x.head_yaw, x.head_pitch, x.head_roll])
        Rn = M.ray_rotation(m["ray"])
        assert np.allclose(m["head_ypr"], M.euler(Rn @ m["head_R"]), atol=1e-4)
    new, old = np.array(new), np.array(old)
    for k, name in enumerate(("yaw", "pitch", "roll")):
        c = np.corrcoef(new[:, k], old[:, k])[0, 1]
        slope, off = np.polyfit(old[:, k], new[:, k], 1)
        print(f"{name}: corr {c:.3f}, new = {slope:.3f} x old + {off:.2f} deg")
        assert c > 0.9 and 0.85 < slope < 1.2, (name, c, slope)          # same signs and the same scale


def test_head_R_falls_back_to_mesh_fit():
    """Without a face matrix, head_R is the mesh fit's R_fit (inputs() head_source 'auto'), flagged MPG_M_HEAD_R_FIT; the fit
    runs for it even when compute_resid is 0. head_pitch_deg stays NaN as in gaze-deploy."""
    lm = R.image_mode(R.load_rgb(), True)["lm"].astype(np.float32)
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    for cr in (True, False):
        m, rc = M.measure(lm, W, H, None, ln, compute_resid=cr)
        assert rc == 0 and m["flags"] & 2 and m["flags"] & (1 << 8) and m["flags"] & (1 << 6)
        assert np.array_equal(m["head_R"], m["R_fit"]) and np.isfinite(m["head_ypr"]).all() and np.isnan(m["head_pitch"])
    mat, _ = M.face_geometry(lm, W, H)
    m, _ = M.measure(lm, W, H, mat, ln, compute_resid=False)
    assert m["flags"] & 2 and not m["flags"] & (1 << 8) and not m["flags"] & (1 << 6) and np.isnan(m["resid"])


def test_mesh_fit_relief_scale():
    """mpg_mesh_fit_relief: relief 1 is mpg_mesh_fit bit for bit; relief 0.9 (Track G's head) is a nearby fit of the mesh
    with z scaled about its mean z, and mpg_measure uses the option's relief for R_fit."""
    import ctypes as C
    import numpy as np
    from tests import mpgraph_lib as M
    from tests import mpgraph_ref as R
    ref = R.image_mode(R.load_rgb(), uint8_warp=True)
    H, W = R.load_rgb().shape[:2]
    lm = np.ascontiguousarray(ref["lm"], np.float32)
    lens = M.lens_from_fov(M.LENS_PINHOLE, 62.0, W, H)
    lib = M.load()
    fp = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))  # noqa: E731
    out = {}
    for name, rel in (("plain", None), (1.0, 1.0), (0.9, 0.9)):
        Rm, t, res = np.zeros(9, np.float32), np.zeros(3, np.float32), np.zeros(1, np.float32)
        if rel is None:
            rc = lib.mpg_mesh_fit(fp(lm), W, H, C.byref(lens), fp(Rm), fp(t), fp(res))
        else:
            rc = lib.mpg_mesh_fit_relief(fp(lm), W, H, C.byref(lens), C.c_float(rel), fp(Rm), fp(t), fp(res))
        assert rc == 0
        out[name] = (Rm.copy(), float(res[0]))
    assert np.array_equal(out["plain"][0], out[1.0][0]) and out["plain"][1] == out[1.0][1]
    Ra, Rb = out[1.0][0].reshape(3, 3).astype(np.float64), out[0.9][0].reshape(3, 3).astype(np.float64)
    d = np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1)))
    assert 0.0 < d < 10.0, d
    o = M.MeasureOpts()
    lib.mpg_measure_default_opts(C.byref(o))
    assert o.fit_relief == 1.0
    o.fit_relief = 0.9
    m = M.Measure()
    assert lib.mpg_measure(fp(lm), W, H, None, C.byref(lens), C.byref(o), C.byref(m)) == 0
    assert np.allclose(np.array(m.R_fit), out[0.9][0])
