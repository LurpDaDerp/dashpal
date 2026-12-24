"""(c) mpgraph measurements against gaze-deploy's DriverMonitor.inputs() on the same landmarks and matrices.

gaze-deploy runs READ-ONLY in a subprocess with its own interpreter (tools/mpgraph/gd_inputs.py, -B, log off); its outputs go
to build_mpgraph/gd/. Rows: the C pipeline's landmarks and matrix on the bench stills, MediaPipe's own landmarks and matrix
on the same stills, and (when the local fixture exists) 200 real LBW landmark rows with the C face matrix.

Tolerances (float32 C against float64 numpy): gaze tokens within 2 float32 steps of the value (1e-6 for values below 4; a
token of 13 to 23 at extreme yaw has a float32 step of 1e-6 to 2e-6, so an absolute 1e-6 bar is below one step there:
review finding); unit vectors and rotation entries 1e-5 (a few float32 roundings through SVD and products); EAR and lid
separation 1e-5 relative; pixels 1e-3; degrees 1e-3. The validity residual comes from a 30-step Levenberg-Marquardt fit
whose float32 run stops at a slightly different point: 1 % relative. The mesh-fit rotation R_fit (head_R when no matrix
exists) 1e-3, and the head angles of such rows 0.1 degree.

Lenses: gaze-deploy's default for 640 x 480 (Kannala-Brandt refit to 140 degrees) and the contract's product lens form
(ARCHITECTURE.md 3.6 and 6: pinhole with k1, k2), passed to inputs() as camera=Lens('pinhole', ...).
"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_pipe as P  # noqa: E402
import mpgraph_ref as R  # noqa: E402

GAZE_DEPLOY = Path(os.environ.get("MPG_GAZE_DEPLOY", "/home/lurpd/DevelopmentWSL2/gaze-deploy"))
GD_PY = GAZE_DEPLOY / ".venv" / "bin" / "python"
OUT = ROOT / "build_mpgraph" / "gd"
W, H = 640, 480

pytestmark = pytest.mark.skipif(not GD_PY.exists(), reason="gaze-deploy and its venv are not available")


def run_gaze_deploy(lm, mat, tag, lens=None):
    """lens: an mpgraph Lens to pass as inputs(camera=...) (its float32 parameters, so both sides use the same numbers)."""
    OUT.mkdir(parents=True, exist_ok=True)
    inp, out = OUT / f"{tag}_rows.npz", OUT / f"{tag}_ref.npz"
    np.savez(inp, lm=np.asarray(lm, np.float32), matrix=np.asarray(mat, np.float32), w=W, h=H)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    extra = []
    if lens is not None:
        model = {M.LENS_PINHOLE: "pinhole", M.LENS_KB: "kb"}[lens.model]
        nk = 3 if lens.model == M.LENS_PINHOLE else 4
        extra = ["--lens", ",".join([model] + [repr(float(v)) for v in (lens.fx, lens.fy, lens.cx, lens.cy, *lens.k[:nk])])]
    subprocess.run([str(GD_PY), "-B", str(ROOT / "tools" / "mpgraph" / "gd_inputs.py"), "--gaze-deploy", str(GAZE_DEPLOY),
                    "--inp", str(inp), "--out", str(out), *extra], check=True, env=env, cwd=str(OUT), capture_output=True)
    return dict(np.load(out))


def token_steps(c, g):
    """Token difference in units of the larger of 1e-6 and two float32 steps of the reference value."""
    g = np.asarray(g, np.float32)
    tol = np.maximum(1e-6, 2.0 * np.spacing(np.abs(g)))
    return float((np.abs(np.asarray(c, np.float64) - g.astype(np.float64)) / tol).max())


@lru_cache(maxsize=1)
def rows():
    lm, mat, src = [], [], []
    mp = R.MediaPipe("image")
    for name, rgb in R.stills():
        c = P.c_image_mode(M.image_rgb(rgb))
        lm.append(c["lm"])
        mat.append(c["matrix"])
        src.append(f"C:{name}")
        r = mp(rgb)
        lm.append(r["lm"])
        mat.append(r["matrix"])
        src.append(f"MP:{name}")
    mp.close()
    fx = ROOT / "tests" / "data" / "lbw_frames_200.npz"
    if fx.exists():
        for i, x in enumerate(np.load(fx)["landmarks"]):
            m, rc = M.face_geometry(x, W, H)
            lm.append(x)
            mat.append(m if rc == 0 else np.full((4, 4), np.nan, np.float32))
            src.append(f"LBW:{i}")
    for j, x in enumerate(unreadable_variants(lm[0])):
        lm.append(x)
        mat.append(np.full((4, 4), np.nan, np.float32))                   # no matrix: inputs() falls back to the mesh fit
        src.append(f"SYN:{j}")
    lm = np.array(lm, np.float32)
    mat = np.array(mat, np.float32)
    return lm, mat, src, run_gaze_deploy(lm, mat, "inputs")


def unreadable_variants(x):
    """Rows that make the validity rules fire: a tiny face (eye narrower than 10 px), crossed lids, the nose bridge past
    an iris (nose_hidden), a folded lid polygon."""
    x = np.asarray(x, np.float64)
    out = []
    c = x[:, :2].mean(0)
    t = x.copy()
    t[:, :2] = (x[:, :2] - c) * 0.18 + c
    out.append(t)
    t = x.copy()
    t[[159, 145], 1] = t[[145, 159], 1]                                    # right eye: upper and lower lid midpoints swapped
    out.append(t)
    t = x.copy()
    t[[168, 6], 0] = x[468, 0] - 0.01                                      # bridge left of the right iris
    out.append(t)
    t = x.copy()
    eye = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
    cy = x[eye, 1].mean()
    t[eye, 1] = 2 * cy - x[eye, 1]                                         # left eye contour flipped vertically
    out.append(t)
    return [v.astype(np.float32) for v in out]


def c_measure_all(lm, mat, lens):
    return [M.measure(lm[i], W, H, mat[i] if np.isfinite(mat[i]).all() else None, lens)[0] for i in range(len(lm))]


def test_lens_matches_gaze_deploy():
    _, _, _, g = rows()
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    assert str(g["lens_model"]) == "kb"
    assert np.allclose([ln.fx, ln.fy, ln.cx, ln.cy], g["lens"][:4], rtol=1e-6)


def _compare(lm, mat, src, g, ln):
    cm = c_measure_all(lm, mat, ln)
    assert g["ok"].all()
    worst = {}

    def upd(k, v):
        worst[k] = max(worst.get(k, 0.0), float(v))
    for i, m in enumerate(cm):
        assert m["flags"] & 1
        upd("tokens", np.abs(m["tokens"] - g["tokens"][i]).max())
        upd("tokens_steps", token_steps(m["tokens"], g["tokens"][i]))
        upd("ray", np.abs(m["ray"] - g["ray"][i]).max())
        if np.isfinite(mat[i]).all():
            assert m["flags"] & 2 and not m["flags"] & (1 << 8)
            upd("head_R", np.abs(m["head_R"] - g["head_R"][i]).max())
            upd("head_ypr_deg", np.abs(m["head_ypr"] - g["head_ypr"][i]).max())
            upd("head_pitch_deg", abs(m["head_pitch"] - g["head_pitch"][i]))
        else:                                                              # inputs() used the mesh-fit rotation as head_R
            assert m["flags"] & 2 and m["flags"] & (1 << 8) and np.isnan(m["head_pitch"]) and np.isnan(g["head_pitch"][i])
            upd("head_R_fit", np.abs(m["head_R"] - g["head_R"][i]).max())
            upd("head_ypr_fit_deg", np.abs(m["head_ypr"] - g["head_ypr"][i]).max())
        upd("lid_rel", (np.abs(m["lid"] - g["lid"][i]) / np.abs(g["lid"][i])).max())
        upd("r_drowsy_rel", abs(m["r_drowsy"] - g["r_drowsy"][i]) / abs(g["r_drowsy"][i]))
        upd("face_box_px", np.abs(m["face_box"] - g["face_box"][i]).max())
        upd("eye_px", np.abs(m["eye_px"] - g["eye_px"][i]).max())
        upd("eye_ok_mismatch", float((m["eye_ok"] != g["eye_ok"][i].astype(bool)).any()))
        upd("vis_mismatch", float((m["vis"] != g["vis"][i].astype(bool)).any()))
        upd("eye_w_px", np.abs(m["eye_w_px"] - g["eye_w_px"][i]).max())
        upd("lid_sep", np.abs(m["lid_sep"] - g["lid_sep"][i]).max())
        upd("iod_px", abs(m["iod_px"] - g["iod_px"][i]))
        upd("resid_rel", abs(m["resid"] - g["resid"][i]) / g["resid"][i])
        upd("R_fit", np.abs(m["R_fit"] - g["R_fit"][i]).max())
        gc = M.ray_to_cam(g["g_ray"][i], m["ray"])                   # the C conversion of gaze-deploy's network output
        upd("gaze", np.abs(gc - g["gaze"][i]).max())
    for k, v in worst.items():
        print(f"{k:18s} max |C - gaze-deploy| = {v:.3g}" + (" (in units of max(1e-6, 2 float32 steps))" if k == "tokens_steps" else ""))
    print(f"rows: {len(cm)} ({sum(s.startswith('C:') for s in src)} C pipeline, {sum(s.startswith('MP:') for s in src)} MediaPipe, "
          f"{sum(s.startswith('LBW:') for s in src)} LBW, {sum(s.startswith('SYN:') for s in src)} synthetic unreadable-eye rows)")
    assert worst["tokens_steps"] <= 1.0
    assert worst["ray"] <= 1e-5 and worst["head_R"] <= 1e-5 and worst["gaze"] <= 1e-5
    assert worst["lid_rel"] <= 1e-5 and worst["r_drowsy_rel"] <= 1e-5 and worst["lid_sep"] <= 1e-5
    assert worst["eye_ok_mismatch"] == 0 and worst["vis_mismatch"] == 0
    assert worst["head_pitch_deg"] <= 1e-3 and worst["head_ypr_deg"] <= 1e-3
    assert worst["face_box_px"] <= 1e-3 and worst["eye_px"] <= 1e-3 and worst["eye_w_px"] <= 1e-3 and worst["iod_px"] <= 1e-3
    assert worst["resid_rel"] <= 1e-2 and worst["R_fit"] <= 1e-3
    assert worst["head_R_fit"] <= 1e-3 and worst["head_ypr_fit_deg"] <= 0.1
    return worst


def test_measurements_match_inputs():
    lm, mat, src, g = rows()
    _compare(lm, mat, src, g, M.lens_from_fov(M.LENS_KB, 140.0, W, H))


def test_measurements_match_inputs_pinhole_lens():
    """The contract's lens form (pinhole + k1, k2; ARCHITECTURE.md 3.6, SET_LENS): a 66 degree diagonal pinhole with barrel
    distortion k1 = -0.28, k2 = 0.08 (a test lens of the OV5647 module's kind, not a calibration), passed to gaze-deploy as
    inputs(camera=Lens('pinhole', ...))."""
    lm, mat, src, _ = rows()
    ln = M.lens_from_fov(M.LENS_PINHOLE, 66.0, W, H, (-0.28, 0.08, 0.0, 0.0))
    g = run_gaze_deploy(lm, mat, "inputs_pinhole", lens=ln)
    assert str(g["lens_model"]) == "pinhole" and np.allclose(g["lens"][6:8], [-0.28, 0.08], atol=1e-7)
    worst = _compare(lm, mat, src, g, ln)
    ref_kb = rows()[3]
    print(f"pinhole lens vs KB 140 lens: face ray differs by up to {np.abs(g['ray'] - ref_kb['ray']).max():.3f} (unit vector), "
          f"so this run checks a different lens, not a copy of the default; C max token steps {worst['tokens_steps']:.2f}")
    assert np.abs(g["ray"] - ref_kb["ray"]).max() > 0.01


def test_eye_ok_cases_present():
    """The row set must exercise both readable and unreadable eyes, or the eye_ok comparison proves little."""
    _, _, _, g = rows()
    ok = g["eye_ok"].astype(bool)
    print(f"eye_ok: {ok.mean() * 100:.1f} % readable, rows with an unreadable eye: {int((~ok).any(1).sum())}, "
          f"reasons seen: {sorted(set(g['reasons'].astype(int).ravel().tolist()))}")
    assert ok.any() and (~ok).sum() >= 4
    assert {1, 2} <= set(g["reasons"].astype(int).ravel().tolist())


def _yawed(x, yaw_deg):
    """The landmark cloud turned about its vertical axis (pixel units, MediaPipe z in units of the width)."""
    p = np.asarray(x, np.float64) * [W, H, W]
    c = p[:468].mean(0)
    a = np.radians(yaw_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return (((p - c) @ Ry.T + c) / [W, H, W]).astype(np.float32)


def test_tokens_bit_level_on_perturbed_rows():
    """Tokens on 500 randomly perturbed landmark rows (wide face sizes and positions) plus 64 rows turned to extreme yaw
    (+-55 to +-80 degrees, where tokens reach 10 to 25) stay within 2 float32 steps of gaze-deploy (1e-6 below 4)."""
    lm, mat, _, _ = rows()
    rng = np.random.default_rng(7)
    base = lm[rng.integers(0, len(lm), 500)].astype(np.float64)
    s = rng.uniform(0.3, 1.6, (500, 1, 1))
    c = base[:, :, :2].mean(1, keepdims=True)
    base[:, :, :2] = (base[:, :, :2] - c) * s + c + rng.uniform(-0.2, 0.2, (500, 1, 2)) + rng.normal(0, 2e-4, base[:, :, :2].shape)
    pert = list(base.astype(np.float32))
    for j in range(64):
        yaw = float(rng.choice([-1, 1]) * rng.uniform(55, 80))
        pert.append(_yawed(lm[int(rng.integers(0, len(lm)))], yaw))
    pert = np.array(pert, np.float32)
    g = run_gaze_deploy(pert, np.full((len(pert), 4, 4), np.nan, np.float32), "perturbed")
    worst = worst_steps = vmax = 0.0
    for i in range(len(pert)):
        t, rc = M.gaze_tokens(pert[i], W, H)
        assert rc == 0
        worst = max(worst, float(np.abs(t - g["tokens"][i]).max()))
        worst_steps = max(worst_steps, token_steps(t, g["tokens"][i]))
        vmax = max(vmax, float(np.abs(g["tokens"][i]).max()))
    print(f"tokens on {len(pert)} perturbed / extreme-yaw rows (largest token {vmax:.1f}): max |C - gaze-deploy| = {worst:.3g}, "
          f"{worst_steps:.2f} in units of max(1e-6, 2 float32 steps)")
    assert vmax > 8.0 and worst_steps <= 1.0
