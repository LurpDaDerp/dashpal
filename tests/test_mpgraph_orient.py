"""(d) Mount orientation: a frame turned by 90, 180 or 270 degrees, processed with the matching orient_k and the physical
lens, gives the same landmarks (in the virtual upright image) and the same measurements as the upright frame.

The quarter-turn remap is an exact pixel permutation and the CV warps step their coordinates in exact fixed point, so the
results are bit-identical in practice (measured 0 difference); the tolerances leave room for the FLOAT warp and the float-only
build: landmarks within 0.01 px, unit vectors and rotations within 1e-4, tokens
within 1e-4, angles within 0.01 degree.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_pipe as P  # noqa: E402
import mpgraph_ref as R  # noqa: E402

W, H = 640, 480
TURN = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}


@pytest.fixture(scope="module")
def upright():
    lens_a = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    out = []
    for name, rgb in R.stills()[:4]:
        c = P.c_image_mode(M.image_rgb(rgb))
        m, rc = M.measure(c["lm"], W, H, c["matrix"], lens_a)
        assert rc == 0
        out.append((name, rgb, c, m))
    return lens_a, out


@pytest.mark.parametrize("k", [1, 2, 3])
def test_quarter_turn_same_measurements(upright, k):
    lens_a, rows = upright
    lens_phys = M.lens_to_virtual(lens_a, (4 - k) % 4)        # the physical camera whose virtual upright view is lens A
    lens_v = M.lens_to_virtual(lens_phys, k)
    assert (lens_v.width, lens_v.height) == (W, H)
    assert np.allclose([lens_v.fx, lens_v.fy, lens_v.cx, lens_v.cy], [lens_a.fx, lens_a.fy, lens_a.cx, lens_a.cy], atol=1e-4)
    for name, rgb, cu, mu in rows:
        phys = cv2.rotate(rgb, TURN[k])
        c = P.c_image_mode(M.image_rgb(phys, k))
        assert (c["W"], c["H"]) == (W, H)
        m, rc = M.measure(c["lm"], c["W"], c["H"], c["matrix"], lens_v)
        dl = (np.abs(c["lm"] - cu["lm"])[:, :2] * [W, H]).max()
        d = dict(lm_px=dl, tokens=np.abs(m["tokens"] - mu["tokens"]).max(), head_R=np.abs(m["head_R"] - mu["head_R"]).max(),
                 ray=np.abs(m["ray"] - mu["ray"]).max(), ypr=np.abs(m["head_ypr"] - mu["head_ypr"]).max(),
                 ear=np.abs(m["ear"] - mu["ear"]).max(), pitch=abs(m["head_pitch"] - mu["head_pitch"]),
                 resid=abs(m["resid"] - mu["resid"]))
        print(f"k={k} {name}: " + ", ".join(f"{a} {b:.2e}" for a, b in d.items()))
        assert dl <= 0.01 and d["tokens"] <= 1e-4 and d["head_R"] <= 1e-4 and d["ray"] <= 1e-5
        assert d["ypr"] <= 0.01 and d["pitch"] <= 0.01 and d["ear"] <= 1e-4 and d["resid"] <= 1e-4
        assert np.array_equal(m["eye_ok"], mu["eye_ok"])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_orient_maps_match_cv2_rotate(upright, k):
    """mpg_orient_to_physical is the pixel permutation of cv2.rotate: the upright pixel (x, y) is the physical pixel it maps to."""
    rgb = upright[1][0][1]
    phys = cv2.rotate(rgb, TURN[k])
    Hp, Wp = phys.shape[:2]
    rng = np.random.default_rng(k)
    for x, y in zip(rng.integers(0, W, 200), rng.integers(0, H, 200)):
        xp, yp = M.to_physical(k, Wp, Hp, float(x), float(y))
        assert np.array_equal(phys[int(round(yp)), int(round(xp))], rgb[y, x])


def test_orientation_search_finds_face(upright):
    """The orientation search (ARCHITECTURE.md 3.3): on a turned frame the detector run with the right k finds the face with
    the upright score; the measurements in the wrong orientation are not upright (the gaze tokens differ)."""
    lens_a, rows = upright
    name, rgb, cu, mu = rows[0]
    phys = cv2.rotate(rgb, TURN[1])
    right = P.c_image_mode(M.image_rgb(phys, 1))
    wrong = P.c_image_mode(M.image_rgb(phys, 0))
    assert right["det"].score == pytest.approx(cu["det"].score, abs=1e-4)
    print(f"detector score upright {cu['det'].score:.3f}, turned frame with k=1 {right['det'].score:.3f}, "
          f"with k=0 {wrong['det'].score if wrong else float('nan'):.3f}")
    if wrong is not None:
        lp = M.lens_to_virtual(lens_a, 3)
        mw, _ = M.measure(wrong["lm"], wrong["W"], wrong["H"], wrong["matrix"], lp)
        assert np.abs(mw["tokens"] - mu["tokens"]).max() > 0.1


def _i420(rgb):
    Y, U, V = R.rgb_to_i420_full(rgb)
    return Y, U, V


@pytest.mark.parametrize("k", [1, 2, 3])
def test_luma_and_chroma_box_orientation(upright, k):
    """mpg_luma_mean / mpg_chroma_mean over a virtual box read exactly the same pixels for every orientation (step 1), so the
    means are equal, not just close; the exclusive box end is mapped as an inclusive corner (the review found a one-pixel
    shift for k != 0 before). Boxes with fractional and out-of-frame edges included."""
    _, rows = upright
    rgb = rows[0][1]
    phys = cv2.rotate(rgb, TURN[k])
    Y, U, V = _i420(rgb)
    Yp, Up, Vp = (cv2.rotate(np.ascontiguousarray(a), TURN[k]) for a in (Y, U, V))
    L = M.load()
    up_i = M.image_i420(np.concatenate([Y.ravel(), U.ravel(), V.ravel()]), W, H)
    hp, wp = Yp.shape
    ph_i = M.image_i420(np.concatenate([Yp.ravel(), Up.ravel(), Vp.ravel()]), wp, hp, k=k)
    q = rgb.astype(np.int64)
    luma = (77 * q[..., 0] + 150 * q[..., 1] + 29 * q[..., 2]) >> 8
    for box in ((200.0, 150.0, 420.0, 380.0), (199.5, 150.25, 420.5, 379.75), (-30.0, 400.0, 100.0, 520.0), (0.0, 0.0, 640.0, 480.0),
                (639.0, 479.0, 640.0, 480.0)):
        a = L.mpg_luma_mean(M.image_rgb(rgb, 0), *box, 1)
        b = L.mpg_luma_mean(M.image_rgb(phys, k), *box, 1)
        x0, y0 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
        x1, y1 = min(int(np.ceil(box[2])), W), min(int(np.ceil(box[3])), H)
        assert a == pytest.approx(luma[y0:y1, x0:x1].mean(), abs=1e-3), box
        assert a == b, (box, a, b)
        assert L.mpg_luma_mean(up_i, *box, 1) == L.mpg_luma_mean(ph_i, *box, 1)
        ca, cb = L.mpg_chroma_mean(up_i, *box, 1), L.mpg_chroma_mean(ph_i, *box, 1)
        assert ca == cb, (box, ca, cb)
        assert L.mpg_chroma_mean(M.image_rgb(rgb, 0), *box, 1) == L.mpg_chroma_mean(M.image_rgb(phys, k), *box, 1)
    # step 2: same pixels up to the grid anchor
    a = L.mpg_luma_mean(M.image_rgb(rgb, 0), 200.0, 150.0, 420.0, 380.0, 2)
    b = L.mpg_luma_mean(M.image_rgb(phys, k), 200.0, 150.0, 420.0, 380.0, 2)
    assert abs(a - b) < 1.0
    for bad in ((np.nan, 0.0, 10.0, 10.0), (0.0, 0.0, np.inf, 10.0), (50.0, 50.0, 50.0, 60.0)):
        assert np.isnan(L.mpg_luma_mean(M.image_rgb(rgb, 0), *bad, 1))


def test_ir_scene_flag_from_chroma(upright):
    """The infrared scene flag (FRAME bit 9) is chroma_mean < MPG_IR_CHROMA_MAX (4.0, an estimate until device frames
    exist): the colour bench frame is far above, its gray (IR-like) version is at 0, a gray frame gives NaN (no colour
    information)."""
    _, rows = upright
    rgb = rows[0][1]
    L = M.load()
    Y, U, V = _i420(rgb)
    col = L.mpg_chroma_mean(M.image_i420(np.concatenate([Y.ravel(), U.ravel(), V.ravel()]), W, H), 0.0, 0.0, W, H, 4)
    flat = np.full_like(U, 128)
    ir = L.mpg_chroma_mean(M.image_i420(np.concatenate([Y.ravel(), flat.ravel(), flat.ravel()]), W, H), 0.0, 0.0, W, H, 4)
    g = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    irr = L.mpg_chroma_mean(M.image_rgb(g), 0.0, 0.0, W, H, 4)
    print(f"chroma mean: colour frame {col:.2f}, neutral-chroma frame {ir:.2f}, gray RGB frame {irr:.2f} (IR threshold 4.0)")
    assert col > 4.0 and ir == 0.0 and irr < 1.0
    assert np.isnan(L.mpg_chroma_mean(M.image_gray(Y), 0.0, 0.0, W, H, 4))
