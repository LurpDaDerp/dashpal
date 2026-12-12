"""Face clipping gate (firmware/we2/app/dashpal_vision/dpv_clip.h; thresholds docs/CLIP_BENCH.md, dpv_config.h DPV_CLIP_*).

Unit part (the host library's standalone gate, dpvh_clipu_*): the overhang formula per side and for corners, every output's
cut-off per side, the hysteresis, the box-shrink check (held size, its edge condition, its reset and arming), the iris rule
and that a closed eye is never gated.

Pipeline part (the F4 E1 host twin, tools/we2/clip_bench.py's renderer and tracking sweep, one face): with the gate on, a
face slid off the left edge and off the bottom edge
  - is not given to the eye network or the gaze stage past the cut-off (fewer eye-network runs and gaze-stage runs than with
    the gate off on the same frames),
  - gives FRAMEs with bit 10 set and bits 1, 3, 4 clear (gaze decided: none) past the gaze cut-off, bits 5 and 6 clear with
    lid and r_drowsy NaN past the lid cut-off, head_R untouched while the head gate is off and cleared with it on,
    lm_box / face_box / iod_px always sent,
  - and leaves every frame of the face inside the picture bit for bit as with the gate off.
The pipeline part skips without the F4 models or the gaze sets on disk. DPV_CLIP_LIB: use that library instead of building.
"""
from __future__ import annotations

import ctypes as C
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))
from tests import we2app_lib as WL  # noqa: E402

F32 = C.POINTER(C.c_float)
U32 = C.POINTER(C.c_uint32)
L, R, T, B = 0, 1, 2, 3
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]


def fp(a):
    return a.ctypes.data_as(F32)


@pytest.fixture(scope="module")
def lib():
    return WL.load()


@pytest.fixture()
def gate(lib):
    lib.dpvh_clipu_init(None)
    return lib


def cfg(lib):
    c = np.zeros(19, np.float32)
    lib.dpvh_clipu_cfg(fp(c))
    return c


def step(lib, box, iris=0):
    b = np.asarray(box, np.float32)
    v, f = (C.c_uint32 * 32)(), (C.c_float * 8)()
    n = lib.dpvh_clipu_step(fp(b), iris, v, 32, f)
    d = dict(zip(WL.CLIP_STATE, list(v)[:n]))
    d.update(o=np.array(list(f)[:4]), size=f[4], held=f[5])
    return d


def box_with(o, w=0.25, h=0.40, cx=0.5, cy=0.5):
    """A box w x h (normalised) placed so that side k overhangs by o[k] where o[k] is not None (else centred on that axis)."""
    x0, y0 = cx - w / 2, cy - h / 2
    if o[L] is not None:
        x0 = -o[L] * w
    elif o[R] is not None:
        x0 = 1.0 + o[R] * w - w
    if o[T] is not None:
        y0 = -o[T] * h
    elif o[B] is not None:
        y0 = 1.0 + o[B] * h - h
    return [x0, y0, x0 + w, y0 + h]


def test_config_is_the_benchmark(lib):
    c = cfg(lib)
    assert np.allclose(c[0:4], [0.06, 0.06, 0.25, 0.35])       # gaze L R T B
    assert np.allclose(c[4:8], [0.125, 0.125, 0.25, 0.30])     # head
    assert np.allclose(c[8:12], [0.06, 0.06, 0.25, 0.50])      # lids
    assert np.allclose(c[12:16], [0.02, 0.85, 0.87, 0.10])     # hysteresis, shrink, shrink exit, shrink edge
    assert np.allclose(c[16:19], [0.02, 0.125, 3])             # hold overhang, hold weight, hold frames


def test_overhang_formula(lib):
    o = np.zeros(4, np.float32)
    for box, want in (([0.2, 0.1, 0.6, 0.9], [-0.5, -1.0, -0.125, -0.125]),
                      ([-0.1, 0.0, 0.4, 0.5], [0.2, -1.2, 0.0, -1.0]),
                      ([0.7, -0.2, 1.1, 1.3], [-1.75, 0.25, 0.2 / 1.5, 0.2])):
        b = np.asarray(box, np.float32)
        lib.dpvh_clip_overhang(fp(b), fp(o))
        assert np.allclose(o, want, atol=1e-6), (box, o)
        w, h = b[2] - b[0], b[3] - b[1]   # the documented formula, in float32
        assert np.array_equal(o, np.array([-b[0] / w, (b[2] - 1) / w, -b[1] / h, (b[3] - 1) / h], np.float32))
    for box in ([0.5, 0.1, 0.5, 0.9], [0.2, 0.6, 0.6, 0.5], [np.nan, 0, 1, 1]):
        lib.dpvh_clip_overhang(fp(np.asarray(box, np.float32)), fp(o))
        assert np.isnan(o).all()


def test_box_of_points(lib):
    rng = np.random.default_rng(1)
    lm = rng.uniform(-0.3, 1.2, (478, 3)).astype(np.float32)
    box = np.zeros(4, np.float32)
    assert lib.dpvh_clip_box(fp(lm), 468, fp(box)) == 0
    assert np.array_equal(box, [lm[:468, 0].min(), lm[:468, 1].min(), lm[:468, 0].max(), lm[:468, 1].max()])
    assert lib.dpvh_clip_box(fp(lm), 0, fp(box)) == -1 and np.isnan(box).all()


@pytest.mark.parametrize("side", [L, R, T, B])
def test_each_side_cutoffs(gate, side):
    c = cfg(gate)
    cuts = dict(gaze=c[0:4], head=c[4:8], lid=c[8:12])
    for out, cut in cuts.items():
        for d, want in ((-0.005, 0), (+0.005, 1)):
            gate.dpvh_clipu_reset()   # no hysteresis between the probes
            o = [None] * 4
            o[side] = float(cut[side]) + d
            r = step(gate, box_with(o))
            assert abs(r["o"][side] - o[side]) < 1e-5
            assert r[out] == want, (out, side, o[side], r)
    # the three outputs differ where the benchmark says: bottom 0.40 gates gaze and head, not lids; left 0.10 gaze and lids, not head
    gate.dpvh_clipu_reset()
    o = [None] * 4
    o[side] = 0.40 if side == B else 0.10
    r = step(gate, box_with(o))
    if side == B:
        assert (r["gaze"], r["head"], r["lid"]) == (1, 1, 0)
    elif side in (L, R):
        assert (r["gaze"], r["head"], r["lid"]) == (1, 0, 1)
    else:
        assert (r["gaze"], r["head"], r["lid"]) == (0, 0, 0)   # top 0.10: forehead only


def test_corners_by_their_side(gate):
    for o in ([0.07, None, 0.07, None], [None, 0.07, None, 0.07]):
        gate.dpvh_clipu_reset()
        r = step(gate, box_with(o))
        assert r["gaze"] == 1 and r["lid"] == 1 and r["why"] & WL.CLIP_WHY_GAZE
    gate.dpvh_clipu_reset()
    r = step(gate, box_with([0.05, None, 0.20, None]))   # both sides inside their own cut-offs
    assert (r["gaze"], r["head"], r["lid"]) == (0, 0, 0)


def test_hysteresis(gate):
    seq = [(0.05, 0), (0.07, 1), (0.05, 1), (0.041, 1), (0.039, 0), (0.05, 0), (0.061, 1)]
    for ovh, want in seq:
        r = step(gate, box_with([ovh, None, None, None]))
        assert r["gaze"] == want and r["lid"] == want, (ovh, r)
    gate.dpvh_clipu_reset()
    for ovh, want in [(0.13, 1), (0.11, 1), (0.104, 0)]:   # head: 0.125, back at 0.105
        r = step(gate, box_with([ovh, None, None, None]))
        assert r["head"] == want, (ovh, r)


def test_box_shrink(gate):
    held_box = box_with([None, None, -0.05, None])           # near the top edge, every side <= 0.02
    for k in range(2):
        r = step(gate, held_box)
        assert r["why"] & WL.CLIP_WHY_SHRINK == 0
    small = box_with([None, None, -0.05, None], w=0.25 * 0.8, h=0.40 * 0.8)
    r = step(gate, small)                                    # held only 2 frames: the check is not armed yet
    assert r["gaze"] == 0
    gate.dpvh_clipu_reset()
    for k in range(5):
        r = step(gate, held_box)
    assert r["hold_n"] == 5 and abs(r["held"] - math.sqrt(0.25 * 0.40)) < 1e-6
    r = step(gate, small)                                    # ratio 0.80 against an edge: gaze gated, lids and head not
    assert (r["gaze"], r["lid"], r["head"]) == (1, 0, 0) and r["why"] == WL.CLIP_WHY_SHRINK
    assert abs(r["held"] - math.sqrt(0.25 * 0.40)) < 1e-6    # a shrunk frame does not feed the held size
    r = step(gate, box_with([None, None, -0.05, None], w=0.25 * 0.86, h=0.40 * 0.86))
    assert r["gaze"] == 1                                    # 0.86: still gated (exit 0.87)
    r = step(gate, box_with([None, None, -0.05, None], w=0.25 * 0.88, h=0.40 * 0.88))
    assert r["gaze"] == 0                                    # 0.88: back
    # mid-frame (every side below -0.10): a driver leaning back is not gated, and the held size follows him
    gate.dpvh_clipu_reset()
    for k in range(5):
        step(gate, box_with([None] * 4))
    held0 = step(gate, box_with([None] * 4))["held"]
    r = step(gate, box_with([None] * 4, w=0.25 * 0.8, h=0.40 * 0.8))
    assert r["gaze"] == 0 and r["held"] < held0
    # reset (face loss, new track) forgets the held size
    gate.dpvh_clipu_reset()
    r = step(gate, small)
    assert r["gaze"] == 0 and r["hold_n"] == 1


def test_unusable_box_resets(gate):
    for k in range(4):
        step(gate, box_with([0.08, None, None, None]))
    r = step(gate, [np.nan] * 4)
    assert (r["gaze"], r["lid"], r["head"], r["gaze_on"], r["hold_n"]) == (0, 0, 0, 0, 0)
    assert np.isnan(r["o"]).all()


def face_lm():
    """A plausible 478-point face in the middle of the frame: points on an ellipse, the eye contours on small ellipses."""
    lm = np.zeros((478, 3), np.float32)
    t = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    lm[:468, 0] = 0.5 + 0.12 * np.cos(t)
    lm[:468, 1] = 0.5 + 0.18 * np.sin(t)
    for idx, cx in ((EYE_R, 0.45), (EYE_L, 0.55)):
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        lm[idx, 0] = cx + 0.025 * np.cos(a)
        lm[idx, 1] = 0.45 + 0.010 * np.sin(a)
    lm[468:478, 0] = np.repeat([0.45, 0.55], 5)
    lm[468:478, 1] = 0.45
    return lm


def frame(lib, lm):
    v, f = (C.c_uint32 * 32)(), (C.c_float * 8)()
    n = lib.dpvh_clipu_frame(fp(np.ascontiguousarray(lm, np.float32)), v, 32, f)
    d = dict(zip(WL.CLIP_STATE, list(v)[:n]))
    d.update(o=np.array(list(f)[:4]))
    return d


def test_iris_rule(gate):
    lm = face_lm()
    r = frame(gate, lm)
    assert (r["iris"], r["gaze"], r["lid"]) == (0, 0, 0)
    # one eye's whole contour outside the frame (x < 0), the box itself inside every cut-off: gaze and lids gated, head not
    out = lm.copy()
    out[EYE_R, 0] = -0.01
    gate.dpvh_clipu_reset()
    r = frame(gate, out)
    assert r["iris"] == 1 and (r["gaze"], r["lid"], r["head"]) == (1, 1, 0) and r["why"] & WL.CLIP_WHY_IRIS
    out = lm.copy()
    out[EYE_L, 1] = 1.0                                     # y = 1 is outside (pixel rows 0 .. h-1)
    gate.dpvh_clipu_reset()
    assert frame(gate, out)["iris"] == 2
    # 15 of 16 points out: the iris may still show
    out = lm.copy()
    out[EYE_R[:15], 0] = -0.01
    gate.dpvh_clipu_reset()
    assert frame(gate, out)["iris"] == 0
    # a closed eye (upper lid points on the lower lid) inside the frame is not an obscured iris
    closed = lm.copy()
    closed[EYE_R, 1] = 0.45
    closed[EYE_L, 1] = 0.45
    for k in range(5):
        r = frame(gate, closed)
        assert (r["iris"], r["gaze"], r["lid"]) == (0, 0, 0)


# ------------------------------------------------------------------------------------------------ pipeline (F4 E1 twin)
PARTS = WT / "build_models/student/export/parts/R192_float_a16w8_a.tflite"
FF_FACE, FF_GAZE, FF_HEAD_R, FF_EYE_R, FF_EYE_L, FF_LID, FF_DROWSY, FF_PITCH, FF_GAZE_RAN = (
    0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x400)


@pytest.fixture(scope="module")
def e1lib(tmp_path_factory):
    if os.environ.get("DPV_CLIP_LIB"):
        return Path(os.environ["DPV_CLIP_LIB"])
    if not PARTS.exists():
        pytest.skip("F4 models missing")
    out = tmp_path_factory.mktemp("cliplib")
    subprocess.run(["make", "-s", "-C", str(WT / "firmware/we2/app/dashpal_vision/host"), "lib", f"OUT={out}",
                    "EXTRA=-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_F4_EAR_SRC=2"], check=True)
    return out / "libdpv_host.so"


@pytest.fixture(scope="module")
def sweeps(e1lib):
    """The left and bottom tracking sweeps of one face (clip_bench run_job), gate off, gate on, gate on with the head gate."""
    if not PARTS.exists():
        pytest.skip("F4 models missing")
    import tools.we2.clip_bench as CB
    try:
        faces = CB.select_faces(quick=True)
    except Exception as e:   # the gaze sets are not on this machine
        pytest.skip(f"gaze sets missing: {e}")
    # devpath's worker loads the library through tests/we2app_lib.py (WL.SO, no rebuild): keep the module's own library
    saved = (WL._lib, WL.SO, WL.build, CB.lib_path)
    WL._lib = None
    CB.lib_path = lambda: e1lib
    CB._S.clear()
    try:
        CB._init()
    finally:
        e1 = WL._lib
        WL._lib, WL.SO, WL.build, CB.lib_path = saved
    S = CB._S
    lib = S["s"].lib
    assert lib is e1
    rows = {}
    rec0 = CB.record
    frames = []

    def record(fr, *a, **k):
        row = rec0(fr, *a, **k)
        row["frame"] = fr
        row["clip"] = S["s"].clip_state()
        row["gz_why"] = S["s"].gaze_state()["why"]
        frames.append(row)
        return row

    CB.record = record
    take0 = S["s"].take
    logs = []

    def take():
        m = take0()
        logs.extend(x for t, _, x in m if t == S["L"].T_LOG)
        return m

    S["s"].take = take
    try:
        for name, on, head in (("off", 0, 0), ("on", 1, 0), ("head", 1, 1)):
            lib.dpvh_clip_cfg(on, head)
            for d in ("left", "bottom"):
                g0, e0 = S["s"].gaze_state()["runs"], int(CB.eye_last()[1][2])
                frames.clear()
                res = CB.run_job(dict(face=faces[0], iod=CB.IOD_MAIN, dir=d, mode="track"))
                assert res["ok"]
                rows[(name, d)] = dict(rows=list(frames), gaze_runs=S["s"].gaze_state()["runs"] - g0,
                                       eye_runs=int(CB.eye_last()[1][2]) - e0)
    finally:
        CB.record = rec0
        S["s"].take = take0
        CB._S.clear()
    rows["logs"] = [x.text.decode(errors="replace") if isinstance(x.text, (bytes, bytearray)) else str(x.text) for x in logs]
    return rows


def _flags(r):
    return int(r["frame"].flags) if r["frame"] is not None else 0


def test_pipeline_gates_past_the_cutoff(sweeps):
    for d in ("left", "bottom"):
        on = sweeps[("on", d)]
        off = sweeps[("off", d)]
        gated = [r for r in on["rows"] if r["clip"]["gaze"]]
        assert gated, d
        # fewer eye-network and gaze-stage runs: one less of each per gated frame (both run on every face frame otherwise)
        n_eye_skip = sum(r["clip"]["eye_skipped"] for r in on["rows"])
        assert n_eye_skip > 0
        assert off["gaze_runs"] - on["gaze_runs"] >= len(gated) - 3, (d, off["gaze_runs"], on["gaze_runs"], len(gated))
        assert off["eye_runs"] - on["eye_runs"] >= n_eye_skip - 3, (d, off["eye_runs"], on["eye_runs"], n_eye_skip)
        for r in on["rows"]:
            fl = _flags(r)
            if not fl & FF_FACE:
                continue
            assert np.isfinite(r["frame"].lm_box).all() and np.isfinite(r["frame"].face_box).all() and math.isfinite(r["frame"].iod_px)
            c = r["clip"]
            o = c["o"]
            if c["gaze"]:
                assert fl & FF_GAZE_RAN and not fl & (FF_GAZE | FF_EYE_R | FF_EYE_L), hex(fl)
                assert np.isnan(r["frame"].gaze).all() and r["gz_why"] == WL.GZ_WHY.index("clipped")
            if c["lid"]:
                assert not fl & (FF_LID | FF_DROWSY) and np.isnan(r["frame"].lid).all() and math.isnan(r["frame"].r_drowsy)
            if c["eye_skipped"]:
                assert c["gaze"] and c["lid"]
            if c["head"]:
                assert fl & FF_HEAD_R          # head gate off: head_R still sent
            # the decision follows the cut-offs (hysteresis 0.02)
            if max(o[0], o[1]) > 0.06 or o[2] > 0.25 or o[3] > 0.35:
                assert c["gaze"], o
            if max(o[0], o[1]) <= 0.04 and o[2] <= 0.23 and o[3] <= 0.33 and not c["why"] & (WL.CLIP_WHY_SHRINK | WL.CLIP_WHY_IRIS):
                assert not c["gaze"], (o, c)
            if d == "bottom" and 0.37 < o[3] < 0.48 and max(o[0], o[1]) <= 0.04 and not c["why"] & WL.CLIP_WHY_IRIS:
                assert c["gaze"] and not c["lid"] and fl & FF_LID   # bottom: lids live longer than gaze


def test_pipeline_unchanged_inside(sweeps):
    """Every frame whose face lies inside the picture (no gate) is the same FRAME, bit for bit, with the gate on and off."""
    for d in ("left", "bottom"):
        on, off = sweeps[("on", d)]["rows"], sweeps[("off", d)]["rows"]
        assert len(on) == len(off)
        n = 0
        for a, b in zip(on, off):
            if a["clip"]["why"]:
                break                       # from the first gated frame on, the track's history differs (eye network skipped)
            if a["frame"] is None or b["frame"] is None:
                continue
            fa, fb = a["frame"], b["frame"]
            for k in ("flags", "gaze", "ray", "head_R", "lid", "r_drowsy", "head_pitch_deg", "face_box", "lm_box", "iod_px",
                      "eye_px", "head_ypr_deg", "mar", "presence", "resid"):
                x, y = np.asarray(getattr(fa, k), np.float64), np.asarray(getattr(fb, k), np.float64)
                assert np.array_equal(x, y, equal_nan=True), (d, k, x, y)
            n += 1
        assert n >= 10, n


def test_pipeline_head_gate(sweeps):
    rows = [r for d in ("left", "bottom") for r in sweeps[("head", d)]["rows"] if _flags(r) & FF_FACE]
    hg = [r for r in rows if r["clip"]["head"]]
    assert hg
    for r in rows:
        fl = _flags(r)
        if r["clip"]["head"]:
            assert not fl & (FF_HEAD_R | FF_PITCH) and np.isnan(r["frame"].head_R).all() and math.isnan(r["frame"].head_pitch_deg)
            assert np.isfinite(r["frame"].lm_box).all()
        elif r["clip"]["frames"]:
            assert fl & FF_HEAD_R


def test_pipeline_clip_log(sweeps):
    """The 10 s statistics carry a 'clip' LOG line while the gate acts."""
    lines = [t for t in sweeps["logs"] if t.startswith("clip ")]
    assert lines and all(" g=" in t and " e=" in t and " on=1" in t for t in lines), sweeps["logs"][:4]
