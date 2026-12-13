"""Aim mode on the WE2 (dpv_pipe.h dpv_pipe_aim_frame): while VIEW runs, the face detector alone on every frame, one FRAME
with DP_FF_AIM, the square picture, the quarter-turn rules (roll, search, lock at the view's end) and the normal path left
as it was. Host build of the real code.

Two detectors: the task file's float BlazeFace (LiteRT, as tests/test_we2_pipeline.py) on the bench face, for the FRAME
fields against the Python reference and the normal path; and a fake detector whose single detection the test places
(box and eye keypoints in the detector's letterbox tensor), for the exact roll, hold, search and lock rules.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes as C  # noqa: E402
import math  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests import mpgraph_ref as R  # noqa: E402
from tests.test_we2_pipeline import FloatNets, decoded_rgb  # noqa: E402
from tests.we2app_lib import NET_DET, NET_LMK, Q4X, Q10X, T_F32, Sim, grey_i420, i420_from_rgb  # noqa: E402

W, H = 640, 480
FRAME_MS = 41.6           # the shipped sensor mode's frame period (VTS 1312)
AIM_KEYS = ["on", "k", "try_step", "alt_phase", "roll_q", "face_ms", "frames", "alt_runs", "roll_switches", "search_switches",
            "locks", "gw", "gh", "aim_frames", "caps", "probe_runs", "probe_switches", "alt_first"]
ROTATE = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]   # upright -> physical for k


def aim_state(s: Sim) -> dict:
    lib = s.lib
    lib.dpvh_aim_state.argtypes = [C.POINTER(C.c_uint32), C.c_int]
    v = (C.c_uint32 * 32)()
    n = lib.dpvh_aim_state(v, 32)
    d = dict(zip(AIM_KEYS, list(v)[:n]))
    d["roll_q"] = C.c_int32(d["roll_q"]).value
    return d


def physical(upright: np.ndarray, k: int) -> np.ndarray:
    return upright if k == 0 else cv2.rotate(upright, ROTATE[k])


def i420_grey(y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    return np.concatenate([y.reshape(-1), np.full(w * h // 2, 128, np.uint8)])


def control(s: Sim, **kw) -> None:
    s.send(L.Control(**kw))
    s.poll()


def frames_of(pk):
    return [m for t, _, m in pk if t == L.T_FRAME]


def run(s: Sim, frame, n: int, w=W, h=H, start_id=0, ms=FRAME_MS, per_frame=None):
    pk = []
    for i in range(n):
        s.frame(frame, w, h, start_id + i)
        if per_frame:
            per_frame(i)
        s.advance(ms)
        s.poll()
        pk += s.take()
    return pk


class FakeDet:
    """A detector whose output is one detection the test sets (tensor-normalised box and eye keypoints, score), or none.
    `gate(din)` may decide per Invoke from the input tensor (the quarter-turn search): True / False, or the detection's
    logit (a number), or None (no detection)."""

    def __init__(self, sim: Sim):
        self.din = np.zeros((1, 128, 128, 3), np.float32)
        self.dreg = np.zeros((1, 896, 16), np.float32)
        self.dcls = np.full((1, 896, 1), -20.0, np.float32)
        self.lin = np.zeros((1, 256, 256, 3), np.float32)
        self.lout = np.zeros((1, 1, 1, 1434), np.float32)
        self.lpres = np.zeros((1, 1, 1, 1), np.float32)
        self.anchors = np.asarray(R.anchors(), np.float64)
        self.det = None           # (box x0, y0, x1, y1, kp0 (x, y), kp1 (x, y)) in the letterbox tensor, 0..1
        self.gate = None
        self.calls = 0
        self.lmk_calls = 0

        def det():
            self.calls += 1
            self.dreg[:] = 0
            self.dcls[:] = -20.0
            g = True if self.gate is None or self.det is None else self.gate(self.din[0])
            if self.det is not None and g is not None and g is not False:
                (x0, y0, x1, y1), k0, k1 = self.det
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                i = int(np.argmin(np.hypot(self.anchors[:, 0] - cx, self.anchors[:, 1] - cy)))
                ax, ay = self.anchors[i]
                r = self.dreg[0, i]
                r[0], r[1], r[2], r[3] = (cx - ax) * 128, (cy - ay) * 128, (x1 - x0) * 128, (y1 - y0) * 128
                for j, (kx, ky) in enumerate((k0, k1, (cx, cy), (cx, y1 - 0.1 * (y1 - y0)), (x0, cy), (x1, cy))):
                    r[4 + 2 * j], r[5 + 2 * j] = (kx - ax) * 128, (ky - ay) * 128
                self.dcls[0, i, 0] = 5.0 if g is True else float(g)
            return 0

        def lmk():
            self.lmk_calls += 1
            return 0

        sim.set_net(NET_DET, [dict(array=self.din, type=T_F32)],
                    [dict(array=self.dreg, type=T_F32, name="regressors"), dict(array=self.dcls, type=T_F32, name="classificators")],
                    det)
        sim.set_net(NET_LMK, [dict(array=self.lin, type=T_F32)],
                    [dict(array=self.lout, type=T_F32, name="Identity"), dict(array=self.lpres, type=T_F32, name="Identity_1")],
                    lmk)

    def face(self, roll_deg: float, iod: float = 0.12, centre=(0.5, 0.5), size: float = 0.3):
        """A face whose eye line (subject's right eye -> left eye) has this roll, positive clockwise on screen (y down)."""
        cx, cy = centre
        a = math.radians(roll_deg)
        dx, dy = 0.5 * iod * math.cos(a), 0.5 * iod * math.sin(a)
        self.det = ((cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2), (cx - dx, cy - dy), (cx + dx, cy + dy))


def started(jpeg=True, size4x=1000) -> tuple[Sim, FakeDet]:
    s = Sim(jpeg=jpeg, size4x=size4x)
    fd = FakeDet(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    return s, fd


# ------------------------------------------------------------------------------------------------ HELLO, FRAME basics
def test_hello_announces_aim_fast_with_the_picture():
    s = Sim()
    s.start()
    h = [m for t, _, m in s.take() if t == L.T_HELLO][0]
    assert h.caps & L.CAP_VIEW and h.caps & L.CAP_AIM_FAST
    s = Sim(jpeg=False)
    s.start()
    h = [m for t, _, m in s.take() if t == L.T_HELLO][0]
    assert not h.caps & L.CAP_VIEW and not h.caps & L.CAP_AIM_FAST


def test_aim_frames_run_the_detector_alone_and_carry_its_face():
    s, fd = started()
    fd.face(10.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    pk = run(s, grey_i420(), 12)
    fr = frames_of(pk)
    assert fd.calls == 12 and fd.lmk_calls == 0                             # one detector run per frame, no landmark model
    # frames 1, 3, 5 probe the other quarter-turns (the same score there with this detector: k kept, no FRAME)
    assert [f.frame_id for f in fr] == [0, 2, 4, 6, 7, 8, 9, 10, 11]
    for f in fr:
        assert f.flags & L.FF_AIM and f.flags & L.FF_DET_RAN and f.flags & L.FF_FACE
        assert not f.flags & (L.FF_GAZE | L.FF_HEAD_R | L.FF_LID | L.FF_R_DROWSY | L.FF_HEAD_PITCH | L.FF_GAZE_RAN |
                              L.FF_EYE_OK_R | L.FF_EYE_OK_L)
        assert all(math.isnan(v) for v in list(f.gaze) + list(f.ray) + list(f.head_R) + list(f.lid))
        assert math.isnan(f.resid) and math.isnan(f.r_drowsy) and math.isnan(f.head_pitch_deg) and math.isnan(f.mar)
        assert math.isnan(f.head_ypr_deg[0]) and math.isnan(f.head_ypr_deg[1]) and math.isnan(f.presence)
        assert abs(f.head_ypr_deg[2] - 10.0) < 0.01
        assert (f.img_w, f.img_h, f.orient_k) == (W, H, 0)
        assert abs(f.det_score - 1 / (1 + math.exp(-5.0))) < 1e-5
    # the box and eyes through the 640 x 640 letterbox (tensor y 0.125 .. 0.875 holds the 480 rows)
    f = fr[-1]
    (x0, y0, x1, y1), k0, k1 = fd.det
    px = lambda tx, ty: (tx * 640.0, ty * 640.0 - 80.0)   # noqa: E731
    np.testing.assert_allclose(f.face_box, [*px(x0, y0), *px(x1, y1)], atol=1e-3)
    np.testing.assert_allclose(f.lm_box, [x0 * 640 / W, (y0 * 640 - 80) / H, x1 * 640 / W, (y1 * 640 - 80) / H], atol=1e-6)
    e0, e1 = np.array(px(*k0)), np.array(px(*k1))
    np.testing.assert_allclose(f.eye_px, (e0 + e1) / 2, atol=1e-3)
    assert abs(f.iod_px - 1.43 * np.linalg.norm(e1 - e0)) < 1e-3
    st = aim_state(s)
    assert st["on"] == 1 and st["aim_frames"] == 12 and (st["gw"], st["gh"]) == (40, 30)
    assert s.state()["n_lmk"] == 0


def test_no_face_frame_and_failed_detector():
    s, fd = started()
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    f = frames_of(run(s, grey_i420(), 1))[0]
    assert f.flags & L.FF_AIM and f.flags & L.FF_DET_RAN and not f.flags & L.FF_FACE
    assert math.isnan(f.det_score) and f.face_luma == 0 and all(math.isnan(v) for v in f.face_box)
    # a failed Invoke: no FRAME and no picture for that frame (as normal frames)
    s.nets[NET_DET] = lambda: -1
    pk = run(s, grey_i420(), 1, start_id=5)
    assert not frames_of(pk) and all(t != L.T_VIEW for t, _, _ in pk)


def test_face_luma_is_the_mean_inside_the_box():
    s, fd = started()
    y = np.full((H, W), 50, np.uint8)
    fd.face(0.0, centre=(0.5, 0.5), size=0.25)                              # box x 240..400, y 160..320 in the image
    y[160:320, 240:400] = 200
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    f = frames_of(run(s, i420_grey(y), 1))[0]
    assert f.face_luma == 200 and abs(f.scene_luma - (200 * 160 * 160 + 50 * (W * H - 160 * 160)) / (W * H)) < 2


# ------------------------------------------------------------------------------------------------ square picture
UNTURN = [None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE]   # physical -> upright for k


def square_ref(phys: np.ndarray, k: int, n: int = 128) -> np.ndarray:
    """The picture by definition: the upright image at k, its centred square, n x n samples; sample i averages the B x B
    pixels from s_i = floor(((2 i + 1) side - (B - 1) n) / (2 n)) (the box centred on (2 i + 1) side / (2 n) - 1/2), moved
    inside the image; B = 4 at 128 (rounded mean (s + 8) >> 4), B = 3 at 192 ((s + 4) // 9)."""
    up = phys if k == 0 else cv2.rotate(phys, UNTURN[k])
    vh, vw = up.shape
    side = min(vw, vh)
    b = 4 if n == 128 else 3
    i = np.arange(n)
    si = ((2 * i + 1) * side - (b - 1) * n) // (2 * n)          # numpy // is floor for negative values too
    cx = np.clip((vw - side) // 2 + si, 0, vw - b)
    cy = np.clip((vh - side) // 2 + si, 0, vh - b)
    a = up.astype(np.uint32)
    s = sum(a[np.ix_(cy + dy, cx + dx)] for dy in range(b) for dx in range(b))
    return ((s + 8) >> 4).astype(np.uint8) if b == 4 else ((s + 4) // 9).astype(np.uint8)


def test_square_ref_at_192_is_the_former_3x3_definition():
    """At 192 (DPV_AIM_SIDE=192 build) s_i + 1 = floor((2 i + 1) side / 384): the 3 x 3 box around the old sample centre."""
    side, n = 480, 192
    i = np.arange(n)
    assert np.array_equal(((2 * i + 1) * side - 2 * n) // (2 * n) + 1, ((2 * i + 1) * side) // (2 * n))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("portrait", [False, True])
def test_square_picture_is_the_centred_square_at_each_quarter_turn(k, portrait):
    rng = np.random.default_rng(7 + k)
    phys = rng.integers(0, 256, (W, H) if portrait else (H, W), dtype=np.uint8)
    ph, pw = phys.shape
    s, fd = started()
    control(s, op=L.OP_SET_ORIENT, orient_k=k)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    pk = run(s, i420_grey(phys), 1, w=pw, h=ph)
    assert s.jpeg_calls and s.jpeg_calls[-1][:2] == (128, 128)
    np.testing.assert_array_equal(s.greys[-1].reshape(128, 128), square_ref(phys, k))
    assert [m for t, _, m in pk if t == L.T_VIEW]


def test_picture_size_rule_4x_then_10x_then_skip():
    """4X kept when its body (after the SOS) is at most 430 bytes, else 10X; an output larger than the 5120-byte encoder
    buffer is an encoder failure (no picture, the FRAME still goes out)."""
    for size4x, size10x, want_q, sent in ((1000, None, [Q4X], True), (1100, 900, [Q4X, Q10X], True), (7000, 7000, [Q4X], False)):
        s, fd = started(size4x=size4x)
        s.size10x = size10x
        control(s, op=L.OP_VIEW_START, view_rate=30)
        s.take()
        pk = run(s, grey_i420(), 1)
        assert [q for _, _, q in s.jpeg_calls] == want_q, (size4x, s.jpeg_calls)
        assert bool([m for t, _, m in pk if t == L.T_VIEW]) == sent
        assert frames_of(pk)                                   # the FRAME goes out either way


# ------------------------------------------------------------------------------------------------ real detector
@pytest.fixture(scope="module")
def bench():
    rgb = R.load_rgb()
    i420 = i420_from_rgb(rgb)
    ref = R.image_mode(decoded_rgb(i420), uint8_warp=True)
    return dict(rgb=rgb, i420=i420, ref=ref)


def normal_and_aim(i420, w=W, h=H):
    """The same frame through the normal path (a fresh WE2) and through aim mode (another fresh WE2)."""
    s = Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    s.frame(i420, w, h, 1)
    normal = frames_of(s.take())[0]
    a = Sim()
    nets = FloatNets(a)
    a.check_nets()
    a.start()
    a.take()
    control(a, op=L.OP_VIEW_START, view_rate=30)
    a.take()
    a.frame(i420, w, h, 1)
    pk = a.take()
    return normal, frames_of(pk)[0], a, nets, pk


def test_aim_frame_against_the_reference_detector_and_the_normal_frame(bench):
    normal, aim, a, nets, pk = normal_and_aim(bench["i420"])
    d = bench["ref"]["det"]
    assert aim.flags & L.FF_AIM and aim.flags & L.FF_FACE and len(nets.det_inputs) == 1
    assert abs(aim.det_score - d["s"]) < 2e-3
    box = np.asarray(d["box"], np.float64)
    np.testing.assert_allclose(aim.lm_box, box, atol=2e-3)
    np.testing.assert_allclose(aim.face_box, box * [W, H, W, H], atol=1.0)
    kp = np.asarray(d["kp"], np.float64) * [W, H]
    np.testing.assert_allclose(aim.eye_px, (kp[0] + kp[1]) / 2, atol=1.0)
    assert abs(aim.iod_px - 1.43 * np.linalg.norm(kp[1] - kp[0])) < 1.5
    # against the normal frame of the same picture: the same scene luma; face luma, eye midpoint and the outer-corner IOD
    # (the aim score's size measure) close
    assert aim.scene_luma == normal.scene_luma
    assert abs(int(aim.face_luma) - int(normal.face_luma)) <= 12, (aim.face_luma, normal.face_luma)
    assert np.linalg.norm(np.subtract(aim.eye_px, normal.eye_px)) < 6.0
    assert abs(aim.iod_px / normal.iod_px - 1.0) < 0.15, (aim.iod_px, normal.iod_px)
    assert abs(aim.head_ypr_deg[2] - normal.head_ypr_deg[2]) < 4.0
    # the picture of that frame follows its FRAME
    views = [m for t, _, m in pk if t == L.T_VIEW]
    assert views and all(v.frame_id == aim.frame_id for v in views)
    assert a.jpeg_calls[0][:2] == (128, 128)


@pytest.mark.parametrize("cv_angle", [-25.0, 25.0])
def test_roll_sign_matches_normal_frames(bench, cv_angle):
    """cv2 angle > 0 turns the picture counter-clockwise on screen: both paths give a negative roll, and the reverse."""
    M = cv2.getRotationMatrix2D((320, 240), cv_angle, 1.0)
    img = cv2.warpAffine(bench["rgb"], M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    normal, aim, _, _, _ = normal_and_aim(i420_from_rgb(img))
    assert np.sign(aim.head_ypr_deg[2]) == np.sign(normal.head_ypr_deg[2]) == -np.sign(cv_angle)
    assert abs(aim.head_ypr_deg[2] - normal.head_ypr_deg[2]) < 5.0, (aim.head_ypr_deg[2], normal.head_ypr_deg[2])


def test_sideways_face_turns_the_picture_upright(bench):
    """The bench face on a mount turned a quarter-turn: the detector finds the turned face at k = 0 (roll about +70), the
    first probe tries k = 1, finds the face upright with a clearly higher score and switches; from then on the FRAME and
    the square picture are upright."""
    up = bench["rgb"]
    phys = cv2.rotate(up, cv2.ROTATE_90_CLOCKWISE)          # 480 x 640 physical: the face lies on its side
    ph, pw = phys.shape[:2]
    s = Sim()
    FloatNets(s)
    s.check_nets()
    s.start()
    s.take()
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    fr = frames_of(run(s, i420_from_rgb(phys), 24, w=pw, h=ph))
    ks = [f.orient_k for f in fr]
    assert ks[0] == 0 and fr[0].flags & L.FF_FACE and fr[0].head_ypr_deg[2] > 55.0
    first = ks.index(1)
    # the first probe (frame 1, the side the face leans to first) sees the face upright with a higher score: k = 1 at
    # once, reported by frame 1's FRAME (before the 200 ms roll hold could run out)
    assert fr[first].frame_id == 1 and fr[first].flags & L.FF_FACE, ks
    assert all(k == 1 for k in ks[first:])
    up_f = fr[-1]
    assert up_f.flags & L.FF_FACE and abs(up_f.head_ypr_deg[2]) < 10.0 and (up_f.img_w, up_f.img_h) == (W, H)
    assert s.jpeg_calls[-1][:2] == (128, 128)
    st = aim_state(s)
    assert st["probe_switches"] == 1 and st["roll_switches"] == 0


# ------------------------------------------------------------------------------------------------ roll rule (exact)
def frame_ks(s, n, start_id=0, ms=FRAME_MS, frame=None):
    """orient_k of the FRAMEs of n frames (a probe frame that kept k sends none)."""
    return [f.orient_k for f in frames_of(run(s, grey_i420() if frame is None else frame, n, start_id=start_id, ms=ms))]


def ks_by_frame(pk, n, start_id=0):
    """Per input frame: the orient_k of its FRAME, or None (a probe frame that kept k: no FRAME)."""
    by = {f.frame_id: f.orient_k for f in frames_of(pk)}
    return [by.get(start_id + i) for i in range(n)]


def frame_seq(s, n, start_id=0, ms=40.0, frame=None, per_frame=None, w=W, h=H):
    pk = run(s, grey_i420() if frame is None else frame, n, w=w, h=h, start_id=start_id, ms=ms, per_frame=per_frame)
    return ks_by_frame(pk, n, start_id), pk


# With the fake detector every quarter-turn sees the same detection (same score): a probe never wins (odds ratio 1), its
# frame sends no FRAME. Frames at 40 ms: after the first face at k the probes run on frames 1, 3, 5 (the burst), then one
# frame in 8 (13, 21, ...).
BURST_PROBES = [1, 3, 5]


@pytest.mark.parametrize("roll,new_k", [(60.0, 1), (-60.0, 3), (100.0, 1), (170.0, 2), (-150.0, 2)])
def test_roll_beyond_55_held_200_ms_moves_k_to_the_nearest_quarter_turn(roll, new_k):
    s, fd = started()
    fd.face(roll)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 8)
    # roll run from frame 0 (t = 0), seen again at frames 2 and 4 (frames 1, 3, 5 are probes): due at t >= 200 ms, the
    # next frame at k is frame 6 (240 ms), and k moves from frame 7
    assert ks[:7] == [0, None, 0, None, 0, None, 0] and ks[7] == new_k, ks
    st = aim_state(s)
    assert st["roll_switches"] == 1 and st["probe_switches"] == 0 and s.state()["orient_k"] == new_k


def test_roll_near_180_degrees_is_one_quarter_turn():
    """-179 and +179 degrees suggest the same half-turn: a run that wobbles across 180 degrees is not broken."""
    s, fd = started()
    fd.face(179.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 8, per_frame=lambda i: fd.face(-179.0 if i % 4 == 1 else 179.0))   # frames 2, 6 at -179
    assert ks[:7] == [0, None, 0, None, 0, None, 0] and ks[7] == 2, ks
    assert aim_state(s)["roll_switches"] == 1


@pytest.mark.parametrize("roll", [50.0, -54.0, 30.0, 0.0])
def test_roll_below_55_never_moves_k(roll):
    s, fd = started()
    fd.face(roll)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 40)
    assert {k for k in ks if k is not None} == {0}
    assert [i for i, k in enumerate(ks) if k is None] == BURST_PROBES + [13, 21, 29, 37]   # the probe schedule
    st = aim_state(s)
    assert st["probe_runs"] == 7 and st["probe_switches"] == 0 and st["roll_switches"] == 0


def test_roll_hold_restarts_when_broken():
    s, fd = started()
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()

    def flip(i):            # the face for the next frame: 60 degrees, 20 on frame 4 (a frame at k)
        fd.face(20.0 if i == 3 else 60.0)
    fd.face(60.0)
    ks, _ = frame_seq(s, 14, per_frame=flip)
    # the run restarts at frame 6 (t = 240 ms; frame 5 is the last burst probe) and is due at t >= 440 ms (frame 11)
    assert ks[:12] == [0, None, 0, None, 0, None, 0, 0, 0, 0, 0, 0] and ks[12] == 1, ks


def test_short_detector_gaps_keep_the_roll_run():
    s, fd = started()
    fd.face(70.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    face = fd.det

    def gap(i):            # frames 2 and 3 without a face (the next detection is 160 ms after the last one: < 200 ms)
        fd.det = None if i in (1, 2) else face
    ks, _ = frame_seq(s, 8, per_frame=gap)
    # frame 1 probes; frames 2, 3 at k without a face; frame 4 face (run kept), frame 5 probes, frame 6 (240 ms) switches
    assert ks[:7] == [0, None, 0, 0, 0, None, 0] and ks[7] == 1, ks


def test_no_flapping_after_a_switch():
    """A 56-degree face moves k by one; at the new k the same head reads about -34 degrees and stays (the probes see the
    same score at every quarter-turn, and a face reading 35 degrees or more off upright never counts for a probe)."""
    s, fd = started()
    fd.face(56.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 8)
    assert ks[-1] == 1
    fd.face(56.0 - 90.0)
    ks, _ = frame_seq(s, 60, start_id=100)
    assert {k for k in ks if k is not None} == {1}
    assert aim_state(s)["roll_switches"] == 1 and aim_state(s)["probe_switches"] == 0


# ------------------------------------------------------------------------------------------------ search and probe (exact)
def corner_scene(k_true: int):
    """A physical frame whose upright image at quarter-turn k_true has a bright block at the top left. The upright image
    at k is that image turned clockwise by (k_true - k) quarter-turns, so the block is top right at k_true - 1, bottom
    right at k_true + 2 and bottom left at k_true + 1."""
    up = np.full((H, W), 30, np.uint8)
    up[0:140, 50:230] = 230
    return physical(up, k_true)


def corner_gate(din):
    return float(din[19:39, 19:39].mean()) > 0.5        # tensor x, y 0.15 .. 0.3, MediaPipe's [-1, 1] input


def corner_of(din) -> str:
    """Which corner of the letterbox tensor holds the bright block: 'tl', 'tr', 'br' or 'bl'."""
    q = {"tl": din[:64, :64].mean(), "tr": din[:64, 64:].mean(), "br": din[64:, 64:].mean(), "bl": din[64:, :64].mean()}
    return max(q, key=q.get)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


@pytest.mark.parametrize("k_true,hit", [(2, 5), (1, 7), (3, 9)])
def test_search_tries_one_other_quarter_turn_every_second_frame(k_true, hit):
    s, fd = started()
    fd.face(0.0)
    fd.gate = corner_gate
    y = corner_scene(k_true)
    ph, pw = y.shape
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    calls = []
    ks, pk = frame_seq(s, 40, frame=i420_grey(y), w=pw, h=ph, per_frame=lambda i: calls.append(fd.calls))
    per_frame = np.diff([0] + calls)
    assert per_frame.max() == 1                             # never more than one detector run in a frame
    fr = {f.frame_id: f for f in frames_of(pk)}
    # no face at k = 0, so no probe: the search starts at 200 ms (frame 5 at 40 ms) and every second frame tries another
    # quarter-turn, the half-turn first (no roll seen at k), then k+1, then k+3: k_true = 2 on frame 5, 1 on 7, 3 on 9
    assert ks[:hit] == [0] * hit and all(k in (k_true, None) for k in ks[hit:]), ks
    assert fr[hit].flags & L.FF_FACE and fr[hit].flags & L.FF_DET_RAN and (fr[hit].img_w, fr[hit].img_h) == (W, H)
    misses = [fr[i] for i in range(5, hit)]
    assert all(not f.flags & L.FF_FACE and math.isnan(f.det_score) for f in misses)
    assert all(not f.flags & L.FF_DET_RAN for f in misses[::2])    # the searched frames: no detector run at k
    st = aim_state(s)
    assert st["search_switches"] == 1 and st["alt_runs"] >= 1
    # the hit frame's picture (made at the old quarter-turn) is not sent; the next frame runs at k_true (its picture goes
    # out), then the burst probes the other three (no face there: no FRAME, no picture)
    views = {v.frame_id for t, _, v in pk if t == L.T_VIEW}
    assert hit not in views and hit + 1 in views and ks[hit + 1] == k_true
    assert ks[hit + 2] is None and hit + 2 not in views


@pytest.mark.parametrize("roll,first", [(40.0, 1), (-40.0, 3), (10.0, 2)])
def test_search_tries_the_side_the_face_leaned_to_first(roll, first):
    """The face last seen at k leaning 35 degrees or more: the search tries that side's quarter-turn first."""
    s, fd = started()
    fd.face(roll)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    frame_seq(s, 2)                                         # a face at k = 0, then a probe (no face elsewhere counts)
    fd.det = None
    ks, _ = frame_seq(s, 7, start_id=10)                    # the face is gone: the search starts 200 ms after it
    assert aim_state(s)["alt_first"] == first and s.state()["orient_k"] == 0


def test_probe_turns_an_upside_down_face_at_once():
    """The detector finds an upside-down face as an upright one (lower score): the probe of the half-turn sees it upright
    with odds over 2.117 times higher and switches at once; that FRAME reports the face at the new k."""
    s, fd = started()
    fd.face(3.0)
    fd.gate = lambda din: logit(0.95) if corner_of(din) == "tl" else logit(0.77)
    y = corner_scene(2)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, pk = frame_seq(s, 6, frame=i420_grey(y))
    assert ks[:2] == [0, 2] and all(k == 2 or k is None for k in ks[2:]), ks
    f1 = [f for f in frames_of(pk) if f.frame_id == 1][0]
    assert f1.flags & L.FF_FACE and abs(f1.det_score - 0.95) < 1e-3
    st = aim_state(s)
    assert st["probe_switches"] == 1 and st["roll_switches"] == 0 and st["search_switches"] == 0


def test_probe_round_end_takes_the_best_candidate():
    """Margins between 0.35 and 0.75 in logits: no switch at once; at the end of the round of three probes the quarter-turn
    with the highest odds ratio wins, not the first candidate. Scene upright at 2: the view at k shows the block bottom
    right (logit 1.0), k+2 top left (1.4, probed first), k+1 top right (1.6, the best), k+3 bottom left (0.5)."""
    s, fd = started()
    fd.face(0.0)
    lg = {"br": 1.0, "tl": 1.4, "tr": 1.6, "bl": 0.5}
    fd.gate = lambda din: lg[corner_of(din)]
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, pk = frame_seq(s, 30, frame=i420_grey(corner_scene(2)))
    # probes on frames 1 (k+2), 3 (k+1), 5 (k+3, the round's end: k+1 wins); frame 5 sends no FRAME, k = 1 from frame 6
    assert ks[:6] == [0, None, 0, None, 0, None] and ks[6] == 1, ks
    assert all(k in (1, None) for k in ks[6:])              # at k = 1 the others score lower: it stays
    assert aim_state(s)["probe_switches"] == 1


def test_probe_ignores_a_face_read_35_degrees_off_upright():
    """A higher score at another quarter-turn does not count when the face there reads 35 degrees or more off upright."""
    s, fd = started()
    fd.face(40.0)
    fd.gate = lambda din: logit(0.97) if corner_of(din) == "tl" else logit(0.7)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 30, frame=i420_grey(corner_scene(2)))
    assert {k for k in ks if k is not None} == {0}
    assert aim_state(s)["probe_switches"] == 0 and aim_state(s)["probe_runs"] >= 3


def test_roll_never_turns_back_to_the_quarter_turn_k_left():
    """A head turned far to the side (DrivFace 20130529_02_Driv_034, host device-path): the detector misreads its eye
    keypoints, -83 degrees at k = 0 and +64 at k = 3, so the roll rule alone would turn the picture 0 -> 3 -> 0 -> ...
    every 300 ms. The roll rule never goes back to the quarter-turn k last left; the probe ignores k = 0 there (its face
    reads 83 degrees off upright). Scene upright at 0: the block is top left at k = 0, top right at k = 3."""
    s, fd = started()
    fd.face(0.0)

    def gate(din):
        c = corner_of(din)
        if c == "tl":
            fd.face(-83.0)
            return logit(0.969)
        if c == "tr":
            fd.face(64.0)
            return logit(0.757)
        return None
    fd.gate = gate
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, _ = frame_seq(s, 60, frame=i420_grey(corner_scene(0)))
    seen = [k for k in ks if k is not None]
    assert seen[0] == 0 and seen[-1] == 3 and sum(a != b for a, b in zip(seen, seen[1:])) == 1, ks
    st = aim_state(s)
    assert st["roll_switches"] == 1 and st["probe_switches"] == 0 and st["search_switches"] == 0


def test_probe_frame_sends_no_frame_and_no_picture():
    s, fd = started()
    fd.face(0.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    ks, pk = frame_seq(s, 6)
    views = {v.frame_id for t, _, v in pk if t == L.T_VIEW}
    assert ks == [0, None, 0, None, 0, None]
    assert views == {0, 2, 4}                                # pictures of the frames at k only
    assert s.state()["pictures"] == 3


def test_no_search_while_a_face_is_seen():
    s, fd = started()
    fd.face(5.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    frame_ks(s, 60, ms=40.0)
    st = aim_state(s)
    assert st["search_switches"] == 0 and st["probe_switches"] == 0
    assert st["alt_runs"] == st["probe_runs"] == 3 + (60 - 6) // 8   # only the probes run another quarter-turn


# ------------------------------------------------------------------------------------------------ lock at the end
def health(s: Sim):
    s.advance(1100.0)
    s.poll()
    return [m for t, _, m in s.take() if t == L.T_HEALTH][-1]


@pytest.mark.parametrize("stop", ["view_stop", "pause"])
def test_face_for_a_second_locks_k_at_the_end_of_the_view(stop):
    s, fd = started()
    fd.face(0.0)
    control(s, op=L.OP_SET_ORIENT, orient_k=L.ORIENT_AUTO)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    frame_ks(s, 30, ms=40.0)                                # 1.16 s of face at k = 0
    assert s.state()["orient_locked"] == 0                  # never locked while aiming
    assert health(s).orient_locked == 0
    control(s, op=L.OP_VIEW_STOP if stop == "view_stop" else L.OP_PAUSE)
    st = s.state()
    assert st["orient_locked"] == 1 and st["orient_k"] == 0 and st["has_roi"] == 0 and aim_state(s)["locks"] == 1
    h = health(s)
    assert h.orient_locked == 1 and h.orient_k == 0
    assert aim_state(s)["on"] == 0


def test_face_after_a_roll_switch_locks_the_new_k():
    s, fd = started()
    fd.face(80.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    frame_ks(s, 12, ms=40.0)
    fd.face(-10.0)
    frame_ks(s, 30, start_id=50, ms=40.0)
    control(s, op=L.OP_VIEW_STOP)
    st = s.state()
    assert st["orient_k"] == 1 and st["orient_locked"] == 1


@pytest.mark.parametrize("face_frames", [0, 20])
def test_too_little_face_leaves_k_automatic(face_frames):
    s, fd = started()
    control(s, op=L.OP_SET_ORIENT, orient_k=2)              # a stored k (locked) ...
    control(s, op=L.OP_SET_ORIENT, orient_k=L.ORIENT_AUTO)  # ... set free at VIEW_START, as the XIAO does
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    fd.face(0.0)
    frame_ks(s, face_frames, ms=40.0)                       # 0 or 0.76 s of face (under 1 s)
    fd.det = None
    frame_ks(s, 5, start_id=100, ms=40.0)
    control(s, op=L.OP_VIEW_STOP)
    assert s.state()["orient_locked"] == 0


# ------------------------------------------------------------------------------------------------ normal path unchanged
def strip(f):
    d = dict(vars(f)) if hasattr(f, "__dict__") else {k: getattr(f, k) for k in f.__dataclass_fields__}
    d.pop("t_cap_us", None)
    return {k: (np.nan_to_num(np.asarray(v, np.float64), nan=-999.0).tolist() if isinstance(v, (float, list, tuple)) else v)
            for k, v in d.items()}


def test_normal_frames_after_the_view_are_those_of_a_fresh_device(bench):
    """VIEW_START, aim frames, VIEW_STOP: the next normal frames are bit for bit those of a device that never aimed (the
    tracker starts afresh, nothing of aim mode leaks into the normal path)."""
    a = Sim()
    FloatNets(a)
    a.check_nets()
    a.start()
    a.take()
    ref = frames_of(run(a, bench["i420"], 4, start_id=1000))
    b = Sim()
    FloatNets(b)
    b.check_nets()
    b.start()
    b.take()
    run(b, bench["i420"], 3)                                # normal frames, then the view
    control(b, op=L.OP_VIEW_START, view_rate=30)
    aim = frames_of(run(b, bench["i420"], 5, start_id=100))
    assert all(f.flags & L.FF_AIM for f in aim)
    control(b, op=L.OP_VIEW_STOP)
    b.take()
    after = frames_of(run(b, bench["i420"], 4, start_id=1000))
    assert not any(f.flags & L.FF_AIM for f in after)
    assert [strip(f) for f in after] == [strip(f) for f in ref]


def test_timing_line_counts_aim_frames():
    s, fd = started()
    fd.face(0.0)
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    pk = run(s, grey_i420(), 260, ms=FRAME_MS)              # more than 10 s
    texts = [m.text.decode() if isinstance(m.text, bytes) else m.text for t, _, m in pk if t == L.T_LOG]
    logs = [x for x in texts if x.startswith("tim ")]
    assert logs and " aim=" in logs[0] and " dw=" in logs[0]
    hs = [m for t, _, m in pk if t == L.T_HEALTH]
    assert hs and all(h.t_lm_x10 == 0 and h.t_gaze_x10 == 0 for h in hs[1:])


def test_frame_is_released_before_the_detector_invoke():
    """Aim mode releases the camera frame (the next capture starts) before the detector Invoke, so the capture overlaps it;
    the normal path's release order is unchanged (tests/test_we2_gaze.py test_frame_release_order_of_both_memory_plans)."""
    s, fd = started()
    fd.face(0.0)
    seen = []
    det = s.nets[NET_DET]

    def watch():
        seen.append(s.state()["releases"])
        return det()
    s.nets[NET_DET] = watch
    control(s, op=L.OP_VIEW_START, view_rate=30)
    s.take()
    for i in range(5):
        r0 = s.state()["releases"]
        s.frame(grey_i420(), W, H, i)
        assert seen[-1] == r0 + 1                               # released already when the detector ran
        s.advance(FRAME_MS)
        s.poll()
        s.take()
