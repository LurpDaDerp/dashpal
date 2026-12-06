"""T6: the WE2 pipeline glue on the host: a fake camera feeds real face frames (planar I420, as the WE2 datapath writes
them) through the application core, mpgraph and the MediaPipe networks run by LiteRT; the FRAME messages that leave the
transmit queue are decoded with dms/dp_link.py and compared with a Python reference.

Reference: the numpy MediaPipe port of note F Appendix A (tests/mpgraph_ref.py, float networks) on the RGB image the I420
frame decodes to, and the measurements of mpgraph's mpg_measure (validated against gaze-deploy's inputs() by track T5) on
those reference landmarks, plus plain numpy for the box, eye midpoint, IOD and mouth fields.
Tolerances cover the device sampler's integer YUV fast path (T5: up to 0.085 px on landmarks) and OpenCV 5's warp versus
MediaPipe's classic warp (T5: 6.7 % of crop values differ by up to 3 levels).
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
from tests import mpgraph_lib as M  # noqa: E402
from tests import mpgraph_ref as R  # noqa: E402
from tests.we2app_lib import NET_DET, NET_LMK, T_F32, T_I8, Sim, i420_from_rgb  # noqa: E402

W, H = 640, 480
INT8_DIR = R.ROOT / "firmware" / "xiao_esp32s3_sense" / "models"


def frames_of(sim):
    return [m for t, _, m in sim.take() if t == L.T_FRAME]


class FloatNets:
    """The task file's float networks (LiteRT), wired to the harness's tensor descriptors."""

    def __init__(self, sim: Sim):
        n = R.nets()
        self.n = n
        self.din = np.zeros((1, 128, 128, 3), np.float32)
        self.dreg = np.zeros((1, 896, 16), np.float32)
        self.dcls = np.zeros((1, 896, 1), np.float32)
        self.lin = np.zeros((1, 256, 256, 3), np.float32)
        self.lout = np.zeros((1, 1, 1, 1434), np.float32)
        self.lpres = np.zeros((1, 1, 1, 1), np.float32)
        self.ltongue = np.zeros((1, 1), np.float32)
        self.det_inputs = []

        def det():
            self.det_inputs.append(self.din.copy())
            rb, rs = n.detector(self.din[0])
            self.dreg[0] = rb
            self.dcls[0, :, 0] = rs
            return 0

        def lmk():
            raw, logit = n.landmarks(self.lin[0])
            self.lout.reshape(-1)[:] = raw
            self.lpres.reshape(-1)[0] = logit
            return 0

        sim.set_net(NET_DET, [dict(array=self.din, type=T_F32)],
                    [dict(array=self.dreg, type=T_F32, name="regressors"), dict(array=self.dcls, type=T_F32, name="classificators")],
                    det)
        sim.set_net(NET_LMK, [dict(array=self.lin, type=T_F32)],
                    [dict(array=self.lout, type=T_F32, name="Identity"), dict(array=self.ltongue, type=T_F32, name="Identity_2"),
                     dict(array=self.lpres, type=T_F32, name="Identity_1")],   # presence found by name, not by position
                    lmk)


def reference(rgb_u8):
    ref = R.image_mode(rgb_u8, uint8_warp=True)
    lm = np.asarray(ref["lm"], np.float32)
    lens = M.lens_from_fov(M.LENS_PINHOLE, 62.0, W, H)            # the firmware's default lens estimate
    meas, rc = M.measure(lm, W, H, ref["matrix"], lens)
    assert rc == 0
    return ref, lm, meas


def decoded_rgb(i420):
    y = i420[:W * H].reshape(H, W)
    u = i420[W * H:W * H + W * H // 4].reshape(H // 2, W // 2)
    v = i420[W * H + W * H // 4:].reshape(H // 2, W // 2)
    return np.clip(np.round(R.yuv420_to_rgb_image(y, u, v)), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def bench():
    rgb = R.load_rgb()
    assert rgb.shape == (H, W, 3)
    i420 = i420_from_rgb(rgb)
    ref, lm, meas = reference(decoded_rgb(i420))
    return dict(rgb=rgb, i420=i420, ref=ref, lm=lm, meas=meas)


def test_frame_matches_python_reference(bench):
    s = Sim()
    nets = FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    s.frame(bench["i420"], W, H, 1001)
    fr = frames_of(s)
    assert len(fr) == 1
    f = fr[0]
    ref, lm, meas = bench["ref"], bench["lm"], bench["meas"]
    # flags and bookkeeping
    assert f.frame_id == 1001
    assert f.flags & L.FF_FACE and f.flags & L.FF_DET_RAN and f.flags & L.FF_HEAD_R and f.flags & L.FF_LID
    assert f.flags & L.FF_R_DROWSY and f.flags & L.FF_HEAD_PITCH
    assert not f.flags & L.FF_GAZE and f.flags & L.FF_GAZE_RAN          # gaze stage off: decided, invalid (not a rate skip)
    assert all(math.isnan(v) for v in f.gaze)
    assert bool(f.flags & L.FF_EYE_OK_R) == bool(meas["eye_ok"][0])
    assert bool(f.flags & L.FF_EYE_OK_L) == bool(meas["eye_ok"][1])
    assert not f.flags & L.FF_IR and not f.flags & L.FF_MIRRORED
    assert (f.img_w, f.img_h, f.orient_k) == (W, H, 0)
    # scores
    assert abs(f.det_score - ref["det"]["s"]) < 2e-3
    assert abs(f.presence - ref["presence"]) < 1e-3
    # landmarks inside the WE2 (dpvh_landmarks) against the numpy MediaPipe port
    c_lm = s.landmarks()
    d = np.abs(c_lm[:, :2] - lm[:, :2]) * [W, H]
    assert d.max() < 0.35, d.max()
    eye_iris = list(range(468, 478)) + [33, 133, 159, 145, 263, 362, 386, 374]
    assert d[eye_iris].max() < 0.25, d[eye_iris].max()
    # independent numpy: boxes, eye midpoint, IOD, mouth
    P = lm[:, :2].astype(np.float64) * [W, H]
    np.testing.assert_allclose(f.face_box, [P[:468, 0].min(), P[:468, 1].min(), P[:468, 0].max(), P[:468, 1].max()], atol=0.35)
    np.testing.assert_allclose(f.eye_px, (P[33] + P[263]) / 2, atol=0.25)
    assert abs(f.iod_px - np.linalg.norm(P[33] - P[263])) < 0.3
    np.testing.assert_allclose(f.lm_box, [P[:, 0].min() / W, P[:, 1].min() / H, P[:, 0].max() / W, P[:, 1].max() / H], atol=6e-4)
    mar = np.linalg.norm(P[13] - P[14]) / np.linalg.norm(P[61] - P[291])
    assert abs(f.mar - mar) < 5e-3
    # gaze-deploy measurements (mpg_measure on the reference landmarks and matrix, default lens)
    np.testing.assert_allclose(f.lid, meas["lid"], atol=6e-3)
    assert abs(f.r_drowsy - meas["r_drowsy"]) < 6e-3
    np.testing.assert_allclose(np.array(f.head_R).reshape(3, 3), meas["head_R"], atol=4e-3)
    np.testing.assert_allclose(f.head_ypr_deg, meas["head_ypr"], atol=0.3)
    assert abs(f.head_pitch_deg - meas["head_pitch"]) < 0.3
    np.testing.assert_allclose(f.ray, meas["ray"], atol=1e-4)
    assert abs(f.resid - meas["resid"]) < 0.01
    # lumas
    assert abs(f.scene_luma - cv2.cvtColor(bench["rgb"], cv2.COLOR_RGB2GRAY).mean()) < 3
    assert 20 < f.face_luma < 250


def test_staging_path_gives_the_same_frame(bench):
    """On the WE2 the landmark crop goes through a staging buffer because the camera frame shares SRAM with the arena; the
    FRAME must be byte-identical to the direct path."""
    out = []
    for stage in (0, 1):
        s = Sim()
        FloatNets(s)
        assert s.check_nets() == 0
        s.lib.dpvh_use_stage(stage)
        s.start()
        s.take()
        s.frame(bench["i420"], W, H, 7)
        out.append([L.encode(m, 0) for m in frames_of(s)])
    assert out[0] == out[1] and len(out[0]) == 1


def test_detector_runs_every_frame_by_default(bench):
    """T10: det_refresh_ms = 0 (DPV_DET_EVERY_FRAME=1), as track T1 recommends and gaze-deploy validated: the detector runs on
    every frame and its ROI feeds the landmark model."""
    s = Sim()
    nets = FloatNets(s)
    assert s.const(8) == 1
    assert s.check_nets() == 0
    s.start()
    s.take()
    for i in range(10):
        s.frame(bench["i420"], W, H, i)
        s.advance(1000 / 15)
        f = frames_of(s)[0]
        assert f.flags & L.FF_FACE and f.flags & L.FF_DET_RAN
    assert len(nets.det_inputs) == 10 and s.state()["n_lmk"] == 10


def _landmark_chain(rgb_u8, n_frames):
    """Configuration C on a held still (tracker association, DPV_TRACK_ASSOC_IOU 0.5): frame 0 crops at the detector ROI,
    every later frame at the previous landmarks' ROI (a hit overlapping it keeps it; a miss keeps it too)."""
    ref = R.image_mode(rgb_u8, uint8_warp=True)
    n = R.nets()
    lm = np.asarray(ref["lm"])
    for _ in range(1, n_frames):
        roi = R.roi_from_landmarks(lm, W, H)
        raw, logit = n.landmarks(R.landmark_input(rgb_u8, roi, uint8_warp=True))
        lm, _ = R.landmarks_decode(raw, logit, roi, W, H)
    return lm


def _miss_run(s, nets, bench, miss):
    real_det = s.nets[NET_DET]
    frame_no = [0]

    def det():
        rc = real_det()
        if frame_no[0] in miss:
            nets.dcls[...] = -50.0                                # every anchor below the 0.5 score threshold
        return rc
    s.nets[NET_DET] = det
    s.start()
    s.take()
    for i in range(8):
        frame_no[0] = i
        s.frame(bench["i420"], W, H, i)
        s.advance(1000 / 15)
        f = frames_of(s)[0]
        assert f.flags & L.FF_DET_RAN and f.flags & L.FF_FACE, i
        if i in miss:
            assert math.isnan(f.det_score)                        # no detection on this frame: tracked ROI
    assert s.state()["n_lmk"] == 8


def test_tracking_roi_kept_through_misses_and_hits(bench):
    """Configuration C (association on, the build default): a detector miss keeps the tracked ROI of the previous frame's
    landmarks, so the landmark model still runs and the face stays found; hits overlapping that ROI keep it as well, so
    from frame 1 on every crop is the previous landmarks' ROI (Python chain of the same rule)."""
    s = Sim()
    nets = FloatNets(s)
    assert s.check_nets() == 0
    _miss_run(s, nets, bench, {3, 4, 5})
    ref = _landmark_chain(decoded_rgb(bench["i420"]), 8)
    d = np.abs(s.landmarks()[:, :2] - ref[:, :2]) * [W, H]
    assert d.max() < 0.35


def test_tracking_roi_only_when_the_detector_misses_hhyb(bench):
    """H_hyb (association off, -DDPV_TRACK_ASSOC_IOU=0.0f; host dpvh_track_assoc(0)): a detector miss keeps the tracked ROI
    of the previous frame's landmarks, so the landmark model still runs and the face stays found; the next hit takes the
    detector ROI again."""
    s = Sim()
    nets = FloatNets(s)
    s.lib.dpvh_track_assoc(C.c_float(0.0))
    assert s.check_nets() == 0
    _miss_run(s, nets, bench, {3, 4, 5})
    d = np.abs(s.landmarks()[:, :2] - bench["lm"][:, :2]) * [W, H]
    assert d.max() < 0.35


def test_tracking_frames_skip_the_detector_until_refresh(bench):
    """DPV_DET_EVERY_FRAME=0 (the earlier default, kept as an option): tracking frames skip the detector until the 1 s
    refresh."""
    s = Sim()
    nets = FloatNets(s)
    s.lib.dpvh_det_every_frame(0, 1000)
    assert s.check_nets() == 0
    s.start()
    s.take()
    det_ran = []
    for i in range(20):                                           # 20 frames at 15 fps = 1.33 s
        s.frame(bench["i420"], W, H, i)
        s.advance(1000 / 15)
        f = frames_of(s)[0]
        assert f.flags & L.FF_FACE
        det_ran.append(bool(f.flags & L.FF_DET_RAN))
    assert det_ran[0] and sum(det_ran) == 2                       # frame 0 and one refresh after det_refresh_ms (1 s)
    assert det_ran.index(True, 1) in (15, 16)
    assert len(nets.det_inputs) == 2
    st = s.state()
    assert st["n_lmk"] == 20 and st["releases"] == 20


def test_detector_input_tensor_is_the_mediapipe_letterbox(bench):
    """The crop written into the detector's input tensor equals MediaPipe's letterbox of the same image (float model)."""
    s = Sim()
    nets = FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.frame(bench["i420"], W, H, 1)
    x_ref, _ = R.detector_input(decoded_rgb(bench["i420"]), uint8_warp=True)
    diff = np.abs(nets.det_inputs[0][0] - x_ref)
    assert np.mean(diff) < 2.0 / 127.5 and np.percentile(diff, 99) < 4.0 / 127.5


def test_int8_models_get_quantised_crops(bench):
    """int8 networks (the old firmware's PTQ detector and QAT landmark model, int8 inputs, float heads): the crops are
    written as int8 with each tensor's own scale and zero point, read from the model file, and the face is found."""
    from ai_edge_litert.interpreter import Interpreter
    det_p, lmk_p = INT8_DIR / "face_detector_int8.tflite", INT8_DIR / "face_landmarks_detector_int8.tflite"
    if not det_p.exists() or not lmk_p.exists():
        pytest.skip("int8 models not present")
    s = Sim()
    di = Interpreter(model_path=str(det_p))
    di.allocate_tensors()
    li = Interpreter(model_path=str(lmk_p))
    li.allocate_tensors()

    def desc(it, d):
        arr = np.zeros(d["shape"], d["dtype"])
        sc, zp = d["quantization"]
        return dict(array=arr, type=T_I8 if d["dtype"] == np.int8 else T_F32, scale=sc, zp=zp, name=d["name"])

    din = desc(di, di.get_input_details()[0])
    douts = [desc(di, d) for d in di.get_output_details()]
    lin = desc(li, li.get_input_details()[0])
    louts = [desc(li, d) for d in li.get_output_details()]
    seen = {}

    def run(it, i, outs, key):
        def f():
            seen[key] = i["array"].copy()
            it.set_tensor(it.get_input_details()[0]["index"], i["array"])
            it.invoke()
            for o, d in zip(outs, it.get_output_details()):
                o["array"][...] = it.get_tensor(d["index"])
            return 0
        return f

    s.set_net(NET_DET, [din], douts, run(di, din, douts, "det"))
    s.set_net(NET_LMK, [lin], louts, run(li, lin, louts, "lmk"))
    assert s.check_nets() == 0
    s.start()
    s.take()
    s.frame(bench["i420"], W, H, 5)
    f = frames_of(s)[0]
    assert f.flags & L.FF_FACE
    # the int8 detector input equals the float letterbox quantised with the tensor's parameters (within 1 step)
    x_ref, _ = R.detector_input(decoded_rgb(bench["i420"]), uint8_warp=True)
    sc, zp = din["scale"], din["zp"]
    r = x_ref.astype(np.float64) / sc                              # pixel / 127.5 - 1 over 1 / 127.5 lands on .5 steps:
    q_ref = np.clip(np.sign(r) * np.floor(np.abs(r) + 0.5) + zp, -128, 127)   # round half away from zero, as mpgraph does
    dq = np.abs(seen["det"][0].astype(np.int32) - q_ref)
    tie = np.abs(np.abs(r) - np.floor(np.abs(r)) - 0.5) < 1e-3       # this model's scale puts every pixel on a tie: the
    assert np.percentile(dq, 99) <= 1                                 # float32 maths may round either way (0.5 LSB)
    assert dq[tie].max(initial=0) <= 1
    if (~tie).any():
        assert dq[~tie].mean() < 0.2
    # landmarks close to the float pipeline (QAT model: T5/G report about 1 px mean on 256 px crops)
    d = np.abs(s.landmarks()[:, :2] - bench["lm"][:, :2]) * [W, H]
    assert np.median(d) < 2.5, np.median(d)


def run_rotated_mount(bench, roll_correct: int, search_when_locked: int, n: int = 40):
    """Feed the bench face as a camera mounted turned by 90 degrees (physical frame 480 x 640 of a k = 1 mount)."""
    s = Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.lib.dpvh_orient_flags(roll_correct, search_when_locked)
    s.lib.dpvh_orient_times(600, 1500)                            # shorter search time; the lock (1.5 s) still comes after
                                                                  # the 1 s roll hold: a locked k needs a 30 s hold
    s.start()
    s.take()
    rot = cv2.rotate(decoded_rgb(bench["i420"]), cv2.ROTATE_90_CLOCKWISE)
    i420r = i420_from_rgb(rot)
    h2, w2 = rot.shape[:2]
    faces, ks = [], []
    f = None
    for i in range(n):
        s.frame(i420r, w2, h2, i)
        s.advance(100)
        s.poll()
        f = frames_of(s)[0]
        faces.append(bool(f.flags & L.FF_FACE))
        ks.append(f.orient_k)
    return s, f, faces, ks


def test_build_defaults_follow_the_orientation_contract():
    """ARCHITECTURE section 3 (updated after T6): roll correction on by default (DPV_ORIENT_ROLL_CORRECT=1); the search while
    locked stays off (DPV_ORIENT_SEARCH_LOCKED=0)."""
    assert Sim().const(7) == 2


def test_rotated_mount_with_roll_correction_is_found_corrected_and_locked(bench):
    """DPV_ORIENT_ROLL_CORRECT=1 (not in the contract): BlazeFace finds the turned face at k = 0, the tracked roll stays near
    90 degrees, k moves to 1 and locks; the landmarks then match the upright frame's (mpgraph's quarter-turn sampling is
    exact)."""
    s, f, faces, ks = run_rotated_mount(bench, roll_correct=1, search_when_locked=0)
    st = s.state()
    assert st["orient_switches"] >= 1 and ks[-1] == 1
    assert st["orient_locked"] == 1
    assert faces[-1] and (f.img_w, f.img_h) == (W, H)            # virtual upright image
    d = np.abs(s.landmarks()[:, :2] - bench["lm"][:, :2]) * [W, H]
    assert np.median(d) < 1.0


def test_rotated_mount_without_roll_correction_locks_the_turned_face(bench):
    """With roll correction switched off (DPV_ORIENT_ROLL_CORRECT=0, not the default since T10): the turned face is found at
    k = 0, so "no face for orient_search_s" never happens, no search runs and k = 0 locks with a turned face (the gap T6
    reported, closed by the roll-correction default)."""
    s, f, faces, ks = run_rotated_mount(bench, roll_correct=0, search_when_locked=0)
    st = s.state()
    assert all(k == 0 for k in ks) and st["orient_switches"] == 0
    assert faces[-1] and st["orient_locked"] == 1
    assert (f.img_w, f.img_h) == (480, 640)


def lock_then_lose_face(bench, search_when_locked: int):
    """Upright face until k = 0 locks, then 3.5 s of empty frames; returns the full-frame detector runs per empty frame
    (the orientation search runs full frames too). Since track T11 every empty frame also tries DPV_ACQ_TILES_PER_MISS (2)
    acquisition windows at the current k (dpv_acq.h); they are counted apart and checked here."""
    s = Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.lib.dpvh_orient_flags(0, search_when_locked)
    s.lib.dpvh_orient_times(600, 400)
    s.start()
    for i in range(10):
        s.frame(bench["i420"], W, H, i)
        s.advance(100)
        s.poll()
    assert s.state()["orient_locked"] == 1
    blank = np.concatenate([np.full(W * H, 30, np.uint8), np.full(W * H // 2, 128, np.uint8)])
    per_frame = []
    for i in range(35):
        acq0 = s.acq_state()
        s.frame(blank, W, H, 100 + i)
        s.advance(100)
        s.poll()
        acq1 = s.acq_state()
        windows = sum(acq1[k] - acq0[k] for k in ("run_tile", "run_last"))
        # frame 0 still has the track (its landmarks then lose it); from frame 1 on: the last place, then the tile cycle
        assert windows == (0 if i == 0 else 2) and acq1["run_face"] == acq0["run_face"]
        if i == 1:
            assert acq1["run_last"] - acq0["run_last"] == 1
        per_frame.append(acq1["run_full"] - acq0["run_full"])   # cumulative counters (n_det restarts at every HEALTH)
    s.take()
    return s, per_frame


def test_locked_orientation_is_not_searched(bench):
    """Contract: a locked k stays. After the face is gone for longer than orient_search_s the detector still runs once per
    frame (no alternative quarter-turn), and k stays locked."""
    s, per_frame = lock_then_lose_face(bench, search_when_locked=0)
    assert max(per_frame) == 1
    st = s.state()
    assert st["orient_locked"] == 1 and st["orient_k"] == 0 and st["orient_switches"] == 0


def test_search_while_locked_only_with_its_build_flag(bench):
    """DPV_ORIENT_SEARCH_LOCKED=1 (not in the contract): the same empty frames make the detector try one alternative
    quarter-turn per frame once orient_search_s has passed."""
    s, per_frame = lock_then_lose_face(bench, search_when_locked=1)
    assert per_frame[0] == 1 and per_frame[-1] == 2


def test_no_face_frame(bench):
    s = Sim()
    nets = FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    blank = np.concatenate([np.full(W * H, 30, np.uint8), np.full(W * H // 2, 128, np.uint8)])
    s.frame(blank, W, H, 9)
    f = frames_of(s)[0]
    assert f.flags & L.FF_DET_RAN and not f.flags & L.FF_FACE
    assert f.flags & L.FF_IR                                      # neutral chroma reads as an infrared scene
    assert math.isnan(f.presence) and math.isnan(f.det_score)
    assert f.scene_luma == 30 and f.face_luma == 0


def test_track_t1_16x8_models(bench):
    """Track T1's final models (firmware/we2/models, pre-Vela files run by LiteRT): int8 inputs, int16 outputs (dequantised
    by the pipeline), detector input = pixel - 128 at 2/255 (models_manifest.json). The face is found and the landmarks are
    close to the float pipeline's."""
    from ai_edge_litert.interpreter import Interpreter
    MD = R.ROOT / "firmware" / "we2" / "models"
    det_p, lmk_p = MD / "face_detector_dp_a16w8.tflite", MD / "face_landmarks_v2_dp_a16w8.tflite"
    if not det_p.exists() or not lmk_p.exists():
        pytest.skip("track T1 models not present")
    s = Sim()
    seen = {}

    def wire(path, net_id, key):
        it = Interpreter(model_path=str(path))
        it.allocate_tensors()
        tmap = {np.int8: T_I8, np.float32: T_F32, np.int16: 2}

        def desc(d):
            sc, zp = d["quantization"]
            return dict(array=np.zeros(d["shape"], d["dtype"]), type=tmap[d["dtype"]], scale=sc, zp=zp, name=d["name"])
        ins = [desc(d) for d in it.get_input_details()]
        outs = [desc(d) for d in it.get_output_details()]

        def run():
            seen[key] = ins[0]["array"].copy()
            it.set_tensor(it.get_input_details()[0]["index"], ins[0]["array"])
            it.invoke()
            for o, d in zip(outs, it.get_output_details()):
                o["array"][...] = it.get_tensor(d["index"])
            return 0
        s.set_net(net_id, ins, outs, run)
        return ins, outs

    din, douts = wire(det_p, NET_DET, "det")
    lin, louts = wire(lmk_p, NET_LMK, "lmk")
    assert douts[0]["type"] == 2 and louts[0]["type"] == 2          # int16 outputs
    assert s.check_nets() == 0
    s.start()
    s.take()
    s.frame(bench["i420"], W, H, 3)
    f = frames_of(s)[0]
    assert f.flags & L.FF_FACE and f.presence > 0.9
    # detector input: exactly pixel - 128 of MediaPipe's letterbox (zero border -> -128)
    x_ref, _ = R.detector_input(decoded_rgb(bench["i420"]), uint8_warp=True)
    q_ref = np.round((x_ref + 1.0) * 127.5) - 128
    dq = np.abs(seen["det"][0].astype(np.int32) - q_ref)
    assert np.percentile(dq, 99) <= 1 and dq.mean() < 0.1, (np.percentile(dq, 99), dq.mean())
    d = np.abs(s.landmarks()[:, :2] - bench["lm"][:, :2]) * [W, H]
    print({"t1_landmarks_px_median": float(np.median(d)), "p95": float(np.percentile(d, 95)), "max": float(d.max())})
    assert np.median(d) < 1.5
