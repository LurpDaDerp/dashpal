"""T11: face acquisition and the face window (firmware/we2/app/dashpal_vision/dpv_acq.c, dpv_pipe.c) against the Python
twin (tools/we2/frontend_ref.py FrontEnd, mode 'zoom'), with the shipped integer models run by LiteRT.

A real LBW face (held-out subject 21, read-only dataset) is rendered as the WE2's 640 x 480 view at a mount-size
inter-ocular distance (tools/we2/mount_data.py). T10's front end (full-frame detector only) never finds it; the T11 front
end acquires it through the acquisition windows and keeps it with the face window. The C pipeline and the Python twin
choose the same detector windows on every frame and give the same landmarks (exact YUV sampler on both sides).
"""
from __future__ import annotations

import ctypes as C
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "we2"))
spec = importlib.util.spec_from_file_location("e2e_host", ROOT / "tools" / "we2" / "e2e_host.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
import frontend_ref as FR  # noqa: E402
import mount_data as D  # noqa: E402
from tests import we2app_lib as WL  # noqa: E402

SEQ = "Subject21_1_data"
pytestmark = pytest.mark.skipif(not (E.LBW / SEQ / "face_ims").is_dir(), reason="LBW frames not available")
DT_MS = 70.0      # frame step: 1 s refreshes fall between frames 14 and 15 without rounding ties


def kinds(d):
    return (d["run_full"], d["run_face"], d["run_tile"], d["run_last"])


def py_kinds(windows, srcs):
    """Python FrontEnd window list of one frame -> (full, face, tile, last) counts."""
    full = sum(w == "full" for w in windows)
    rest = [w for w in windows if w != "full"]
    if srcs == "acq":
        return full, 0, len(rest), 0
    return full, len(rest), 0, 0


@pytest.fixture(scope="module")
def small():
    """24 frames (from the 41st stored frame on, where the driver looks ahead) at IOD 30 px with the face off-centre
    (upper left), the first frame's face fixing the camera."""
    frames = E.frames_of_sequence(SEQ, 24, 40)
    first = D.locate_face(frames[0][1])
    out = []
    for name, rgb in frames:
        fr, _ = D.render_mount(rgb, first["centre"], first["iod"], 30.0, (0.28, 0.32))
        out.append((name, fr))
    return out


def test_tile_list_and_face_window_match_python():
    lib = WL.load()
    o = (C.c_float * 96)()
    for w, h in ((640, 480), (480, 640)):
        n = lib.dpvh_acq_tiles(w, h, o, 32)
        a = np.array(o[:3 * n]).reshape(-1, 3)
        b = np.array(FR.tile_list(w, h))
        assert n == len(b) == 31 and np.abs(a - b).max() < 1e-3
        assert tuple(a[0]) == (w / 2, h / 2, 320.0)                     # centred 2x window first
    rng = np.random.default_rng(3)
    out = (C.c_float * 3)()
    for _ in range(2000):
        roi = np.r_[rng.uniform(0, 640, 2), np.repeat(rng.uniform(20, 400), 2), rng.uniform(-1, 1)].astype(np.float32)
        c = lib.dpvh_acq_face_window(roi.ctypes.data_as(C.POINTER(C.c_float)), 640, 480, out)
        p = FR.face_window(tuple(float(v) for v in roi), 640, 480)
        assert bool(c) == (p is not None), roi
        if c:
            assert np.allclose(list(out), p, atol=1e-3)
    # the rule: window below 0.65 x 640 = 416 px (ROI side < 173.3 px), never below 128 px
    assert FR.face_window((320, 240, 173.0, 173.0, 0), 640, 480) is not None
    assert FR.face_window((320, 240, 174.0, 174.0, 0), 640, 480) is None
    assert FR.face_window((320, 240, 174.0, 174.0, 0), 640, 480, win_mode=True) is not None      # hysteresis
    assert FR.face_window((320, 240, 200.0, 200.0, 0), 640, 480, win_mode=True) is None
    assert FR.face_window((320, 240, 20.0, 20.0, 0), 640, 480)[2] == 128.0


def test_t10_front_end_never_finds_a_mount_size_face(small):
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    we2 = E.we2_run(small, lens, yuv_fast=0, acq=0, dt_ms=DT_MS)
    assert not any(r["frame"].flags & E.L.FF_FACE for r in we2)


def test_acquisition_and_face_window_c_matches_python(small):
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    we2 = E.we2_run(small, lens, yuv_fast=0, acq=1, dt_ms=DT_MS)
    fe = FR.FrontEnd(E.IntNets(), mode="zoom", W=E.W, H=E.H)
    prev = dict(run_full=0, run_face=0, run_tile=0, run_last=0)
    faces, lm_d, n_face_win, n_refresh = 0, [], 0, 0
    for i, ((_, rgb), r) in enumerate(zip(small, we2)):
        o = fe.step(D.decoded_rgb(D.i420(rgb)), int(round(i * DT_MS)))
        d = {k: r["acq"][k] - prev[k] for k in prev}
        prev = r["acq"]
        tracked_before = i > 0 and we2[i - 1]["frame"].flags & E.L.FF_FACE
        assert kinds(d) == py_kinds(fe.last["windows"], "track" if tracked_before else "acq"), (i, d, fe.last["windows"])
        face = bool(r["frame"].flags & E.L.FF_FACE)
        assert face == (o is not None), i
        if face:
            faces += 1
            lm_d.append(float((np.abs(r["lm"][:, :2] - o["lm"][:, :2]) * [E.W, E.H])[E.EYE_IRIS].max()))
            iod = r["frame"].iod_px
            assert 24.0 < iod < 38.0, iod
        n_face_win += d["run_face"]
        if tracked_before:
            assert sum(kinds(d)) == 1, (i, d)    # refresh fix: one detector run on every tracked frame
            n_refresh += d["run_full"]
    print({"faces": faces, "eye_iris_px_median": float(np.median(lm_d)), "eye_iris_px_max": max(lm_d),
           "face_window_runs": n_face_win, "refresh_frames": n_refresh})
    assert faces >= 22                       # acquired on the second frame (2x tile) and kept
    assert we2[1]["frame"].flags & E.L.FF_FACE
    assert n_face_win >= 18                  # the small face is followed by the face window ...
    assert 1 <= n_refresh <= 3               # ... with the full frame instead of it about once per second (24 x 70 ms)
    # same windows on both sides; the crops differ only by the C and OpenCV samplers' rounding (T10 e2e: median 0.25 px),
    # which the 2.2x upsampled small-face crop magnifies a little
    assert np.median(lm_d) < 0.6 and max(lm_d) < 2.0


def test_large_face_keeps_t10_behaviour():
    """The T10 end-to-end LBW sequence (IOD about 78 px): the full-frame letterbox on every frame, no window."""
    frames = E.frames_of_sequence(SEQ, 12, 0)
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    we2 = E.we2_run(frames, lens, acq=1)
    a = we2[-1]["acq"]
    assert a["run_face"] == 0 and a["run_tile"] == 0 and a["run_last"] == 0 and a["run_full"] == 12


def test_timing_line_reports_detector_windows():
    lib = WL.load()
    z = (C.c_uint32 * 11)()
    buf = C.create_string_buffer(256)
    n = lib.dpvh_timing_line(z, z, z, 60, 60, 10000, buf, 200)
    line = buf.value.decode()
    assert n == len(line) and line.endswith(" dw=0/0/0")


def test_driver_size_rule_keeps_a_small_back_seat_face_out(small):
    """The driver (IOD about 75 px) is tracked, then leaves the view and only a much smaller face (IOD 30 px, elsewhere in
    the frame: a back-seat passenger) remains. The acquisition windows find it but the driver-size rule drops it while
    the driver's size is remembered (60 s); after that it is acquired. C and Python agree frame by frame."""
    frames = E.frames_of_sequence(SEQ, 6, 40)
    first = D.locate_face(frames[0][1])
    big = [(n, D.render_mount(rgb, first["centre"], first["iod"], 75.0, (0.5, 0.5))[0]) for n, rgb in frames]
    seq = big + small[:8]
    dts = [70.0] * len(seq)
    dts[len(big) + 3] = 61000.0                # the memory runs out after the 4th passenger-only frame
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    # the orientation search (3 s without a face, not in the Python twin) is moved past the test's 61 s gap
    we2 = E.we2_run(seq, lens, yuv_fast=0, acq=1, dt_ms=dts, orient_search_ms=10 ** 8)
    fe = FR.FrontEnd(E.IntNets(), mode="zoom", W=E.W, H=E.H)
    t, faces_c, faces_p = 0.0, [], []
    for (_, rgb), r, dt in zip(seq, we2, dts):
        o = fe.step(D.decoded_rgb(D.i420(rgb)), int(round(t)))
        t += dt
        faces_c.append(bool(r["frame"].flags & E.L.FF_FACE))
        faces_p.append(o is not None)
    print(faces_c, we2[-1]["acq"])
    assert faces_c == faces_p
    assert all(faces_c[:len(big)])
    assert not any(faces_c[len(big):len(big) + 4])          # the small face is refused while the driver is remembered
    assert any(faces_c[len(big) + 4:])                      # and acquired once the memory has run out
    assert fe.rejected > 0


@pytest.mark.parametrize("iod", [30.0, 45.0, 60.0])
def test_refresh_frame_runs_one_detector_and_keeps_a_small_face(iod):
    """Refresh fix: with a tracked face every frame runs exactly one detector (the face window, or once a second the full
    letterbox instead of it), and a refresh frame does not drop the small face, also when the letterbox misses it (IOD 30:
    the full frame never finds that face, test_t10_front_end_never_finds_a_mount_size_face): the track carries over that
    frame on the landmarks' own ROI."""
    frames = E.frames_of_sequence(SEQ, 30, 40)
    first = D.locate_face(frames[0][1])
    seq = [(n, D.render_mount(rgb, first["centre"], first["iod"], iod, (0.28, 0.32))[0]) for n, rgb in frames]
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    we2 = E.we2_run(seq, lens, yuv_fast=0, acq=1, dt_ms=DT_MS)
    prev = dict(run_full=0, run_face=0, run_tile=0, run_last=0)
    window_frames, refresh, refresh_kept = 0, 0, 0
    in_window = False
    for i, r in enumerate(we2):
        d = {k: r["acq"][k] - prev[k] for k in prev}
        prev = r["acq"]
        tracked_before = i > 0 and we2[i - 1]["frame"].flags & E.L.FF_FACE
        if not tracked_before:
            in_window = False
            continue
        assert sum(kinds(d)) == 1, (iod, i, d)
        face = bool(r["frame"].flags & E.L.FF_FACE)
        if d["run_face"]:
            window_frames += 1
            in_window = True
        elif d["run_full"] and in_window:
            refresh += 1                                  # window mode: the full letterbox instead of the window
            refresh_kept += face
    faces = sum(bool(r["frame"].flags & E.L.FF_FACE) for r in we2)
    print({"iod": iod, "frames": len(we2), "faces": faces, "window_frames": window_frames, "refresh_frames": refresh,
           "refresh_kept": refresh_kept})
    assert refresh_kept == refresh                       # never dropped on a refresh frame
    assert faces >= len(we2) - 2
    if iod <= 45.0:
        assert window_frames >= 15 and refresh >= 1      # the small face is in window mode and meets refresh frames
