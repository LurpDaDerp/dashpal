"""ctypes binding of the dashpal_vision host harness (firmware/we2/app/dashpal_vision/host/dpv_host.c) for the T6 tests.

The shared object (build_we2app/libdpv_host.so) holds the WE2 application core exactly as it runs on the board (control
handling, link I/O, pipeline glue, aiming picture, health, stall watchdog) on top of mpgraph and dp_link. The test plays
the platform: it sets the clock, feeds I420 camera frames and UART bytes, runs the networks (LiteRT) in a callback and
drains the transmit queue, which it decodes with dms/dp_link.py.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes as C  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from dms import dp_link as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware" / "we2" / "app" / "dashpal_vision"
# DPV_HOST_BUILD: build and load the host library in another folder (never rebuild a library devpath jobs use in place)
BUILD = Path(os.environ["DPV_HOST_BUILD"]).resolve() if os.environ.get("DPV_HOST_BUILD") else ROOT / "build_we2app"
SO = BUILD / "libdpv_host.so"

T_F32, T_I8, T_I16 = 0, 1, 2
NET_DET, NET_LMK, NET_GAZE_A, NET_GAZE_B = 0, 1, 2, 3
GZ_RATE_AUTO, GZ_RATE_EVERY, GZ_RATE_HALF = 0, 1, 2
GZ_WHY = ["ok", "off", "rule_a", "rule_b", "rule_c", "rule_d", "no_ray", "skipped", "net", "clipped"]
ST_NAMES = ["wait", "det", "crop", "lmk", "meas", "gaze_a", "matmul", "gaze_b", "tx", "jpeg", "period"]
GAZE_STATE = ["every_frame", "runs", "skipped", "rate_switches", "frames", "present", "ran", "valid", "why", "n_rest", "n_gaze",
              "ew_rest_us", "ew_gaze_us", "no_gain_switches", "hold_frames", "hold_reprobes", "skip_max_us"]
Q4X, Q10X = 0, 1
# face clipping gate (dpv_clip.h): dpvh_clip_state / dpvh_clipu_* order; why bits
CLIP_STATE = ["frames", "n_gaze", "n_head", "n_lid", "n_shrink", "n_iris", "resets", "gaze_on", "head_on", "lid_on", "shrink_on",
              "hold_n", "gaze", "head", "lid", "iris", "why", "eye_skipped"]
CLIP_WHY_GAZE, CLIP_WHY_LID, CLIP_WHY_HEAD, CLIP_WHY_SHRINK, CLIP_WHY_IRIS = 1, 2, 4, 8, 16

STATE_FIELDS = ["running", "control_seen", "view_rate", "view_state", "orient_k", "orient_locked", "has_roi", "controls",
                "acks", "frames_processed", "frames_dropped", "err_state", "camera_on", "camera_run_calls",
                "camera_restarts", "releases", "pictures", "skipped_big", "enc_errors", "wdt_feed", "rx_packets",
                "rx_err_crc", "rx_skipped", "tx_dropped", "stall_restarts", "orient_switches", "qtable_used", "view_stops",
                "n_det", "n_lmk", "net_errors", "rx_err_timeout"]

ERR = {"CAM_INIT": 1 << 0, "CAM_STALL": 1 << 1, "CAM_DMA": 1 << 2, "NPU_INIT": 1 << 3, "NPU_INVOKE": 1 << 4, "MODEL": 1 << 5,
       "MODEL_HASH": 1 << 6, "ARENA": 1 << 7, "JPEG": 1 << 8, "TX_FULL": 1 << 9, "RX_OVERFLOW": 1 << 10,
       "CAM_RESTART": 1 << 11, "TEMP": 1 << 12, "GAZE_OFF": 1 << 13, "LINK_RX": 1 << 14, "WDT_RESET": 1 << 15,
       "RX_REARM": 1 << 16, "RESET_RUNNING": 1 << 17, "NPU_FAULT": 1 << 18}

INVOKE_CB = C.CFUNCTYPE(C.c_int, C.c_int)
JPEG_CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_uint8), C.c_int, C.c_int, C.c_int, C.POINTER(C.c_uint8), C.c_uint32,
                      C.POINTER(C.c_uint32))


def build() -> None:
    subprocess.run(["make", "-s", "-C", str(APP / "host"), "lib", f"OUT={BUILD}"], check=True)


_lib = None


def load():
    global _lib
    if _lib is not None:
        return _lib
    build()
    lib = C.CDLL(str(SO))
    u8p = C.POINTER(C.c_uint8)
    lib.dpvh_reset.argtypes = [C.c_uint64, C.c_int]
    lib.dpvh_set_time.argtypes = [C.c_uint64]
    lib.dpvh_set_invoke.argtypes = [INVOKE_CB]
    lib.dpvh_set_jpeg.argtypes = [JPEG_CB]
    lib.dpvh_set_temp_ok.argtypes = [C.c_int]
    lib.dpvh_use_stage.argtypes = [C.c_int]
    lib.dpvh_net_io.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_int32), C.c_float, C.c_int32,
                                C.c_void_p, C.c_uint32, C.c_char_p]
    lib.dpvh_check_nets.restype = C.c_uint32
    lib.dpvh_frame_i420.argtypes = [u8p, C.c_int, C.c_int, C.c_uint32, C.c_int]
    lib.dpvh_poll.restype = C.c_int
    lib.dpvh_rx.argtypes = [u8p, C.c_int]
    lib.dpvh_tx_take.argtypes = [u8p, C.c_uint32]
    lib.dpvh_tx_take.restype = C.c_uint32
    lib.dpvh_tx_count.restype = C.c_uint32
    lib.dpvh_memory_contains.argtypes = [u8p, C.c_int]
    lib.dpvh_state.argtypes = [C.POINTER(C.c_uint32), C.c_int]
    lib.dpvh_lens.argtypes = [C.POINTER(C.c_float)]
    lib.dpvh_landmarks.argtypes = [C.POINTER(C.c_float)]
    lib.dpvh_sha256.argtypes = [u8p, C.c_uint32, u8p]
    lib.dpvh_orient_times.argtypes = [C.c_uint32, C.c_uint32]
    lib.dpvh_orient_flags.argtypes = [C.c_int, C.c_int]
    lib.dpvh_set_wdt_reset_allowed.argtypes = [C.c_int]
    lib.dpvh_set_restart_rc.argtypes = [C.c_int]
    lib.dpvh_clock_cycles.argtypes = [C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32]
    lib.dpvh_clock_cycles.restype = C.c_uint64
    lib.dpvh_wiped.argtypes = [C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
    lib.dpvh_const.argtypes = [C.c_int]
    lib.dpvh_const.restype = C.c_uint32
    f32p, i16p, u32p = C.POINTER(C.c_float), C.POINTER(C.c_int16), C.POINTER(C.c_uint32)
    lib.dpvh_gaze_init.restype = C.c_int
    lib.dpvh_gaze_rate.argtypes = [C.c_int, C.c_uint32]
    lib.dpvh_gaze_state.argtypes = [u32p, C.c_int]
    lib.dpvh_gaze_last.argtypes = [f32p] * 6
    lib.dpvh_gaze_run.argtypes = [f32p, C.c_int, C.c_int, f32p, u32p, f32p]
    lib.dpvh_gz_features.argtypes = [f32p, C.c_int, C.c_int, f32p]
    lib.dpvh_gz_gather.argtypes = [f32p, f32p, f32p]
    lib.dpvh_gz_quantize16.argtypes = [f32p, C.c_int, C.c_float, C.c_int32, i16p]
    lib.dpvh_gz_dequant16.argtypes = [C.c_int16, C.c_float, C.c_int32]
    lib.dpvh_gz_dequant16.restype = C.c_float
    lib.dpvh_gz_rot6d.argtypes = [f32p, f32p]
    lib.dpvh_gz_post.argtypes = [f32p, f32p, f32p, f32p]
    lib.dpvh_ray_to_cam.argtypes = [f32p, f32p, f32p]
    lib.dpvh_mpg_tokens.argtypes = [f32p, C.c_int, C.c_int, f32p]
    lib.dpvh_gz_tables.argtypes = [C.POINTER(C.c_int32)]
    lib.dpvh_det_every_frame.argtypes = [C.c_int, C.c_uint32]
    lib.dpvh_release_before_lmk.argtypes = [C.c_int]
    lib.dpvh_releases.restype = C.c_uint32
    lib.dpvh_stage_stats.argtypes = [C.c_int, u32p, C.c_int]
    lib.dpvh_timing_line.argtypes = [u32p, u32p, u32p, C.c_uint32, C.c_uint32, C.c_uint32, C.c_char_p, C.c_int]
    lib.dpvh_net_cpu_us.argtypes = [C.c_int, C.c_uint32]
    lib.dpvh_acq_enable.argtypes = [C.c_int]
    lib.dpvh_acq_state.argtypes = [u32p, C.c_int]
    lib.dpvh_acq_tiles.argtypes = [C.c_int, C.c_int, f32p, C.c_int]
    lib.dpvh_acq_face_window.argtypes = [f32p, C.c_int, C.c_int, f32p]
    lib.dpvh_roi.argtypes = [f32p]
    lib.dpvh_lm_mode.argtypes = [C.c_int]
    lib.dpvh_lm_mode.restype = C.c_int
    lib.dpvh_release_early.argtypes = [C.c_int]
    lib.dpvh_eye_last.argtypes = [u8p, f32p, u8p, f32p, u32p]
    lib.dpvh_eye_warp.argtypes = [u8p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_double), u8p]
    lib.dpvh_eye_warp.restype = C.c_uint32
    if hasattr(lib, "dpvh_clip_cfg"):   # face clipping gate (libraries built before it have none: pinned twins)
        lib.dpvh_clip_cfg.argtypes = [C.c_int, C.c_int]
        lib.dpvh_clip_state.argtypes = [u32p, C.c_int, f32p]
        lib.dpvh_clipu_init.argtypes = [f32p]
        lib.dpvh_clipu_cfg.argtypes = [f32p]
        lib.dpvh_clipu_step.argtypes = [f32p, C.c_int, u32p, C.c_int, f32p]
        lib.dpvh_clipu_frame.argtypes = [f32p, u32p, C.c_int, f32p]
        lib.dpvh_clip_box.argtypes = [f32p, C.c_int, f32p]
        lib.dpvh_clip_overhang.argtypes = [f32p, f32p]
    _lib = lib
    return lib


def u8ptr(a: np.ndarray):
    return a.ctypes.data_as(C.POINTER(C.c_uint8))


FAKE_HDR = 600   # bytes before the entropy-coded data of the stand-in JPEG (SOI, an APP0 with the size and table, SOS)


def fake_jpeg(grey: np.ndarray, q: int, size4x: int | None = None, size10x: int | None = None) -> bytes:
    """A stand-in JPEG file: SOI, an APP0 segment with the picture size and quantisation table (padded so the header is
    FAKE_HDR bytes), an SOS segment, picture bytes as the entropy-coded data, EOI. Its length is chosen by the test (size4x /
    size10x) to exercise the 4X body rule (body = length - FAKE_HDR) and the 6144-byte limit; the bytes depend on the
    picture. Below FAKE_HDR + 12 bytes there is no SOS (the firmware then takes the whole file as the body)."""
    h, w = grey.shape
    n = size4x if q == Q4X else size10x
    if n is None:
        n = 1000 if q == Q4X else 900
    pix = grey.reshape(-1).tobytes()
    if n >= FAKE_HDR + 12:
        app = bytes([w >> 8, w & 255, h >> 8, h & 255, q])
        app += bytes(FAKE_HDR - 14 - 2 - len(app))
        head = b"\xFF\xD8\xFF\xE0" + (len(app) + 2).to_bytes(2, "big") + app + b"\xFF\xDA\x00\x08\x01\x01\x00\x00\x3F\x00"
        assert len(head) == FAKE_HDR
        reps = (n // max(len(pix), 1)) + 1
        return head + (pix * reps)[: n - FAKE_HDR - 2] + b"\xFF\xD9"
    body = bytes([0xFF, 0xD8, 0xFF, 0xE0, w >> 8, w & 255, h >> 8, h & 255, q])
    reps = (n // max(len(pix), 1)) + 1
    data = (body + (pix * reps))[: max(n - 2, len(body))] + b"\xFF\xD9"
    return data[:n] if n >= 11 else data


class Sim:
    """One simulated WE2 running the dashpal_vision core."""

    def __init__(self, t0_us: int = 1_000_000, jpeg: bool = True, size4x: int | None = None, size10x: int | None = None):
        self.lib = load()
        self.t_us = t0_us
        self.lib.dpvh_reset(t0_us, 1 if jpeg else 0)
        self.size4x, self.size10x = size4x, size10x
        self.jpeg_calls: list[tuple[int, int, int]] = []
        self.jpegs: list[bytes] = []
        self.greys: list[np.ndarray] = []   # the grey pictures handed to the encoder
        self.jpeg_fail = False
        self.dec = L.StreamDecoder()
        self.seq = 0
        self._keep = []
        self.nets: dict[int, object] = {}

        self.jpeg_delay_ms = 0.0                                       # host clock advance per encode (timing tests)

        def _jpeg(grey_p, w, h, q, out_p, cap, len_p):
            if self.jpeg_delay_ms:
                self.advance(self.jpeg_delay_ms)
            if self.jpeg_fail:
                return -1
            grey = np.ctypeslib.as_array(grey_p, shape=(h * w,)).reshape(h, w).copy()
            self.greys.append(grey)
            data = fake_jpeg(grey, q, self.size4x, self.size10x)
            self.jpeg_calls.append((w, h, q))
            if len(data) > cap:
                return -1
            C.memmove(out_p, data, len(data))
            len_p[0] = len(data)
            self.jpegs.append(data)
            return 0

        def _invoke(net_id):
            fn = self.nets.get(net_id)
            return fn() if fn else -1

        self._jpeg_cb = JPEG_CB(_jpeg)
        self._invoke_cb = INVOKE_CB(_invoke)
        self.lib.dpvh_set_jpeg(self._jpeg_cb)
        self.lib.dpvh_set_invoke(self._invoke_cb)

    # ---- clock ----
    def advance(self, ms: float) -> None:
        self.t_us += int(round(ms * 1000))
        self.lib.dpvh_set_time(self.t_us)

    # ---- link ----
    def send(self, msg) -> int:
        seq = self.seq & 255
        self.rx(L.encode(msg, seq))
        self.seq += 1
        return seq

    def rx(self, data: bytes) -> None:
        a = np.frombuffer(bytes(data), np.uint8).copy()
        if len(a):
            self.lib.dpvh_rx(u8ptr(a), len(a))

    def poll(self) -> int:
        return self.lib.dpvh_poll()

    def take(self) -> list:
        """Drain the transmit queue; returns decoded (type, seq, message) tuples."""
        buf = np.zeros(1 << 20, np.uint8)
        n = self.lib.dpvh_tx_take(u8ptr(buf), len(buf))
        out = []
        for pkt in self.dec.feed(buf[:n].tobytes()):
            out.append((pkt.type, pkt.seq, L.decode(pkt)))
        return out

    def state(self) -> dict:
        v = (C.c_uint32 * 64)()
        n = self.lib.dpvh_state(v, 64)
        return dict(zip(STATE_FIELDS, list(v)[:n]))

    def lens(self) -> list[float]:
        v = (C.c_float * 6)()
        self.lib.dpvh_lens(v)
        return list(v)

    def landmarks(self) -> np.ndarray:
        v = np.zeros(478 * 3, np.float32)
        self.lib.dpvh_landmarks(v.ctypes.data_as(C.POINTER(C.c_float)))
        return v.reshape(478, 3)

    def memory_contains(self, needle: bytes) -> bool:
        a = np.frombuffer(needle, np.uint8).copy()
        return bool(self.lib.dpvh_memory_contains(u8ptr(a), len(a)))

    # ---- networks ----
    def set_net(self, net_id: int, inputs: list[dict], outputs: list[dict], fn) -> None:
        """inputs/outputs: dicts with array (numpy, owned by the caller), type, scale, zp, name. fn() runs the model from the
        input arrays into the output arrays (in place) and returns 0."""
        for is_out, lst in ((0, inputs), (1, outputs)):
            for i, t in enumerate(lst):
                arr = t["array"]
                dims = (C.c_int32 * 4)(*(list(arr.shape) + [0] * (4 - arr.ndim)))
                self.lib.dpvh_net_io(net_id, is_out, i, t["type"], arr.ndim, dims, float(t.get("scale", 0.0)),
                                     int(t.get("zp", 0)), arr.ctypes.data_as(C.c_void_p), arr.nbytes,
                                     (t.get("name") or "").encode())
                self._keep.append(arr)
        self.nets[net_id] = fn

    def check_nets(self) -> int:
        return self.lib.dpvh_check_nets()

    def start(self) -> None:
        self.lib.dpvh_start()

    def frame(self, i420: np.ndarray, w: int, h: int, frame_id: int, yuv_fast: int = 1) -> None:
        a = np.ascontiguousarray(i420, np.uint8)
        self.lib.dpvh_frame_i420(u8ptr(a), w, h, frame_id, yuv_fast)

    def const(self, which: int) -> int:
        return self.lib.dpvh_const(which)

    # ---- gaze stage and timing (track T10) ----
    def acq_state(self) -> dict:
        v = (C.c_uint32 * 16)()
        n = self.lib.dpvh_acq_state(v, 16)
        keys = ["run_full", "run_face", "run_tile", "run_last", "tile_i", "have_last", "have_full", "has_roi", "n_tiles"]
        return dict(zip(keys, list(v)[:n]))

    def roi(self) -> list[float]:
        o = (C.c_float * 5)()
        self.lib.dpvh_roi(o)
        return list(o)

    def gaze_init(self) -> int:
        return self.lib.dpvh_gaze_init()

    def gaze_state(self) -> dict:
        v = (C.c_uint32 * 32)()
        n = self.lib.dpvh_gaze_state(v, 32)
        return dict(zip(GAZE_STATE, list(v)[:n]))

    def clip_state(self) -> dict:
        """The pipeline's face clipping gate (dpv_clip.h): counters, hysteresis state, the last frame's decision (CLIP_STATE)
        and o (overhang L, R, T, B), size, held."""
        v, f = (C.c_uint32 * 32)(), (C.c_float * 8)()
        n = self.lib.dpvh_clip_state(v, 32, f)
        d = dict(zip(CLIP_STATE, list(v)[:n]))
        d.update(o=list(f)[:4], size=f[4], held=f[5])
        return d

    def stage_stats(self, which: int = 0) -> dict:
        v = (C.c_uint32 * 64)()
        n = self.lib.dpvh_stage_stats(which, v, 64)
        a = list(v)[:n]
        k = len(ST_NAMES)
        return dict(sum=dict(zip(ST_NAMES, a[:k])), max=dict(zip(ST_NAMES, a[k:2 * k])), n=dict(zip(ST_NAMES, a[2 * k:3 * k])),
                    frames=a[3 * k], gaze_ran=a[3 * k + 1], det_runs=a[3 * k + 2:3 * k + 6])

    def wiped(self) -> tuple[int, int]:
        """(wipe-hook calls, calls that saw a non-zero byte)."""
        a, b = C.c_uint32(), C.c_uint32()
        self.lib.dpvh_wiped(C.byref(a), C.byref(b))
        return a.value, b.value


def i420_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Planar I420 (Y, U, V), BT.601 full range, 2 x 2 box chroma, as one contiguous buffer."""
    from tests.mpgraph_ref import rgb_to_i420_full
    y, u, v = rgb_to_i420_full(rgb)
    return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)])


def grey_i420(w: int = 640, h: int = 480, value: int = 90) -> np.ndarray:
    y = np.full((h, w), value, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    y = ((xx // 40 + yy // 40) % 2 * 60 + value).astype(np.uint8)   # a checkerboard so pictures are not constant
    uv = np.full((h // 2) * (w // 2), 128, np.uint8)
    return np.concatenate([y.reshape(-1), uv, uv])
