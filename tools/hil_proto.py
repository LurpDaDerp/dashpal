#!/usr/bin/env python3
"""PC side of the hardware-in-the-loop replay protocol (firmware: main/hil.c, main/hil_proto.h) and a
Python mock of the device side, so the protocol is testable without the board.

    hil start | hil status | hil stop                       -> {"hil":"start"|"status"|"stop",...}
    hilf <seq> <t_us> <raw|zlib|jpeg> <len> <crc32>[ <chunk>]\\n<payload>
                                                            -> {"hil":"ack",...} | {"hil":"nak",...} (+ {"hil":"ready"})
    per processed frame (the device's back end)             -> {"hil":"r","seq":N,...}

Codecs (payload -> 640 x 480 RGB565, high byte first):
    raw   the frame bytes;   zlib   zlib(filter_sub16(frame)), lossless;   jpeg   baseline JPEG (lossy).

``Link`` owns the serial port (or any object with read / write / in_waiting) and a reader thread
that sorts the device's output: HIL replies go to a queue, result lines / engine frame lines / event
lines / log text are kept in order.  ``HilClient`` sends frames with stop-and-wait acknowledgement,
retries refused frames, falls back to chunked transfer after repeated losses and resumes from the
device's ``next_seq`` when an acknowledgement goes missing.  ``MockDevice`` implements the device
side over an in-memory pipe (``PipePair``), with optional fault injection.
"""

from __future__ import annotations

import json
import queue
import random
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

PROTO_VERSION = 1
W, H = 640, 480
FRAME_BYTES = W * H * 2
MAX_PAYLOAD = FRAME_BYTES + 8192
CODECS = ("raw", "zlib", "jpeg")


# ------------------------------------------------------------------------------------- codecs
def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def filter_sub16(frame: np.ndarray) -> np.ndarray:
    """(H, W, 2) big-endian RGB565 bytes -> the same with each pixel but a row's first replaced by
    (pixel - left neighbour) mod 2^16 (hil_proto.c hil_filter_sub16)."""
    v = frame[..., 0].astype(np.uint32) << 8 | frame[..., 1]
    d = v.copy()
    d[:, 1:] = (v[:, 1:] - v[:, :-1]) & 0xFFFF
    return np.stack([(d >> 8).astype(np.uint8), (d & 0xFF).astype(np.uint8)], axis=-1)


def unfilter_sub16(frame: np.ndarray) -> np.ndarray:
    d = frame[..., 0].astype(np.uint32) << 8 | frame[..., 1]
    v = np.cumsum(d, axis=1, dtype=np.uint64) & 0xFFFF
    return np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1)


def rgb_to_rgb565_be(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (H, W, 2) big-endian RGB565 (truncation: the camera's quantization)."""
    q = img.astype(np.uint16)
    v = ((q[..., 0] & 0xF8) << 8) | ((q[..., 1] & 0xFC) << 3) | (q[..., 2] >> 3)
    return np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1)


def rgb565_be_to_rgb(frame: np.ndarray) -> np.ndarray:
    """(H, W, 2) -> (H, W, 3) uint8 exactly as main/glue/mp_glue.c expands it (no low-bit replication)."""
    hb = frame[..., 0].astype(np.int32)
    lb = frame[..., 1].astype(np.int32)
    return np.stack([hb & 0xF8, ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3), (lb & 0x1F) << 3], axis=-1).astype(np.uint8)


def encode(codec: str, rgb: np.ndarray, jpeg_quality: int = 95, jpeg_444: bool = True, zlib_level: int = 6) -> bytes:
    """The device frame (RGB888 canvas, (H, W, 3) uint8) as a payload.  raw / zlib carry the RGB565
    quantization of rgb; jpeg encodes rgb itself (the device's decoder quantizes to RGB565)."""
    if codec == "raw":
        return rgb_to_rgb565_be(rgb).tobytes()
    if codec == "zlib":
        return zlib.compress(filter_sub16(rgb_to_rgb565_be(rgb)).tobytes(), zlib_level)
    if codec == "jpeg":
        import cv2

        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality), cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                  cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444 if jpeg_444 else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), params)
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes()
    raise ValueError(f"unknown codec {codec!r}")


def decode(codec: str, payload: bytes, width: int = W, height: int = H) -> np.ndarray:
    """payload -> (H, W, 2) big-endian RGB565, as the device decodes it (jpeg: OpenCV's decoder, then
    the camera's truncation - the device's esp_new_jpeg may differ by an LSB; compare img_crc)."""
    if codec == "raw":
        if len(payload) != width * height * 2:
            raise ValueError("raw payload size")
        return np.frombuffer(payload, np.uint8).reshape(height, width, 2).copy()
    if codec == "zlib":
        out = zlib.decompress(payload)
        if len(out) != width * height * 2:
            raise ValueError("zlib payload size")
        return unfilter_sub16(np.frombuffer(out, np.uint8).reshape(height, width, 2))
    if codec == "jpeg":
        import cv2

        img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (height, width):
            raise ValueError("jpeg decode / size")
        return rgb_to_rgb565_be(img[..., ::-1])
    raise ValueError(f"unknown codec {codec!r}")


def header_line(seq: int, t_us: int, codec: str, payload: bytes, chunk: int = 0) -> bytes:
    """The frame header; a leading newline terminates any garbage a previous transfer left behind."""
    tail = f" {chunk}" if chunk else ""
    return f"\nhilf {seq} {t_us} {codec} {len(payload)} {crc32(payload):08x}{tail}\n".encode()


def parse_json_line(raw: bytes) -> dict | None:
    s = raw.strip()
    if not s.startswith(b"{"):
        return None
    try:
        v = json.loads(s.decode("utf-8", "replace"))
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


def decode_landmarks(b64: str, width: int = W, height: int = H) -> np.ndarray:
    """The result line's "lm" -> (478, 3) normalized (x/W, y/H, z/W) float64."""
    import base64

    v = np.frombuffer(base64.b64decode(b64), "<i2").astype(np.float64).reshape(478, 3) / 32.0
    v[:, 0] /= width
    v[:, 1] /= height
    v[:, 2] /= width
    return v


# ------------------------------------------------------------------------------------- the link
class Link:
    """Reader thread over a byte transport: device lines are split and sorted.

    replies   queue of {"hil": start/status/stop/ack/nak/c/ready/error} dicts
    on_result callback for {"hil":"r"} result lines (also kept in ``results`` when keep=True)
    other     engine per-frame lines ({"t":..,"q":..}), {"event":..}, other JSON: ``json_lines``
    text      non-JSON lines (ESP_LOG): ``log_lines`` (the last ``log_keep``)"""

    def __init__(self, transport, on_result: Callable[[dict], None] | None = None, on_line: Callable[[dict], None] | None = None,
                 log_keep: int = 2000, echo_log: bool = False):
        self.tr = transport
        self.replies: queue.Queue = queue.Queue()
        self.on_result = on_result
        self.on_line = on_line
        self.results: list[dict] = []
        self.json_lines: list[dict] = []
        self.log_lines: list[str] = []
        self.log_keep = log_keep
        self.echo_log = echo_log
        self.wlock = threading.Lock()
        self._stop = threading.Event()
        self.rx_bytes = 0
        self._thread = threading.Thread(target=self._run, name="hil-reader", daemon=True)
        self._thread.start()

    def write(self, data: bytes) -> None:
        with self.wlock:
            view = memoryview(data)
            while len(view):
                n = self.tr.write(view[:65536])
                n = len(view[:65536]) if n is None else n
                view = view[n:]

    def flush(self) -> None:
        f = getattr(self.tr, "flush", None)
        if f:
            f()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _dispatch(self, raw: bytes) -> None:
        msg = parse_json_line(raw)
        if msg is None:
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                self.log_lines.append(text)
                if len(self.log_lines) > self.log_keep:
                    del self.log_lines[: len(self.log_lines) - self.log_keep]
                if self.echo_log:
                    print(f"  [device] {text}", flush=True)
            return
        kind = msg.get("hil")
        if kind == "r":
            self.results.append(msg)
            if self.on_result:
                self.on_result(msg)
        elif kind is not None:
            self.replies.put(msg)
        else:
            self.json_lines.append(msg)
            if self.on_line:
                self.on_line(msg)

    def _run(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            try:
                n = getattr(self.tr, "in_waiting", 0) or 1
                chunk = self.tr.read(min(max(n, 1), 65536))
            except Exception:   # port closed under us
                if self._stop.is_set():
                    return
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            self.rx_bytes += len(chunk)
            buf.extend(chunk)
            while True:
                i = buf.find(b"\n")
                if i < 0:
                    if len(buf) > 1 << 20:   # no newline in 1 MB: garbage
                        buf.clear()
                    break
                line = bytes(buf[:i])
                del buf[: i + 1]
                self._dispatch(line)

    def drain_replies(self) -> None:
        while True:
            try:
                self.replies.get_nowait()
            except queue.Empty:
                return

    def wait_reply(self, kinds: tuple[str, ...], timeout: float, pred: Callable[[dict], bool] | None = None) -> dict | None:
        """The next reply whose "hil" is in kinds (and pred holds); others are dropped."""
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return None
            try:
                msg = self.replies.get(timeout=left)
            except queue.Empty:
                return None
            if msg.get("hil") in kinds and (pred is None or pred(msg)):
                return msg
            if msg.get("hil") == "error" and "error" not in kinds:
                raise HilError(msg.get("what", "device error"))


class HilError(RuntimeError):
    pass


@dataclass
class SendStats:
    frames: int = 0
    bytes: int = 0
    retries: int = 0
    naks: dict = field(default_factory=dict)
    timeouts: int = 0
    resumes: int = 0
    chunked: bool = False
    t_send: float = 0.0


class HilClient:
    """Frames to the device with acknowledgement, retry and resume."""

    def __init__(self, link: Link, ack_timeout: float = 20.0, max_retries: int = 6, chunk: int = 0, chunk_fallback: int = 3072):
        self.link = link
        self.ack_timeout = ack_timeout
        self.max_retries = max_retries
        self.chunk = chunk
        self.chunk_fallback = chunk_fallback
        self.stats = SendStats(chunked=bool(chunk))
        self.start_info: dict | None = None
        self.acks: dict[int, dict] = {}

    def command(self, line: str, kind: str, timeout: float = 5.0) -> dict:
        self.link.drain_replies()
        self.link.write(f"\n{line}\n".encode())
        r = self.link.wait_reply((kind, "error"), timeout)
        if r is None:
            raise HilError(f"no reply to {line!r} within {timeout} s (is the HIL firmware flashed?)")
        if r.get("hil") == "error":
            raise HilError(f"{line!r}: {r.get('what')}")
        return r

    def start(self) -> dict:
        self.start_info = self.command("hil start", "start", 8.0)
        return self.start_info

    def status(self) -> dict:
        return self.command("hil status", "status")

    def stop(self) -> dict:
        return self.command("hil stop", "stop", 8.0)

    def _transfer(self, seq: int, t_us: int, codec: str, payload: bytes) -> dict | None:
        """One attempt: the ack / nak, or None (no reply)."""
        chunk = self.chunk
        self.link.drain_replies()
        self.link.write(header_line(seq, t_us, codec, payload, chunk))
        if not chunk:
            self.link.write(payload)
        else:
            for off in range(0, len(payload), chunk):
                self.link.write(payload[off: off + chunk])
                if off + chunk < len(payload):
                    r = self.link.wait_reply(("c", "nak"), 5.0, lambda m: m.get("seq") == seq)
                    if r is None or r.get("hil") == "nak":
                        return r
        self.link.flush()
        return self.link.wait_reply(("ack", "nak"), self.ack_timeout, lambda m: m.get("seq") == seq or m.get("hil") == "nak")

    def send(self, seq: int, t_us: int, codec: str, payload: bytes) -> dict:
        """Deliver frame seq; returns its ack.  Raises HilError when the device keeps refusing."""
        if len(payload) > MAX_PAYLOAD:
            raise HilError(f"frame {seq}: payload {len(payload)} bytes > {MAX_PAYLOAD}")
        losses = 0
        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            r = self._transfer(seq, t_us, codec, payload)
            if r is not None and r.get("hil") == "ack":
                self.stats.frames += 0 if r.get("dup") else 1
                self.stats.bytes += len(payload)
                self.stats.t_send += time.monotonic() - t0
                self.acks[seq] = r
                return r
            self.stats.retries += 1
            if r is None:
                # no reply: the ack may be lost (resume from the device's next_seq) or the device is wedged
                self.stats.timeouts += 1
                st = self.status()
                nxt = int(st.get("next_seq", -1))
                if nxt == seq + 1:
                    self.stats.resumes += 1
                    ack = {"hil": "ack", "seq": seq, "resumed": 1}
                    self.acks[seq] = ack
                    self.stats.frames += 1
                    return ack
                if not st.get("active"):
                    raise HilError("the device left replay mode (rebooted?)")
                losses += 1
            else:
                why = r.get("why", "?")
                self.stats.naks[why] = self.stats.naks.get(why, 0) + 1
                self.link.wait_reply(("ready",), 3.0)   # the device discards the rest, then says so
                if why in ("timeout", "crc"):
                    losses += 1
                elif why == "seq":
                    nxt = int(r.get("next_seq", -1))
                    if nxt == seq + 1:   # it already has this one
                        self.stats.resumes += 1
                        return {"hil": "ack", "seq": seq, "resumed": 1}
                    raise HilError(f"frame {seq}: the device expects seq {nxt}")
                elif why in ("inactive", "time", "size", "header", "codec"):
                    raise HilError(f"frame {seq}: refused ({why}): {r}")
                elif why == "busy":
                    raise HilError("the device does not consume replay frames: is the HIL hook in main.cpp (HIL_INTEGRATION.md)?")
            if losses >= 2 and not self.chunk and self.chunk_fallback:
                self.chunk = self.chunk_fallback   # bytes lost in a burst: stop-and-wait per chunk from now on
                self.stats.chunked = True
        raise HilError(f"frame {seq}: no acknowledgement after {self.max_retries + 1} attempts")


# ------------------------------------------------------------------------------------- in-memory transport
class _Pipe:
    def __init__(self):
        self.buf = bytearray()
        self.cv = threading.Condition()
        self.closed = False

    def put(self, data: bytes) -> None:
        with self.cv:
            self.buf.extend(data)
            self.cv.notify_all()

    def get(self, n: int, timeout: float | None) -> bytes:
        end = None if timeout is None else time.monotonic() + timeout
        with self.cv:
            while not self.buf and not self.closed:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return b""
                self.cv.wait(left)
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

    def available(self) -> int:
        with self.cv:
            return len(self.buf)


class PipeEnd:
    """One end of an in-memory serial line (pyserial-like: write / read / in_waiting / timeout)."""

    def __init__(self, rx: _Pipe, tx: _Pipe, timeout: float = 0.05):
        self.rx, self.tx, self.timeout = rx, tx, timeout

    def write(self, data) -> int:
        self.tx.put(bytes(data))
        return len(data)

    def read(self, n: int = 1) -> bytes:
        return self.rx.get(n, self.timeout)

    @property
    def in_waiting(self) -> int:
        return self.rx.available()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        with self.rx.cv:
            self.rx.closed = True
            self.rx.cv.notify_all()


def pipe_pair(timeout: float = 0.05) -> tuple[PipeEnd, PipeEnd]:
    a, b = _Pipe(), _Pipe()
    return PipeEnd(a, b, timeout), PipeEnd(b, a, timeout)


# ------------------------------------------------------------------------------------- the mock device
@dataclass
class Faults:
    """Fault injection for MockDevice (probabilities per frame transfer)."""
    drop_bytes: float = 0.0       # lose a run of payload bytes (the driver's ring overflowing)
    corrupt: float = 0.0          # flip one payload byte
    lose_ack: float = 0.0         # the ack line never reaches the PC
    ring_bytes: int = 0           # >0: payload bytes beyond this many in one unacknowledged burst are lost
    seed: int = 1


def fake_processor(frame: np.ndarray, info: dict) -> dict:
    """A stand-in for the firmware's pipeline + back end: deterministic values from the frame."""
    luma = float(rgb565_be_to_rgb(frame[::8, ::8]).mean())
    return {"face": 1, "pres": 0.9, "trk": 0 if info["first"] else 1, "det": int(info["first"]), "q": "TRACKING", "mode": "VALID",
            "gaze_ran": 1, "gv": [0.0, 0.0, 1.0], "g": [0.0, 0.0], "head": [0.0, 0.0, 0.0], "hrel": [0.0, 0.0], "rel": [0.0, 0.0],
            "zone": "ROAD_CENTRE", "cat": 0, "cal": "NONE", "calp": 0.0, "cen": [None, None], "r": None, "warm": 1, "open": 1.0,
            "closed": 0, "closure": 0.0, "perclos": 0.0, "fat": [0.0, 0, 0], "glance": 0.0, "vats": 0.0, "buf": 0.0, "sound": "none",
            "chime": 0, "crit": 0, "ev": [], "evt": [], "luma": luma, "sharp": 0.0,
            "ms": {"det": 0.0, "crop": 0.0, "face": 0.0, "eye": 0.0, "gaze": 0.0, "core": 0.0, "rx": info["rx_ms"], "dec": info["dec_ms"]}}


class MockDevice:
    """The device side of the protocol in Python (main/hil.c + the pipeline / back-end hand-off):
    a console thread parses lines and payloads into a one-frame slot, a pipeline thread takes frames
    from the slot and emits one result line each via ``processor(frame_rgb565, info) -> dict``."""

    def __init__(self, port: PipeEnd, processor: Callable[[np.ndarray, dict], dict] = fake_processor, faults: Faults | None = None,
                 process_s: float = 0.0, rx_gap_s: float = 0.3, drain_gap_s: float = 0.05):
        self.port = port
        self.processor = processor
        self.f = faults or Faults()
        self.rng = random.Random(self.f.seed)
        self.process_s = process_s
        self.rx_gap_s = rx_gap_s
        self.drain_gap_s = drain_gap_s
        self.active = False
        self.next_seq = 0
        self.last_t_us = -1
        self.have_frame = False
        self.first_pending = True
        self.slot: tuple[np.ndarray, dict] | None = None
        self.slot_cv = threading.Condition()
        self.stats = {"accepted": 0, "taken": 0, "reported": 0, "naks": 0, "dups": 0, "timeouts": 0, "crc_errors": 0}
        self.engine_resets = 0
        self.received: list[tuple[int, int, int]] = []   # (seq, t_us, img_crc) accepted
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._rx = bytearray()
        self._threads = [threading.Thread(target=self._console, daemon=True, name="mock-console"),
                         threading.Thread(target=self._pipeline, daemon=True, name="mock-pipeline")]
        for t in self._threads:
            t.start()

    def close(self) -> None:
        self._stop.set()
        with self.slot_cv:
            self.slot_cv.notify_all()

    # -- io
    def _out(self, obj: dict) -> None:
        with self._lock:
            self.port.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())

    def _read_some(self, timeout: float) -> bytes:
        if self._rx:
            out = bytes(self._rx)
            self._rx.clear()
            return out
        end = time.monotonic() + timeout
        while not self._stop.is_set():
            d = self.port.read(65536)
            if d:
                return d
            if time.monotonic() >= end:
                return b""
        return b""

    def _read_line(self) -> bytes | None:
        line = bytearray()
        while not self._stop.is_set():
            d = self._read_some(0.1)
            if not d:
                continue
            i = d.find(b"\n")
            if i < 0:
                line.extend(d)
                continue
            line.extend(d[:i])
            self._rx[:0] = d[i + 1:]
            return bytes(line)
        return None

    def _read_payload(self, n: int, chunk: int, seq: int) -> bytes | None:
        out = bytearray()
        next_ack = chunk if chunk else None
        burst = 0
        while len(out) < n:
            d = self._read_some(self.rx_gap_s)
            if not d:
                return None   # a gap longer than rx_gap_s before the payload was complete
            if len(out) + len(d) > n:   # the rest is the next line
                self._rx[:0] = d[n - len(out):]
                d = d[: n - len(out)]
            if self.f.ring_bytes and not chunk:
                keep = max(0, self.f.ring_bytes - burst)
                burst += len(d)
                if len(d) > keep:
                    d = d[:keep]   # the ring overflowed: bytes lost
            out.extend(d)
            if chunk and next_ack is not None and len(out) >= next_ack and len(out) < n:
                self._out({"hil": "c", "seq": seq, "off": len(out)})
                next_ack += chunk
        return bytes(out)

    def _drain(self) -> None:
        self._rx.clear()
        while self.port.read(65536) or self._wait_quiet():
            pass

    def _wait_quiet(self) -> bool:
        end = time.monotonic() + self.drain_gap_s
        while time.monotonic() < end:
            if self.port.in_waiting:
                return True
            time.sleep(0.005)
        return False

    def _nak(self, seq: int, why: str, got: int = 0) -> None:
        self.stats["naks"] += 1
        self._out({"hil": "nak", "seq": seq, "why": why, "got": got, "next_seq": self.next_seq})

    def _resync(self) -> None:
        self._drain()
        self._out({"hil": "ready", "next_seq": self.next_seq})

    # -- the console task
    def _console(self) -> None:
        while not self._stop.is_set():
            raw = self._read_line()
            if raw is None:
                return
            line = raw.decode("ascii", "replace").strip()
            if not line:
                continue
            if line.startswith("hilf"):
                self._frame(line)
            elif line in ("hil start", "hil start "):
                with self.slot_cv:
                    self.slot = None
                self.active, self.next_seq, self.have_frame, self.first_pending = True, 0, False, True
                self.stats = {k: 0 for k in self.stats}
                self._out({"hil": "start", "ok": 1, "version": PROTO_VERSION, "w": W, "h": H, "max_payload": MAX_PAYLOAD,
                           "codecs": list(CODECS), "crc": "mock", "next_seq": 0, "psram_free": 4 << 20})
            elif line == "hil status":
                self._out({"hil": "status", "active": int(self.active), "next_seq": self.next_seq,
                           "slot": "ready" if self.slot else "empty", **{k: self.stats[k] for k in ("accepted", "taken", "reported", "naks", "dups")},
                           "last_t_us": self.last_t_us if self.have_frame else -1})
            elif line == "hil stop":
                was = self.active
                self.active = False
                with self.slot_cv:
                    self.slot = None
                    self.slot_cv.notify_all()
                self._out({"hil": "stop", "ok": 1, "was_active": int(was), **self.stats})
            else:
                self._out({"error": "unknown command", "line": line[:60]})

    def _frame(self, line: str) -> None:
        parts = line.split()
        try:
            seq, t_us, codec, n, crc = int(parts[1]), int(parts[2]), parts[3], int(parts[4]), int(parts[5], 16)
            chunk = int(parts[6]) if len(parts) > 6 else 0
            if codec not in CODECS or len(parts) > 7 or seq < 0 or t_us < 0 or n < 0:
                raise ValueError
        except (ValueError, IndexError):
            self._nak(0, "header")
            self._resync()
            return
        dup = self.have_frame and seq + 1 == self.next_seq
        why = None
        if not self.active:
            why = "inactive"
        elif n == 0 or n > MAX_PAYLOAD:
            why = "size"
        elif not dup and seq != self.next_seq:
            why = "seq"
        elif not dup and self.have_frame and t_us <= self.last_t_us:
            why = "time"
        if why:
            self._nak(seq, why)
            self._read_payload(n, chunk, seq) if n <= MAX_PAYLOAD else None
            self._resync()
            return
        t0 = time.monotonic()
        payload = self._read_payload(n, chunk, seq)
        if payload is not None and self.f.drop_bytes and self.rng.random() < self.f.drop_bytes:
            time.sleep(self.rx_gap_s)   # 64 bytes lost on the way: the device waits for bytes that never come
            payload = None
        if payload is None or len(payload) < n:
            self.stats["timeouts"] += 1
            self._nak(seq, "timeout", 0 if payload is None else len(payload))
            self._resync()
            return
        t1 = time.monotonic()
        if self.f.corrupt and self.rng.random() < self.f.corrupt:
            b = bytearray(payload)
            b[self.rng.randrange(len(b))] ^= 0x40
            payload = bytes(b)
        if crc32(payload) != crc:
            self.stats["crc_errors"] += 1
            self._nak(seq, "crc", n)
            self._resync()
            return
        if dup:
            self.stats["dups"] += 1
            self._out({"hil": "ack", "seq": seq, "dup": 1, "next_seq": self.next_seq})
            return
        with self.slot_cv:
            end = time.monotonic() + 15.0
            while self.slot is not None and self.active and time.monotonic() < end:
                self.slot_cv.wait(0.05)
            if not self.active or self.slot is not None:
                self._nak(seq, "inactive" if not self.active else "busy", n)
                self._resync()
                return
        t2 = time.monotonic()
        try:
            frame = decode(codec, payload)
        except Exception:
            self._nak(seq, "decode", n)
            self._resync()
            return
        t3 = time.monotonic()
        img_crc = crc32(frame.tobytes())
        info = {"seq": seq, "t": t_us * 1e-6, "first": int(self.first_pending), "rx_ms": (t1 - t0) * 1e3, "dec_ms": (t3 - t2) * 1e3}
        with self.slot_cv:
            self.slot = (frame, info)
            self.slot_cv.notify_all()
        self.first_pending = False
        self.have_frame = True
        self.last_t_us = t_us
        self.next_seq = seq + 1
        self.stats["accepted"] += 1
        self.received.append((seq, t_us, img_crc))
        if self.f.lose_ack and self.rng.random() < self.f.lose_ack:
            return
        self._out({"hil": "ack", "seq": seq, "t_us": t_us, "rx_us": int((t1 - t0) * 1e6), "dec_us": int((t3 - t2) * 1e6),
                   "wait_us": int((t2 - t1) * 1e6), "img_crc": f"{img_crc:08x}"})

    # -- the pipeline + back end
    def _pipeline(self) -> None:
        while not self._stop.is_set():
            with self.slot_cv:
                while self.slot is None and not self._stop.is_set():
                    self.slot_cv.wait(0.1)
                if self._stop.is_set():
                    return
                frame, info = self.slot
                self.slot = None
                self.stats["taken"] += 1
                self.slot_cv.notify_all()
            if info["first"]:
                self.engine_resets += 1
            if self.process_s:
                time.sleep(self.process_s)
            res = self.processor(frame, info)
            out = {"hil": "r", "seq": info["seq"], "t": round(info["t"], 3)}
            out.update(res)
            self.stats["reported"] += 1
            self._out(out)
