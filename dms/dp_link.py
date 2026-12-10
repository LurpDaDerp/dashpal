"""Python twin of the WE2 <-> XIAO link codec (firmware/common/dp_link/dp_link.c), version 1.

Contract: docs/rewrite/ARCHITECTURE.md section 6. Wire format: docs/LINK_PROTOCOL.md. Standard library only.

Wire packet (the contract calls it a frame; "packet" here so it is not confused with the FRAME message)::

    A5 5A | ver u8 (=1) | type u8 | seq u8 | len u16 LE (<= 1024) | payload[len] | crc u16 LE

crc is CRC-16/CCITT-FALSE over ver..payload. Every message is packed field by field, little-endian, floats as IEEE-754
binary32. The stream decoder follows the same rules as the C one, byte for byte, including the statistics, and
tests/test_dp_link.py checks that both give the same packets for the same bytes.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import ClassVar, Iterable

VERSION = 1
SYNC0, SYNC1 = 0xA5, 0x5A
HDR_LEN = 7
CRC_LEN = 2
OVERHEAD = HDR_LEN + CRC_LEN
MAX_PAYLOAD = 1024
MAX_PACKET = MAX_PAYLOAD + OVERHEAD

T_HELLO, T_FRAME, T_HEALTH, T_VIEW, T_LOG, T_ACK, T_CONTROL = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x81

E_OK, E_TYPE, E_LEN, E_RANGE, E_OP, E_BUF, E_ORDER = 0, -1, -2, -3, -4, -5, -6

FF_FACE, FF_GAZE, FF_HEAD_R, FF_EYE_OK_R, FF_EYE_OK_L, FF_LID = 0x0001, 0x0002, 0x0004, 0x0008, 0x0010, 0x0020
FF_R_DROWSY, FF_HEAD_PITCH, FF_DET_RAN, FF_IR, FF_GAZE_RAN, FF_MIRRORED = 0x0040, 0x0080, 0x0100, 0x0200, 0x0400, 0x0800

FF_AIM = 0x1000   # a detector-only aiming frame (sent while VIEW runs, CAP_AIM_FAST)
FF_MOTION_SHIFT, FF_MOTION_MASK = 13, 0x6000   # bits 13-14: the scene-motion level 0-3 (outside the driver), valid with FF_MOTION_OK
FF_MOTION_OK = 0x8000   # the scene-motion level of this frame is valid (CAP_MOTION)

CAP_GAZE, CAP_VIEW, CAP_ORIENT, CAP_LENS, CAP_AIM_FAST = 0x1, 0x2, 0x4, 0x8, 0x10
CAP_MOTION = 0x20   # FRAMEs carry the scene-motion level

ACK_OK, ACK_UNKNOWN_OP, ACK_BAD_ARG, ACK_BUSY = 0, 1, 2, 3

OP_RUN, OP_PAUSE, OP_VIEW_START, OP_VIEW_STOP = 1, 2, 3, 4
OP_SET_ORIENT, OP_SET_LENS, OP_RESET_TRACKER, OP_HELLO_REQ = 5, 6, 7, 8
VIEW_RATE_MAX = 30
ORIENT_AUTO = 255
CONTROL_LEN = {OP_RUN: 1, OP_PAUSE: 1, OP_VIEW_START: 2, OP_VIEW_STOP: 1, OP_SET_ORIENT: 2, OP_SET_LENS: 25,
               OP_RESET_TRACKER: 1, OP_HELLO_REQ: 1}

HASH_LEN = 8
VIEW_HDR_LEN = 8
VIEW_CHUNK_MAX = 1000
VIEW_MAX_BYTES = 6144


class DecodeError(ValueError):
    """A payload that does not decode; ``code`` is the C return code (E_TYPE, E_LEN, E_RANGE, E_OP)."""

    def __init__(self, code: int, msg: str = ""):
        super().__init__(msg or f"dp_link decode error {code}")
        self.code = code


# --------------------------------------------------------------------------------------------------------- CRC

def _crc_table() -> list[int]:
    table = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) if c & 0x8000 else (c << 1)
        table.append(c & 0xFFFF)
    return table


_CRC_TABLE = _crc_table()


def crc16(data: bytes | bytearray | memoryview, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no final xor)."""
    t = _CRC_TABLE
    for b in bytes(data):
        crc = ((crc << 8) & 0xFFFF) ^ t[((crc >> 8) ^ b) & 0xFF]
    return crc


# --------------------------------------------------------------------------------------------------------- packets

def encode_packet(ptype: int, seq: int, payload: bytes = b"") -> bytes:
    payload = bytes(payload)
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload {len(payload)} bytes > {MAX_PAYLOAD}")
    for name, v in (("type", ptype), ("seq", seq)):
        if not isinstance(v, int) or not 0 <= v <= 0xFF:
            raise ValueError(f"{name} {v!r} is not 0..255")
    body = struct.pack("<BBBH", VERSION, ptype, seq, len(payload)) + payload
    return bytes((SYNC0, SYNC1)) + body + struct.pack("<H", crc16(body))


@dataclass(frozen=True)
class Packet:
    ver: int
    type: int
    seq: int
    payload: bytes

    def raw(self) -> bytes:
        return encode_packet(self.type, self.seq, self.payload)


class StreamDecoder:
    """Byte-at-a-time decoder. ``push(b)`` then ``poll()`` until it returns None; ``feed(data)`` does exactly that for
    every byte and returns the packets. ``idle()`` fails a half-received candidate after a quiet line (see dp_link.h)."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.head = 0
        self.stats = dict(packets=0, err_ver=0, err_len=0, err_crc=0, err_timeout=0, skipped=0)

    def reset(self) -> None:
        self.buf = bytearray()
        self.head = 0

    @property
    def pending(self) -> int:
        return len(self.buf) - self.head

    def _compact(self) -> None:
        if self.head:
            del self.buf[:self.head]
            self.head = 0

    def push(self, b: int) -> None:
        if len(self.buf) >= MAX_PACKET:
            self._compact()
        if len(self.buf) >= MAX_PACKET:          # only when pushing without polling, as in C
            del self.buf[0]
            self.stats["skipped"] += 1
        self.buf.append(b & 0xFF)

    def _hunt(self) -> int:
        avail = len(self.buf) - self.head
        if avail == 0:
            return 0
        if self.buf[self.head] == SYNC0:
            return avail
        i = self.buf.find(SYNC0, self.head)
        if i < 0:
            self.stats["skipped"] += avail
            self.buf = bytearray()
            self.head = 0
            return 0
        self.stats["skipped"] += i - self.head
        self.head = i
        return len(self.buf) - i

    def poll(self) -> Packet | None:
        st = self.stats
        while True:
            avail = self._hunt()
            if avail < 2:
                return None
            h, b = self.head, self.buf
            if b[h + 1] != SYNC1:
                self.head += 1
                st["skipped"] += 1
                continue
            if avail < 3:
                return None
            if b[h + 2] != VERSION:
                st["err_ver"] += 1
                self.head += 1
                continue
            if avail < HDR_LEN:
                return None
            n = b[h + 5] | (b[h + 6] << 8)
            if n > MAX_PAYLOAD:
                st["err_len"] += 1
                self.head += 1
                continue
            total = n + OVERHEAD
            if avail < total:
                return None
            crc_rx = b[h + HDR_LEN + n] | (b[h + HDR_LEN + n + 1] << 8)
            if crc_rx != crc16(b[h + 2:h + HDR_LEN + n]):
                st["err_crc"] += 1
                self.head += 1
                continue
            pkt = Packet(b[h + 2], b[h + 3], b[h + 4], bytes(b[h + HDR_LEN:h + HDR_LEN + n]))
            self.head += total
            st["packets"] += 1
            if self.head > 4096:
                self._compact()
            return pkt

    def _decidable(self, avail: int) -> bool:
        """True if poll() can accept or fail the candidate at head without more bytes (as rx_decidable in C)."""
        b, h = self.buf, self.head
        if avail < 2:
            return False
        if b[h + 1] != SYNC1:
            return True
        if avail < 3:
            return False
        if b[h + 2] != VERSION:
            return True
        if avail < HDR_LEN:
            return False
        n = b[h + 5] | (b[h + 6] << 8)
        return n > MAX_PAYLOAD or avail >= n + OVERHEAD

    def idle(self) -> None:
        """Quiet-line rule: fail the candidate at head only if it is still incomplete (a complete one is left for
        poll(), so idle() before poll() never loses a packet)."""
        avail = self._hunt()
        if avail > 0 and not self._decidable(avail):
            self.stats["err_timeout"] += 1
            self.head += 1

    def feed(self, data: Iterable[int] | bytes) -> list[Packet]:
        """Same result as push() + poll()-until-None for each byte (the decision for a candidate depends only on its
        own bytes), but appends in bulk for speed."""
        self._compact()
        self.buf.extend(bytes(data))
        out = []
        while (p := self.poll()) is not None:
            out.append(p)
        self._compact()
        return out

    def flush(self) -> list[Packet]:
        """End of stream: call idle() until nothing is pending, collecting what the rescans uncover."""
        out = []
        while self.pending:
            self.idle()
            while (p := self.poll()) is not None:
                out.append(p)
        return out


# --------------------------------------------------------------------------------------------------------- messages
# A layout is a list of (name, struct code, count). Packing goes through it field by field, little-endian.

def _layout_fmt(layout) -> str:
    return "<" + "".join(f"{n}{c}" if n > 1 and c == "s" else c * n for _, c, n in layout)


def layout_table(layout) -> list[tuple[str, int, int, str]]:
    """(name, offset, size, type) rows for docs and tests."""
    sizes = {"B": 1, "b": 1, "H": 2, "I": 4, "Q": 8, "f": 4, "s": 1}
    names = {"B": "u8", "b": "i8", "H": "u16", "I": "u32", "Q": "u64", "f": "f32", "s": "u8"}
    rows, off = [], 0
    for name, code, n in layout:
        size = sizes[code] * n
        typ = names[code] + (f"[{n}]" if n > 1 else "")
        rows.append((name, off, size, typ))
        off += size
    return rows


class _Fixed:
    """Mixin for fixed-length messages described by LAYOUT."""

    TYPE: ClassVar[int]
    LAYOUT: ClassVar[list]

    @classmethod
    def size(cls) -> int:
        return struct.calcsize(_layout_fmt(cls.LAYOUT))

    def pack(self) -> bytes:
        vals = []
        for name, code, n in self.LAYOUT:
            v = getattr(self, name)
            if code == "s":
                v = bytes(v)
                if len(v) != n:
                    raise ValueError(f"{name}: need {n} bytes")
                vals.append(v)
            elif n > 1:
                v = tuple(v)
                if len(v) != n:
                    raise ValueError(f"{name}: need {n} values")
                vals.extend(v)
            else:
                vals.append(v)
        try:
            return struct.pack(_layout_fmt(self.LAYOUT), *vals)
        except (struct.error, OverflowError) as e:      # an integer out of range, or a float beyond float32
            raise ValueError(f"{type(self).__name__}: {e}") from None

    @classmethod
    def unpack(cls, payload: bytes):
        if len(payload) != cls.size():
            raise DecodeError(E_LEN, f"{cls.__name__}: {len(payload)} bytes, need {cls.size()}")
        vals = list(struct.unpack(_layout_fmt(cls.LAYOUT), payload))
        kw, i = {}, 0
        for name, code, n in cls.LAYOUT:
            if code == "s" or n == 1:
                kw[name] = vals[i]
                i += 1
            else:
                kw[name] = tuple(vals[i:i + n])
                i += n
        return cls(**kw)


def _z(n: int):
    return field(default_factory=lambda: (0.0,) * n)


@dataclass
class Hello(_Fixed):
    TYPE: ClassVar[int] = T_HELLO
    LAYOUT: ClassVar[list] = [("fw_major", "B", 1), ("fw_minor", "B", 1), ("fw_patch", "B", 1), ("link_ver", "B", 1),
                              ("hash_det", "s", 8), ("hash_lm", "s", 8), ("hash_gaze", "s", 8),
                              ("img_w", "H", 1), ("img_h", "H", 1), ("caps", "I", 1)]
    fw_major: int = 0
    fw_minor: int = 0
    fw_patch: int = 0
    link_ver: int = VERSION
    hash_det: bytes = bytes(8)
    hash_lm: bytes = bytes(8)
    hash_gaze: bytes = bytes(8)
    img_w: int = 640
    img_h: int = 480
    caps: int = 0


@dataclass
class Frame(_Fixed):
    TYPE: ClassVar[int] = T_FRAME
    LAYOUT: ClassVar[list] = [("frame_id", "I", 1), ("t_cap_us", "Q", 1), ("flags", "H", 1),
                              ("gaze", "f", 3), ("ray", "f", 3), ("head_R", "f", 9), ("lid", "f", 2),
                              ("resid", "f", 1), ("r_drowsy", "f", 1), ("head_pitch_deg", "f", 1),
                              ("face_box", "f", 4), ("eye_px", "f", 2), ("iod_px", "f", 1), ("head_ypr_deg", "f", 3),
                              ("lm_box", "f", 4), ("mar", "f", 1), ("presence", "f", 1), ("det_score", "f", 1),
                              ("face_luma", "B", 1), ("scene_luma", "B", 1), ("orient_k", "B", 1),
                              ("img_w", "H", 1), ("img_h", "H", 1), ("proc_ms", "H", 1)]
    frame_id: int = 0
    t_cap_us: int = 0
    flags: int = 0
    gaze: tuple = _z(3)
    ray: tuple = _z(3)
    head_R: tuple = _z(9)
    lid: tuple = _z(2)
    resid: float = 0.0
    r_drowsy: float = 0.0
    head_pitch_deg: float = 0.0
    face_box: tuple = _z(4)
    eye_px: tuple = _z(2)
    iod_px: float = 0.0
    head_ypr_deg: tuple = _z(3)
    lm_box: tuple = _z(4)
    mar: float = 0.0
    presence: float = 0.0
    det_score: float = 0.0
    face_luma: int = 0
    scene_luma: int = 0
    orient_k: int = 0
    img_w: int = 640
    img_h: int = 480
    proc_ms: int = 0


@dataclass
class Health(_Fixed):
    TYPE: ClassVar[int] = T_HEALTH
    LAYOUT: ClassVar[list] = [("temp_c", "b", 1), ("fps_x10", "H", 1), ("t_det_x10", "H", 1), ("t_lm_x10", "H", 1),
                              ("t_gaze_x10", "H", 1), ("frames_dropped", "I", 1), ("err_flags", "I", 1),
                              ("orient_k", "B", 1), ("orient_locked", "B", 1), ("uptime_s", "I", 1)]
    temp_c: int = 0
    fps_x10: int = 0
    t_det_x10: int = 0
    t_lm_x10: int = 0
    t_gaze_x10: int = 0
    frames_dropped: int = 0
    err_flags: int = 0
    orient_k: int = 0
    orient_locked: int = 0
    uptime_s: int = 0


@dataclass
class Ack(_Fixed):
    TYPE: ClassVar[int] = T_ACK
    LAYOUT: ClassVar[list] = [("ack_seq", "B", 1), ("status", "B", 1)]
    ack_seq: int = 0
    status: int = ACK_OK


@dataclass
class View:
    TYPE: ClassVar[int] = T_VIEW
    LAYOUT: ClassVar[list] = [("pic_id", "H", 1), ("chunk", "B", 1), ("nchunks", "B", 1), ("frame_id", "I", 1)]
    pic_id: int = 0
    chunk: int = 0
    nchunks: int = 1
    frame_id: int = 0
    data: bytes = b""

    @staticmethod
    def _ok(chunk: int, nchunks: int, n: int) -> bool:
        return nchunks >= 1 and chunk < nchunks and 1 <= n <= VIEW_CHUNK_MAX

    def pack(self) -> bytes:
        if not self._ok(self.chunk, self.nchunks, len(self.data)):
            raise ValueError("VIEW: bad chunk fields")
        try:
            return struct.pack("<HBBI", self.pic_id, self.chunk, self.nchunks, self.frame_id) + bytes(self.data)
        except struct.error as e:
            raise ValueError(f"VIEW: {e}") from None

    @classmethod
    def unpack(cls, payload: bytes) -> "View":
        if not VIEW_HDR_LEN + 1 <= len(payload) <= VIEW_HDR_LEN + VIEW_CHUNK_MAX:
            raise DecodeError(E_LEN, f"VIEW: {len(payload)} bytes")
        pic_id, chunk, nchunks, frame_id = struct.unpack_from("<HBBI", payload)
        v = cls(pic_id, chunk, nchunks, frame_id, bytes(payload[VIEW_HDR_LEN:]))
        if not cls._ok(chunk, nchunks, len(v.data)):
            raise DecodeError(E_RANGE, "VIEW: chunk out of range")
        return v


@dataclass
class Log:
    TYPE: ClassVar[int] = T_LOG
    text: bytes = b""

    def pack(self) -> bytes:
        t = self.text.encode() if isinstance(self.text, str) else bytes(self.text)
        if len(t) > MAX_PAYLOAD:
            raise ValueError("LOG: over 1024 bytes")
        return t

    @classmethod
    def unpack(cls, payload: bytes) -> "Log":
        if len(payload) > MAX_PAYLOAD:
            raise DecodeError(E_LEN)
        return cls(bytes(payload))


def _f32(x: float) -> float:
    """x as the float32 a C sender would hold: rounded to float32, +-inf beyond the float32 range."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _finite32(x: float) -> bool:
    return math.isfinite(_f32(x))


@dataclass
class Control:
    TYPE: ClassVar[int] = T_CONTROL
    op: int = OP_RUN
    view_rate: int = 0                   # VIEW_START only
    orient_k: int = 0                    # SET_ORIENT only
    lens: tuple = (0.0,) * 6             # SET_LENS only: fx, fy, cx, cy, k1, k2

    def _args_ok(self) -> bool:
        if self.op == OP_VIEW_START:
            return 1 <= self.view_rate <= VIEW_RATE_MAX
        if self.op == OP_SET_ORIENT:
            return 0 <= self.orient_k <= 3 or self.orient_k == ORIENT_AUTO
        if self.op == OP_SET_LENS:
            if len(self.lens) != 6:
                return False
            lens = [_f32(v) for v in self.lens]                  # the rules apply to the float32 values on the wire
            return all(math.isfinite(v) for v in lens) and lens[0] > 0 and lens[1] > 0
        return True

    def pack(self) -> bytes:
        if self.op not in CONTROL_LEN:
            raise ValueError(f"CONTROL: unknown op {self.op}")
        if not self._args_ok():
            raise ValueError("CONTROL: bad argument")
        if self.op == OP_VIEW_START:
            return struct.pack("<BB", self.op, self.view_rate)
        if self.op == OP_SET_ORIENT:
            return struct.pack("<BB", self.op, self.orient_k)
        if self.op == OP_SET_LENS:
            return struct.pack("<B6f", self.op, *(_f32(v) for v in self.lens))
        return struct.pack("<B", self.op)

    @classmethod
    def unpack(cls, payload: bytes) -> "Control":
        if len(payload) < 1:
            raise DecodeError(E_LEN)
        op = payload[0]
        if op not in CONTROL_LEN:
            raise DecodeError(E_OP, f"CONTROL: unknown op {op}")
        if len(payload) != CONTROL_LEN[op]:
            raise DecodeError(E_LEN)
        c = cls(op)
        if op == OP_VIEW_START:
            c.view_rate = payload[1]
        elif op == OP_SET_ORIENT:
            c.orient_k = payload[1]
        elif op == OP_SET_LENS:
            c.lens = struct.unpack_from("<6f", payload, 1)
        if not c._args_ok():
            raise DecodeError(E_RANGE)
        return c


def control_ack_status(code: int) -> int:
    return ACK_OK if code == E_OK else ACK_UNKNOWN_OP if code == E_OP else ACK_BAD_ARG


MESSAGES = {cls.TYPE: cls for cls in (Hello, Frame, Health, View, Log, Ack, Control)}


def encode(msg, seq: int) -> bytes:
    return encode_packet(msg.TYPE, seq, msg.pack())


def decode(pkt: Packet):
    """Decode a packet's payload into its message; raises DecodeError (E_TYPE for an unknown type)."""
    cls = MESSAGES.get(pkt.type)
    if cls is None:
        raise DecodeError(E_TYPE, f"unknown type 0x{pkt.type:02x}")
    return cls.unpack(pkt.payload)


# --------------------------------------------------------------------------------------------------------- VIEW

def view_nchunks(n: int) -> int:
    return 0 if n <= 0 or n > VIEW_MAX_BYTES else (n + VIEW_CHUNK_MAX - 1) // VIEW_CHUNK_MAX


def view_chunks(jpeg: bytes, pic_id: int, frame_id: int) -> list[View]:
    n = view_nchunks(len(jpeg))
    if n == 0:
        raise ValueError("picture must be 1..6144 bytes")
    return [View(pic_id, i, n, frame_id, bytes(jpeg[i * VIEW_CHUNK_MAX:(i + 1) * VIEW_CHUNK_MAX])) for i in range(n)]


class ViewReassembler:
    """Same rules as dp_view_rx_t: push() returns 1 (picture complete, see .picture), 0 (taken) or a negative code."""

    def __init__(self) -> None:
        self.buf = bytearray(VIEW_MAX_BYTES)
        self.len = 0
        self.pic_id = self.frame_id = self.nchunks = self.next_chunk = self.state = 0
        self.completed = self.dropped = 0

    def _wipe(self, n: int) -> None:
        self.buf[:n] = bytes(n)

    def _drop(self) -> None:
        self._wipe(self.len)
        self.len = self.state = self.next_chunk = 0
        self.dropped += 1

    def reset(self) -> None:
        self._wipe(VIEW_MAX_BYTES)
        self.len = self.pic_id = self.frame_id = self.nchunks = self.next_chunk = self.state = 0

    def release(self) -> None:
        self._wipe(self.len)
        self.len = self.state = self.next_chunk = 0

    @property
    def picture(self) -> tuple[bytes, int, int] | None:
        """(data, frame_id, pic_id) of a complete picture, else None."""
        return (bytes(self.buf[:self.len]), self.frame_id, self.pic_id) if self.state == 2 else None

    def push(self, c: View) -> int:
        if self.state == 2:
            self.release()
        if not View._ok(c.chunk, c.nchunks, len(c.data)):
            self._drop()
            return E_RANGE
        if c.chunk == 0:
            if self.state == 1:
                self._drop()
            self.state, self.pic_id, self.nchunks, self.frame_id = 1, c.pic_id, c.nchunks, c.frame_id
            self.len = self.next_chunk = 0
        elif (self.state != 1 or c.pic_id != self.pic_id or c.nchunks != self.nchunks or c.frame_id != self.frame_id
              or c.chunk != self.next_chunk):
            self._drop()
            return E_ORDER
        if self.len + len(c.data) > VIEW_MAX_BYTES:
            self._drop()
            return E_RANGE
        self.buf[self.len:self.len + len(c.data)] = c.data
        self.len += len(c.data)
        self.next_chunk += 1
        if self.next_chunk == self.nchunks:
            self.state = 2
            self.completed += 1
            return 1
        return 0

