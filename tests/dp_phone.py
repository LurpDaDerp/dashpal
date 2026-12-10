"""An independent Python reference of the DashPal link v3 (docs/BLE_PROTOCOL.md sections 2.2, 3.3 and 3.4), over the
`cryptography` package and the standard library: the phone's side of one-tap pairing and of sessions (and the dashcam's
derivations, which are the same formulas), the sealed frames with their replay window, the setup frames, and the aiming
stream's VIEW records (chunker, reassembly, the simulator's stand-in JPEG).  The tests drive the firmware's C (ble_auth.c
through ctypes, the simulator over its line protocol) with it, and tools/make_auth_vectors.py writes the shared vectors
with it.  Nothing here imports the C."""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass, field

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

VERSION = 2                       # the AUTH records' layout byte (and the seal's AAD prefix)
PAIR_FIN, SESSION_REQ, SESSION_FIN = 0x11, 0x20, 0x21
REC_PENDING, REC_PAIR_RESP, REC_SESSION_RESP, REC_RESULT = 0x00, 0x90, 0xA0, 0xE0
DIR_DP, DIR_PD = 0x01, 0x02


# ---- primitives --------------------------------------------------------------------------------------
def sha256(*parts: bytes) -> bytes:
    return hashlib.sha256(b"".join(parts)).digest()


def mac16(key: bytes, *parts: bytes) -> bytes:
    return hmac.new(key, b"".join(parts), hashlib.sha256).digest()[:16]


def hkdf(salt: bytes, ikm: bytes, info: bytes, n: int) -> bytes:
    return HKDF(hashes.SHA256(), n, salt, info).derive(ikm)


def x25519_public(priv: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(priv).public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def x25519(priv: bytes, peer: bytes) -> bytes:
    """the shared secret; raises ValueError for an all-zero result (a low-order point), as the firmware refuses it"""
    return X25519PrivateKey.from_private_bytes(priv).exchange(X25519PublicKey.from_public_bytes(peer))


# ---- the derivations ----------------------------------------------------------------------------------
def bid(k_pair: bytes, mac: bytes, nc: bytes) -> bytes:
    return hmac.new(k_pair, b"DPv2 id" + mac + nc, hashlib.sha256).digest()[:8]


def session_keys(k_pair: bytes, mac: bytes, id_p: bytes, np: bytes, nd: bytes) -> dict:
    t = sha256(b"DPv2 session", mac, id_p, np, nd)
    okm = hkdf(np + nd, k_pair, t, 48)
    k_conf = okm[32:48]
    return {"T_s": t, "k_dp": okm[:16], "k_pd": okm[16:32], "k_conf": k_conf, "proof_d": mac16(k_conf, b"DPv2 dashcam", t),
            "proof_p": mac16(k_conf, b"DPv2 phone", t)}


def seal(key: bytes, direction: int, ctr: int, frame: bytes) -> bytes:
    nonce = bytes([direction]) + bytes(7) + struct.pack("<I", ctr)
    return struct.pack("<I", ctr) + AESGCM(key).encrypt(nonce, frame, bytes([VERSION, direction]))


def open_sealed(key: bytes, direction: int, wire: bytes) -> tuple[int, bytes] | None:
    if len(wire) < 22:
        return None
    ctr = struct.unpack_from("<I", wire)[0]
    nonce = bytes([direction]) + bytes(7) + wire[:4]
    try:
        return ctr, AESGCM(key).decrypt(nonce, wire[4:], bytes([VERSION, direction]))
    except Exception:
        return None


def result_record(code: int) -> bytes:
    return bytes([REC_RESULT, VERSION, code])


# ---- link v3: one-tap pairing (PAIR_OPEN), the setup frames, the aiming stream ---------------------------
PAIR_OPEN = 0x12
PAIR_OPEN_LEN = 82
R3 = {"R_OK": 0, "R_NOT_NOW": 1, "R_UNKNOWN_PHONE": 2, "R_BUSY": 3, "R_WRONG_PROOF": 4, "R_ID_IN_USE": 7, "R_STORE_FAILED": 8,
      "R_MTU": 9, "R_BAD_KEY": 10, "R_EXPIRED": 11}
R3_NAME = {v: k for k, v in R3.items()}
DIR_VIEW = 0x03
VIEW_HDR = 8                      # [kind][ver][frame][rsv][total u16][offset u16]
VIEW_KIND_JPEG = 0x01             # a whole JPEG
VIEW_KIND_COMPACT = 0x02          # a compact picture: the JPEG without its header; total / offset count the body (section 3.4)
VIEW_MAX_JPEG = 6144
VIEW_HDR_MAX = 1024               # a header longer than this goes whole
# the TX frames link v3 adds (docs/BLE_PROTOCOL.md section 3): name -> (type, fields)
V3_FRAMES = {
    "AIM": (0x0A, [("seq", "u8"), ("score", "u8"), ("hint", "u8"), ("flags", "u8"), ("iod", "u8"), ("yaw", "i8"), ("pitch", "i8")]),
    "VIEW_STATE": (0x0B, [("on", "u8"), ("reason", "u8"), ("left_s", "u16")]),
    "SETUP_RESULT": (0x0C, [("op", "u8"), ("code", "u8"), ("bond_count", "u8")]),
}
_FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I"}


def frame_v3(name: str, **fields) -> bytes:
    """[type][1] + the fields of one of V3_FRAMES, little-endian"""
    t, spec = V3_FRAMES[name]
    return bytes([t, 1]) + b"".join(struct.pack("<" + _FMT[k], fields[f]) for f, k in spec)


def replace_proof(k_pair_prev: bytes, mac: bytes, nc: bytes, id_p: bytes, prev_id: bytes, A: bytes, np: bytes) -> bytes:
    """prev_proof of a PAIR_OPEN: HMAC(K_pair of prev_id, "DPv3 replace" || mac || Nc || id_p || prev_id || A || Np)[0..16], the rest
    of the request in its order, so the proof is good for that one request only (a relay cannot carry it to its own key pair)"""
    return mac16(k_pair_prev, b"DPv3 replace", mac, nc, id_p, prev_id, A, np)


def open_keys(mac: bytes, nc: bytes, open_: bytes, B: bytes, nd: bytes, z: bytes) -> dict:
    """the v3 derivation: T_pair over PAIR_OPEN[2..82], HKDF salted with Nc || Nd, the key-confirmation proofs"""
    t = sha256(b"DPv3 pair", mac, nc, open_[2:82], B, nd)
    okm = hkdf(nc + nd, z, t, 64)
    k_pair, k_conf = okm[:32], okm[32:]
    return {"T_pair": t, "K_pair": k_pair, "k_conf": k_conf, "proof_d": mac16(k_conf, b"DPv3 dashcam", t),
            "proof_p": mac16(k_conf, b"DPv3 phone", t)}


def jpeg_gen(n: int, frame: int) -> bytes:
    """the simulator's stand-in JPEG of n bytes (n >= 4): ff d8, (i*31 + frame*7) & 0xff for i = 2 .. n-3, ff d9"""
    return b"\xff\xd8" + bytes((i * 31 + frame * 7) & 0xFF for i in range(2, n - 2)) + b"\xff\xd9"


def jpeg_header(n: int, seed: int) -> bytes:
    """the simulator's VIEWJ header of n bytes (16-4096): ff d8, a quantisation-table segment ff db of length n - 14 whose
    bytes are (seed*13 + i*7 + 1) & 0xff, a start-of-scan segment ff da 00 08 01 01 00 00 3f 00"""
    dqt = n - 14
    return (b"\xff\xd8\xff\xdb" + struct.pack(">H", dqt) + bytes((seed * 13 + i * 7 + 1) & 0xFF for i in range(dqt - 2)) +
            bytes.fromhex("ffda000801010000" "3f00"))


def jpeg_gen_h(n: int, frame: int, hdr_len: int, seed: int = 0) -> bytes:
    """the simulator's VIEWJ stand-in: jpeg_gen(n, frame) with its first hdr_len bytes a parseable header (jpeg_header)"""
    return jpeg_header(hdr_len, seed) + jpeg_gen(n, frame)[hdr_len:]


def jpeg_header_len(jpeg: bytes) -> int:
    """H of section 3.4: from ff d8, segments ff xx len_hi len_lo ... up to and including the ff da segment (its 2-byte length
    gives its end); 0 when it does not parse, is longer than VIEW_HDR_MAX, or leaves no body byte"""
    if len(jpeg) < 4 or jpeg[:2] != b"\xff\xd8":
        return 0
    p = 2
    while p + 4 <= len(jpeg):
        m = jpeg[p + 1]
        if jpeg[p] != 0xFF or m in (0xFF, 0x00, 0x01) or 0xD0 <= m <= 0xD9:
            return 0
        seg = jpeg[p + 2] << 8 | jpeg[p + 3]
        if seg < 2:
            return 0
        p += 2 + seg
        if p > VIEW_HDR_MAX:
            return 0
        if m == 0xDA:
            return p if p < len(jpeg) else 0
    return 0


def view_data_max(mtu: int) -> int:
    """the image bytes in one VIEW notification: MTU - 3 (ATT) - 20 (counter and tag) - 8 (header)"""
    return mtu - 3 - 20 - VIEW_HDR


VIEW_ORIENT_KNOWN = 0x80   # byte 3: 0x80 | k (the quarter turns the picture was made at), 0 unknown


def view_record(frame: int, total: int, offset: int, data: bytes, orient: int = 0, kind: int = VIEW_KIND_JPEG) -> bytes:
    return bytes([kind, 1, frame, orient]) + struct.pack("<HH", total, offset) + data


def view_records(jpeg: bytes, frame: int, mtu: int, orient: int = 0, compact: bool = False) -> list[bytes]:
    """one image as VIEW records, in offset order, each as long as the MTU allows; orient: byte 3 of every record;
    compact: kind 2, the body after the header (jpeg_header_len) only"""
    step = view_data_max(mtu)
    if compact:
        body = jpeg[jpeg_header_len(jpeg):]
        return [view_record(frame, len(body), o, body[o:o + step], orient, VIEW_KIND_COMPACT) for o in range(0, len(body), step)]
    return [view_record(frame, len(jpeg), o, jpeg[o:o + step], orient) for o in range(0, len(jpeg), step)]


class ViewAssembler:
    """the phone's reassembly (docs/BLE_PROTOCOL.md section 3.4): up to 2 frames open, chunks in offset order; a complete
    or given-up frame is acknowledged once; a frame number among the last 128 completed is ignored; start() before
    asking for a stream that is not on (each stream numbers its frames from 1 again).  compact (a phone that asked with
    COMMAND 10 arg 3): kind 2 records too, each completed one shown behind the header of the last whole image completed in
    this stream (none: acknowledged and dropped, counted in no_header); a phone that did not ask ignores kind 2."""

    def __init__(self, compact: bool = True) -> None:
        self.compact = compact
        self.slots: dict[int, dict] = {}
        self.done: list[int] = []
        self.acks: list[int] = []
        self.images: list[tuple[int, bytes]] = []
        self.kinds: list[int] = []         # the kind each image of images arrived as
        self.header: bytes | None = None   # the first H bytes of the last whole image completed in this stream
        self.no_header = 0
        self.seq = 0

    def start(self) -> None:
        """a new stream: the completed frames and the header forgotten, the open images dropped unacknowledged"""
        self.slots.clear()
        self.done.clear()
        self.header = None

    def _give_up(self, f: int) -> None:
        self.slots.pop(f, None)
        self.acks.append(f)

    def put(self, rec: bytes) -> None:
        kinds = (VIEW_KIND_JPEG, VIEW_KIND_COMPACT) if self.compact else (VIEW_KIND_JPEG,)
        if len(rec) < VIEW_HDR or rec[0] not in kinds or rec[1] != 1:
            return
        kind, f, total, off = rec[0], rec[2], *struct.unpack_from("<HH", rec, 4)
        data = rec[VIEW_HDR:]
        if f == 0 or f in self.done[-128:]:
            return
        s = self.slots.get(f)
        if s is None:
            if len(self.slots) >= 2:
                self._give_up(min(self.slots, key=lambda k: self.slots[k]["order"]))
            s = self.slots[f] = {"total": total, "next": 0, "buf": bytearray(), "order": self.seq, "kind": kind}
            self.seq += 1
        if off != s["next"] or off + len(data) > total or total > VIEW_MAX_JPEG or total != s["total"] or kind != s["kind"]:
            self._give_up(f)
            return
        s["buf"] += data
        s["next"] += len(data)
        if s["next"] == total:
            self.slots.pop(f)
            self.done.append(f)
            self.acks.append(f)
            img = bytes(s["buf"])
            if kind == VIEW_KIND_JPEG:
                h = jpeg_header_len(img)
                self.header = img[:h] if h else None
            elif self.header is None:
                self.no_header += 1        # acknowledged, dropped
                return
            else:
                img = self.header + img
            self.images.append((f, img))
            self.kinds.append(kind)


# ---- the phone --------------------------------------------------------------------------------------
@dataclass
class ReplayWindow:
    """the receiver's 64-frame window: newer than the highest, or up to 63 behind it and not seen"""
    hi: int | None = None
    seen: set = field(default_factory=set)

    def accept(self, ctr: int) -> bool:
        if self.hi is None or ctr > self.hi:
            self.hi = ctr
            self.seen = {c for c in self.seen if c > ctr - 64} | {ctr}
            return True
        if self.hi - ctr > 63 or ctr in self.seen:
            return False
        self.seen.add(ctr)
        return True


class Sealer:
    """one session's keys on the phone: seal toward the dashcam (k_pd, dir 2), open from it (k_dp, dir 1)"""

    def __init__(self, k_dp: bytes, k_pd: bytes) -> None:
        self.k_dp, self.k_pd, self.tx, self.win = k_dp, k_pd, 0, ReplayWindow()
        self.view_win = ReplayWindow()     # the VIEW direction (3) has a replay window of its own

    def open_view(self, wire: bytes) -> bytes | str:
        """a VIEW notification (dir 3 under k_dp): the record, "bad" or "replay" """
        got = open_sealed(self.k_dp, DIR_VIEW, wire)
        if got is None:
            return "bad"
        ctr, rec = got
        return rec if self.view_win.accept(ctr) else "replay"

    def seal(self, frame: bytes) -> bytes:
        w = seal(self.k_pd, DIR_PD, self.tx, frame)
        self.tx += 1
        return w

    def open(self, wire: bytes) -> bytes | str:
        got = open_sealed(self.k_dp, DIR_DP, wire)
        if got is None:
            return "bad"
        ctr, frame = got
        return frame if self.win.accept(ctr) else "replay"


@dataclass
class Pairing:
    """a phone's pending pairing: the PAIR_OPEN it wrote and what it needs to check the answer (unused: always b"")"""
    req: bytes
    a: bytes
    unused: bytes
    mac: bytes
    nc: bytes
    id_p: bytes


class Phone:
    """the phone's side; rand(n) -> bytes supplies every random value (seeded in tests)"""

    def __init__(self, rand, id_p: bytes | None = None) -> None:
        self.rand = rand
        self.id_p = id_p or rand(8)
        self.k_pair: bytes | None = None
        self.sealer: Sealer | None = None

    # pairing
    def pair_open(self, mac: bytes, nc: bytes, prev: tuple[bytes, bytes] | None = None, a: bytes | None = None,
                  np: bytes | None = None, id_p: bytes | None = None) -> Pairing:
        """PAIR_OPEN for INFO's mac and nc (no code); prev = (prev_id, its K_pair) to replace that record"""
        a = a or self.rand(32)
        np = np or self.rand(16)
        id_p = id_p or self.id_p
        A = x25519_public(a)
        prev_id, pp = bytes(8), bytes(16)
        if prev:
            prev_id, pp = prev[0], replace_proof(prev[1], mac, nc, id_p, prev[0], A, np)
        req = bytes([PAIR_OPEN, VERSION]) + id_p + prev_id + pp + A + np
        return Pairing(req, a, b"", mac, nc, id_p)

    def open_fin(self, p: Pairing, resp: bytes) -> bytes | None:
        """PAIR_FIN for the PAIR_RESP to a PAIR_OPEN, or None when its key confirmation does not check"""
        if len(resp) != 66 or resp[0] != REC_PAIR_RESP or resp[1] != VERSION:
            return None
        B, nd, proof_d = resp[2:34], resp[34:50], resp[50:66]
        k = open_keys(p.mac, p.nc, p.req, B, nd, x25519(p.a, B))
        if not hmac.compare_digest(k["proof_d"], proof_d):
            return None
        self.k_pair, self.id_p = k["K_pair"], p.id_p
        return bytes([PAIR_FIN, VERSION]) + k["proof_p"]

    # sessions
    def session_req(self, mac: bytes, nc: bytes, np: bytes | None = None) -> tuple[bytes, bytes]:
        np = np or self.rand(16)
        return bytes([SESSION_REQ, VERSION]) + bid(self.k_pair, mac, nc) + np, np

    def session_fin(self, mac: bytes, np: bytes, resp: bytes) -> tuple[bytes, dict] | None:
        if len(resp) != 34 or resp[0] != REC_SESSION_RESP or resp[1] != VERSION:
            return None
        nd, proof_d = resp[2:18], resp[18:34]
        k = session_keys(self.k_pair, mac, self.id_p, np, nd)
        if not hmac.compare_digest(k["proof_d"], proof_d):
            return None
        return bytes([SESSION_FIN, VERSION]) + k["proof_p"], k

    def up(self, keys: dict) -> Sealer:
        self.sealer = Sealer(keys["k_dp"], keys["k_pd"])
        return self.sealer


def parse_info(raw: bytes) -> dict:
    return {"ver": raw[0], "proto_min": raw[1], "proto_max": raw[2], "fw": (raw[3], raw[4]), "mac": raw[5:11], "peer_bonded": raw[11],
            "bond_count": raw[12], "flags": raw[13], "nc": raw[14:30] if len(raw) >= 30 else None}
