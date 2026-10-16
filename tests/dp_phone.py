"""An independent Python reference of the DashPal link v2 (docs/BLE_PROTOCOL.md sections 2.2 and 3.3), over the `cryptography`
package and the standard library: the pairing code, its text and link, the phone's side of pairing and sessions (and the
dashcam's derivations, which are the same formulas), and the sealed frames with their replay window.  The tests drive the
firmware's C (ble_auth.c through ctypes, the simulator over its line protocol) with it, and tools/make_auth_vectors.py
writes the shared vectors with it.  Nothing here imports the C."""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass, field

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
LABEL, ONCE = "label", "once"
VERSION = 2
PAIR_REQ, PAIR_FIN, SESSION_REQ, SESSION_FIN = 0x10, 0x11, 0x20, 0x21
REC_PENDING, REC_PAIR_RESP, REC_SESSION_RESP, REC_RESULT = 0x00, 0x90, 0xA0, 0xE0
R = {"R_OK": 0, "R_NOT_NOW": 1, "R_UNKNOWN_PHONE": 2, "R_BUSY": 3, "R_WRONG_PROOF": 4, "R_WRONG_CODE": 5, "R_UNKEYED": 6,
     "R_ID_IN_USE": 7, "R_STORE_FAILED": 8, "R_MTU": 9}
R_NAME = {v: k for k, v in R.items()}
DIR_DP, DIR_PD = 0x01, 0x02
ADD_PHONE = 0x88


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


# ---- the code ---------------------------------------------------------------------------------------
def check_byte(s: bytes, kind: str) -> int:
    return sha256(b"DashPal once v1" if kind == ONCE else b"DashPal code v1", s)[0]


def code_text(s: bytes, kind: str = LABEL, dashes: bool = True) -> str:
    raw = s + bytes([check_byte(s, kind)])
    n = int.from_bytes(raw, "big") << 4                 # 136 bits + 4 zero padding bits = 28 symbols
    chars = "".join(CROCKFORD[(n >> (5 * (27 - i))) & 31] for i in range(28))
    return "-".join(chars[i:i + 4] for i in range(0, 28, 4)) if dashes else chars


def code_parse(text: str) -> tuple[bytes, str] | None:
    """(S, kind) or None: case-insensitive, spaces and '-' ignored, I and L read as 1, O as 0, U refused"""
    sym = []
    for ch in text.upper():
        if ch in " -":
            continue
        ch = {"I": "1", "L": "1", "O": "0"}.get(ch, ch)
        if ch not in CROCKFORD:
            return None
        sym.append(CROCKFORD.index(ch))
    if len(sym) != 28:
        return None
    n = 0
    for v in sym:
        n = n << 5 | v
    if n & 15:
        return None                                      # padding bits
    raw = (n >> 4).to_bytes(17, "big")
    s, c = raw[:16], raw[16]
    if c == check_byte(s, LABEL):
        return s, LABEL
    if c == check_byte(s, ONCE):
        return s, ONCE
    return None


def link_text(domain: str, mac: bytes, s: bytes, kind: str = LABEL) -> str:
    return f"https://{domain}/dashpal#d={mac.hex()}&k={code_text(s, kind, dashes=False)}"


def draw_once(rand) -> bytes:
    """a one-time code whose label and one-time check bytes differ, so its text is only 'once'"""
    while True:
        s = rand(16)
        if check_byte(s, LABEL) != check_byte(s, ONCE) and any(s):
            return s


def label_block(s: bytes) -> bytes:
    """the 24 bytes of eFuse BLOCK_USR_DATA: 'DPK1', S, CRC-32 LE of bytes 0-19"""
    import zlib
    head = b"DPK1" + s
    return head + struct.pack("<I", zlib.crc32(head))


# ---- the derivations ----------------------------------------------------------------------------------
def pair_tag(code: bytes, mac: bytes, nc: bytes, req: bytes) -> bytes:
    return mac16(code, b"DPv2 pair-req", mac, nc, req[2:82])


def prev_proof(k_pair: bytes, mac: bytes, nc: bytes, id_p: bytes) -> bytes:
    return mac16(k_pair, b"DPv2 replace", mac, nc, id_p)


def pair_keys(code: bytes, mac: bytes, nc: bytes, req: bytes, B: bytes, nd: bytes, z: bytes) -> dict:
    t = sha256(b"DPv2 pair", mac, nc, req[2:82], B, nd)
    okm = hkdf(code, z, t, 64)
    k_pair, k_conf = okm[:32], okm[32:]
    return {"T_pair": t, "K_pair": k_pair, "k_conf": k_conf, "proof_d": mac16(k_conf, b"DPv2 dashcam", t),
            "proof_p": mac16(k_conf, b"DPv2 phone", t)}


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


def add_phone(s1: bytes) -> bytes:
    return bytes([ADD_PHONE, 1]) + s1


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
    """a phone's pending pairing: the request it wrote and what it needs to check the answer"""
    req: bytes
    a: bytes
    code: bytes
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
    def pair_req(self, code: bytes, mac: bytes, nc: bytes, prev: tuple[bytes, bytes] | None = None, a: bytes | None = None,
                 np: bytes | None = None, id_p: bytes | None = None) -> Pairing:
        """PAIR_REQ under code for INFO's mac and nc; prev = (prev_id, its K_pair) to replace that record"""
        a = a or self.rand(32)
        np = np or self.rand(16)
        id_p = id_p or self.id_p
        prev_id, pp = bytes(8), bytes(16)
        if prev:
            prev_id, pp = prev[0], prev_proof(prev[1], mac, nc, id_p)
        body = bytes([PAIR_REQ, VERSION]) + id_p + prev_id + pp + x25519_public(a) + np
        req = body + pair_tag(code, mac, nc, body + bytes(16))
        return Pairing(req, a, code, mac, nc, id_p)

    def pair_fin(self, p: Pairing, resp: bytes) -> bytes | None:
        """PAIR_FIN for a PAIR_RESP, or None when its proof does not check (a dashcam without the code)"""
        if len(resp) != 66 or resp[0] != REC_PAIR_RESP or resp[1] != VERSION:
            return None
        B, nd, proof_d = resp[2:34], resp[34:50], resp[50:66]
        k = pair_keys(p.code, p.mac, p.nc, p.req, B, nd, x25519(p.a, B))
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
