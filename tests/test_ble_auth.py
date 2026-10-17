"""The link v3 authentication core (firmware/xiao_esp32s3_sense/main/ble_auth.c with ble_link.c, docs/BLE_PROTOCOL.md sections
2.2 and 3.3) on the host through ctypes, driven by the independent Python phone of tests/dp_phone.py: every derivation against
the reference, the records blob, INFO, the PAIR_OPEN checks in their order (a malformed write changes nothing; checks 2-6
change only the read value; an accepted request redraws Nc), the claim's fixed 15 s and its 4 requests, PAIR_FIN holding the
phone provisionally (nothing persisted), sessions under the provisional record, the commit (eviction, a proven prev_id, an
unproven one, R_STORE_FAILED) and the undo (cancel, its reopen, the link ended 1 s later), sessions and re-handshakes, a
PAIR_OPEN on an authenticated link, sealed frames (counters, replay window, 32 bad seals) and VIEW records in direction 3,
the deadlines, the worker's generation check and precomputed pairs, forgetting, the shared v3 vectors, and a randomized
property run.  Skipped without the cryptography package or the mbedTLS tree."""

from __future__ import annotations

import ctypes
import json
import random
import unittest
from pathlib import Path

from tests.ble_host_build import build

try:
    from tests import dp_phone as dp
except ImportError:   # pragma: no cover - the cryptography package is a dev extra
    dp = None

U8, U16, U32 = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32
P = ctypes.c_void_p
RAND = ctypes.CFUNCTYPE(None, P, ctypes.POINTER(U8), ctypes.c_size_t)
SAVE = ctypes.CFUNCTYPE(ctypes.c_int, P, ctypes.POINTER(U8), ctypes.c_size_t)
POST = ctypes.CFUNCTYPE(ctypes.c_int, P, P)
NOTIFY = ctypes.CFUNCTYPE(None, P, ctypes.c_int, U16, ctypes.POINTER(U8))
LINKCB = ctypes.CFUNCTYPE(None, P, ctypes.c_int, U16, ctypes.c_int)

MAC = bytes.fromhex("f412fa0c9e01")
R = dict(dp.R3) if dp else {}
R_NAME = dict(dp.R3_NAME) if dp else {}
TERM = {0: "auth", 1: "seal", 2: "proof", 3: "key", 4: "claim", 5: "forget", 6: "replaced"}
ST = ["none", "pair_computing", "pair_wait_fin", "session_wait", "up", "up_rekey"]
E_BAD, E_REPLAY, E_NOT_UP, E_SPENT = -1, -2, -3, -4
EV = {1: "up", 2: "rekey", 3: "dropped", 4: "paired", 5: "committed"}
DO_FORGET, DO_TERMINATE, DO_PAIRED_CHIME, DO_WINDOW, DO_UNDO = 7, 8, 3, 10, 11
WSRC_BOOT, WSRC_BUTTON, WSRC_CONSOLE, WSRC_COMMAND = 1, 2, 3, 4
UNDO = {1: "cancel", 2: "expired", 3: "max", 4: "window", 5: "wipe"}
HELLO = bytes.fromhex("86010700")
DONE = bytes.fromhex("86010800")
CANCEL = bytes.fromhex("86010900")
STATE = bytes.fromhex("81010c1e00000000b979379e00000000")   # drive_active | speed_valid, 0 cm/s


class LinkConfig(ctypes.Structure):
    _fields_ = [("boot_id", U32), ("ack_ms", U32), ("bond_count", U8)]


class AuthConfig(ctypes.Structure):
    _fields_ = [("rand", RAND), ("rand_user", P), ("save", SAVE), ("post_job", POST), ("notify", NOTIFY), ("user", P),
                ("mac", U8 * 6), ("fw_major", U8), ("fw_minor", U8)]


class Job(ctypes.Structure):
    _fields_ = [("conn", U16), ("gen", U32), ("mac", U8 * 6), ("nc", U8 * 16), ("req", U8 * 82), ("have_pair", U8),
                ("b", U8 * 32), ("B", U8 * 32), ("ok", ctypes.c_int8), ("nd", U8 * 16), ("proof_d", U8 * 16), ("proof_p", U8 * 16),
                ("k_pair", U8 * 32)]


class AuthStats(ctypes.Structure):
    _fields_ = [(n, U32) for n in ("auth_ok", "auth_fail", "pair_ok", "seal_fail", "rx_replay", "rekey_ok")]


class Tx(ctypes.Structure):
    _fields_ = [("conn", U16), ("len", U8), ("buf", U8 * 20), ("token", U32), ("is_event", U8), ("slot", U8)]


class HoldInfo(ctypes.Structure):
    _fields_ = [("live", ctypes.c_int), ("conn", ctypes.c_int), ("src", ctypes.c_int), ("left_ms", U32)]


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(build("libble_auth.so")))
        B, S_ = ctypes.c_char_p, ctypes.c_size_t
        sig = {
            "ble_link_sizeof": ([], S_), "ble_auth_sizeof": ([], S_),
            "ble_link_init": ([P, ctypes.POINTER(LinkConfig), LINKCB, P, U32], None),
            "ble_link_on_connect": ([P, U32, U16], None), "ble_link_on_disconnect": ([P, U32, U16], None),
            "ble_link_tick": ([P, U32], None), "ble_link_open_window": ([P, U32, U32, ctypes.c_int], None),
            "ble_link_close_window": ([P, U32], None), "ble_link_window_open": ([P, U32], ctypes.c_int),
            "ble_link_window_src": ([P], ctypes.c_int), "ble_link_authorized": ([P, U16], ctypes.c_int),
            "ble_link_on_rx": ([P, U32, U16, B, S_], None), "ble_link_tx_next": ([P, U32, ctypes.c_uint, ctypes.POINTER(Tx)], ctypes.c_int),
            "ble_link_tx_done": ([P, U32, ctypes.POINTER(Tx), ctypes.c_int], None),
            "ble_link_claim_conn": ([P, U32, ctypes.POINTER(U16)], ctypes.c_int), "ble_link_holds_claim": ([P, U32, U16], ctypes.c_int),
            "ble_link_hold_info": ([P, U32, ctypes.POINTER(HoldInfo)], None), "ble_link_adv_uuid": ([P, U32], U16),
            "ble_link_context": ([P, U32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)], None),
            "ble_auth_init": ([P, ctypes.POINTER(AuthConfig), P], None),
            "ble_auth_load": ([P, B, S_], ctypes.c_int), "ble_auth_serialize": ([P, B, S_], S_), "ble_auth_count": ([P], ctypes.c_int),
            "ble_auth_record_id": ([P, ctypes.c_int, B], ctypes.c_int), "ble_auth_provisional": ([P, B], ctypes.c_int),
            "ble_auth_on_connect": ([P, U32, U16], None), "ble_auth_on_disconnect": ([P, U16], None),
            "ble_auth_info": ([P, U32, U16, B], None), "ble_auth_write": ([P, U32, U16, U16, B, S_], ctypes.c_int),
            "ble_auth_read": ([P, U16, B, S_], S_), "ble_auth_compute": ([P, P], None), "ble_auth_install": ([P, U32, P], None),
            "ble_auth_wants_pair": ([P, U32], ctypes.c_int), "ble_auth_make_pair": ([P, B, B], ctypes.c_int),
            "ble_auth_give_pair": ([P, B, B], None),
            "ble_auth_seal": ([P, U32, U16, B, S_, B, S_], ctypes.c_int), "ble_auth_open": ([P, U32, U16, B, S_, B, S_], ctypes.c_int),
            "ble_auth_seal_view": ([P, U32, U16, B, S_, B, S_], ctypes.c_int),
            "ble_auth_forget": ([P, U32, U16], ctypes.c_int), "ble_auth_forget_all": ([P, U32], None),
            "ble_auth_stats": ([P, ctypes.POINTER(AuthStats)], None), "ble_auth_link_state": ([P, U16], ctypes.c_int),
            "ble_auth_debug_set_tx_ctr": ([P, U16, U32], None),
            "ble_auth_prev_proof": ([B, B, B, B, B, B, B, B], None),
            "ble_auth_pair_keys": ([B, B, B, B, B, B, B, B, B, B, B, B], ctypes.c_int), "ble_auth_bid": ([B, B, B, B], None),
            "ble_auth_session_keys": ([B, B, B, B, B, B, B, B, B, B, B], None),
            "ble_auth_seal_raw": ([B, U8, U32, B, S_, B], ctypes.c_int),
            "ble_auth_open_raw": ([B, U8, B, S_, B, ctypes.POINTER(U32)], ctypes.c_int),
        }
        for name, (args, res) in sig.items():
            fn = getattr(L, name)
            fn.argtypes = args
            fn.restype = res
        _LIB = L
    return _LIB


def buf(n: int) -> ctypes.Array:
    return ctypes.create_string_buffer(n)


class Rng:
    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)

    def __call__(self, n: int) -> bytes:
        return self.r.randbytes(n)


class Cam:
    """ble_link + ble_auth with a fake NimBLE: links are connected by hand, TX frames are sealed and recorded."""

    def __init__(self, records: list[tuple[bytes, bytes]] = (), seed: int = 7, worker: bool = False, t: int = 0) -> None:
        self.L = lib()
        self.t = t
        self.rng = Rng(seed)
        self.link = buf(self.L.ble_link_sizeof())
        self.auth = buf(self.L.ble_auth_sizeof())
        self.calls: list[tuple[int, int, int]] = []   # (what, conn, arg) from the link core
        self.events: list[tuple[str, int, bytes | None]] = []
        self.saves: list[bytes] = []
        self.save_fail = False
        self.jobs: list[Job] = []
        self.tx: list[tuple[int, bytes, bytes]] = []  # (conn, wire, plain)
        self.script: list[bytes] = []                 # random values handed out first, in order (the vectors' fixed inputs)
        self._lcb = LINKCB(lambda u, what, conn, arg: self.calls.append((what, conn, arg)))

        def rand(_u, out, n):
            v = self.script.pop(0) if self.script else self.rng(n)
            assert len(v) == n, (len(v), n)
            ctypes.memmove(out, v, n)

        def save(_u, blob, n):
            self.saves.append(ctypes.string_at(blob, n))
            return -1 if self.save_fail else 0

        def post(_u, job):
            j = Job()
            ctypes.memmove(ctypes.byref(j), job, ctypes.sizeof(Job))
            self.jobs.append(j)
            return 0

        def notify(_u, what, conn, idp):
            self.events.append((EV[what], conn, ctypes.string_at(idp, 8) if idp else None))

        self._rand, self._save, self._post, self._notify = RAND(rand), SAVE(save), POST(post), NOTIFY(notify)
        cfg = LinkConfig(0x9E3779B9, 750, len(records))
        self.L.ble_link_init(self.link, ctypes.byref(cfg), self._lcb, None, t)
        acfg = AuthConfig(self._rand, None, self._save, self._post if worker else POST(), self._notify, None, (U8 * 6)(*MAC), 3, 5)
        self.L.ble_auth_init(self.auth, ctypes.byref(acfg), self.link)
        if records:
            self.L.ble_auth_load(self.auth, *(lambda b: (b, len(b)))(blob_of(records)))

    # --- time, links ---
    def at(self, t: int) -> "Cam":
        assert t >= self.t
        self.t = t
        self.L.ble_link_tick(self.link, t)
        self.flush()
        return self

    def connect(self, conn: int) -> None:
        self.L.ble_link_on_connect(self.link, self.t, conn)
        self.L.ble_auth_on_connect(self.auth, self.t, conn)

    def disconnect(self, conn: int) -> None:
        self.L.ble_auth_on_disconnect(self.auth, conn)
        self.L.ble_link_on_disconnect(self.link, self.t, conn)

    def info(self, conn: int) -> dict:
        out = buf(30)
        self.L.ble_auth_info(self.auth, self.t, conn, out)
        return dp.parse_info(out.raw)

    def write(self, conn: int, data: bytes, mtu: int = 247) -> int:
        st = self.L.ble_auth_write(self.auth, self.t, conn, mtu, data, len(data))
        self.flush()
        return st

    def read(self, conn: int) -> bytes:
        out = buf(80)
        n = self.L.ble_auth_read(self.auth, conn, out, 80)
        return out.raw[:n]

    def verdict(self, conn: int) -> str:
        r = self.read(conn)
        assert r[0] == dp.REC_RESULT and len(r) == 3, r.hex()
        return R_NAME[r[2]]

    def state(self, conn: int) -> str:
        s = self.L.ble_auth_link_state(self.auth, conn)
        return ST[s] if s >= 0 else "-"

    def rx(self, conn: int, wire: bytes) -> int:
        out = buf(64)
        n = self.L.ble_auth_open(self.auth, self.t, conn, wire, len(wire), out, 64)
        if n > 0:
            self.L.ble_link_on_rx(self.link, self.t, conn, out.raw[:n], n)
        elif n == E_NOT_UP:
            self.L.ble_link_on_rx(self.link, self.t, conn, None, 0)
        self.flush()
        return n

    def flush(self) -> None:
        skip = 0
        tx = Tx()
        while self.L.ble_link_tx_next(self.link, self.t, skip, ctypes.byref(tx)):
            plain = bytes(tx.buf[:tx.len])
            out = buf(48)
            n = self.L.ble_auth_seal(self.auth, self.t, tx.conn, plain, len(plain), out, 48)
            self.L.ble_link_tx_done(self.link, self.t, ctypes.byref(tx), 1)
            if n > 0:
                self.tx.append((tx.conn, out.raw[:n], plain))

    # --- queries ---
    def terms(self, conn: int | None = None) -> list[tuple[int, str]]:
        return [(c, TERM[a]) for w, c, a in self.calls if w == DO_TERMINATE and (conn is None or c == conn)]

    def undos(self) -> list[str]:
        return [UNDO[a] for w, _, a in self.calls if w == DO_UNDO]

    def chimes(self) -> int:
        return sum(1 for w, _, _ in self.calls if w == DO_PAIRED_CHIME)

    def window(self) -> bool:
        return bool(self.L.ble_link_window_open(self.link, self.t))

    def open_window(self, src: int = WSRC_BUTTON) -> None:
        self.L.ble_link_open_window(self.link, self.t, 120_000, src)
        self.flush()

    def claim(self) -> int | None:
        c = U16()
        return c.value if self.L.ble_link_claim_conn(self.link, self.t, ctypes.byref(c)) else None

    def hold(self) -> HoldInfo:
        h = HoldInfo()
        self.L.ble_link_hold_info(self.link, self.t, ctypes.byref(h))
        return h

    def adv(self) -> str:
        return f"{self.L.ble_link_adv_uuid(self.link, self.t):04x}"

    def count(self) -> int:
        return self.L.ble_auth_count(self.auth)

    def ids(self) -> list[bytes]:
        out = []
        for i in range(self.count()):
            b = buf(8)
            assert self.L.ble_auth_record_id(self.auth, i, b) == 0
            out.append(b.raw)
        return out

    def prov(self) -> bytes | None:
        b = buf(8)
        return b.raw if self.L.ble_auth_provisional(self.auth, b) else None

    def stats(self) -> AuthStats:
        s = AuthStats()
        self.L.ble_auth_stats(self.auth, ctypes.byref(s))
        return s

    def authorized(self, conn: int) -> bool:
        return bool(self.L.ble_link_authorized(self.link, conn))

    def results(self, conn: int) -> list[tuple[int, int, int]]:
        """the SETUP_RESULT frames sent to conn: (op, code, bond_count)"""
        return [(p[2], p[3], p[4]) for c, _, p in self.tx if c == conn and p[0] == 0x0C]

    def speed(self) -> float:
        sp, lm = ctypes.c_double(), ctypes.c_double()
        self.L.ble_link_context(self.link, self.t, ctypes.byref(sp), ctypes.byref(lm))
        return sp.value

    def snapshot(self, conn: int) -> tuple:
        """everything a malformed write must not change"""
        blob = buf(200)
        n = self.L.ble_auth_serialize(self.auth, blob, 200)
        return (self.read(conn), self.info(conn)["nc"], self.state(conn), self.claim(), blob.raw[:n], self.window(), len(self.calls),
                self.prov())


def blob_of(records: list[tuple[bytes, bytes]]) -> bytes:
    """a records blob as the firmware writes it (an independent encoder)"""
    import struct
    import zlib
    body = bytes([1, len(records)]) + struct.pack("<I", len(records))
    for i, (id_p, k) in enumerate(records):
        body += id_p + k + struct.pack("<I", i + 1)
    return body + struct.pack("<I", zlib.crc32(body))


# --- the phone's steps -------------------------------------------------------------------------------------
def pair(cam: Cam, conn: int, phone, prev=None, fin: bool = True, mtu: int = 247, **kw) -> str:
    """PAIR_OPEN, the answer, PAIR_FIN: the final verdict ('R_OK' ...) or the PAIR_OPEN verdict when it did not answer"""
    nc = cam.info(conn)["nc"]
    p = phone.pair_open(MAC, nc, prev=prev, **kw)
    assert cam.write(conn, p.req, mtu=mtu) == 0
    resp = cam.read(conn)
    if resp[0] != dp.REC_PAIR_RESP:
        return R_NAME[resp[2]] if resp[0] == dp.REC_RESULT else "pending"
    f = phone.open_fin(p, resp)
    if f is None:
        return "bad_proof"
    if not fin:
        return "resp"
    assert cam.write(conn, f) == 0
    return cam.verdict(conn)


def session(cam: Cam, conn: int, phone, finish: bool = True) -> str:
    nc = cam.info(conn)["nc"]
    req, np = phone.session_req(MAC, nc)
    assert cam.write(conn, req) == 0
    resp = cam.read(conn)
    if resp[0] == dp.REC_RESULT:
        return R_NAME[resp[2]]
    got = phone.session_fin(MAC, np, resp)
    assert got is not None, "the dashcam's session proof"
    fin, keys = got
    if not finish:
        phone._pending = (fin, keys)
        return "resp"
    assert cam.write(conn, fin) == 0
    v = cam.verdict(conn)
    if v == "R_OK":
        phone.up(keys)
    return v


def setup(cam: Cam, conn: int, phone, commit: bool = True, **kw) -> str:
    """a whole setup on conn (connected already): pair, session, hello, then COMMAND 8 (commit) - the commit's code name, or
    the first step's verdict that failed"""
    v = pair(cam, conn, phone, **kw)
    if v != "R_OK":
        return v
    v = session(cam, conn, phone)
    if v != "R_OK":
        return v
    cam.rx(conn, phone.sealer.seal(HELLO))
    if not commit:
        return "held"
    cam.rx(conn, phone.sealer.seal(DONE))
    return R_NAME[cam.results(conn)[-1][1]]


def paired_cam(n: int = 1, **kw) -> tuple[Cam, list]:
    """a dashcam with n phones paired (records preloaded), and those phones"""
    rng = Rng(99)
    phones = []
    for _ in range(n):
        ph = dp.Phone(rng)
        ph.k_pair = rng(32)
        phones.append(ph)
    cam = Cam(records=[(p.id_p, p.k_pair) for p in phones], **kw)
    return cam, phones


def up(cam: Cam, conn: int, phone) -> None:
    cam.connect(conn)
    assert session(cam, conn, phone) == "R_OK"
    cam.rx(conn, phone.sealer.seal(HELLO))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if dp is None:
            raise unittest.SkipTest("the cryptography package is not installed (pip install cryptography)")
        lib()


# =========================================================================================================
class Derivations(Base):
    def test_against_the_reference(self):
        L = lib()
        rng = Rng(5)
        for _ in range(50):
            nc, nd, np = rng(16), rng(16), rng(16)
            ph = dp.Phone(rng)
            req = ph.pair_open(MAC, nc).req
            b = rng(32)
            B = dp.x25519_public(b)
            outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
            self.assertEqual(L.ble_auth_pair_keys(MAC, nc, req, b, B, nd, *outs), 0)
            ref = dp.open_keys(MAC, nc, req, B, nd, dp.x25519(b, req[34:66]))
            self.assertEqual([o.raw for o in outs], [dp.x25519(b, req[34:66]), ref["T_pair"], ref["K_pair"], ref["k_conf"],
                                                     ref["proof_d"], ref["proof_p"]])
            k_pair, id_p, prev_id = rng(32), rng(8), rng(8)
            pp, bd = buf(16), buf(8)
            L.ble_auth_prev_proof(k_pair, MAC, nc, id_p, prev_id, req[34:66], req[66:82], pp)
            self.assertEqual(pp.raw, dp.replace_proof(k_pair, MAC, nc, id_p, prev_id, req[34:66], req[66:82]))
            other = buf(16)
            L.ble_auth_prev_proof(k_pair, MAC, nc, id_p, prev_id, dp.x25519_public(rng(32)), req[66:82], other)
            self.assertNotEqual(other.raw, pp.raw)                                   # another A: another proof
            L.ble_auth_bid(k_pair, MAC, nc, bd)
            self.assertEqual(bd.raw, dp.bid(k_pair, MAC, nc))
            so = [buf(32), buf(16), buf(16), buf(16), buf(16), buf(16)]
            L.ble_auth_session_keys(k_pair, MAC, id_p, np, nd, *so)
            sref = dp.session_keys(k_pair, MAC, id_p, np, nd)
            self.assertEqual([o.raw for o in so], [sref[k] for k in ("T_s", "k_dp", "k_pd", "k_conf", "proof_d", "proof_p")])
            for d in (1, 2, 3):
                frame, ctr = rng(rng.r.randrange(2, 21 if d < 3 else 488)), rng.r.randrange(0, 2 ** 32 - 1)
                w = buf(520)
                n = L.ble_auth_seal_raw(sref["k_dp"], d, ctr, frame, len(frame), w)
                self.assertEqual(w.raw[:n], dp.seal(sref["k_dp"], d, ctr, frame))
                o, c = buf(520), U32()
                self.assertEqual(L.ble_auth_open_raw(sref["k_dp"], d, w.raw[:n], n, o, ctypes.byref(c)), len(frame))
                self.assertEqual((o.raw[:len(frame)], c.value), (frame, ctr))
                self.assertEqual(L.ble_auth_open_raw(sref["k_dp"], 1 + d % 3, w.raw[:n], n, o, ctypes.byref(c)), -1)   # another direction

    def test_a_low_order_phone_key_is_refused(self):
        L = lib()
        req = bytearray(dp.Phone(Rng(1)).pair_open(MAC, bytes(16)).req)
        req[34:66] = bytes(32)
        b = bytes(range(32))
        outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
        self.assertEqual(L.ble_auth_pair_keys(MAC, bytes(16), bytes(req), b, dp.x25519_public(b), bytes(16), *outs), -1)


class Records(Base):
    def test_blob_round_trip_and_damage(self):
        rng = Rng(8)
        recs = [(rng(8), rng(32)) for _ in range(4)]
        cam = Cam(records=recs)
        self.assertEqual(cam.ids(), [r[0] for r in recs])
        out = buf(200)
        n = cam.L.ble_auth_serialize(cam.auth, out, 200)
        self.assertEqual(out.raw[:n], blob_of(recs))
        self.assertEqual(n, 186)
        blob = blob_of(recs)
        for bad in (blob[:-1], bytes([2]) + blob[1:], blob[:-1] + bytes([blob[-1] ^ 1]), blob_of(recs[:1] * 2), b"",
                    blob_of([(bytes(8), rng(32))])):
            with self.subTest(bad=bad[:8].hex()):
                c = Cam()
                self.assertEqual(c.L.ble_auth_load(c.auth, bad, len(bad)), -1)
                self.assertEqual(c.count(), 0)
        c = Cam()
        self.assertEqual(c.L.ble_auth_load(c.auth, blob_of([]), 10), 0)


class Info(Base):
    def test_info_layout_and_nonces(self):
        cam = Cam()                                     # no phones: the window is open
        cam.connect(1)
        cam.connect(2)
        a, b = cam.info(1), cam.info(2)
        self.assertEqual((a["ver"], a["proto_min"], a["proto_max"], a["fw"], a["mac"], a["peer_bonded"], a["bond_count"]),
                         (1, 3, 3, (3, 5), MAC, 0, 0))
        self.assertEqual(a["flags"], 0x01)               # window open; bit 2 is gone
        self.assertNotEqual(a["nc"], b["nc"])            # one Nc per link
        self.assertEqual(cam.info(1)["nc"], a["nc"])      # stable until a request is accepted
        self.assertEqual(cam.info(9)["nc"], bytes(16))    # not a link
        cam2, _ = paired_cam(1)
        cam2.connect(1)
        self.assertEqual((cam2.info(1)["flags"], cam2.info(1)["bond_count"]), (0x00, 1))   # window closed

    def test_info_during_a_hold(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        cam.connect(2)
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(3))), "R_OK")
        self.assertEqual((cam.info(2)["flags"], cam.info(2)["bond_count"]), (0x03, 2))   # 1 phone + the provisional one, busy
        self.assertEqual(cam.info(1)["flags"], 0x01)                                      # the holder is not told busy
        cam.at(cam.t + 150_000)                                                           # past the window's own time
        self.assertEqual(cam.info(2)["flags"] & 0x01, 0x01)                               # the hold keeps it open


class PairOpen(Base):
    def setUp(self):
        self.cam = Cam()
        self.cam.connect(1)
        self.phone = dp.Phone(Rng(21))

    def test_a_malformed_write_is_0x80_and_changes_nothing(self):
        cam = self.cam
        req = self.phone.pair_open(MAC, cam.info(1)["nc"]).req
        before = cam.snapshot(1)
        v2 = bytes([0x10, 2]) + req[2:] + bytes(16)                   # link v2's PAIR_REQ (98 bytes): unknown
        for bad in (req[:-1], req + b"\x00", bytes([0x12, 1]) + req[2:], bytes([0x10, 2]) + req[2:], v2, b"", b"\x12",
                    bytes([0x11, 2]) + bytes(15), bytes([0x20, 2]) + bytes(25), bytes([0x21, 2]) + bytes(17), bytes([0x90, 2]) + bytes(64)):
            with self.subTest(bad=bad[:3].hex(), n=len(bad)):
                self.assertEqual(cam.write(1, bad), 0x80)
                self.assertEqual(cam.snapshot(1), before)

    def test_checks_2_to_6_change_only_the_read_value(self):
        cases = []
        cam = Cam()
        cam.connect(1)
        cases.append((cam, "R_MTU", 42, None))
        cam = Cam()
        cam.connect(1)
        cam.L.ble_link_close_window(cam.link, 0)
        cases.append((cam, "R_NOT_NOW", 247, None))             # window closed
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        cases.append((cam, "R_ID_IN_USE", 247, phones[0].id_p))  # a stored id
        cam = Cam()
        cam.connect(1)
        cases.append((cam, "R_ID_IN_USE", 247, bytes(8)))        # a zero id
        for cam, want, mtu, id_p in cases:
            with self.subTest(want=want):
                nc = cam.info(1)["nc"]
                before = cam.snapshot(1)
                self.assertEqual(cam.write(1, self.phone.pair_open(MAC, nc, id_p=id_p).req, mtu=mtu), 0)
                self.assertEqual(cam.verdict(1), want)
                after = cam.snapshot(1)
                self.assertEqual(after[1:], before[1:])   # no Nc redraw, no claim, no record, window, no side effect
                self.assertEqual(cam.terms(), [])

    def test_check_order(self):
        """the MTU beats a closed window; a closed window beats busy; busy beats a stored id"""
        cam = Cam()
        cam.connect(1)
        cam.L.ble_link_close_window(cam.link, 0)
        cam.write(1, self.phone.pair_open(MAC, cam.info(1)["nc"]).req, mtu=23)
        self.assertEqual(cam.verdict(1), "R_MTU")
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        cam.connect(2)
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(5)), fin=False), "resp")       # 1 holds the claim
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(6)), id_p=phones[0].id_p), "R_BUSY")
        self.assertEqual(cam.L.ble_link_holds_claim(cam.link, cam.t, 1), 1)
        cam.at(125_000)                                                # the window timed out; 1's claim long gone
        self.assertEqual(cam.terms(1), [(1, "claim")])
        cam.disconnect(1)
        cam.disconnect(2)
        cam.connect(3)
        self.assertEqual(pair(cam, 3, dp.Phone(Rng(7))), "R_NOT_NOW")

    def test_no_secret_any_request_in_the_window_is_answered_and_nc_redrawn(self):
        cam = self.cam
        cam.connect(2)
        for c in (1, 2):
            nc = cam.info(c)["nc"]
            p = dp.Phone(Rng(c)).pair_open(MAC, nc)
            if c == 2:
                cam.disconnect(1)                                     # (the first one's claim ends with its link)
            self.assertEqual(cam.write(c, p.req), 0)
            self.assertEqual(cam.read(c)[0], dp.REC_PAIR_RESP)
            self.assertNotEqual(cam.info(c)["nc"], nc)                # redrawn: answered over one Nc only

    def test_id_in_use_keeps_nc(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        nc = cam.info(1)["nc"]
        for id_p in (phones[0].id_p, bytes(8)):
            with self.subTest(id_p=id_p.hex()):
                self.assertEqual(cam.write(1, dp.Phone(Rng(2)).pair_open(MAC, nc, id_p=id_p).req), 0)
                self.assertEqual(cam.verdict(1), "R_ID_IN_USE")
                self.assertEqual(cam.info(1)["nc"], nc)                 # so the phone retries at once with a new id
                self.assertIsNone(cam.claim())
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(3))), "R_OK")         # same Nc, new id: accepted

    def test_an_undone_provisional_id_is_free_again(self):
        cam = self.cam
        a = dp.Phone(Rng(4))
        self.assertEqual(pair(cam, 1, a), "R_OK")
        cam.disconnect(1)
        cam.at(cam.t + 61_000)                                          # undone (away 60 s): the window reopens
        cam.connect(2)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(5)), id_p=a.id_p), "R_OK")   # free again once it was undone

    def test_a_refused_key_condemns(self):
        cam = self.cam
        req = bytearray(self.phone.pair_open(MAC, cam.info(1)["nc"]).req)
        req[34:66] = bytes.fromhex(V3["pair"]["bad_key"]["A"])
        self.assertEqual(cam.write(1, bytes(req)), 0)
        self.assertEqual(cam.verdict(1), "R_BAD_KEY")
        self.assertEqual(cam.stats().auth_fail, 1)
        cam.at(999)
        self.assertEqual(cam.terms(1), [])
        cam.at(1000)
        self.assertEqual(cam.terms(1), [(1, "key")])

    def test_four_requests_per_claim(self):
        cam = self.cam
        for _ in range(4):
            self.assertEqual(pair(cam, 1, self.phone, fin=False), "resp")
        self.assertEqual(pair(cam, 1, self.phone, fin=False), "R_NOT_NOW")   # the 5th on one claim
        self.assertEqual(cam.claim(), 1)

    def test_the_captured_nc_completes_the_pairing(self):
        cam = self.cam
        nc = cam.info(1)["nc"]
        p = self.phone.pair_open(MAC, nc)
        cam.write(1, p.req)
        self.assertNotEqual(cam.info(1)["nc"], nc)
        fin = self.phone.open_fin(p, cam.read(1))
        self.assertIsNotNone(fin)                                       # confirmed over the Nc read before the request
        self.assertEqual(cam.write(1, fin), 0)
        self.assertEqual(cam.verdict(1), "R_OK")

    def test_a_prev_proof_is_spent_with_its_nc(self):
        """an accepted request consumes the link's Nc, so the same PAIR_OPEN again (a replay) is answered over the new Nc:
        unproven, a new phone; and the request's own keys (over its Nc) cannot confirm the answer"""
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        owner, new_id = phones[0], Rng(80)(8)
        nc = cam.info(1)["nc"]
        p = owner.pair_open(MAC, nc, prev=(owner.id_p, owner.k_pair), id_p=new_id)
        self.assertEqual(cam.write(1, p.req), 0)
        self.assertEqual(cam.read(1)[0], dp.REC_PAIR_RESP)
        nc2 = cam.info(1)["nc"]
        self.assertEqual(cam.write(1, p.req), 0)                        # the same bytes again
        resp = cam.read(1)
        self.assertEqual(resp[0], dp.REC_PAIR_RESP)
        self.assertIsNone(dp.Phone(Rng(81)).open_fin(p, resp))          # not over the request's Nc
        ph = dp.Phone(Rng(81), id_p=new_id)
        fin = ph.open_fin(dp.Pairing(p.req, p.a, b"", MAC, nc2, new_id), resp)
        self.assertIsNotNone(fin)                                       # (only whoever holds a can go on: over nc2)
        self.assertEqual(cam.write(1, fin), 0)
        self.assertEqual(cam.verdict(1), "R_OK")
        self.assertEqual(session(cam, 1, ph), "R_OK")
        cam.rx(1, ph.sealer.seal(HELLO))
        cam.rx(1, ph.sealer.seal(DONE))
        self.assertEqual(cam.ids(), [owner.id_p, new_id])               # unproven over nc2: a new phone, the owner's record stays


class Claim(Base):
    def test_busy_then_the_holder_ends_at_15s(self):
        cam = Cam()
        cam.at(1000)
        cam.connect(1)
        cam.connect(2)
        a, b = dp.Phone(Rng(1)), dp.Phone(Rng(2))
        self.assertEqual(pair(cam, 1, a, fin=False), "resp")
        self.assertEqual(cam.claim(), 1)
        self.assertEqual(cam.info(2)["flags"] & 0x02, 0x02)            # INFO bit 1 for the other reader
        self.assertEqual(cam.info(1)["flags"] & 0x02, 0)
        self.assertEqual(pair(cam, 2, b), "R_BUSY")
        cam.at(11_000)                                                  # a second request by the holder at +10 s ...
        self.assertEqual(pair(cam, 1, a, fin=False), "resp")
        cam.at(15_999)
        self.assertEqual(cam.claim(), 1)
        cam.at(16_000)                                                  # ... does not move the end: first request + 15 s
        self.assertIsNone(cam.claim())
        self.assertEqual(cam.terms(1), [(1, "claim")])
        self.assertEqual(pair(cam, 2, b), "R_OK")                       # B goes through now

    def test_a_window_timeout_keeps_the_claim_and_opening_it_ends_it(self):
        cam = Cam()
        cam.at(BOOT := 600_000 - 5000)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        cam.at(BOOT + 6000)                                             # the 10-minute window timed out
        self.assertFalse(cam.window())
        self.assertEqual(cam.claim(), 1)
        cam.write(1, a.open_fin(p, cam.read(1)))
        self.assertEqual(cam.verdict(1), "R_OK")                        # paired within the claim
        self.assertTrue(cam.window())                                   # the hold keeps the window open
        cam2 = Cam()
        cam2.connect(1)
        self.assertEqual(pair(cam2, 1, a, fin=False), "resp")
        cam2.open_window()
        self.assertIsNone(cam2.claim())                                 # 5 presses break it
        self.assertEqual(pair(cam2, 1, a, fin=False), "resp")           # a new request takes it again (a new end)

    def test_a_fin_after_the_claim_ended_is_refused(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        fin = a.open_fin(p, cam.read(1))
        cam.open_window()                                              # the 5 presses during the claim
        cam.write(1, fin)
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        self.assertIsNone(cam.prov())


class PairFin(Base):
    def test_right_fin_holds_the_phone_provisionally(self):
        cam = Cam()
        cam.at(500)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        self.assertEqual(pair(cam, 1, a), "R_OK")
        self.assertEqual((cam.count(), cam.prov()), (0, a.id_p))       # held, not stored
        self.assertEqual(cam.saves, [])                                 # nothing persisted
        self.assertEqual(cam.chimes(), 1)
        self.assertTrue(cam.window())                                   # the hold keeps the window open
        self.assertIsNone(cam.claim())
        self.assertEqual((cam.hold().live, cam.hold().conn, cam.hold().src), (1, 1, WSRC_BOOT))
        self.assertEqual(cam.adv(), "00f1")
        self.assertFalse(cam.authorized(1))                             # not yet: its session comes next
        self.assertEqual(cam.events, [("paired", 1, a.id_p)])
        self.assertEqual(cam.stats().pair_ok, 1)
        self.assertEqual(cam.info(1)["bond_count"], 1)                  # the provisional phone counts in INFO
        cam.at(30_499)                                                  # the hold keeps the window open: 30 s from connecting
        self.assertEqual(cam.terms(1), [])
        cam.at(30_500)
        self.assertEqual(cam.terms(1), [(1, "auth")])

    def test_wrong_fin_condemns(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        a.open_fin(p, cam.read(1))
        cam.write(1, bytes([0x11, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_WRONG_PROOF")
        self.assertIsNone(cam.prov())
        cam.at(1000)
        self.assertEqual(cam.terms(1), [(1, "proof")])

    def test_fin_without_a_pairing_is_not_now(self):
        cam = Cam()
        cam.connect(1)
        cam.write(1, bytes([0x11, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        self.assertEqual(cam.terms(), [])

    def test_a_session_under_the_provisional_record(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        a = dp.Phone(Rng(2))
        self.assertEqual(pair(cam, 1, a), "R_OK")
        self.assertEqual(session(cam, 1, a), "R_OK")
        self.assertTrue(cam.authorized(1))
        self.assertEqual(cam.events[-1], ("up", 1, a.id_p))
        cam.connect(2)
        self.assertEqual(session(cam, 2, phones[0]), "R_OK")            # a committed phone as before
        self.assertEqual(cam.ids(), [phones[0].id_p])


class Commit(Base):
    def test_commit_stores_closes_and_answers(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        self.assertEqual(setup(cam, 1, a), "R_OK")
        self.assertEqual((cam.ids(), cam.prov()), ([a.id_p], None))
        self.assertEqual(len(cam.saves), 1)
        self.assertFalse(cam.window())
        self.assertEqual(cam.hold().live, 0)
        self.assertEqual(cam.results(1), [(8, 0, 1)])
        self.assertIn(("committed", 1, a.id_p), cam.events)
        self.assertEqual(cam.adv(), "0001")
        cam.rx(1, a.sealer.seal(DONE))                                  # again (the answer was lost): R_OK, nothing changes
        self.assertEqual((cam.results(1)[-1], len(cam.saves)), ((8, 0, 1), 1))
        cam.rx(1, a.sealer.seal(CANCEL))                                # a cancel after the commit: not now
        self.assertEqual(cam.results(1)[-1], (9, 1, 1))
        self.assertEqual(cam.ids(), [a.id_p])

    def test_store_failure_keeps_the_hold_and_a_second_commit_succeeds(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        cam.save_fail = True
        self.assertEqual(setup(cam, 1, a), "R_STORE_FAILED")
        self.assertEqual((cam.ids(), cam.prov()), ([phones[0].id_p], a.id_p))
        self.assertEqual(cam.hold().live, 1)
        self.assertTrue(cam.window())
        cam.save_fail = False
        cam.rx(1, a.sealer.seal(DONE))
        self.assertEqual(cam.results(1)[-1], (8, 0, 2))
        self.assertEqual(cam.ids(), [phones[0].id_p, a.id_p])

    def test_store_full_replaces_the_oldest_not_authenticated(self):
        cam, phones = paired_cam(4)
        up(cam, 1, phones[0])                                           # phone 0 (the oldest) is authenticated now
        cam.open_window()
        cam.connect(2)
        new = dp.Phone(Rng(50))
        self.assertEqual(setup(cam, 2, new), "R_OK")
        self.assertEqual(cam.ids(), [phones[0].id_p, phones[2].id_p, phones[3].id_p, new.id_p])   # phone 1 went

    def test_a_proven_prev_id_replaces_its_record_at_the_commit(self):
        cam, phones = paired_cam(2)
        cam.open_window()
        cam.connect(1)
        again = dp.Phone(Rng(60))
        self.assertEqual(setup(cam, 1, again, prev=(phones[1].id_p, phones[1].k_pair), commit=False), "held")
        self.assertEqual(cam.ids(), [phones[0].id_p, phones[1].id_p])    # the old pairing stays until the commit
        cam.rx(1, again.sealer.seal(DONE))
        self.assertEqual(cam.ids(), [phones[0].id_p, again.id_p])        # the count is unchanged

    def test_an_unproven_prev_id_is_a_new_phone(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        thief = dp.Phone(Rng(61))
        self.assertEqual(setup(cam, 1, thief, prev=(phones[0].id_p, bytes(32))), "R_OK")   # a random key: no proof
        self.assertEqual(cam.ids(), [phones[0].id_p, thief.id_p])       # the owner's record stays, the count rises
        cam.open_window()
        cam.connect(2)
        cam.disconnect(1)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(62)), id_p=phones[0].id_p), "R_ID_IN_USE")   # never under the owner's id

    def test_a_relay_with_its_own_key_behind_the_owners_prev_proof_is_a_new_phone(self):
        """a device relaying the real DashPal at setup time shows the owner the real Nc and sees the owner's PAIR_OPEN: with its
        own key pair (and Np) behind the owner's prev_proof it pairs, as anyone in range may, but as a new phone: the proof
        binds A and Np, so the owner's record is never replaced by a key the owner does not hold"""
        for swap in ("A", "A and Np"):
            with self.subTest(swap=swap):
                cam, phones = paired_cam(1)
                cam.open_window()
                cam.connect(1)
                owner, new_id = phones[0], Rng(70)(8)
                nc = cam.info(1)["nc"]
                captured = owner.pair_open(MAC, nc, prev=(owner.id_p, owner.k_pair), id_p=new_id).req   # seen in flight, never delivered
                rng = Rng(71)
                a = rng(32)
                req = captured[:34] + dp.x25519_public(a) + (rng(16) if "Np" in swap else captured[66:])
                self.assertEqual(req[18:34], captured[18:34])                                           # the owner's prev_proof, reused
                relay = dp.Phone(rng, id_p=new_id)
                p = dp.Pairing(req, a, b"", MAC, nc, new_id)
                self.assertEqual(cam.write(1, p.req), 0)
                fin = relay.open_fin(p, cam.read(1))
                self.assertIsNotNone(fin)
                self.assertEqual(cam.write(1, fin), 0)
                self.assertEqual(cam.verdict(1), "R_OK")
                self.assertEqual(session(cam, 1, relay), "R_OK")
                cam.rx(1, relay.sealer.seal(HELLO))
                cam.rx(1, relay.sealer.seal(DONE))
                self.assertEqual(R_NAME[cam.results(1)[-1][1]], "R_OK")
                self.assertEqual(cam.ids(), [owner.id_p, new_id])                  # a new phone: the owner's record stays ...
                up(cam, 2, owner)                                                  # ... and still works

    def test_a_committed_phone_answers_ok_and_another_phones_hold_stays(self):
        cam, phones = paired_cam(1)
        up(cam, 2, phones[0])
        cam.open_window()
        cam.connect(1)
        a = dp.Phone(Rng(3))
        self.assertEqual(setup(cam, 1, a, commit=False), "held")
        cam.rx(2, phones[0].sealer.seal(DONE))
        self.assertEqual(cam.results(2), [(8, 0, 1)])                   # already committed: R_OK, nothing changes
        cam.rx(2, phones[0].sealer.seal(CANCEL))
        self.assertEqual(cam.results(2)[-1], (9, 1, 1))                 # not its hold: not now
        self.assertEqual((cam.hold().live, cam.prov()), (1, a.id_p))


class Undo(Base):
    def test_cancel_forgets_reopens_and_ends_the_link(self):
        cam, phones = paired_cam(1)
        cam.at(1000)
        cam.open_window(WSRC_BUTTON)
        cam.connect(1)
        a = dp.Phone(Rng(4))
        self.assertEqual(setup(cam, 1, a, commit=False), "held")
        cam.at(100_000)
        cam.rx(1, a.sealer.seal(CANCEL))
        self.assertEqual(cam.results(1), [(9, 0, 1)])                   # answered before it ends
        self.assertEqual((cam.prov(), cam.ids(), cam.saves), (None, [phones[0].id_p], []))
        self.assertEqual(cam.undos(), ["cancel"])
        self.assertTrue(cam.window())
        self.assertEqual(cam.L.ble_link_window_src(cam.link), WSRC_BUTTON)   # the hold's source
        self.assertEqual(cam.adv(), "00f2")                             # open again, phones paired
        cam.at(100_999)
        self.assertEqual(cam.terms(1), [])
        cam.at(101_000)
        self.assertEqual(cam.terms(1), [(1, "claim")])
        cam.disconnect(1)
        cam.at(219_999)
        self.assertTrue(cam.window())                                    # at least 120 s from the cancel
        cam.at(220_000)
        self.assertFalse(cam.window())
        cam.connect(1)
        self.assertEqual(session(cam, 1, a), "R_UNKNOWN_PHONE")          # forgotten on the dashcam

    def test_command_4_from_the_holds_link_counts_as_cancel(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(4))
        setup(cam, 1, a, commit=False)
        cam.rx(1, a.sealer.seal(bytes.fromhex("86010400")))
        self.assertEqual((cam.results(1), cam.undos()), ([(9, 0, 0)], ["cancel"]))
        self.assertNotIn((DO_FORGET, 1, 0), cam.calls)

    def test_away_60s_or_10_minutes_undo(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(4))
        setup(cam, 1, a, commit=False)
        cam.disconnect(1)
        cam.at(59_999)
        self.assertEqual(cam.hold().live, 1)
        cam.connect(2)
        self.assertEqual(session(cam, 2, a), "R_OK")                     # back within the grace: the hold's link again
        cam.rx(2, a.sealer.seal(HELLO))
        self.assertEqual(cam.hold().conn, 2)
        cam.at(599_999)
        self.assertEqual(cam.hold().live, 1)
        cam.at(600_000)                                                  # 10 minutes from the pairing, connected: told first
        self.assertEqual(cam.results(2)[-1], (9, 11, 0))
        self.assertEqual(cam.undos(), ["max"])
        cam.at(601_000)
        self.assertEqual(cam.terms(2), [(2, "claim")])
        cam2 = Cam()
        cam2.connect(1)
        setup(cam2, 1, dp.Phone(Rng(5)), commit=False)
        cam2.disconnect(1)
        cam2.at(60_000)
        self.assertEqual(cam2.undos(), ["expired"])
        self.assertTrue(cam2.window())

    def test_five_presses_and_a_wipe(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(4))
        setup(cam, 1, a, commit=False)
        cam.open_window(WSRC_BUTTON)
        self.assertEqual((cam.undos(), cam.prov()), (["window"], None))
        self.assertEqual(cam.L.ble_link_window_src(cam.link), WSRC_BUTTON)
        cam.connect(2)
        setup(cam, 2, dp.Phone(Rng(5)), commit=False)
        cam.L.ble_auth_forget_all(cam.auth, cam.t)                       # 10 presses' first half
        self.assertEqual((cam.undos(), cam.prov(), cam.count()), (["window", "wipe"], None, 0))
        self.assertIn((2, "forget"), cam.terms())

    def test_setting_up_takes_the_car_as_stopped(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(4))
        self.assertNotEqual(cam.speed(), cam.speed())                   # NaN: unknown
        setup(cam, 1, a, commit=False)
        self.assertEqual(cam.speed(), 0.0)                               # a known stop while the hold lasts
        cam.rx(1, a.sealer.seal(DONE))
        self.assertNotEqual(cam.speed(), cam.speed())                    # unknown again


class Session(Base):
    def test_session_outcomes(self):
        cam, phones = paired_cam(1)
        cam.connect(1)
        stranger = dp.Phone(Rng(80))
        stranger.k_pair = bytes(32)
        self.assertEqual(session(cam, 1, stranger), "R_UNKNOWN_PHONE")
        nc = cam.info(1)["nc"]
        cam.write(1, phones[0].session_req(MAC, nc)[0], mtu=23)
        self.assertEqual(cam.verdict(1), "R_MTU")
        self.assertEqual(session(cam, 1, phones[0]), "R_OK")
        self.assertTrue(cam.authorized(1))
        self.assertEqual(cam.state(1), "up")
        self.assertEqual(cam.events[-1], ("up", 1, phones[0].id_p))

    def test_a_bid_over_another_links_nc_matches_nothing(self):
        cam, phones = paired_cam(1)
        cam.connect(1)
        cam.connect(2)
        req, _ = phones[0].session_req(MAC, cam.info(2)["nc"])
        cam.write(1, req)
        self.assertEqual(cam.verdict(1), "R_UNKNOWN_PHONE")

    def test_wrong_fin_on_a_new_link_condemns(self):
        cam, phones = paired_cam(1)
        cam.connect(1)
        self.assertEqual(session(cam, 1, phones[0], finish=False), "resp")
        cam.write(1, bytes([0x21, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_WRONG_PROOF")
        cam.at(cam.t + 1000)
        self.assertEqual(cam.terms(1), [(1, "proof")])

    def test_the_same_phone_on_the_other_link_ends_the_older(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.connect(2)
        self.assertEqual(session(cam, 2, phones[0]), "R_OK")
        self.assertEqual(cam.terms(1), [(1, "replaced")])
        self.assertFalse(cam.authorized(1))
        self.assertTrue(cam.authorized(2))

    def test_session_req_during_a_pairing_is_not_now(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(81)), fin=False), "resp")
        self.assertEqual(session(cam, 1, phones[0]), "R_NOT_NOW")

    def test_a_second_session_req_replaces_the_pending_one(self):
        cam, phones = paired_cam(1)
        cam.connect(1)
        self.assertEqual(session(cam, 1, phones[0], finish=False), "resp")
        old_fin, _ = phones[0]._pending
        self.assertEqual(session(cam, 1, phones[0], finish=False), "resp")
        cam.write(1, old_fin)                                           # the first FIN is for a replaced Nd
        self.assertEqual(cam.verdict(1), "R_WRONG_PROOF")


class Rehandshake(Base):
    def test_rekey_keeps_old_keys_until_fin_then_swaps(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        old = phones[0].sealer
        self.assertEqual(session(cam, 1, phones[0], finish=False), "resp")
        self.assertEqual(cam.state(1), "up_rekey")
        self.assertGreater(cam.rx(1, old.seal(HELLO)), 0)               # the old keys still open
        fin, keys = phones[0]._pending
        cam.write(1, fin)
        self.assertEqual(cam.verdict(1), "R_OK")
        self.assertEqual(cam.events[-1][0], "rekey")
        self.assertEqual(cam.stats().rekey_ok, 1)
        self.assertEqual(cam.rx(1, old.seal(HELLO)), E_BAD)             # the old keys are gone
        new = phones[0].up(keys)
        self.assertGreater(cam.rx(1, new.seal(HELLO)), 0)              # counters from 0 again
        tx = [w for c, w, p in cam.tx if c == 1][-1]
        self.assertNotEqual(new.open(tx), "bad")

    def test_rekey_unsyncs_the_link_until_its_next_hello(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        self.assertEqual(session(cam, 1, phones[0]), "R_OK")
        n = len(cam.tx)
        cam.flush()
        self.assertEqual(cam.tx[n:], [])                                # nothing until its next COMMAND 7

    def test_a_wrong_rekey_fin_keeps_the_link_and_counts(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        old = phones[0].sealer
        session(cam, 1, phones[0], finish=False)
        cam.write(1, bytes([0x21, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_WRONG_PROOF")
        self.assertEqual(cam.state(1), "up")
        self.assertGreater(cam.rx(1, old.seal(HELLO)), 0)
        self.assertEqual(cam.terms(), [])

    def test_a_bid_naming_another_record_is_not_now(self):
        cam, phones = paired_cam(2)
        up(cam, 1, phones[0])
        self.assertEqual(session(cam, 1, phones[1]), "R_NOT_NOW")

    def test_pair_open_on_an_authenticated_link(self):
        """an iPhone setting up again over the link it kept: the session is dropped first, then it pairs and commits"""
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.open_window()
        again = dp.Phone(Rng(91))
        self.assertEqual(setup(cam, 1, again, prev=(phones[0].id_p, phones[0].k_pair)), "R_OK")
        self.assertIn(("dropped", 1, None), cam.events)
        self.assertEqual(cam.ids(), [again.id_p])

    def test_busy_on_an_authenticated_link_keeps_its_session(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.open_window()
        cam.connect(2)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(92))), "R_OK")         # another phone holds the hold
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(93))), "R_BUSY")
        self.assertTrue(cam.authorized(1))


class Sealing(Base):
    def test_counters_replay_window_and_bad_seals(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        s = phones[0].sealer
        st = bytes.fromhex("81010d1e00000000b979379e00000000")
        frames = [s.seal(st) for _ in range(70)]                       # counters 1..70 (0 was the hello)
        self.assertGreater(cam.rx(1, frames[69]), 0)                   # 70 first
        self.assertGreater(cam.rx(1, frames[10]), 0)                   # 59 behind: inside the window
        self.assertEqual(cam.rx(1, frames[10]), E_REPLAY)              # a duplicate
        self.assertEqual(cam.rx(1, frames[5]), E_REPLAY)               # 64 behind: outside
        self.assertEqual(cam.stats().rx_replay, 2)
        self.assertTrue(cam.authorized(1))
        bad = bytearray(frames[60])
        bad[-1] ^= 1
        for i in range(31):
            self.assertEqual(cam.rx(1, bytes(bad)), E_BAD)
        self.assertEqual(cam.terms(), [])
        self.assertEqual(cam.rx(1, frames[60][:21]), E_BAD)            # the 32nd: too short counts too
        self.assertEqual(cam.terms(1), [(1, "seal")])
        self.assertEqual(cam.stats().seal_fail, 32)

    def test_dashcam_counters_rise_per_seal_and_run_out(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        ctrs = [int.from_bytes(w[:4], "little") for c, w, p in cam.tx if c == 1]
        self.assertEqual(ctrs, list(range(len(ctrs))))
        for c, w, p in cam.tx:
            self.assertEqual(phones[0].sealer.open(w), p)
        cam.L.ble_auth_debug_set_tx_ctr(cam.auth, 1, 0xFFFFFFFE)
        out = buf(48)
        self.assertEqual(cam.L.ble_auth_seal(cam.auth, cam.t, 1, HELLO, 4, out, 48), 24)   # the last counter
        self.assertEqual(cam.terms(), [])
        self.assertEqual(cam.L.ble_auth_seal(cam.auth, cam.t, 1, HELLO, 4, out, 48), E_SPENT)
        self.assertEqual(cam.terms(1), [(1, "seal")])

    def test_view_records_have_their_own_direction_and_counter(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        s = phones[0].sealer
        tx_before = [w for c, w, p in cam.tx if c == 1]
        recs = dp.view_records(dp.jpeg_gen(1000, 1), 1, 247)
        out = buf(520)
        for i, r in enumerate(recs):
            n = cam.L.ble_auth_seal_view(cam.auth, cam.t, 1, r, len(r), out, 520)
            self.assertEqual(n, len(r) + 20)
            self.assertEqual(int.from_bytes(out.raw[:4], "little"), i)   # 0, 1, 2 ... whatever TX used
            self.assertEqual(s.open_view(out.raw[:n]), r)
            self.assertEqual(s.open(out.raw[:n]), "bad")                  # not a TX frame
        self.assertEqual(cam.L.ble_auth_seal_view(cam.auth, cam.t, 1, bytes(489), 489, out, 520), E_NOT_UP)   # too long
        self.assertEqual(cam.L.ble_auth_seal_view(cam.auth, cam.t, 1, bytes(100), 100, out, 100), E_NOT_UP)   # no room
        cam.flush()
        self.assertEqual([w for c, w, p in cam.tx if c == 1], tx_before)  # the TX counter did not move
        self.assertEqual(cam.L.ble_auth_seal_view(cam.auth, cam.t, 2, recs[0], len(recs[0]), out, 520), E_NOT_UP)   # no link

    def test_nothing_before_a_session(self):
        cam, phones = paired_cam(1)
        cam.connect(1)
        out = buf(48)
        self.assertEqual(cam.L.ble_auth_seal(cam.auth, cam.t, 1, HELLO, 4, out, 48), E_NOT_UP)
        self.assertEqual(cam.rx(1, dp.seal(bytes(16), 2, 0, HELLO)), E_NOT_UP)
        self.assertEqual(cam.tx, [])

    def test_wrong_direction_key(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        s = phones[0].sealer
        self.assertEqual(cam.rx(1, dp.seal(s.k_dp, 2, 50, HELLO)), E_BAD)   # the dashcam's own key
        self.assertEqual(cam.rx(1, dp.seal(s.k_pd, 1, 50, HELLO)), E_BAD)   # the wrong direction byte
        self.assertEqual(cam.rx(1, dp.seal(s.k_pd, 3, 51, HELLO)), E_BAD)   # the VIEW direction byte


class Deadlines(Base):
    def test_unauthenticated_deadlines(self):
        cam, phones = paired_cam(1)                                    # window closed
        cam.connect(1)
        cam.at(4999)
        self.assertEqual(cam.terms(), [])
        cam.at(5000)
        self.assertEqual(cam.terms(1), [(1, "auth")])                  # no request: 5 s
        cam.connect(2)                                                 # at 5000
        self.assertEqual(session(cam, 2, phones[0], finish=False), "resp")
        cam.at(14_999)
        self.assertEqual(cam.terms(2), [])
        cam.at(15_000)
        self.assertEqual(cam.terms(2), [(2, "auth")])                  # an accepted SESSION_REQ: connect + 10 s

    def test_connected_in_the_window_30s_while_it_stays_open(self):
        cam = Cam()
        cam.connect(1)
        cam.at(29_999)
        self.assertEqual(cam.terms(), [])
        cam.at(30_000)
        self.assertEqual(cam.terms(1), [(1, "auth")])
        cam.connect(2)                                                 # at 30 s, window open
        cam.at(31_000)
        cam.L.ble_link_close_window(cam.link, cam.t)
        cam.at(35_000)                                                 # the window closed: back to 5 s from connecting
        self.assertEqual(cam.terms(2), [(2, "auth")])

    def test_another_phones_commit_ends_the_30s_of_a_link_in_the_window(self):
        cam = Cam()
        cam.connect(2)                                                 # phone B, inside the window
        cam.connect(1)
        cam.at(8000)
        self.assertEqual(cam.terms(), [])
        a = dp.Phone(Rng(1))
        self.assertEqual(setup(cam, 1, a), "R_OK")                     # phone A sets up: the window closes at its commit
        self.assertFalse(cam.window())
        cam.at(8000)
        self.assertEqual(cam.terms(), [(2, "auth")])                   # B is past connect + 5 s: cut now, not at 30 s


class Worker(Base):
    def test_results_for_a_gone_link_or_an_older_request_are_discarded(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        self.assertEqual(cam.read(1), b"\x00")                         # pending while the worker computes
        self.assertEqual(cam.state(1), "pair_computing")
        self.assertEqual(cam.write(1, p.req), 0)                       # a second one while computing: refused, and the
        self.assertEqual(cam.read(1), b"\x00")                        # read stays pending until the result
        job = cam.jobs[0]
        cam.disconnect(1)
        cam.connect(1)
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(job))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(job))
        self.assertEqual(cam.state(1), "none")                         # the new connection is untouched
        self.assertEqual(bytes(job.k_pair), bytes(32))                 # and the material wiped

    def test_a_fresh_request_after_a_lost_answer_wins(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p1 = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p1.req)
        j1 = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j1))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j1))      # PAIR_RESP ready; the phone missed it
        p2 = a.pair_open(MAC, cam.info(1)["nc"])
        cam.write(1, p2.req)
        j2 = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j2))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j2))
        fin = a.open_fin(p2, cam.read(1))
        self.assertIsNotNone(fin)
        cam.write(1, fin)
        self.assertEqual(cam.verdict(1), "R_OK")

    def test_our_own_failure_is_not_now(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        cam.write(1, a.pair_open(MAC, cam.info(1)["nc"]).req)
        job = cam.jobs[-1]
        job.ok = -2                                                     # the dashcam's X25519 or HKDF failed (an mbedTLS error)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(job))
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        self.assertEqual((cam.stats().auth_fail, cam.state(1), cam.claim()), (0, "none", 1))
        cam.at(cam.t + 2000)
        self.assertEqual(cam.terms(1), [])                             # not condemned
        p = a.pair_open(MAC, cam.info(1)["nc"])                        # it asks again within its claim
        cam.write(1, p.req)
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        self.assertEqual(j.ok, 1)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        cam.write(1, a.open_fin(p, cam.read(1)))
        self.assertEqual(cam.verdict(1), "R_OK")

    def test_a_refused_phone_key_is_bad_key(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        cam.write(1, a.pair_open(MAC, cam.info(1)["nc"]).req)
        job = cam.jobs[-1]
        job.req[34:66] = (U8 * 32)()                                   # an all-zero phone key: a low-order point
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(job))
        self.assertEqual(job.ok, -1)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(job))
        self.assertEqual((cam.verdict(1), cam.stats().auth_fail), ("R_BAD_KEY", 1))
        cam.at(cam.t + 1000)
        self.assertEqual(cam.terms(1), [(1, "key")])

    def test_a_precomputed_pair_is_used_once(self):
        cam = Cam(worker=True)
        self.assertEqual(cam.L.ble_auth_wants_pair(cam.auth, cam.t), 1)
        b, B = buf(32), buf(32)
        self.assertEqual(cam.L.ble_auth_make_pair(cam.auth, b, B), 0)
        cam.L.ble_auth_give_pair(cam.auth, b, B)
        self.assertEqual(cam.L.ble_auth_wants_pair(cam.auth, cam.t), 0)
        cam.connect(1)
        cam.connect(2)
        a = dp.Phone(Rng(1))
        cam.write(1, a.pair_open(MAC, cam.info(1)["nc"]).req)
        self.assertEqual((cam.jobs[-1].have_pair, bytes(cam.jobs[-1].B)), (1, B.raw))
        self.assertEqual(cam.L.ble_auth_wants_pair(cam.auth, cam.t), 1)   # a new one is wanted
        cam.write(1, bytes([0x11, 2]) + bytes(16))                      # (not now: still computing)
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        resp1 = cam.read(1)
        self.assertEqual(resp1[2:34], B.raw)
        cam.write(1, a.pair_open(MAC, cam.info(1)["nc"]).req)
        self.assertEqual(cam.jobs[-1].have_pair, 0)
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        self.assertNotEqual(cam.read(1)[2:34], B.raw)                  # two requests, two distinct pairs

    def test_no_pair_wanted_during_a_hold(self):
        cam = Cam()
        cam.connect(1)
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(1))), "R_OK")
        self.assertEqual(cam.L.ble_auth_wants_pair(cam.auth, cam.t), 0)   # nobody else can pair now


class Forget(Base):
    def test_forget_one_and_all(self):
        cam, phones = paired_cam(3)
        up(cam, 1, phones[1])
        self.assertEqual(cam.L.ble_auth_forget(cam.auth, cam.t, 1), 0)
        self.assertEqual(cam.ids(), [phones[0].id_p, phones[2].id_p])
        self.assertEqual(cam.terms(1), [(1, "forget")])
        self.assertEqual(len(cam.saves), 1)
        cam.disconnect(1)
        cam.connect(2)
        self.assertEqual(cam.L.ble_auth_forget(cam.auth, cam.t, 2), -1)   # not authenticated: nothing
        up(cam, 3, phones[0])
        cam.L.ble_auth_forget_all(cam.auth, cam.t)
        self.assertEqual(cam.count(), 0)
        self.assertEqual(sorted(cam.terms()), [(1, "forget"), (2, "forget"), (3, "forget")])
        cam.disconnect(3)
        cam.connect(3)
        self.assertEqual(session(cam, 3, phones[0]), "R_UNKNOWN_PHONE")

    def test_forget_all_wipes_the_provisional_phone(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        setup(cam, 1, a, commit=False)
        cam.L.ble_auth_forget_all(cam.auth, cam.t)
        self.assertEqual((cam.prov(), cam.hold().live), (None, 0))
        cam.disconnect(1)
        cam.connect(1)
        self.assertEqual(session(cam, 1, a), "R_UNKNOWN_PHONE")

    def test_command_4_asks_for_the_forget(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.rx(1, phones[0].sealer.seal(bytes.fromhex("86010400")))
        self.assertIn((DO_FORGET, 1, 0), cam.calls)                    # BLE_DO_FORGET: the glue calls ble_auth_forget


VECTORS = json.loads((Path(__file__).resolve().parent / "ble_vectors.json").read_text(encoding="utf-8"))
V2, V3 = VECTORS.get("v2"), VECTORS.get("v3")
h = bytes.fromhex


class Vectors(Base):
    """every byte of the shared v3 vectors (tools/make_auth_vectors.py, the cryptography package) through the C (mbedTLS), and
    v2's sections that apply unchanged (x25519, session, sealed)"""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if V3 is None:
            raise unittest.SkipTest("tests/ble_vectors.json has no v3 section")
        L = lib()
        L.bc_x25519_public.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        L.bc_x25519.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]

    def test_the_generator_reproduces_the_section(self):
        import hashlib
        import subprocess
        import sys
        tool = Path(__file__).resolve().parents[1] / "tools/make_auth_vectors.py"
        r = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(list(VECTORS)[-2:], ["v2", "v3"])              # v3 appended last: the file is append-only
        canon = json.dumps(V2, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(canon).hexdigest(), "59fa278ea76d21e008062f6fe819fa40c5a8c7f7a57ad0e9079e730744873d52")   # v2 frozen

    def test_info(self):
        for v in V3["info"]["valid"]:
            f = v["fields"]
            raw = bytes([f["ver"], f["proto_min"], f["proto_max"], f["fw_major"], f["fw_minor"]]) + h(f["mac"]) + \
                bytes([f["peer_bonded"], f["bond_count"], f["flags"]]) + h(f["nc"])
            self.assertEqual(raw.hex(), v["hex"])
        cam = Cam()                                                     # window open, no phone
        cam.script = [h(V3["info"]["valid"][0]["fields"]["nc"])]
        cam.connect(1)
        out = buf(30)
        cam.L.ble_auth_info(cam.auth, cam.t, 1, out)
        self.assertEqual(out.raw.hex(), V3["info"]["valid"][0]["hex"])

    def test_x25519(self):
        L, x = lib(), V2["x25519"]
        pub = buf(32)
        L.bc_x25519_public(h(x["alice_priv"]), pub)
        self.assertEqual(pub.raw.hex(), x["alice_pub"])
        out = buf(32)
        self.assertEqual(L.bc_x25519(out, h(x["alice_priv"]), h(x["bob_pub"])), 0)
        self.assertEqual(out.raw.hex(), x["shared"])

    def test_pair_derivations(self):
        L, p = lib(), V3["pair"]
        req = h(p["pair_open"])
        self.assertEqual(req[34:66].hex(), p["A"])
        outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
        self.assertEqual(L.ble_auth_pair_keys(h(p["mac"]), h(p["nc"]), req, h(p["b"]), h(p["B"]), h(p["nd"]), *outs), 0)
        self.assertEqual([o.raw.hex() for o in outs], [p["Z"], p["T_pair"], p["K_pair"], p["k_conf"], p["proof_d"], p["proof_p"]])
        pp = buf(16)
        r = p["replace"]
        ro = h(r["pair_open"])
        L.ble_auth_prev_proof(h(r["prev_K_pair"]), h(p["mac"]), h(p["nc"]), ro[2:10], ro[10:18], ro[34:66], ro[66:82], pp)
        self.assertEqual(pp.raw.hex(), r["prev_proof"])
        for v in r["relay"]:                                               # the owner's proof behind another A or Np: not that request's
            rr = h(v["pair_open"])
            self.assertEqual(rr[18:34].hex(), r["prev_proof"])
            L.ble_auth_prev_proof(h(r["prev_K_pair"]), h(p["mac"]), h(p["nc"]), rr[2:10], rr[10:18], rr[34:66], rr[66:82], pp)
            self.assertNotEqual(pp.raw.hex(), r["prev_proof"])
        bad = h(p["bad_key"]["pair_open"])
        self.assertEqual(L.ble_auth_pair_keys(h(p["mac"]), h(p["nc"]), bad, h(p["b"]), h(p["B"]), h(p["nd"]), *outs), -1)

    def pair_flow(self, cam: Cam, conn: int, req: bytes, nc: bytes, a: bytes | None = None) -> tuple[bytes, str]:
        """the request on conn (whose Nc is nc), the dashcam's key pair and Nd from the vectors: the PAIR_RESP and the verdict
        (a: the phone's private key when it is not the vectors')"""
        p = V3["pair"]
        cam.script = [bytes(16), h(p["b"]), h(p["nd"])]               # the redrawn Nc, b, Nd
        self.assertEqual(cam.write(conn, req), 0)
        resp = cam.read(conn)
        ph = dp.Phone(Rng(1), id_p=req[2:10])
        fin = ph.open_fin(dp.Pairing(req, a or h(p["a"]), b"", h(p["mac"]), nc, req[2:10]), resp)
        if fin is None:
            return resp, "no_fin"
        cam.write(conn, fin)
        return resp, cam.verdict(conn)

    def test_pair_through_the_state_machine(self):
        p = V3["pair"]
        cam = Cam()
        cam.script = [h(p["nc"])]
        cam.connect(1)
        resp, v = self.pair_flow(cam, 1, h(p["pair_open"]), h(p["nc"]))
        self.assertEqual((resp.hex(), v), (p["pair_resp"], "R_OK"))
        self.assertEqual(cam.prov().hex(), p["id_p"])
        cam = Cam()
        cam.script = [h(p["nc"])]
        cam.connect(1)
        cam.script = [bytes(16), h(p["b"]), h(p["nd"])]
        cam.write(1, h(p["bad_key"]["pair_open"]))
        self.assertEqual(cam.verdict(1), p["bad_key"]["expect"])

    def test_replace_through_the_state_machine(self):
        p, r = V3["pair"], V3["pair"]["replace"]
        cam = Cam(records=[(h(r["prev_id"]), h(r["prev_K_pair"]))])
        cam.open_window()
        cam.script = [h(p["nc"])]
        cam.connect(1)
        _, v = self.pair_flow(cam, 1, h(r["pair_open"]), h(p["nc"]))
        self.assertEqual(v, "R_OK")
        ph = dp.Phone(Rng(1), id_p=h(r["id_p"]))
        ph.k_pair = bytes.fromhex(dp.open_keys(h(p["mac"]), h(p["nc"]), h(r["pair_open"]), h(p["B"]), h(p["nd"]),
                                               dp.x25519(h(p["a"]), h(p["B"])))["K_pair"].hex())
        self.assertEqual(session(cam, 1, ph), "R_OK")
        cam.rx(1, ph.sealer.seal(HELLO))
        cam.rx(1, ph.sealer.seal(DONE))
        self.assertEqual([i.hex() for i in cam.ids()], [r["id_p"]])    # the proven earlier record replaced at the commit

    def test_relay_vectors_through_the_state_machine(self):
        """the owner's prev_proof behind the relay's own key pair (and Np): it pairs, as a new phone; prev_id's record stays"""
        p, r = V3["pair"], V3["pair"]["replace"]
        for v in r["relay"]:
            with self.subTest(desc=v["desc"]):
                cam = Cam(records=[(h(r["prev_id"]), h(r["prev_K_pair"]))])
                cam.open_window()
                cam.script = [h(p["nc"])]
                cam.connect(1)
                _, verdict = self.pair_flow(cam, 1, h(v["pair_open"]), h(p["nc"]), a=h(v["a"]))
                self.assertEqual(verdict, "R_OK")
                ph = dp.Phone(Rng(1), id_p=h(r["id_p"]))
                ph.k_pair = dp.open_keys(h(p["mac"]), h(p["nc"]), h(v["pair_open"]), h(p["B"]), h(p["nd"]), dp.x25519(h(v["a"]), h(p["B"])))["K_pair"]
                self.assertEqual(session(cam, 1, ph), "R_OK")
                cam.rx(1, ph.sealer.seal(HELLO))
                cam.rx(1, ph.sealer.seal(DONE))
                self.assertEqual([i.hex() for i in cam.ids()], [r["prev_id"], r["id_p"]])

    def session_cam(self, sec: dict, nc_key: str = "nc") -> Cam:
        cam = Cam(records=[(h(sec["id_p"]), h(sec["K_pair"]))])
        cam.script = [h(sec[nc_key])]
        cam.connect(1)
        cam.script = [h(sec["nd"])]
        self.assertEqual(cam.write(1, h(sec["session_req"])), 0)
        self.assertEqual(cam.read(1).hex(), sec["session_resp"])
        cam.write(1, h(sec["session_fin"]))
        self.assertEqual(cam.verdict(1), "R_OK")
        return cam

    def test_sessions(self):
        L = lib()
        for sec in (V2["session"], V3["session_after_pair"]):
            bid = buf(8)
            L.ble_auth_bid(h(sec["K_pair"]), h(sec["mac"]), h(sec["nc"]), bid)
            self.assertEqual(bid.raw.hex(), sec["bid"])
            outs = [buf(32), buf(16), buf(16), buf(16), buf(16), buf(16)]
            L.ble_auth_session_keys(h(sec["K_pair"]), h(sec["mac"]), h(sec["id_p"]), h(sec["np"]), h(sec["nd"]), *outs)
            self.assertEqual([o.raw.hex() for o in outs[:4]], [sec["T_s"], sec["k_dp"], sec["k_pd"], sec["k_conf"]])
            self.assertEqual("a002" + sec["nd"] + outs[4].raw.hex(), sec["session_resp"])
            self.assertEqual("2102" + outs[5].raw.hex(), sec["session_fin"])
            self.assertTrue(self.session_cam(sec).authorized(1))

    def test_results(self):
        for r in V2["result"] + V3["results"]:
            self.assertEqual(r["hex"], "e002" + format(r["code"], "02x"))
        self.assertEqual({r["name"]: r["code"] for r in V3["results"]}, {"R_BAD_KEY": 10, "R_EXPIRED": 11})
        self.assertEqual(self.session_cam(V2["session"]).read(1).hex(), "e00200")

    def test_sealed(self):
        L, s = lib(), V2["session"]
        keys = {"k_dp": h(s["k_dp"]), "k_pd": h(s["k_pd"])}
        for v in V2["sealed"]:
            with self.subTest(v["desc"]):
                plain = h(v["plain"])
                out = buf(48)
                n = L.ble_auth_seal_raw(keys[v["key"]], v["dir"], v["ctr"], plain, len(plain), out)
                self.assertEqual(out.raw[:n].hex(), v["wire"])
                o, c = buf(48), U32()
                self.assertEqual(L.ble_auth_open_raw(keys[v["key"]], v["dir"], h(v["wire"]), n, o, ctypes.byref(c)), len(plain))
                self.assertEqual((o.raw[:len(plain)], c.value), (plain, v["ctr"]))

    def test_sealed_invalid_through_a_session(self):
        s = V2["session"]
        for v in V2["sealed_invalid"]:
            with self.subTest(v["desc"]):
                cam = self.session_cam(s)
                for c in v.get("accepted", []):
                    self.assertGreater(cam.rx(1, dp.seal(h(s["k_pd"]), 2, c, bytes.fromhex("86010700"))), 0)
                got = cam.rx(1, h(v["wire"]))
                outcome = "bad" if got == E_BAD else "replay" if got == E_REPLAY else "ok" if got > 0 else str(got)
                self.assertEqual(outcome, v["expect"])

    def test_view_sealed(self):
        L = lib()
        k_dp = h(V3["session_after_pair"]["k_dp"])
        for v in V3["view"]["sealed"]:
            with self.subTest(v["desc"]):
                rec = h(v["record"])
                out = buf(520)
                n = L.ble_auth_seal_raw(k_dp, 3, v["ctr"], rec, len(rec), out)
                self.assertEqual(out.raw[:n].hex(), v["wire"])
                o, c = buf(520), U32()
                self.assertEqual(L.ble_auth_open_raw(k_dp, 3, h(v["wire"]), n, o, ctypes.byref(c)), len(rec))
                self.assertEqual((o.raw[:len(rec)], c.value), (rec, v["ctr"]))
        for v in V3["view"]["sealed_invalid"]:
            with self.subTest(v["desc"]):
                w = h(v["wire"])
                got = L.ble_auth_open_raw(k_dp, 3, w, len(w), buf(520), ctypes.byref(U32()))
                self.assertEqual(got < 0, v["expect"] == "bad")
        # the dashcam's own VIEW seal: counters 0, 1 after the session of the vectors, the records of chunks[0]
        cam = self.session_cam(V3["session_after_pair"])
        for v in V3["view"]["sealed"][:2]:
            out = buf(520)
            rec = h(v["record"])
            n = cam.L.ble_auth_seal_view(cam.auth, cam.t, 1, rec, len(rec), out, 520)
            self.assertEqual(out.raw[:n].hex(), v["wire"])


class V3Phone(unittest.TestCase):
    """the v3 section from the phone's side (tests/dp_phone.py alone): the pairing's key confirmation, the replacement proof,
    the session that follows, the VIEW records reassembled and opened in direction 3"""

    @classmethod
    def setUpClass(cls) -> None:
        if dp is None or V3 is None:
            raise unittest.SkipTest("no cryptography package or no v3 section")

    def test_pairing_and_session(self):
        p = V3["pair"]
        ph = dp.Phone(Rng(1), id_p=h(p["id_p"]))
        req = h(p["pair_open"])
        self.assertEqual((len(req), req[0], req[1], req[34:66].hex()), (82, 0x12, 2, p["A"]))
        fin = ph.open_fin(dp.Pairing(req, h(p["a"]), b"", h(p["mac"]), h(p["nc"]), h(p["id_p"])), h(p["pair_resp"]))
        self.assertEqual((fin.hex(), ph.k_pair.hex()), (p["pair_fin"], p["K_pair"]))
        bad = bytearray(h(p["pair_resp"]))
        bad[-1] ^= 1                                                   # a changed answer fails the key confirmation
        self.assertIsNone(dp.Phone(Rng(1)).open_fin(dp.Pairing(req, h(p["a"]), b"", h(p["mac"]), h(p["nc"]), h(p["id_p"])), bytes(bad)))
        r = p["replace"]
        self.assertEqual(dp.replace_proof(h(r["prev_K_pair"]), h(p["mac"]), h(p["nc"]), h(r["id_p"]), h(r["prev_id"]), h(p["A"]), h(p["np"])).hex(),
                         r["prev_proof"])
        self.assertEqual(h(r["pair_open"])[10:18].hex(), r["prev_id"])
        for v in r["relay"]:                                           # the owner's proof carried over to the relay's own A (and Np)
            rr = h(v["pair_open"])
            self.assertEqual((rr[18:34].hex(), rr[34:66].hex(), dp.x25519_public(h(v["a"])).hex()), (r["prev_proof"], v["A"], v["A"]))
            self.assertNotEqual(dp.replace_proof(h(r["prev_K_pair"]), h(p["mac"]), h(p["nc"]), rr[2:10], rr[10:18], rr[34:66], rr[66:82]), rr[18:34])
        with self.assertRaises(ValueError):
            dp.x25519(h(p["b"]), h(p["bad_key"]["A"]))
        s = V3["session_after_pair"]
        self.assertEqual(s["K_pair"], p["K_pair"])
        k = dp.session_keys(h(s["K_pair"]), h(s["mac"]), h(s["id_p"]), h(s["np"]), h(s["nd"]))
        self.assertEqual((k["k_dp"].hex(), k["k_pd"].hex()), (s["k_dp"], s["k_pd"]))
        self.assertEqual(dp.bid(h(s["K_pair"]), h(s["mac"]), h(s["nc"])).hex(), s["bid"])

    def test_view(self):
        k_dp = h(V3["session_after_pair"]["k_dp"])
        for c in V3["view"]["chunks"]:
            with self.subTest(c["desc"]):
                a = dp.ViewAssembler()
                for r in c["records"]:
                    self.assertLessEqual(len(h(r)) + 23, c["mtu"])
                    a.put(h(r))
                self.assertEqual(a.images, [(c["frame"], h(c["jpeg"]))])
                self.assertEqual(h(c["jpeg"]), dp.jpeg_gen(c["jpeg_len"], c["frame"]))
        s = dp.Sealer(k_dp, bytes(16))
        for v in V3["view"]["sealed"]:
            self.assertEqual(s.open_view(h(v["wire"])), h(v["record"]))
            self.assertEqual(dp.seal(k_dp, 3, v["ctr"], h(v["record"])).hex(), v["wire"])
        for v in V3["view"]["sealed_invalid"]:
            s = dp.Sealer(k_dp, bytes(16))
            for c in v.get("accepted", []):
                self.assertTrue(s.view_win.accept(c))
            self.assertEqual(s.open_view(h(v["wire"])) if v["expect"] != "ok" else "ok", v["expect"])


class Property(Base):
    def test_randomized(self):
        """5000 steps of connects, disconnects, AUTH writes (valid and junk), reads, sealed RX (valid, junk, replayed, setup
        done and cancel), window changes and time, against the invariants of docs/BLE_PROTOCOL.md section 2.2."""
        rng = random.Random(2024)
        cam, owners = paired_cam(2)
        known = {p.id_p: p for p in owners}
        phones: dict[int, object] = {}
        captured: list[tuple[int, bytes]] = []
        claim_start: dict[int, int] = {}
        committed_in_window = 0
        for step in range(5000):
            op = rng.random()
            conns = [c for c in (1, 2) if cam.state(c) != "-"]
            if op < 0.08:
                c = rng.choice([1, 2])
                if cam.state(c) == "-":
                    cam.connect(c)
                    phones[c] = rng.choice(owners + list(known.values())[-2:] + [dp.Phone(Rng(rng.randrange(1 << 30)))])
            elif op < 0.12 and conns:
                c = rng.choice(conns)
                cam.disconnect(c)
                claim_start.pop(c, None)
            elif op < 0.17:
                cam.at(cam.t + rng.choice([10, 300, 1000, 4000, 16000, 61000]))
            elif op < 0.19:
                cam.open_window(rng.choice([WSRC_BUTTON, WSRC_CONSOLE]))
                committed_in_window = 0
            elif op < 0.20:
                cam.L.ble_link_close_window(cam.link, cam.t)
            elif conns:
                c = rng.choice(conns)
                ph = phones.get(c) or dp.Phone(Rng(1))
                kind = rng.random()
                before = cam.snapshot(c)
                if kind < 0.15:                                      # junk
                    junk = bytes([rng.choice([0x10, 0x11, 0x12, 0x20, 0x21, 0x33]), rng.choice([1, 2, 3])]) + rng.randbytes(rng.randrange(0, 100))
                    st = cam.write(c, junk)
                    self.assertIn(st, (0, 0x80))
                    if st == 0x80:
                        self.assertEqual(cam.snapshot(c), before)
                elif kind < 0.35:
                    claim_was = cam.claim()
                    v = pair(cam, c, ph)
                    if cam.claim() == c and claim_was != c:
                        claim_start[c] = cam.t
                    if v == "R_OK":
                        known[ph.id_p] = ph
                        self.assertEqual(cam.prov(), ph.id_p)
                elif kind < 0.55:
                    if getattr(ph, "k_pair", None) is not None:
                        session(cam, c, ph)
                elif kind < 0.75 and getattr(ph, "sealer", None) is not None and cam.authorized(c):
                    frame = rng.choice([bytes.fromhex("81010d1e00000000b979379e00000000"), HELLO, DONE, CANCEL])
                    w = ph.sealer.seal(frame)
                    captured.append((c, w))
                    n_before = cam.count()
                    cam.rx(c, w)
                    if cam.count() > n_before:                       # a commit (a new phone stored)
                        committed_in_window += 1
                        self.assertLessEqual(committed_in_window, 1, "one commit per window opening")
                elif captured:
                    c2, w = rng.choice(captured)
                    if c2 in conns:
                        self.assertLess(cam.rx(c2, w), 0)            # a replayed frame never opens again
                self.assertIn(cam.write(c, b"\x00"), (0x80,))         # always malformed
            # invariants
            ids = set(cam.ids())
            self.assertLessEqual(len(ids), 4)
            self.assertTrue(ids <= set(known), "a record only from a valid FIN")
            self.assertEqual(cam.prov() is not None, bool(cam.hold().live), "a provisional phone exactly while a hold lasts")
            if cam.hold().live:
                self.assertTrue(cam.window())
                self.assertIsNone(cam.claim())
                self.assertEqual(cam.adv(), "00f1")
            for c in (1, 2):
                if cam.authorized(c):
                    self.assertIn(cam.state(c), ("up", "up_rekey"))
            hc = cam.claim()
            if hc is not None and hc in claim_start:
                self.assertLess(cam.t - claim_start[hc], 15_000)
        self.assertGreater(cam.stats().pair_ok + cam.stats().auth_ok, 0)


if __name__ == "__main__":
    unittest.main()
