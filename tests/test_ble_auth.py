"""The link v2 authentication core (firmware/xiao_esp32s3_sense/main/ble_auth.c with ble_link.c, docs/BLE_PROTOCOL.md sections
2.2 and 3.3) on the host through ctypes, driven by the independent Python phone of tests/dp_phone.py: the eFuse label block,
the code text and link, every derivation against the reference, the records blob, INFO, the PAIR_REQ checks in their order
(a malformed write changes nothing; checks 2-7 change only the read value; check 8 redraws Nc pass or fail), the claim's
fixed 15 s, PAIR_FIN and storing (eviction, a proven prev_id, an unproven one, R_STORE_FAILED), the one-time code, sessions
and re-handshakes, a PAIR_REQ on an authenticated link, sealed frames (counters, replay window, 32 bad seals), the
deadlines, the worker's generation check and precomputed pairs, forgetting, and a randomized property run.  Skipped without
the cryptography package or the mbedTLS tree."""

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
S = bytes(range(16))
R = dict(dp.R) if dp else {}
TERM = {0: "auth", 1: "seal", 2: "proof", 3: "code", 4: "claim", 5: "forget", 6: "replaced"}
ST = ["none", "pair_computing", "pair_wait_fin", "session_wait", "up", "up_rekey"]
E_BAD, E_REPLAY, E_NOT_UP, E_SPENT = -1, -2, -3, -4
EV = {1: "up", 2: "rekey", 3: "dropped", 4: "paired"}
DO_TERMINATE, DO_PAIRED_CHIME, DO_WINDOW = 8, 3, 10
HELLO = bytes.fromhex("86010700")


class LinkConfig(ctypes.Structure):
    _fields_ = [("boot_id", U32), ("ack_ms", U32), ("bond_count", U8)]


class AuthConfig(ctypes.Structure):
    _fields_ = [("rand", RAND), ("rand_user", P), ("save", SAVE), ("post_job", POST), ("notify", NOTIFY), ("user", P),
                ("mac", U8 * 6), ("fw_major", U8), ("fw_minor", U8)]


class Job(ctypes.Structure):
    _fields_ = [("conn", U16), ("gen", U32), ("mac", U8 * 6), ("nc", U8 * 16), ("code", U8 * 16), ("req", U8 * 98), ("have_pair", U8),
                ("b", U8 * 32), ("B", U8 * 32), ("ok", ctypes.c_int8), ("nd", U8 * 16), ("proof_d", U8 * 16), ("proof_p", U8 * 16),
                ("k_pair", U8 * 32)]


class AuthStats(ctypes.Structure):
    _fields_ = [(n, U32) for n in ("auth_ok", "auth_fail", "pair_ok", "seal_fail", "rx_replay", "rekey_ok")]


class Tx(ctypes.Structure):
    _fields_ = [("conn", U16), ("len", U8), ("buf", U8 * 20), ("token", U32), ("is_event", U8), ("slot", U8)]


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
            "ble_link_tick": ([P, U32], None), "ble_link_open_window": ([P, U32, U32], None), "ble_link_close_window": ([P, U32], None),
            "ble_link_window_open": ([P, U32], ctypes.c_int), "ble_link_authorized": ([P, U16], ctypes.c_int),
            "ble_link_on_rx": ([P, U32, U16, B, S_], None), "ble_link_tx_next": ([P, U32, ctypes.c_uint, ctypes.POINTER(Tx)], ctypes.c_int),
            "ble_link_tx_done": ([P, U32, ctypes.POINTER(Tx), ctypes.c_int], None),
            "ble_link_claim_conn": ([P, U32, ctypes.POINTER(U16)], ctypes.c_int), "ble_link_holds_claim": ([P, U32, U16], ctypes.c_int),
            "ble_link_once_code": ([P, U32, B], ctypes.c_int),
            "ble_auth_init": ([P, ctypes.POINTER(AuthConfig), P], None), "ble_auth_set_code": ([P, B], None),
            "ble_auth_keyed": ([P], ctypes.c_int), "ble_auth_label_parse": ([B, B], ctypes.c_int), "ble_auth_label_build": ([B, B], None),
            "ble_auth_load": ([P, B, S_], ctypes.c_int), "ble_auth_serialize": ([P, B, S_], S_), "ble_auth_count": ([P], ctypes.c_int),
            "ble_auth_record_id": ([P, ctypes.c_int, B], ctypes.c_int),
            "ble_auth_on_connect": ([P, U32, U16], None), "ble_auth_on_disconnect": ([P, U16], None),
            "ble_auth_info": ([P, U32, U16, B], None), "ble_auth_write": ([P, U32, U16, U16, B, S_], ctypes.c_int),
            "ble_auth_read": ([P, U16, B, S_], S_), "ble_auth_compute": ([P, P], None), "ble_auth_install": ([P, U32, P], None),
            "ble_auth_wants_pair": ([P, U32], ctypes.c_int), "ble_auth_make_pair": ([P, B, B], ctypes.c_int),
            "ble_auth_give_pair": ([P, B, B], None),
            "ble_auth_seal": ([P, U32, U16, B, S_, B, S_], ctypes.c_int), "ble_auth_open": ([P, U32, U16, B, S_, B, S_], ctypes.c_int),
            "ble_auth_forget": ([P, U32, U16], ctypes.c_int), "ble_auth_forget_all": ([P, U32], None),
            "ble_auth_stats": ([P, ctypes.POINTER(AuthStats)], None), "ble_auth_link_state": ([P, U16], ctypes.c_int),
            "ble_auth_debug_set_tx_ctr": ([P, U16, U32], None),
            "ble_auth_check_byte": ([B, ctypes.c_int], U8), "ble_auth_code_text": ([B, ctypes.c_int, ctypes.c_int, B], None),
            "ble_auth_code_parse": ([B, B], ctypes.c_int), "ble_auth_link_text": ([B, B, B, ctypes.c_int, B, S_], ctypes.c_int),
            "ble_auth_pair_tag": ([B, B, B, B, B], None), "ble_auth_prev_proof": ([B, B, B, B, B], None),
            "ble_auth_pair_keys": ([B, B, B, B, B, B, B, B, B, B, B, B, B], ctypes.c_int), "ble_auth_bid": ([B, B, B, B], None),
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

    def __init__(self, records: list[tuple[bytes, bytes]] = (), keyed: bool = True, code: bytes = S, seed: int = 7, worker: bool = False,
                 t: int = 0) -> None:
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
        acfg = AuthConfig(self._rand, None, self._save, self._post if worker else POST(), self._notify, None, (U8 * 6)(*MAC), 3, 4)
        self.L.ble_auth_init(self.auth, ctypes.byref(acfg), self.link)
        if keyed:
            self.L.ble_auth_set_code(self.auth, code)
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
        return dp.R_NAME[r[2]]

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

    def chimes(self) -> int:
        return sum(1 for w, _, _ in self.calls if w == DO_PAIRED_CHIME)

    def window(self) -> bool:
        return bool(self.L.ble_link_window_open(self.link, self.t))

    def open_window(self) -> None:
        self.L.ble_link_open_window(self.link, self.t, 120_000)
        self.flush()

    def claim(self) -> int | None:
        c = U16()
        return c.value if self.L.ble_link_claim_conn(self.link, self.t, ctypes.byref(c)) else None

    def count(self) -> int:
        return self.L.ble_auth_count(self.auth)

    def ids(self) -> list[bytes]:
        out = []
        for i in range(self.count()):
            b = buf(8)
            assert self.L.ble_auth_record_id(self.auth, i, b) == 0
            out.append(b.raw)
        return out

    def stats(self) -> AuthStats:
        s = AuthStats()
        self.L.ble_auth_stats(self.auth, ctypes.byref(s))
        return s

    def authorized(self, conn: int) -> bool:
        return bool(self.L.ble_link_authorized(self.link, conn))

    def snapshot(self, conn: int) -> tuple:
        """everything a malformed write must not change"""
        blob = buf(200)
        n = self.L.ble_auth_serialize(self.auth, blob, 200)
        return (self.read(conn), self.info(conn)["nc"], self.state(conn), self.claim(), blob.raw[:n], self.window(), len(self.calls))


def blob_of(records: list[tuple[bytes, bytes]]) -> bytes:
    """a records blob as the firmware writes it (an independent encoder)"""
    import struct
    import zlib
    body = bytes([1, len(records)]) + struct.pack("<I", len(records))
    for i, (id_p, k) in enumerate(records):
        body += id_p + k + struct.pack("<I", i + 1)
    return body + struct.pack("<I", zlib.crc32(body))


# --- the phone's steps -------------------------------------------------------------------------------------
def pair(cam: Cam, conn: int, phone, code: bytes = S, prev=None, fin: bool = True, **kw) -> str:
    """PAIR_REQ, the answer, PAIR_FIN: the final verdict ('R_OK' ...) or the PAIR_REQ verdict when it did not answer"""
    nc = cam.info(conn)["nc"]
    p = phone.pair_req(code, MAC, nc, prev=prev, **kw)
    assert cam.write(conn, p.req) == 0
    resp = cam.read(conn)
    if resp[0] != dp.REC_PAIR_RESP:
        return dp.R_NAME[resp[2]] if resp[0] == dp.REC_RESULT else "pending"
    f = phone.pair_fin(p, resp)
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
        return dp.R_NAME[resp[2]]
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
class Label(Base):
    def test_efuse_block(self):
        L = lib()
        blk = dp.label_block(S)
        out = buf(16)
        self.assertEqual(L.ble_auth_label_parse(blk, out), 1)
        self.assertEqual(out.raw, S)
        self.assertEqual(L.ble_auth_label_parse(blk + b"\xff" * 8, out), 1)            # bytes 24-31 are not part of it
        self.assertEqual(L.ble_auth_label_parse(bytes(24), out), 0)                    # blank: unkeyed
        bad = bytearray(blk)
        bad[22] ^= 1
        self.assertEqual(L.ble_auth_label_parse(bytes(bad), out), 0)                   # CRC
        self.assertEqual(L.ble_auth_label_parse(b"DPK2" + blk[4:], out), 0)            # magic
        self.assertEqual(L.ble_auth_label_parse(dp.label_block(bytes(16)), out), 0)    # an all-zero code is no code
        built = buf(24)
        L.ble_auth_label_build(S, built)
        self.assertEqual(built.raw, blk)

    def test_code_text_parse_and_link(self):
        L = lib()
        rng = Rng(3)
        for i in range(300):
            s = rng(16)
            for kind, k in ((dp.LABEL, 0), (dp.ONCE, 1)):
                text = buf(35)
                L.ble_auth_code_text(s, k, 1, text)
                self.assertEqual(text.value.decode(), dp.code_text(s, kind))
                L.ble_auth_code_text(s, k, 0, text)
                self.assertEqual(text.value.decode(), dp.code_text(s, kind, dashes=False))
                self.assertEqual(L.ble_auth_check_byte(s, k), dp.check_byte(s, kind))
                if dp.check_byte(s, dp.LABEL) != dp.check_byte(s, dp.ONCE):
                    out = buf(16)
                    self.assertEqual(L.ble_auth_code_parse(dp.code_text(s, kind).encode(), out), k)
                    self.assertEqual(out.raw, s)
        link = buf(128)
        n = L.ble_auth_link_text(b"pair.example.com", MAC, S, 0, link, 128)
        self.assertEqual(link.value.decode(), dp.link_text("pair.example.com", MAC, S))
        self.assertEqual(n, len(link.value))
        self.assertEqual(L.ble_auth_link_text(b"pair.example.com", MAC, S, 0, link, n), -1)   # no room for the NUL

    def test_parse_aliases_and_refusals(self):
        L = lib()
        text = dp.code_text(S)
        out = buf(16)
        for alias in (text.lower(), text.replace("-", " "), text.replace("-", ""), text.replace("1", "I").replace("0", "O"),
                      text.replace("1", "l")):
            with self.subTest(alias=alias):
                self.assertEqual(L.ble_auth_code_parse(alias.encode(), out), 0)
                self.assertEqual(out.raw, S)
        plain = text.replace("-", "")
        last = dp.CROCKFORD[(dp.CROCKFORD.index(plain[-1]) ^ 1)]
        for bad in (plain[:-1], plain + "0", plain[:5] + "U" + plain[6:], plain[:-1] + last, "#" + plain[1:],
                    dp.code_text(bytes([1]) + S[1:])[:-1] + plain[-1]):
            with self.subTest(bad=bad):
                self.assertEqual(L.ble_auth_code_parse(bad.encode(), out), -1)
                self.assertIsNone(dp.code_parse(bad))


class Derivations(Base):
    def test_against_the_reference(self):
        L = lib()
        rng = Rng(5)
        for _ in range(50):
            code, nc, nd, np = rng(16), rng(16), rng(16), rng(16)
            ph = dp.Phone(rng)
            req = ph.pair_req(code, MAC, nc).req
            tag = buf(16)
            L.ble_auth_pair_tag(code, MAC, nc, req, tag)
            self.assertEqual(tag.raw, req[82:])
            b = rng(32)
            B = dp.x25519_public(b)
            outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
            self.assertEqual(L.ble_auth_pair_keys(code, MAC, nc, req, b, B, nd, *outs), 0)
            ref = dp.pair_keys(code, MAC, nc, req, B, nd, dp.x25519(b, req[34:66]))
            self.assertEqual([o.raw for o in outs], [dp.x25519(b, req[34:66]), ref["T_pair"], ref["K_pair"], ref["k_conf"],
                                                     ref["proof_d"], ref["proof_p"]])
            k_pair, id_p = rng(32), rng(8)
            pp, bd = buf(16), buf(8)
            L.ble_auth_prev_proof(k_pair, MAC, nc, id_p, pp)
            self.assertEqual(pp.raw, dp.prev_proof(k_pair, MAC, nc, id_p))
            L.ble_auth_bid(k_pair, MAC, nc, bd)
            self.assertEqual(bd.raw, dp.bid(k_pair, MAC, nc))
            so = [buf(32), buf(16), buf(16), buf(16), buf(16), buf(16)]
            L.ble_auth_session_keys(k_pair, MAC, id_p, np, nd, *so)
            sref = dp.session_keys(k_pair, MAC, id_p, np, nd)
            self.assertEqual([o.raw for o in so], [sref[k] for k in ("T_s", "k_dp", "k_pd", "k_conf", "proof_d", "proof_p")])
            for d in (1, 2):
                frame, ctr = rng(rng.r.randrange(2, 21)), rng.r.randrange(0, 2 ** 32 - 1)
                w = buf(48)
                n = L.ble_auth_seal_raw(sref["k_dp"], d, ctr, frame, len(frame), w)
                self.assertEqual(w.raw[:n], dp.seal(sref["k_dp"], d, ctr, frame))
                o, c = buf(48), U32()
                self.assertEqual(L.ble_auth_open_raw(sref["k_dp"], d, w.raw[:n], n, o, ctypes.byref(c)), len(frame))
                self.assertEqual((o.raw[:len(frame)], c.value), (frame, ctr))
                self.assertEqual(L.ble_auth_open_raw(sref["k_dp"], 3 - d, w.raw[:n], n, o, ctypes.byref(c)), -1)   # the other direction

    def test_a_low_order_phone_key_is_refused(self):
        L = lib()
        ph = dp.Phone(Rng(1))
        req = bytearray(ph.pair_req(S, MAC, bytes(16)).req)
        req[34:66] = bytes(32)
        b = bytes(range(32))
        outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
        self.assertEqual(L.ble_auth_pair_keys(S, MAC, bytes(16), bytes(req), b, dp.x25519_public(b), bytes(16), *outs), -1)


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
                         (1, 2, 2, (3, 4), MAC, 0, 0))
        self.assertEqual(a["flags"], 0x05)               # window open, keyed
        self.assertNotEqual(a["nc"], b["nc"])            # one Nc per link
        self.assertEqual(cam.info(1)["nc"], a["nc"])      # stable until a tag check
        self.assertEqual(Cam(keyed=False).info(9)["flags"], 0x01)
        self.assertEqual(cam.info(9)["nc"], bytes(16))    # not a link
        cam2, _ = paired_cam(1)
        cam2.connect(1)
        self.assertEqual((cam2.info(1)["flags"], cam2.info(1)["bond_count"]), (0x04, 1))   # keyed, window closed


class PairReq(Base):
    def setUp(self):
        self.cam = Cam()
        self.cam.connect(1)
        self.phone = dp.Phone(Rng(21))

    def test_a_malformed_write_is_0x80_and_changes_nothing(self):
        cam = self.cam
        req = self.phone.pair_req(S, MAC, cam.info(1)["nc"]).req
        before = cam.snapshot(1)
        for bad in (req[:-1], req + b"\x00", bytes([0x10, 1]) + req[2:], bytes([0x12, 2]) + req[2:], b"", b"\x10", bytes([0x11, 2]) + bytes(15),
                    bytes([0x20, 2]) + bytes(25), bytes([0x21, 2]) + bytes(17), bytes([0x90, 2]) + bytes(64)):
            with self.subTest(bad=bad[:3].hex()):
                self.assertEqual(cam.write(1, bad), 0x80)
                self.assertEqual(cam.snapshot(1), before)

    def test_checks_2_to_7_change_only_the_read_value(self):
        cases = []
        cam = Cam(keyed=False)
        cam.connect(1)
        cases.append((cam, "R_UNKEYED", 247))
        cam = Cam()
        cam.connect(1)
        cases.append((cam, "R_MTU", 42))
        cam = Cam()
        cam.connect(1)
        cam.L.ble_link_close_window(cam.link, 0)
        cases.append((cam, "R_NOT_NOW", 247))            # window closed
        for cam, want, mtu in cases:
            with self.subTest(want=want):
                nc = cam.info(1)["nc"]
                before = cam.snapshot(1)
                self.assertEqual(cam.write(1, self.phone.pair_req(S, MAC, nc).req, mtu=mtu), 0)
                self.assertEqual(cam.verdict(1), want)
                after = cam.snapshot(1)
                self.assertEqual(after[1:], before[1:])   # no Nc redraw, no claim, no record, window, no side effect
                self.assertEqual(cam.terms(), [])

    def test_check_order(self):
        """unkeyed beats a low MTU; the MTU beats a closed window; a closed window beats busy; busy beats a stored id"""
        cam = Cam(keyed=False)
        cam.connect(1)
        cam.write(1, self.phone.pair_req(S, MAC, cam.info(1)["nc"]).req, mtu=23)
        self.assertEqual(cam.verdict(1), "R_UNKEYED")
        cam = Cam()
        cam.connect(1)
        cam.L.ble_link_close_window(cam.link, 0)
        cam.write(1, self.phone.pair_req(S, MAC, cam.info(1)["nc"]).req, mtu=23)
        self.assertEqual(cam.verdict(1), "R_MTU")
        # busy (check 6) before the id check (7), and a closed window (5) before busy
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        cam.connect(2)
        other = dp.Phone(Rng(5))
        self.assertEqual(pair(cam, 1, other, fin=False), "resp")       # 1 holds the claim
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(6)), id_p=phones[0].id_p), "R_BUSY")
        self.assertEqual(cam.L.ble_link_holds_claim(cam.link, cam.t, 1), 1)
        cam.at(125_000)                                                # the window timed out; 1's claim long gone
        self.assertEqual(cam.terms(1), [(1, "claim")])
        cam.disconnect(1)
        cam.disconnect(2)
        cam.connect(3)
        self.assertEqual(pair(cam, 3, dp.Phone(Rng(7))), "R_NOT_NOW")

    def test_id_in_use_keeps_nc(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        nc = cam.info(1)["nc"]
        for id_p in (phones[0].id_p, bytes(8)):
            with self.subTest(id_p=id_p.hex()):
                self.assertEqual(cam.write(1, dp.Phone(Rng(2)).pair_req(S, MAC, nc, id_p=id_p).req), 0)
                self.assertEqual(cam.verdict(1), "R_ID_IN_USE")
                self.assertEqual(cam.info(1)["nc"], nc)                 # so the phone retries at once with a new id
                self.assertIsNone(cam.claim())
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(3))), "R_OK")         # same Nc, new id: accepted

    def test_wrong_code_condemns_redraws_and_never_locks_out_another_link(self):
        cam = self.cam
        cam.connect(2)
        nc = cam.info(1)["nc"]
        self.assertEqual(cam.write(1, self.phone.pair_req(bytes(16), MAC, nc).req), 0)
        self.assertEqual(cam.verdict(1), "R_WRONG_CODE")
        self.assertNotEqual(cam.info(1)["nc"], nc)                      # redrawn on a failed tag too
        self.assertEqual(cam.stats().auth_fail, 1)
        self.assertIsNone(cam.claim())
        cam.at(10)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(4))), "R_OK")         # 10 ms later, another link pairs
        # the condemned link: every write answers R_NOT_NOW, the read keeps serving, and it ends 1 s after the verdict
        cam.at(900)
        self.assertEqual(cam.terms(1), [])
        self.assertEqual(cam.write(1, self.phone.pair_req(S, MAC, cam.info(1)["nc"]).req), 0)
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        cam.at(999)
        self.assertEqual(cam.terms(1), [])
        cam.at(1000)
        self.assertEqual(cam.terms(1), [(1, "code")])
        cam.at(5000)
        self.assertEqual(cam.terms(1), [(1, "code")])                  # once

    def test_a_captured_request_is_useless_elsewhere_and_later(self):
        cam = self.cam
        cam.connect(2)
        req = self.phone.pair_req(S, MAC, cam.info(1)["nc"]).req
        self.assertEqual(cam.write(2, req), 0)                          # on another link (its own Nc)
        self.assertEqual(cam.verdict(2), "R_WRONG_CODE")
        self.assertEqual(cam.write(1, req), 0)                          # the right link: accepted once ...
        self.assertEqual(cam.read(1)[0], dp.REC_PAIR_RESP)
        cam.disconnect(1)
        cam.connect(1)
        self.assertEqual(cam.write(1, req), 0)                          # ... and on a later connection, refused
        self.assertEqual(cam.verdict(1), "R_WRONG_CODE")

    def test_the_captured_nc_completes_the_pairing(self):
        cam = self.cam
        nc = cam.info(1)["nc"]
        p = self.phone.pair_req(S, MAC, nc)
        cam.write(1, p.req)
        self.assertNotEqual(cam.info(1)["nc"], nc)
        fin = self.phone.pair_fin(p, cam.read(1))
        self.assertIsNotNone(fin)                                       # proven over the Nc read before the request
        self.assertEqual(cam.write(1, fin), 0)
        self.assertEqual(cam.verdict(1), "R_OK")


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
        nc = cam.info(1)["nc"]
        p = a.pair_req(S, MAC, nc)
        cam.write(1, p.req)
        cam.at(BOOT + 6000)                                             # the 10-minute window timed out
        self.assertFalse(cam.window())
        self.assertEqual(cam.claim(), 1)
        cam.write(1, a.pair_fin(p, cam.read(1)))
        self.assertEqual(cam.verdict(1), "R_OK")                        # stored within the claim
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
        p = a.pair_req(S, MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        fin = a.pair_fin(p, cam.read(1))
        cam.open_window()                                              # the 5 presses during the claim
        cam.write(1, fin)
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        self.assertEqual(cam.count(), 0)


class PairFin(Base):
    def test_right_fin_stores_chimes_and_closes(self):
        cam = Cam()
        cam.at(500)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        self.assertEqual(pair(cam, 1, a), "R_OK")
        self.assertEqual((cam.count(), cam.ids()), (1, [a.id_p]))
        self.assertEqual(len(cam.saves), 1)
        self.assertEqual(cam.chimes(), 1)
        self.assertFalse(cam.window())
        self.assertIsNone(cam.claim())
        self.assertFalse(cam.authorized(1))                             # not yet: its session comes next
        self.assertEqual(cam.events, [("paired", 1, a.id_p)])
        self.assertEqual(cam.stats().pair_ok, 1)
        self.assertEqual(cam.info(1)["bond_count"], 1)
        cam.at(10_499)                                                  # the deadline: FIN + 10 s
        self.assertEqual(cam.terms(1), [])
        cam.at(10_500)
        self.assertEqual(cam.terms(1), [(1, "auth")])

    def test_wrong_fin_condemns(self):
        cam = Cam()
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_req(S, MAC, cam.info(1)["nc"])
        cam.write(1, p.req)
        a.pair_fin(p, cam.read(1))
        cam.write(1, bytes([0x11, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_WRONG_PROOF")
        self.assertEqual(cam.count(), 0)
        cam.at(1000)
        self.assertEqual(cam.terms(1), [(1, "proof")])

    def test_store_failure_keeps_everything(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.save_fail = True
        cam.connect(1)
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(1))), "R_STORE_FAILED")
        self.assertEqual(cam.ids(), [phones[0].id_p])
        self.assertEqual(cam.chimes(), 0)
        self.assertTrue(cam.window())
        self.assertEqual(cam.state(1), "none")
        self.assertEqual(cam.claim(), 1)                                # the claim runs to its fixed end
        cam.save_fail = False
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(2))), "R_OK")        # a new request on a fresh Nc

    def test_fin_without_a_pairing_is_not_now(self):
        cam = Cam()
        cam.connect(1)
        cam.write(1, bytes([0x11, 2]) + bytes(16))
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")
        self.assertEqual(cam.terms(), [])


class Store(Base):
    def test_store_full_replaces_the_oldest_not_authenticated(self):
        cam, phones = paired_cam(4)
        up(cam, 1, phones[0])                                           # phone 0 (the oldest) is authenticated now
        cam.open_window()
        cam.connect(2)
        new = dp.Phone(Rng(50))
        self.assertEqual(pair(cam, 2, new), "R_OK")
        self.assertEqual(cam.ids(), [phones[0].id_p, phones[2].id_p, phones[3].id_p, new.id_p])   # phone 1 went

    def test_a_proven_prev_id_replaces_its_record(self):
        cam, phones = paired_cam(2)
        cam.open_window()
        cam.connect(1)
        again = dp.Phone(Rng(60))
        self.assertEqual(pair(cam, 1, again, prev=(phones[1].id_p, phones[1].k_pair)), "R_OK")
        self.assertEqual(cam.ids(), [phones[0].id_p, again.id_p])        # the count is unchanged

    def test_an_unproven_prev_id_is_a_new_phone(self):
        cam, phones = paired_cam(1)
        cam.open_window()
        cam.connect(1)
        thief = dp.Phone(Rng(61))
        self.assertEqual(pair(cam, 1, thief, prev=(phones[0].id_p, bytes(32))), "R_OK")   # a random key: no proof
        self.assertEqual(cam.ids(), [phones[0].id_p, thief.id_p])       # the owner's record stays, the count rises
        self.assertEqual(cam.chimes(), 1)
        cam.open_window()
        cam.connect(2)
        cam.disconnect(1)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(62)), id_p=phones[0].id_p), "R_ID_IN_USE")   # never under the owner's id
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(63)), prev=(phones[0].id_p, phones[0].k_pair), id_p=phones[0].id_p), "R_ID_IN_USE")


class OnceCode(Base):
    def test_add_phone_arms_a_one_time_code_for_the_window(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        s1 = dp.draw_once(Rng(70))
        self.assertFalse(cam.window())
        cam.rx(1, phones[0].sealer.seal(dp.add_phone(s1)))
        self.assertTrue(cam.window())
        o = buf(16)
        self.assertEqual(cam.L.ble_link_once_code(cam.link, cam.t, o), 1)
        self.assertEqual(o.raw, s1)
        cam.connect(2)
        b = dp.Phone(Rng(71))
        self.assertEqual(pair(cam, 2, b, code=s1), "R_OK")
        self.assertEqual(cam.L.ble_link_once_code(cam.link, cam.t, o), 0)   # wiped with the window
        self.assertFalse(cam.window())

    def test_the_label_code_works_in_that_window_too_and_s1_ends_with_it(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        s1 = dp.draw_once(Rng(72))
        cam.rx(1, phones[0].sealer.seal(dp.add_phone(s1)))
        cam.connect(2)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(73)), code=S), "R_OK")
        cam.open_window()                                              # a later window: S1 is gone
        cam.disconnect(2)
        cam.connect(2)
        self.assertEqual(pair(cam, 2, dp.Phone(Rng(74)), code=s1), "R_WRONG_CODE")

    def test_every_close_path_wipes_it(self):
        o = buf(16)
        for how in ("timeout", "reopen", "close", "wipe"):
            with self.subTest(how=how):
                cam, phones = paired_cam(1)
                up(cam, 1, phones[0])
                cam.rx(1, phones[0].sealer.seal(dp.add_phone(dp.draw_once(Rng(75)))))
                self.assertEqual(cam.L.ble_link_once_code(cam.link, cam.t, o), 1)
                if how == "timeout":
                    cam.at(cam.t + 120_000)
                elif how == "reopen":
                    cam.open_window()
                elif how == "close":
                    cam.L.ble_link_close_window(cam.link, cam.t)
                else:
                    cam.L.ble_auth_forget_all(cam.auth, cam.t)
                    cam.open_window()                                   # 10 presses: wipe, then the window
                self.assertEqual(cam.L.ble_link_once_code(cam.link, cam.t, o), 0)

    def test_from_an_unauthenticated_link_or_with_a_zero_code(self):
        cam, phones = paired_cam(1)
        cam.connect(2)
        self.assertEqual(cam.rx(2, dp.add_phone(dp.draw_once(Rng(76)))), E_NOT_UP)   # never opened: not up
        self.assertFalse(cam.window())
        up(cam, 1, phones[0])
        cam.rx(1, phones[0].sealer.seal(dp.add_phone(bytes(16))))     # an all-zero code: ignored, the window opens
        self.assertTrue(cam.window())
        self.assertEqual(cam.L.ble_link_once_code(cam.link, cam.t, buf(16)), 0)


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

    def test_pair_req_on_an_authenticated_link(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.open_window()
        old = phones[0].sealer
        # a junk PAIR_REQ (a wrong tag): the link and its keys stay, it counts
        cam.write(1, dp.Phone(Rng(90)).pair_req(bytes(16), MAC, cam.info(1)["nc"]).req)
        self.assertEqual(cam.verdict(1), "R_WRONG_CODE")
        self.assertTrue(cam.authorized(1))
        self.assertGreater(cam.rx(1, old.seal(HELLO)), 0)
        cam.at(cam.t + 2000)
        self.assertEqual(cam.terms(), [])
        # a valid one (an iPhone re-pairing over the link it kept): the session is dropped first, then it pairs
        again = dp.Phone(Rng(91))
        self.assertEqual(pair(cam, 1, again, prev=(phones[0].id_p, phones[0].k_pair)), "R_OK")
        self.assertIn(("dropped", 1, None), cam.events)
        self.assertFalse(cam.authorized(1))
        self.assertEqual(cam.ids(), [again.id_p])
        self.assertEqual(session(cam, 1, again), "R_OK")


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

    def test_another_phone_pairing_ends_the_30s_of_a_link_in_the_window(self):
        cam = Cam()
        cam.connect(2)                                                 # phone B, inside the window
        cam.connect(1)
        cam.at(8000)
        self.assertEqual(cam.terms(), [])
        self.assertEqual(pair(cam, 1, dp.Phone(Rng(1))), "R_OK")      # phone A pairs: the window closes
        self.assertFalse(cam.window())
        cam.at(8000)
        self.assertEqual(cam.terms(), [(2, "auth")])                   # B is past connect + 5 s: cut now, not at 30 s
        cam.at(17_999)
        self.assertEqual(cam.terms(1), [])                             # A: 10 s from its pairing
        cam.at(18_000)
        self.assertEqual(cam.terms(1), [(1, "auth")])


class Worker(Base):
    def test_results_for_a_gone_link_or_an_older_request_are_discarded(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        p = a.pair_req(S, MAC, cam.info(1)["nc"])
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
        p1 = a.pair_req(S, MAC, cam.info(1)["nc"])
        cam.write(1, p1.req)
        j1 = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j1))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j1))      # PAIR_RESP ready; the phone missed it
        p2 = a.pair_req(S, MAC, cam.info(1)["nc"])
        cam.write(1, p2.req)
        j2 = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j2))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j2))
        fin = a.pair_fin(p2, cam.read(1))
        self.assertIsNotNone(fin)
        cam.write(1, fin)
        self.assertEqual(cam.verdict(1), "R_OK")

    def test_our_own_failure_is_not_a_wrong_code(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        cam.write(1, a.pair_req(S, MAC, cam.info(1)["nc"]).req)
        job = cam.jobs[-1]
        job.ok = -2                                                     # the dashcam's X25519 or HKDF failed (an mbedTLS error)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(job))
        self.assertEqual(cam.verdict(1), "R_NOT_NOW")                  # not R_WRONG_CODE: the phone's code was right
        self.assertEqual((cam.stats().auth_fail, cam.state(1), cam.claim()), (0, "none", 1))
        cam.at(cam.t + 2000)
        self.assertEqual(cam.terms(1), [])                             # not condemned
        p = a.pair_req(S, MAC, cam.info(1)["nc"])                      # it asks again within its claim
        cam.write(1, p.req)
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        self.assertEqual(j.ok, 1)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        cam.write(1, a.pair_fin(p, cam.read(1)))
        self.assertEqual(cam.verdict(1), "R_OK")

    def test_a_refused_phone_key_is_a_wrong_code(self):
        cam = Cam(worker=True)
        cam.connect(1)
        a = dp.Phone(Rng(1))
        cam.write(1, a.pair_req(S, MAC, cam.info(1)["nc"]).req)
        job = cam.jobs[-1]
        job.req[34:66] = (U8 * 32)()                                   # an all-zero phone key: a low-order point
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(job))
        self.assertEqual(job.ok, -1)
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(job))
        self.assertEqual((cam.verdict(1), cam.stats().auth_fail), ("R_WRONG_CODE", 1))
        cam.at(cam.t + 1000)
        self.assertEqual(cam.terms(1), [(1, "code")])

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
        cam.write(1, a.pair_req(S, MAC, cam.info(1)["nc"]).req)
        self.assertEqual((cam.jobs[-1].have_pair, bytes(cam.jobs[-1].B)), (1, B.raw))
        self.assertEqual(cam.L.ble_auth_wants_pair(cam.auth, cam.t), 1)   # a new one is wanted
        cam.write(1, bytes([0x11, 2]) + bytes(16))                      # (not now: still computing)
        # the next request in the same burst (here: the holder's again after its answer) computes its own pair
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        resp1 = cam.read(1)
        self.assertEqual(resp1[2:34], B.raw)
        cam.write(1, a.pair_req(S, MAC, cam.info(1)["nc"]).req)
        self.assertEqual(cam.jobs[-1].have_pair, 0)
        j = cam.jobs[-1]
        cam.L.ble_auth_compute(cam.auth, ctypes.byref(j))
        cam.L.ble_auth_install(cam.auth, cam.t, ctypes.byref(j))
        self.assertNotEqual(cam.read(1)[2:34], B.raw)                  # two requests, two distinct pairs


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

    def test_command_4_asks_for_the_forget(self):
        cam, phones = paired_cam(1)
        up(cam, 1, phones[0])
        cam.rx(1, phones[0].sealer.seal(bytes.fromhex("86010400")))
        self.assertIn((7, 1, 0), cam.calls)                             # BLE_DO_FORGET: the glue calls ble_auth_forget


V2 = json.loads((Path(__file__).resolve().parent / "ble_vectors.json").read_text(encoding="utf-8")).get("v2")
h = bytes.fromhex


class Vectors(Base):
    """every byte of the shared v2 vectors (tools/make_auth_vectors.py, the cryptography package) through the C (mbedTLS)"""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if V2 is None:
            raise unittest.SkipTest("tests/ble_vectors.json has no v2 section")
        L = lib()
        L.bc_x25519_public.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        L.bc_x25519.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]

    def test_the_generator_reproduces_the_section(self):
        import subprocess
        import sys
        tool = Path(__file__).resolve().parents[1] / "tools/make_auth_vectors.py"
        r = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = json.loads((Path(__file__).resolve().parent / "ble_vectors.json").read_text(encoding="utf-8"))
        self.assertEqual(list(data)[-2:], ["v2", "v3"])                 # v3 appended last: the file is append-only
        import hashlib
        canon = json.dumps(data["v2"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(canon).hexdigest(), "59fa278ea76d21e008062f6fe819fa40c5a8c7f7a57ad0e9079e730744873d52")   # v2 frozen

    def test_code_and_link(self):
        L = lib()
        for kind, k in (("label", 0), ("once", 1)):
            c = V2["code"][kind]
            out = buf(35)
            L.ble_auth_code_text(h(c["S"]), k, 1, out)
            self.assertEqual(out.value.decode(), c["text"])
            self.assertEqual(L.ble_auth_check_byte(h(c["S"]), k), c["check"])
            got = buf(16)
            self.assertEqual(L.ble_auth_code_parse(c["text"].encode(), got), k)
            self.assertEqual(got.raw, h(c["S"]))
        for alias in V2["code"]["aliases"]:
            got = buf(16)
            self.assertEqual(L.ble_auth_code_parse(alias.encode(), got), 0, alias)
            self.assertEqual(got.raw, h(V2["code"]["label"]["S"]))
        for bad in V2["code"]["invalid"]:
            self.assertEqual(L.ble_auth_code_parse(bad["text"].encode(), buf(16)), -1, bad)
        for v in V2["link"]["valid"][:2]:
            out = buf(128)
            L.ble_auth_link_text(V2["link"]["domain"].encode(), h(v["d"]), h(v["S"]), 0 if v["kind"] == "label" else 1, out, 128)
            self.assertEqual(out.value.decode(), v["url"])

    def test_info(self):
        for v in V2["info"]["valid"]:
            f = v["fields"]
            raw = bytes([f["ver"], f["proto_min"], f["proto_max"], f["fw_major"], f["fw_minor"]]) + h(f["mac"]) + \
                bytes([f["peer_bonded"], f["bond_count"], f["flags"]]) + h(f["nc"])
            self.assertEqual(raw.hex(), v["hex"])
        cam = Cam()                                                     # keyed, window open, no phone
        cam.script = [h(V2["info"]["valid"][0]["fields"]["nc"])]
        cam.connect(1)
        out = buf(30)
        cam.L.ble_auth_info(cam.auth, cam.t, 1, out)
        self.assertEqual(out.raw.hex(), V2["info"]["valid"][0]["hex"])
        cam = Cam(keyed=False, records=[(bytes(range(1, 9)), bytes(32))])   # unkeyed, window closed (one record here)
        cam.L.ble_auth_info(cam.auth, cam.t, 9, out)                    # not a link: Nc zero
        want = h(V2["info"]["valid"][2]["hex"])
        self.assertEqual(out.raw[:12] + out.raw[13:], want[:12] + want[13:])

    def test_x25519(self):
        L, x = lib(), V2["x25519"]
        pub = buf(32)
        L.bc_x25519_public(h(x["alice_priv"]), pub)
        self.assertEqual(pub.raw.hex(), x["alice_pub"])
        out = buf(32)
        self.assertEqual(L.bc_x25519(out, h(x["alice_priv"]), h(x["bob_pub"])), 0)
        self.assertEqual(out.raw.hex(), x["shared"])

    def test_pair_derivations(self):
        L, p = lib(), V2["pair"]
        req = h(p["pair_req"])
        self.assertEqual(req[34:66].hex(), p["A"])
        tag = buf(16)
        L.ble_auth_pair_tag(h(p["S"]), h(p["mac"]), h(p["nc"]), req, tag)
        self.assertEqual(tag.raw, req[82:])
        outs = [buf(32), buf(32), buf(32), buf(32), buf(16), buf(16)]
        self.assertEqual(L.ble_auth_pair_keys(h(p["S"]), h(p["mac"]), h(p["nc"]), req, h(p["b"]), h(p["B"]), h(p["nd"]), *outs), 0)
        self.assertEqual([o.raw.hex() for o in outs], [p["Z"], p["T_pair"], p["K_pair"], p["k_conf"], p["proof_d"], p["proof_p"]])
        pp = buf(16)
        pv = p["prev_proven"]
        L.ble_auth_prev_proof(h(pv["prev_k_pair"]), h(p["mac"]), h(p["nc"]), h(pv["id_p"]), pp)
        self.assertEqual(pp.raw.hex(), pv["prev_proof"])

    def pair_flow(self, cam: Cam, conn: int, req: bytes, nc: bytes, code: bytes) -> tuple[bytes, str]:
        """the request on conn (whose Nc is nc), the dashcam's key pair and Nd from the vectors: the PAIR_RESP and the verdict"""
        p = V2["pair"]
        cam.script = [bytes(16), h(p["b"]), h(p["nd"])]               # the redrawn Nc, b, Nd
        self.assertEqual(cam.write(conn, req), 0)
        resp = cam.read(conn)
        ph = dp.Phone(Rng(1), id_p=req[2:10])
        fin = ph.pair_fin(dp.Pairing(req, h(p["a"]), code, h(p["mac"]), nc, req[2:10]), resp)
        if fin is None:
            return resp, "no_fin"
        cam.write(conn, fin)
        return resp, cam.verdict(conn)

    def test_pair_through_the_state_machine(self):
        p = V2["pair"]
        cam = Cam()
        cam.script = [h(p["nc"])]
        cam.connect(1)
        resp, v = self.pair_flow(cam, 1, h(p["pair_req"]), h(p["nc"]), h(p["S"]))
        self.assertEqual(resp.hex(), p["pair_resp"])
        self.assertEqual(v, "R_OK")
        blob = buf(200)
        n = cam.L.ble_auth_serialize(cam.auth, blob, 200)
        self.assertEqual(n, 54)                                         # 6 + 44 + the CRC
        self.assertEqual(blob.raw[6:6 + 40], h(p["id_p"]) + h(p["K_pair"]))
        cam = Cam()                                                     # the same phone's request made over another Nc
        cam.script = [h(p["other_nc"]["against_nc"])]
        cam.connect(1)
        cam.write(1, h(p["other_nc"]["pair_req"]))
        self.assertEqual(cam.verdict(1), p["other_nc"]["expect"])

    def test_prev_id_proven_and_unproven(self):
        p = V2["pair"]
        cases = (("prev_proven", [p["prev_proven"]["id_p"]]), ("prev_unproven", [p["id_p"], h(p["prev_unproven"]["pair_req"])[2:10].hex()]))
        for case, want in cases:
            with self.subTest(case=case):
                cam = Cam(records=[(h(p["id_p"]), h(p["K_pair"]))])
                cam.open_window()
                cam.script = [h(p["nc"])]
                cam.connect(1)
                _, v = self.pair_flow(cam, 1, h(p[case]["pair_req"]), h(p["nc"]), h(p["S"]))
                self.assertEqual(v, "R_OK")
                self.assertEqual([i.hex() for i in cam.ids()], want)

    def test_pair_under_the_one_time_code(self):
        p, o = V2["pair"], V2["pair"]["under_once"]
        cam, phones = paired_cam(1)
        up(cam, 2, phones[0])
        cam.rx(2, phones[0].sealer.seal(h(V2["add_phone"]["hex"])))
        cam.script = [h(p["nc"])]
        cam.connect(1)
        resp, v = self.pair_flow(cam, 1, h(o["pair_req"]), h(p["nc"]), h(o["S1"]))
        self.assertEqual(resp.hex(), o["pair_resp"])
        self.assertEqual(v, "R_OK")

    def session_cam(self) -> Cam:
        s = V2["session"]
        cam = Cam(records=[(h(s["id_p"]), h(s["K_pair"]))])
        cam.script = [h(s["nc"])]
        cam.connect(1)
        cam.script = [h(s["nd"])]
        self.assertEqual(cam.write(1, h(s["session_req"])), 0)
        self.assertEqual(cam.read(1).hex(), s["session_resp"])
        cam.write(1, h(s["session_fin"]))
        self.assertEqual(cam.verdict(1), "R_OK")
        return cam

    def test_session(self):
        L, s = lib(), V2["session"]
        bid = buf(8)
        L.ble_auth_bid(h(s["K_pair"]), h(s["mac"]), h(s["nc"]), bid)
        self.assertEqual(bid.raw.hex(), s["bid"])
        L.ble_auth_bid(h(s["K_pair"]), h(s["mac"]), h(s["bid_other_nc"]["nc"]), bid)
        self.assertEqual(bid.raw.hex(), s["bid_other_nc"]["bid"])
        outs = [buf(32), buf(16), buf(16), buf(16), buf(16), buf(16)]
        L.ble_auth_session_keys(h(s["K_pair"]), h(s["mac"]), h(s["id_p"]), h(s["np"]), h(s["nd"]), *outs)
        self.assertEqual([o.raw.hex() for o in outs[:4]], [s["T_s"], s["k_dp"], s["k_pd"], s["k_conf"]])
        self.assertEqual("a002" + s["nd"] + outs[4].raw.hex(), s["session_resp"])
        self.assertEqual("2102" + outs[5].raw.hex(), s["session_fin"])
        self.assertTrue(self.session_cam().authorized(1))

    def test_results_and_add_phone(self):
        for r in V2["result"]:
            self.assertEqual(r["hex"], "e002" + format(r["code"], "02x"))
        want = {r["name"]: r["hex"] for r in V2["result"]}
        cam = Cam(keyed=False)
        cam.connect(1)
        cam.write(1, dp.Phone(Rng(1)).pair_req(S, MAC, cam.info(1)["nc"]).req)
        self.assertEqual(cam.read(1).hex(), want["R_UNKEYED"])
        self.assertEqual(self.session_cam().read(1).hex(), want["R_OK"])
        self.assertEqual(V2["add_phone"]["hex"], "8801" + V2["add_phone"]["S1"])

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
                cam = self.session_cam()
                for c in v.get("accepted", []):
                    self.assertGreater(cam.rx(1, dp.seal(h(s["k_pd"]), 2, c, bytes.fromhex("86010700"))), 0)
                got = cam.rx(1, h(v["wire"]))
                outcome = "bad" if got == E_BAD else "replay" if got == E_REPLAY else "ok" if got > 0 else str(got)
                self.assertEqual(outcome, v["expect"])


V3 = json.loads((Path(__file__).resolve().parent / "ble_vectors.json").read_text(encoding="utf-8")).get("v3")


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
        self.assertEqual(dp.replace_proof(h(r["prev_K_pair"]), h(p["mac"]), h(p["nc"]), h(r["id_p"])).hex(), r["prev_proof"])
        self.assertEqual(h(r["pair_open"])[10:18].hex(), r["prev_id"])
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
        """5000 steps of connects, disconnects, AUTH writes (valid and junk), reads, sealed RX (valid, junk, replayed), window
        changes and time, against the invariants of docs/BLE_PROTOCOL.md section 2.2."""
        rng = random.Random(2024)
        cam, owners = paired_cam(2)
        known = {p.id_p: p for p in owners}
        phones: dict[int, object] = {}
        captured: list[tuple[int, bytes]] = []
        seen_wire: list[tuple[int, bytes]] = []
        claim_start: dict[int, int] = {}
        window_closed_at = None
        prev_count, prev_ids = cam.count(), set(cam.ids())
        stored_in_window = 0
        for step in range(5000):
            op = rng.random()
            conns = [c for c in (1, 2) if cam.state(c) != "-"]
            if op < 0.08:
                c = rng.choice([1, 2])
                if cam.state(c) == "-":
                    cam.connect(c)
                    phones[c] = rng.choice(owners + [dp.Phone(Rng(rng.randrange(1 << 30)))])
            elif op < 0.12 and conns:
                c = rng.choice(conns)
                cam.disconnect(c)
                claim_start.pop(c, None)
            elif op < 0.17:
                cam.at(cam.t + rng.choice([10, 300, 1000, 4000, 16000]))
            elif op < 0.19:
                cam.open_window()
                stored_in_window = 0
            elif op < 0.20:
                cam.L.ble_link_close_window(cam.link, cam.t)
            elif conns:
                c = rng.choice(conns)
                ph = phones.get(c) or dp.Phone(Rng(1))
                kind = rng.random()
                before = cam.snapshot(c)
                if kind < 0.15:                                      # junk
                    junk = bytes([rng.choice([0x10, 0x11, 0x20, 0x21, 0x33]), rng.choice([1, 2, 3])]) + rng.randbytes(rng.randrange(0, 100))
                    st = cam.write(c, junk)
                    self.assertIn(st, (0, 0x80))
                    if st == 0x80:
                        self.assertEqual(cam.snapshot(c), before)
                elif kind < 0.35:
                    code = rng.choice([S, S, bytes(16)])
                    claim_was = cam.claim()
                    v = pair(cam, c, ph, code=code)
                    if cam.claim() == c and claim_was != c:
                        claim_start[c] = cam.t
                    if v == "R_OK":
                        stored_in_window += 1
                        self.assertLessEqual(stored_in_window, 1, "one pairing per window opening")
                        self.assertEqual(code, S)
                        known[ph.id_p] = ph
                elif kind < 0.6:
                    if getattr(ph, "k_pair", None) is not None:
                        session(cam, c, ph)
                elif kind < 0.8 and getattr(ph, "sealer", None) is not None and cam.authorized(c):
                    w = ph.sealer.seal(bytes.fromhex("81010d1e00000000b979379e00000000"))
                    captured.append((c, w))
                    cam.rx(c, w)
                elif captured:
                    c2, w = rng.choice(captured)
                    if c2 in conns:
                        self.assertLess(cam.rx(c2, w), 0)            # a replayed frame never opens again
                self.assertIn(cam.write(c, b"\x00"), (0x80,))         # always malformed
            # invariants
            ids = set(cam.ids())
            self.assertLessEqual(len(ids), 4)
            self.assertTrue(ids <= set(known), "a record only from a valid FIN")
            for c in (1, 2):
                if cam.authorized(c):
                    self.assertIn(cam.state(c), ("up", "up_rekey"))
            h = cam.claim()
            if h is not None and h in claim_start:
                self.assertLess(cam.t - claim_start[h], 15_000)
            prev_count, prev_ids = len(ids), ids
        self.assertGreater(cam.stats().pair_ok + cam.stats().auth_ok, 0)


if __name__ == "__main__":
    unittest.main()
