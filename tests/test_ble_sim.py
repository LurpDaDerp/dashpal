"""The BLE link simulator (firmware/host/ble_sim.c, docs/BLE_PROTOCOL.md section 9): the line protocol the cross-repository
test drives, end to end on the real ble_link.c / ble_auth.c / ble_proto.c with mbedTLS, against the independent Python
phone of tests/dp_phone.py: one-tap pairing over AW / AR (a refused key, the setup hold, its commit and cancel, Add another
phone, a PAIR_OPEN on an authenticated link), sessions and a re-handshake, every TX frame sealed (the phone opens it to the
printed plain frame),
RX frames sealed (tampered ones dropped, the 32nd ends the link), forgetting, and the alerts on the buzzer (no alert frame to
the phone), events and context through the sealed link.  Skipped without the cryptography package or the mbedTLS tree."""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

from tests.ble_host_build import build
from tests.test_ble_proto import ref_decode, ref_encode

try:
    from tests import dp_phone as dp
except ImportError:   # pragma: no cover
    dp = None

BOOT = 0x9E3779B9
MAC = bytes.fromhex("f412fa0c9e01")
LOW_ORDER = bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800")


def frame(name: str, **fields) -> bytes:
    return ref_encode(name, fields)


STATE = frame("STATE", flags=0x05, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0)
HELLO_CMD = frame("COMMAND", op=7, arg=0)
DONE = frame("COMMAND", op=8, arg=0)
CANCEL = frame("COMMAND", op=9, arg=0)


class Rng:
    def __init__(self, seed: int) -> None:
        import random
        self.r = random.Random(seed)

    def __call__(self, n: int) -> bytes:
        return self.r.randbytes(n)


class Sim:
    """A running simulator: send() writes lines and returns what they printed (up to the CTXQ sentinel's answer)."""

    def __init__(self, *args: str, phones=(), seed: str = "1", boot: str = "9e3779b9") -> None:
        argv = [str(build("ble_sim")), "--boot-id", boot, "--seed", seed]
        for p in phones:
            argv += ["--phone", f"{p.id_p.hex()}:{p.k_pair.hex()}"]
        self.p = subprocess.Popen(argv + list(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lines: list[str] = []
        self.phone_of: dict[int, object] = {}   # conn -> the phone whose sealer opens its TX
        self.opened: set[str] = set()           # TX lines already opened (each once: the phone's replay window)
        self.boot = self._read_until_ready()

    def _read_until_ready(self) -> list[str]:
        return self.send()

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.stdin.write("Q\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)

    def send(self, *lines: str) -> list[str]:
        for ln in lines:
            self.p.stdin.write(ln + "\n")
        self.p.stdin.write("CTXQ\n")
        self.p.stdin.flush()
        out = []
        while True:
            ln = self.p.stdout.readline()
            assert ln, f"the simulator exited: {out}"
            ln = ln.rstrip("\n")
            if ln.startswith("CTX "):
                break
            out.append(ln)
        self.lines += out
        return out

    # --- the AUTH characteristic ---
    def info(self, c: int) -> dict:
        (ln,) = [x for x in self.send(f"INFO {c}") if x.startswith("INFO")]
        return dp.parse_info(bytes.fromhex(ln.split()[2]))

    def aw(self, c: int, data: bytes) -> tuple[int, list[str]]:
        out = self.send(f"AW {c} {data.hex()}")
        st = [x for x in out if x.startswith(f"AW {c} ")]
        return int(st[0].split()[2], 16), out

    def ar(self, c: int) -> bytes:
        (ln,) = [x for x in self.send(f"AR {c}") if x.startswith(f"AR {c} ")]
        return bytes.fromhex(ln.split()[2])

    def pair(self, c: int, phone, prev=None) -> tuple[str, list[str]]:
        nc = self.info(c)["nc"]
        p = phone.pair_open(MAC, nc, prev=prev)
        st, out = self.aw(c, p.req)
        assert st == 0
        resp = self.ar(c)
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME[resp[2]], out
        fin = phone.open_fin(p, resp)
        assert fin is not None
        st, out2 = self.aw(c, fin)
        return dp.R3_NAME[self.ar(c)[2]], out + out2

    def setup(self, c: int, phone, commit: bool = True, prev=None) -> list[str]:
        """a whole setup on conn c (connected already): pair, session, hello, COMMAND 8 unless commit is False"""
        v, out = self.pair(c, phone, prev=prev)
        assert v == "R_OK", v
        v, out2 = self.session(c, phone)
        assert v == "R_OK", v
        out3 = self.rx(c, HELLO_CMD)
        return out + out2 + out3 + (self.rx(c, DONE) if commit else [])

    def session(self, c: int, phone) -> tuple[str, list[str]]:
        nc = self.info(c)["nc"]
        req, np = phone.session_req(MAC, nc)
        self.aw(c, req)
        resp = self.ar(c)
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME[resp[2]], []
        fin, keys = phone.session_fin(MAC, np, resp)
        st, out = self.aw(c, fin)
        v = dp.R3_NAME[self.ar(c)[2]]
        if v == "R_OK":
            phone.up(keys)
            self.phone_of[c] = phone
        return v, out

    def up(self, c: int, phone, hello: bool = True) -> list[str]:
        self.send(f"C {c}")
        v, out = self.session(c, phone)
        assert v == "R_OK", v
        return self.rx(c, HELLO_CMD) if hello else out

    def rx(self, c: int, plain: bytes, phone=None) -> list[str]:
        ph = phone or self.phone_of[c]
        return self.send(f"RX {c} {ph.sealer.seal(plain).hex()}")

    # --- output ---
    def tx(self, lines: list[str], c: int | None = None) -> list[tuple[str, dict]]:
        """the TX frames for c in lines, each opened by its phone and checked against the printed plain frame"""
        got = []
        for ln in lines:
            parts = ln.split()
            if parts[0] != "TX" or (c is not None and int(parts[1]) != c):
                continue
            conn, wire, plain = int(parts[1]), bytes.fromhex(parts[2]), bytes.fromhex(parts[3])
            ph = self.phone_of.get(conn)
            if ph is not None and ph.sealer is not None and ln not in self.opened:
                self.opened.add(ln)
                opened = ph.sealer.open(wire)
                assert opened == plain, (opened, plain.hex())
            got.append(ref_decode(plain, "tx"))
        return got


def phone(seed: int, paired: bool = True):
    rng = Rng(seed)
    ph = dp.Phone(rng)
    if paired:
        ph.k_pair = rng(32)
    return ph


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if dp is None:
            raise unittest.SkipTest("the cryptography package is not installed (pip install cryptography)")
        build("ble_sim")

    def sim(self, *args, **kw) -> Sim:
        s = Sim(*args, **kw)
        self.addCleanup(s.close)
        return s


class Boot(Base):
    def test_boot_line_window_and_seed(self):
        s = self.sim()
        self.assertEqual(s.boot, ["BOOT 9e3779b9", "WINDOW 1", "ADV 00f0"])   # no phone paired: the window is open from boot
        a, b = self.sim(seed="5"), self.sim(seed="5")
        self.assertEqual(a.info(1)["nc"], b.info(1)["nc"])              # (no link: zeros) ...
        a.send("C 1")
        b.send("C 1")
        self.assertEqual(a.info(1)["nc"], b.info(1)["nc"])              # ... --seed makes the nonces repeat
        self.assertEqual(self.sim(phones=[phone(1)]).boot, ["BOOT 9e3779b9", "ADV 0001"])   # a phone paired: closed

    def test_info(self):
        s = self.sim(phones=[phone(1)])
        s.send("C 1")
        i = s.info(1)
        self.assertEqual((i["proto_min"], i["proto_max"], i["fw"], i["mac"], i["peer_bonded"], i["bond_count"], i["flags"]),
                         (3, 3, (4, 0), MAC, 0, 1, 0x00))            # firmware 4.0 (the app's re-aim needs >= 3.6)
        self.assertEqual(self.sim().info(1)["flags"], 0x01)            # no phone: the window open


class Pairing(Base):
    def test_pairing_flow(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        ph = phone(2, paired=False)
        nc = s.info(1)["nc"]
        v, out = s.pair(1, ph)
        self.assertEqual(v, "R_OK")
        self.assertNotEqual(s.info(1)["nc"], nc)                        # redrawn at the request, and still paired
        self.assertIn("CLAIM 1", out)
        self.assertIn("PLAY once 6", out)                               # the paired chime at the pairing
        self.assertNotIn("WINDOW 0", out)                               # held: the window stays open
        self.assertIn(f"PAIRED 1 {ph.id_p.hex()}", out)
        self.assertEqual(s.send("PHONES"), ["PHONES 0"])                # provisional: not stored yet
        self.assertEqual(s.info(2)["bond_count"], 1)                    # ... but counted in INFO
        v, out = s.session(1, ph)
        self.assertEqual(v, "R_OK")
        self.assertIn("AUTH 1 up", out)
        out = s.rx(1, HELLO_CMD) + s.rx(1, frame("COMMAND", op=5, arg=0))
        names = [n for n, _ in s.tx(out, 1)]
        self.assertEqual(names[:2], ["HELLO", "STATUS"])
        self.assertEqual([f for n, f in s.tx(out, 1) if n == "PAIRED"][0]["bond_count"], 0)
        self.assertEqual(s.lines.count("PLAY once 6"), 1)               # COMMAND 5 right after: no second chime
        out = s.rx(1, DONE)                                             # setup done
        self.assertIn(f"COMMIT 1 {ph.id_p.hex()}", out)
        self.assertIn("WINDOW 0", out)
        self.assertEqual([f for n, f in s.tx(out, 1) if n == "SETUP_RESULT"], [{"op": 8, "code": 0, "bond_count": 1}])
        self.assertEqual(s.send("PHONES"), [f"PHONES 1 {ph.id_p.hex()}"])
        self.assertFalse([x for x in s.send("T 40000") if x.startswith("TERM")])

    def test_cancel_undoes_on_both_sides(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        ph = phone(3, paired=False)
        s.setup(1, ph, commit=False)
        s.send("T 5000")
        out = s.rx(1, CANCEL)
        self.assertEqual([f for n, f in s.tx(out, 1) if n == "SETUP_RESULT"], [{"op": 9, "code": 0, "bond_count": 0}])
        self.assertIn(f"UNDO {ph.id_p.hex()} cancel", out)
        self.assertEqual(s.send("T 5999"), [])
        self.assertEqual(s.send("T 6000"), ["TERM 1 claim"])            # its link ends 1 s later
        s.send("D 1", "C 2")
        self.assertEqual(s.info(2)["flags"] & 0x01, 0x01)               # pairable again
        self.assertEqual(s.session(2, ph)[0], "R_UNKNOWN_PHONE")        # forgotten on the dashcam
        self.assertEqual(s.pair(2, phone(4, paired=False))[0], "R_OK")

    def test_a_refused_key_condemns_for_one_second(self):
        s = self.sim()
        s.send("T 0", "C 1")
        req = bytearray(phone(3, paired=False).pair_open(MAC, s.info(1)["nc"]).req)
        req[34:66] = LOW_ORDER
        self.assertEqual(s.send(f"AW 1 {bytes(req).hex()}"), ["AW 1 00", "CLAIM 1", "ADV 00f1"])
        self.assertEqual(s.send("AR 1"), ["AR 1 e0020a"])
        self.assertEqual(s.send("T 999"), [])
        self.assertEqual(s.send("T 1000"), ["TERM 1 key"])

    def test_mtu_busy_and_claim_expiry(self):
        s = self.sim()
        s.send("C 1 23")
        self.assertEqual(s.pair(1, phone(5, False))[0], "R_MTU")
        s.send("MTU 1 185")
        s.send("T 1000", "C 2")
        a = phone(6, False)
        p = a.pair_open(MAC, s.info(2)["nc"])
        st, out = s.aw(2, p.req)
        self.assertIn("CLAIM 2", out)
        self.assertEqual(s.pair(1, phone(7, False))[0], "R_BUSY")
        self.assertEqual(s.info(1)["flags"] & 0x02, 0x02)
        self.assertEqual(s.send("T 15999"), [])
        self.assertEqual(s.send("T 16000"), ["TERM 2 claim", "CLAIM -", "ADV 00f0"])   # 15 s after the request that took it

    def test_a_failure_of_its_own_keeps_the_claim_for_a_new_request(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        ph = phone(15, paired=False)
        self.assertEqual(s.send("PAIRFAIL 1"), [])
        v, out = s.pair(1, ph)
        self.assertEqual(v, "R_NOT_NOW")                                # the dashcam's own failure
        self.assertIn("CLAIM 1", out)
        self.assertEqual(s.send("T 2500"), [])                          # not condemned: no TERM 1 s later
        self.assertEqual(s.info(1)["flags"] & 0x03, 0x01)               # the window open; the holder is not told busy
        v, out = s.pair(1, ph)                                          # a new request (new key, the new Nc) in the claim
        self.assertEqual(v, "R_OK")
        self.assertIn(f"PAIRED 1 {ph.id_p.hex()}", out)
        s = self.sim()
        s.send("T 0", "C 1", "PAIRFAIL 2")
        ph = phone(16, paired=False)
        self.assertEqual([s.pair(1, ph)[0] for _ in range(3)], ["R_NOT_NOW", "R_NOT_NOW", "R_OK"])   # two, then none
        s = self.sim()
        s.send("T 0", "C 1", "PAIRFAIL 1", "PAIRFAIL 0")                # 0 cancels
        self.assertEqual(s.pair(1, phone(17, paired=False))[0], "R_OK")
        s = self.sim()
        s.send("T 0", "C 1", "PAIRFAIL 1")
        self.assertEqual(s.pair(1, phone(18, paired=False))[0], "R_NOT_NOW")
        self.assertEqual(s.send("T 14999"), [])
        self.assertEqual(s.send("T 15000"), ["TERM 1 claim", "CLAIM -", "ADV 00f0"])   # the claim still ends 15 s after its request

    def test_add_another_phone(self):
        a = phone(10)
        s = self.sim(phones=[a])
        s.up(1, a)
        self.assertIn("WINDOW 1", s.rx(1, frame("COMMAND", op=3, arg=0)))
        b = phone(12, False)
        s.send("C 2")
        out = s.setup(2, b)
        self.assertIn(f"PAIRED 2 {b.id_p.hex()}", out)
        self.assertIn(f"COMMIT 2 {b.id_p.hex()}", out)
        self.assertIn("WINDOW 0", out)
        self.assertEqual(s.send("PHONES"), [f"PHONES 2 {a.id_p.hex()} {b.id_p.hex()}"])

    def test_pair_open_on_an_authenticated_link(self):
        a = phone(14)
        s = self.sim(phones=[a])
        s.up(1, a)
        s.send("PAIRWIN 1")
        again = phone(15, False)
        out = s.setup(1, again, prev=(a.id_p, a.k_pair))
        self.assertIn("AUTH 1 dropped", out)
        self.assertIn(f"PAIRED 1 {again.id_p.hex()}", out)
        self.assertEqual(s.send("PHONES"), [f"PHONES 1 {again.id_p.hex()}"])   # replaced at the commit: the count is unchanged

    def test_a_relay_with_its_own_key_behind_the_owners_prev_proof_is_a_new_phone(self):
        """the owner's PAIR_OPEN seen in flight over the real Nc, its A swapped for the relay's own key pair: it pairs as a new
        phone (prev_proof binds A and Np), so the owner's record stays and the count rises"""
        a = phone(18)
        s = self.sim(phones=[a])
        s.send("PAIRWIN 1", "C 1")
        nc = s.info(1)["nc"]
        new_id = Rng(19)(8)
        captured = a.pair_open(MAC, nc, prev=(a.id_p, a.k_pair), id_p=new_id).req
        rng = Rng(20)
        a2 = rng(32)
        relay = dp.Phone(rng, id_p=new_id)
        p = dp.Pairing(captured[:34] + dp.x25519_public(a2) + captured[66:], a2, b"", MAC, nc, new_id)
        st, _ = s.aw(1, p.req)
        self.assertEqual(st, 0)
        fin = relay.open_fin(p, s.ar(1))
        self.assertIsNotNone(fin)
        s.aw(1, fin)
        self.assertEqual(dp.R3_NAME[s.ar(1)[2]], "R_OK")
        v, _ = s.session(1, relay)
        self.assertEqual(v, "R_OK")
        s.rx(1, HELLO_CMD)
        out = s.rx(1, DONE)
        self.assertIn(f"COMMIT 1 {new_id.hex()}", out)
        self.assertEqual(s.send("PHONES"), [f"PHONES 2 {a.id_p.hex()} {new_id.hex()}"])   # the owner's record stays

    def test_wipe_and_forget(self):
        a, b = phone(16), phone(17)
        s = self.sim(phones=[a, b])
        s.up(1, a)
        out = s.rx(1, frame("COMMAND", op=4, arg=0))
        self.assertIn("TERM 1 forget", out)
        self.assertEqual(s.send("PHONES"), [f"PHONES 1 {b.id_p.hex()}"])
        s.send("D 1")
        s.up(2, b)
        self.assertEqual(s.send("WIPE"), ["TERM 2 forget", "WINDOW 1", "PHONES 0", "ADV 00f0"])   # no phone: the window
        s.send("D 2", "C 2")
        self.assertEqual(s.session(2, b)[0], "R_UNKNOWN_PHONE")
        self.assertEqual(s.send("AR 2"), ["AR 2 e00202"])


class SetupHold(Base):
    """the setup hold through the line protocol: HOLD and ADV as they change, HOLDQ, the commit, the busy second phone, the
    grace, the 10 minutes, the button's gestures and the boot window's face close"""

    def held(self, s: Sim, c: int, ph) -> list[str]:
        return s.setup(c, ph, commit=False)

    def test_pair_hold_commit(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        a = phone(40, False)
        nc = s.info(1)["nc"]
        p = a.pair_open(MAC, nc)
        st, out = s.aw(1, p.req)
        self.assertEqual(out, ["AW 1 00", "CLAIM 1", "ADV 00f1"])        # a claim: being set up
        st, out = s.aw(1, a.open_fin(p, s.ar(1)))
        self.assertEqual(out, ["PLAY once 6", f"PAIRED 1 {a.id_p.hex()}", "AW 1 00", "CLAIM -", "HOLD 1"])
        self.assertEqual([x for x in s.send("HOLDQ") if x.startswith("HOLD")], ["HOLD 1 boot 600"])
        self.assertEqual(s.session(1, a)[0], "R_OK")
        s.rx(1, HELLO_CMD)
        s.send("C 2")
        self.assertEqual(s.pair(2, phone(41, False))[0], "R_BUSY")      # nobody else while it is held
        self.assertEqual(s.info(2)["flags"], 0x03)
        out = s.send("T 300000") + s.rx(1, DONE)
        self.assertEqual([x for x in out if not x.startswith(("TX", "TERM"))], [f"COMMIT 1 {a.id_p.hex()}", "WINDOW 0", "HOLD -", "ADV 0001"])
        self.assertEqual([f for n, f in s.tx(out, 1) if n == "SETUP_RESULT"], [{"op": 8, "code": 0, "bond_count": 1}])
        self.assertEqual([x for x in s.send("HOLDQ") if x.startswith("HOLD")], ["HOLD - none 0"])

    def test_away_back_and_the_ten_minutes(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        a = phone(42, False)
        self.held(s, 1, a)
        self.assertEqual(s.send("D 1", "T 60999"), [])                 # away, within the grace
        self.assertEqual([x for x in s.send("HOLDQ") if x.startswith("HOLD")], ["HOLD - boot 540"])
        s.send("C 2")
        v, out = s.session(2, a)
        self.assertEqual(v, "R_OK")
        self.assertIn("HOLD 2", out)                                    # back on another link
        s.rx(2, HELLO_CMD)
        self.assertEqual(s.send("T 600999"), [])
        out = s.send("T 601000")                                        # 10 minutes from the pairing
        self.assertEqual([f for n, f in s.tx(out, 2) if n == "SETUP_RESULT"], [{"op": 9, "code": 11, "bond_count": 0}])
        self.assertIn(f"UNDO {a.id_p.hex()} max", out)
        self.assertIn("HOLD -", out)
        self.assertEqual(s.send("T 602000"), ["TERM 2 claim"])

    def test_grace_expiry_and_a_cancel(self):
        s = self.sim()
        s.send("T 1000", "C 1")
        a = phone(43, False)
        self.held(s, 1, a)
        s.send("D 1")
        self.assertEqual(s.send("T 61000"), [f"UNDO {a.id_p.hex()} expired", "HOLD -", "ADV 00f0"])   # pairable again
        s.send("C 1")
        b = phone(44, False)
        self.held(s, 1, b)
        out = s.rx(1, CANCEL)
        self.assertEqual([x for x in out if not x.startswith("TX")], [f"UNDO {b.id_p.hex()} cancel", "HOLD -", "ADV 00f0"])
        self.assertEqual([f for n, f in s.tx(out, 1) if n == "SETUP_RESULT"], [{"op": 9, "code": 0, "bond_count": 0}])

    def test_the_button(self):
        a = phone(45)
        s = self.sim(phones=[a])
        s.send("T 1000")
        self.assertEqual(s.send("PRESS5"), ["WINDOW 1", "ADV 00f2"])
        s.send("C 1")
        b = phone(46, False)
        self.held(s, 1, b)
        out = [x for x in s.send("PRESS5") if not x.startswith("TX")]  # 5 presses during the setup: undone, open again
        self.assertEqual(out, [f"UNDO {b.id_p.hex()} window", "HOLD -", "ADV 00f2"])
        self.assertEqual(s.send("T 2000", "T 3000")[:1], ["TERM 1 claim"])
        s.send("D 1")
        s.up(2, a)
        out = s.send("PRESS10")                                         # every phone forgotten, then the window
        self.assertIn("TERM 2 forget", out)
        self.assertEqual(out[-1], "ADV 00f0")
        self.assertEqual(s.send("PHONES"), ["PHONES 0"])

    def test_the_boot_window_closes_after_five_minutes_of_a_face(self):
        s = self.sim()
        self.assertEqual(s.send("FACE 299999"), [])
        self.assertEqual(s.send("FACE 1"), ["WINDOW 0", "ADV 0001"])
        s2 = self.sim()
        s2.send("C 1")
        self.held(s2, 1, phone(47, False))
        self.assertEqual([x for x in s2.send("FACE 400000") if x.startswith("WINDOW")], [])   # not while it is being set up


class Sessions(Base):
    def test_tampered_frames_and_the_32nd(self):
        a = phone(20)
        s = self.sim(phones=[a])
        s.up(1, a)
        good = a.sealer.seal(STATE)
        bad = bytearray(good)
        bad[6] ^= 0x40
        for _ in range(31):
            self.assertEqual(s.send(f"RX 1 {bytes(bad).hex()}"), ["DROP 1 bad"])
        self.assertEqual(s.send(f"RX 1 {good.hex()}"), [])              # the link is kept
        self.assertEqual(s.send(f"RX 1 {good.hex()}"), ["DROP 1 replay"])
        self.assertEqual(s.send(f"RX 1 {bytes(bad).hex()}"), ["TERM 1 seal", "DROP 1 bad"])

    def test_rekey_then_status_after_the_hello(self):
        a = phone(21)
        s = self.sim(phones=[a])
        s.up(1, a)
        s.rx(1, STATE)
        out = s.send("SND 1 2 0")
        self.assertIn("PLAY cont 1 0", out)                             # the buzzer, the phone connected
        names = [n for n, _ in s.tx(out, 1)]
        v, out2 = s.session(1, a)                                       # an iOS relaunch: a new handshake on the up link
        self.assertEqual(v, "R_OK")
        self.assertIn("AUTH 1 rekey", out2)
        self.assertFalse([x for x in out2 if x.startswith(("PLAY", "STOP"))])   # the buzzer keeps it
        self.assertIn("STOP", s.send("SNDOFF"))
        out3 = s.rx(1, HELLO_CMD) + s.rx(1, STATE) + s.send("SND 2 2 0")
        names3 = [n for n, _ in s.tx(out3, 1)]
        self.assertEqual(names3[:2], ["HELLO", "STATUS"])                # new keys
        self.assertIn("PLAY cont 2 0", out3)
        self.assertEqual([n for n in names + names3 if n.startswith("ALERT")], [])

    def test_unknown_phone_and_no_request_terminated(self):
        s = self.sim(phones=[phone(22)])
        s.send("T 0", "C 4")
        self.assertEqual(s.session(4, phone(23))[0], "R_UNKNOWN_PHONE")
        out = s.send(f"RX 4 {dp.seal(bytes(16), 2, 0, HELLO_CMD).hex()}")
        self.assertEqual(out, [])                                       # not authenticated: dropped, nothing sent
        self.assertEqual(s.send("T 4999"), [])
        self.assertEqual(s.send("T 5000"), ["TERM 4 auth"])

    def test_the_same_phone_on_two_links(self):
        a = phone(24)
        s = self.sim(phones=[a])
        s.up(1, a)
        s.send("C 2")
        v, out = s.session(2, a)
        self.assertEqual(v, "R_OK")
        self.assertIn("TERM 1 replaced", out)


class Routing(Base):
    """every alert on the buzzer, through the sealed link: no ALERT, ALERT_STOP or ALERT_FALLBACK to the phone whatever its
    STATE says (can_play, buzzer_too), an ALERT_ACK ignored, and whether or not a phone is live (no gate)"""

    def linked(self, *args, state: bytes | None = STATE):
        a = phone(30)
        s = self.sim(*args, phones=[a])
        s.send("T 0")
        s.up(1, a)
        if state is not None:
            s.rx(1, state)
        return s, a

    def no_alert_frames(self, s: Sim, out: list[str]) -> None:
        self.assertEqual([n for n, _ in s.tx(out) if n.startswith("ALERT")], [])

    def test_backfill_and_the_buzzer(self):
        a = phone(31)
        s = self.sim(phones=[a])
        s.send("T 0", *[f"EV 3 2 1 0 {1000 * i} 35 35" for i in range(3)], "T 5000")
        s.up(1, a)
        out = s.rx(1, frame("RESUME", boot_id=BOOT, next_seq=1)) + s.rx(1, STATE) + s.send("SND 1 2 0")
        frames = s.tx(out, 1)
        self.assertEqual([f["seq"] for n, f in frames if n == "EVENT"], [1, 2])
        self.assertIn("PLAY cont 1 0", out)                             # the buzzer at once, the phone connected
        self.assertTrue([f for n, f in frames if n == "STATUS"][-1]["flags"] & 0x20)
        later = s.send("T 5750", "T 9000")
        self.assertFalse([x for x in later if x.startswith(("PLAY", "STOP"))])   # no deadline, no fallback
        self.no_alert_frames(s, out + later)
        self.assertIn("STOP", s.send("SNDOFF"))

    def test_every_state_flag_leaves_the_alert_on_the_buzzer(self):
        for flags in (0x05, 0x07, 0x04, 0x06, 0x01, 0x03, 0x00, None):
            with self.subTest(flags=flags):
                st = None if flags is None else frame("STATE", flags=flags, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT,
                                                       ack_seq=0)
                s, a = self.linked(state=st)
                out = s.send("SND 1 2 0")
                self.assertIn("PLAY cont 1 0", out)
                out += s.rx(1, frame("ALERT_ACK", alert_id=1, outcome=1)) + s.rx(1, frame("ALERT_ACK", alert_id=1, outcome=0))
                out += s.send("T 500", "T 2000")
                if st is not None:
                    toggled = frame("STATE", flags=flags ^ 0x02, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0)
                    out += s.rx(1, toggled)                              # buzzer_too switched mid-alert: nothing changes
                self.assertEqual([x for x in out if x.startswith(("PLAY", "STOP"))], ["PLAY cont 1 0"])
                self.no_alert_frames(s, out)

    def test_the_buzzer_whether_or_not_a_phone_is_live(self):
        s, a = self.linked()
        out = s.send("SND 1 2 0")
        self.assertIn("PLAY cont 1 0", out)                             # a live phone: the buzzer sounds it
        cannot = frame("STATE", flags=0x04, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0)
        new = s.send("T 500") + s.rx(1, cannot)
        stale = s.send("T 3500", "T 3510")                              # its STATE past its TTL: no live phone
        back = s.rx(1, STATE)
        gone = s.send("D 1", "T 10000")                                 # a disconnect
        self.assertFalse([x for x in new + stale + back + gone if x.startswith(("PLAY", "STOP"))])   # the buzzer plays on
        self.no_alert_frames(s, out + new + stale + back)
        self.assertIn("STOP", s.send("SNDOFF"))
        alone = self.sim(phones=[phone(32)])
        out = alone.send("T 0", "SND 1 2 0", "T 10000")
        self.assertIn("PLAY cont 1 0", out)                             # no phone at all: the buzzer sounds it
        self.assertFalse([x for x in out if x.startswith(("STOP", "TX"))])

    def test_critical_and_one_shot(self):
        for state in (None, STATE):
            with self.subTest(state=state is not None):
                s, a = self.linked(state=state)
                out = s.send("SND 3 3 0")
                self.assertIn("PLAY cont 3 0", out)                     # at once: nothing waits for a phone
                self.assertFalse([x for x in s.send("ONCE 5", "T 400") if x.startswith("PLAY")])   # no one-shot over a critical
                self.assertIn("STOP", s.send("SNDOFF"))
                self.assertIn("PLAY once 5", s.send("ONCE 5"))           # at once
                self.no_alert_frames(s, out)

    def test_context_and_commands(self):
        s, a = self.linked()
        st = frame("STATE", flags=0x0D, ttl_ds=30, speed_cms=2500, local_min=600, boot_id=BOOT, ack_seq=0)
        s.rx(1, st)
        s.p.stdin.write("CTXQ\n")
        s.p.stdin.flush()
        self.assertEqual(s.p.stdout.readline().strip(), "CTX 90.000 600.000")
        self.assertEqual(s.send(), [])
        self.assertIn("PLAY once 7", s.rx(1, frame("COMMAND", op=1, arg=0)))   # identify: only from an authenticated phone
        self.assertIn("CMD recalibrate 1", s.rx(1, frame("COMMAND", op=2, arg=0)))

    def test_block_simulates_enomem(self):
        a = phone(33)
        s = self.sim(phones=[a])
        s.send("T 0", "C 1")
        s.session(1, a)
        out = s.send("BLOCK 1 1") + s.rx(1, HELLO_CMD) + s.send("EV 3 2 1 0 0 0 0", "T 100")
        self.assertEqual(s.tx(out, 1), [])
        out = s.send("BLOCK 1 0", "T 200")
        self.assertEqual([n for n, _ in s.tx(out, 1)][:2], ["HELLO", "STATUS"])   # the phone opens every one (new counters)

    def test_bad_input(self):
        s = self.sim()
        out = s.send("T 10", "T 5", "RX 1 zz", "RX 1 abc", "SND 9 2 0", "FOO", "EV 1", "AW 1 zz", "C 99", "C 1 22", "MTU 1", "INFO x", "AR", "PAIRFAIL",
                     "PAIRFAIL -1", "PAIRFAIL 256", "FACE", "FACE -1")
        self.assertEqual([x for x in out if x.startswith("ERR")],
                         ["ERR time", "ERR rx", "ERR rx", "ERR sound", "ERR unknown command", "ERR event", "ERR aw", "ERR connect",
                          "ERR connect", "ERR mtu", "ERR info", "ERR ar", "ERR pairfail", "ERR pairfail", "ERR pairfail", "ERR face",
                          "ERR face"])
        s.send("C 1")
        self.assertEqual(s.send("AW 1 1002"), ["AW 1 80"])              # malformed: ATT 0x80
        self.assertEqual(s.send("AR 1"), ["AR 1 00"])


SETUP_STATE = frame("STATE", flags=0, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=0, ack_seq=0)
AIM_ON, AIM_OFF, AIM_QUERY, AIM_COMPACT = (frame("COMMAND", op=10, arg=a) for a in (1, 0, 2, 3))
V3 = __import__("json").loads((Path(__file__).resolve().parents[1] / "tests/ble_vectors.json").read_text())["v3"]


def vack(fr: int) -> bytes:
    return frame("COMMAND", op=11, arg=fr)


class Aiming(Base):
    """the setup's aiming stream through the line protocol: VIEW / LED aim as it starts and stops, VX records reassembled
    byte for byte against v3.view.chunks and opened in direction 3, the 4 credits from VIEWQ, AIMF to AIM, the refusals
    (a drive, Add another phone's window, the camera; a moving speed is none), VIEWBLOCK and the stop at the commit"""

    def held(self, mtu: int = 247, seed: int = 60, src: str | None = None):
        s = self.sim()
        s.send("T 1000")
        if src:
            s.send(src)
        s.send(f"C 1 {mtu}")
        ph = phone(seed, False)
        s.setup(1, ph, commit=False)
        s.rx(1, SETUP_STATE)
        return s, ph

    def records(self, s: Sim, out: list[str], ph, c: int = 1) -> list[bytes]:
        recs = []
        for ln in out:
            parts = ln.split()
            if parts[0] == "VX" and int(parts[1]) == c:
                wire, rec = bytes.fromhex(parts[2]), bytes.fromhex(parts[3])
                self.assertEqual(ph.sealer.open_view(wire), rec)                 # sealed in direction 3, its own window
                recs.append(rec)
        return recs

    def views(self, s: Sim, out: list[str], c: int = 1) -> list[tuple[int, int]]:
        return [(f["on"], f["reason"]) for n, f in s.tx(out, c) if n == "VIEW_STATE"]

    def test_start_records_and_the_vectors(self):
        for v in V3["view"]["chunks"]:
            s, ph = self.held(mtu=v["mtu"])
            out = s.rx(1, AIM_ON)
            self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED "))], ["VIEW 1 on", "LED aim 1"])
            self.assertEqual(self.views(s, out), [(1, 0)])
            t = 1000
            for fr in range(1, v["frame"]):                                     # number the stream up to the vector's frame
                t += 250
                s.send(f"T {t}", "VIEWF 40")
                s.rx(1, vack(fr))
                if fr % 8 == 0:
                    s.rx(1, SETUP_STATE)                                         # the keepalive
            t += 250
            out = s.send(f"T {t}", f"VIEWF {v['jpeg_len']} {v['orient'] & 3 if v['orient'] else -1}")
            recs = self.records(s, out, ph)
            self.assertEqual(recs, [bytes.fromhex(r) for r in v["records"]], v["desc"])
            asm = dp.ViewAssembler()
            for r in recs:
                asm.put(r)
            self.assertEqual(asm.images, [(v["frame"], dp.jpeg_gen(v["jpeg_len"], v["frame"]))])

    def test_credits_aim_and_block(self):
        s, ph = self.held()
        s.rx(1, AIM_ON)
        out = s.send("VIEWF 2900", "T 1250", "VIEWF 2900", "T 1500", "VIEWF 2900", "T 1750", "VIEWF 2900")
        self.assertEqual(len(self.records(s, out, ph)), 4 * len(dp.view_records(dp.jpeg_gen(2900, 1), 1, 247)))
        self.assertEqual([x for x in s.send("VIEWQ") if x.startswith("VIEWS")], ["VIEWS 1 1 4 4 599"])   # 4 credits
        out = s.send("T 1800", "VIEWF 100", "T 1850", "VIEWF 120")          # no credit: it waits, the newer replaces it (both waited)
        self.assertEqual(self.records(s, out, ph), [])
        out = s.rx(1, vack(1))
        self.assertEqual(self.records(s, out, ph), dp.view_records(dp.jpeg_gen(120, 5), 5, 247))   # the newest, number 5
        self.assertIn("VIEWRUN mode=1 mtu=247 offered=6 gated=0 busy=0 taken=6 replaced=1 waits=2 sent=5 acked=1 lost=0 whole=5 "
                      "compact=0 records=57 hdr_saved=0", s.send("VIEWRUN"))
        out = s.send("AIMF 93 0 7 52 -5 3")
        aims = [f for n, f in s.tx(out, 1) if n == "AIM"]
        self.assertEqual([(f["score"], f["hint"], f["flags"], f["iod"], f["yaw"], f["pitch"]) for f in aims], [(93, 0, 7, 52, -5, 3)])
        self.assertEqual(s.send("AIMF 93 0 7 52 -5 300"), ["ERR aimf"])
        s.rx(1, vack(2))
        s.rx(1, vack(3))
        out = s.send("VIEWBLOCK 1 1", "T 2000", "VIEWF 1000")
        self.assertEqual(self.records(s, out, ph), [])                          # VIEW refused: nothing printed ...
        out = s.send("VIEWBLOCK 1 0", "T 2010")
        recs = self.records(s, out, ph)                                          # ... and offered again, newly sealed
        self.assertEqual(recs, dp.view_records(dp.jpeg_gen(1000, 6), 6, 247))

    def test_compact_pictures(self):
        """COMMAND 10 arg 3 and VIEWJ: the first picture whole, then compact ones the Python phone puts behind its header;
        a new header (another seed) whole again; VIEWRUN counts them"""
        s, ph = self.held(mtu=185)
        out = s.rx(1, AIM_COMPACT)
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED "))], ["VIEW 1 on", "LED aim 1"])
        self.assertEqual(self.views(s, out), [(1, 0)])
        asm = dp.ViewAssembler()
        t, kinds = 1000, []
        for k, (n, hl, seed) in enumerate([(900, 600, 1), (900, 600, 1), (950, 600, 1), (900, 600, 2), (880, 600, 2), (700, 0, 0)]):
            t += 40
            line = f"VIEWJ {n} {hl} {seed}" if hl else f"VIEWF {n}"
            recs = self.records(s, s.send(f"T {t}", line), ph)
            kinds.append(recs[0][0])
            for r in recs:
                asm.put(r)
            want = dp.jpeg_gen_h(n, k + 1, hl, seed) if hl else dp.jpeg_gen(n, k + 1)
            self.assertEqual(asm.images[-1], (k + 1, want))
            s.rx(1, vack(k + 1))
        self.assertEqual(kinds, [1, 2, 2, 1, 2, 1])
        self.assertIn("VIEWRUN mode=3 mtu=185 offered=6 gated=0 busy=0 taken=6 replaced=0 waits=0 sent=6 acked=6 lost=0 whole=3 "
                      "compact=3 records=24 hdr_saved=1800", s.send("VIEWRUN"))   # MTU 185: whole 6 + 6 + 5, compact 2 + 3 + 2
        self.assertEqual(s.send("VIEWJ 900 15"), ["ERR viewj"])                 # a header below 16 bytes
        self.assertEqual(s.send("VIEWJ 900 898"), ["ERR viewj"])                # no room for a body byte and ff d9
        self.assertEqual(s.send("VIEWJ 900"), ["ERR viewj"])

    def test_refusals_and_stops(self):
        s, ph = self.held()
        s.rx(1, AIM_ON)
        moving = frame("STATE", flags=0x08, ttl_ds=30, speed_cms=139, local_min=0xFFFF, boot_id=0, ack_seq=0)
        out = s.rx(1, moving)                                                    # a moving speed without a drive: no stop
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED "))], [])
        self.assertEqual(self.views(s, out), [])
        out = s.rx(1, frame("STATE", flags=0x04, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=0, ack_seq=0))
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED "))], ["VIEW 1 off 3", "LED aim 0"])   # a drive open
        self.assertEqual(self.views(s, out), [(0, 3)])
        out = s.rx(1, AIM_ON)
        self.assertEqual(self.views(s, out), [(0, 3)])
        s.rx(1, SETUP_STATE)
        out = s.send("CAM 0") + s.rx(1, AIM_ON)
        self.assertEqual(self.views(s, out), [(0, 6)])
        out = s.send("CAM 1") + s.rx(1, AIM_QUERY)
        self.assertEqual(self.views(s, out), [(1, 0)])
        out = s.rx(1, AIM_ON) + s.send("T 4100")                                 # no STATE for 3 s: the keepalive's grace
        self.assertNotIn("VIEW 1 off 8", out)
        out = s.send("T 9100")                                                   # ... 5 s more: stopped
        self.assertIn("VIEW 1 off 8", out)
        s.rx(1, SETUP_STATE)
        s.rx(1, AIM_ON)
        out = s.rx(1, DONE)                                                      # the commit ends the picture first
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED "))], ["VIEW 1 off 9", "LED aim 0"])
        self.assertEqual([n for n, f in s.tx(out, 1) if n in ("VIEW_STATE", "SETUP_RESULT")], ["VIEW_STATE", "SETUP_RESULT"])
        self.assertEqual([x for x in s.send("VIEWQ") if x.startswith("VIEWS")], ["VIEWS 0 - 0 0 591"])   # the budget, for a re-aim (the keepalive's grace counted)

    def test_a_paired_phone_re_aims(self):
        """After its setup a paired phone may open the picture again (no hold): the dashcam plays the camera-view sound
        (PLAY once 8); any stream's stop recalibrates (CMD recalibrate); STATUS bit 7 is the camera's re-aim flag."""
        s = self.sim()
        a = phone(63, False)
        s.send("T 1000", "C 1 247")
        s.setup(1, a)                                                            # committed: a paired phone
        s.rx(1, SETUP_STATE)
        out = s.rx(1, AIM_ON)
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED ", "PLAY "))], ["VIEW 1 on reaim", "LED aim 1", "PLAY once 8"])
        self.assertEqual(self.views(s, out), [(1, 0)])
        out = s.rx(1, AIM_OFF)
        self.assertEqual([x for x in out if x.startswith(("VIEW ", "LED ", "CMD "))], ["VIEW 1 off 0", "LED aim 0", "CMD recalibrate 1"])
        out = s.send("STATE 3 200")                                              # calibrated, live, re-aim: bits 3, 6 and 7
        flags = [f["flags"] for n, f in s.tx(out, 1) if n == "STATUS"]
        self.assertTrue(flags and flags[-1] & 0xC8 == 0xC8, flags)

    def test_add_another_phone_never_streams(self):
        s = self.sim()
        a = phone(61, False)
        s.send("T 1000", "C 1")
        s.setup(1, a)                                                            # the first phone, committed
        s.rx(1, frame("COMMAND", op=3, arg=0))                                   # Add another phone
        s.send("C 2")
        b = phone(62, False)
        s.setup(2, b, commit=False)
        s.rx(2, SETUP_STATE)
        out = s.rx(2, AIM_ON)
        self.assertEqual(self.views(s, out, 2), [(0, 1)])
        self.assertFalse([x for x in out if x.startswith("VIEW ")])


class Docs(unittest.TestCase):
    """docs/BLE_PROTOCOL.md: every input line the simulator takes is in section 9's table, and section 4 bounds the phone's
    retries after a pairing the dashcam failed to compute (PAIRFAIL drives them)"""

    def test_every_input_line_is_documented_and_the_retry_bounded(self):
        root = Path(__file__).resolve().parents[1]
        doc = (root / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        src = (root / "firmware/host/ble_sim.c").read_text(encoding="utf-8")
        sim = doc[doc.index("## 9. Host simulator"):]
        table = sim[sim.index("Input ("):sim.index("Output:")]
        cmds = re.findall(r'strcmp\(cmd, "([A-Z0-9]+)"\)', src)
        self.assertTrue({"PAIRFAIL", "PRESS5", "PRESS10", "FACE", "HOLDQ", "AIMF", "VIEWF", "VIEWJ", "CAM", "VIEWQ", "VIEWRUN",
                         "VIEWBLOCK"} <= set(cmds))
        for c in cmds:
            self.assertRegex(table, rf"\| `{c}[` ]", c)
        outputs = sim[sim.index("Output:"):]
        for o in set(re.findall(r'printf\("([A-Z]+)[ \\]', src)):         # every line the simulator prints is in a table
            self.assertRegex(table + outputs, rf"`{o}[` ]", o)
        setup = re.sub(r"\s+", " ", doc[doc.index("Setup (a new phone"):doc.index("## 5. Dashcam behaviour")])
        self.assertIn("R_NOT_NOW to a PAIR_OPEN", setup)
        self.assertIn("At most 2 such retries per setup connection", setup)
        self.assertIn("A retry never extends the claim", setup)


if __name__ == "__main__":
    unittest.main()
