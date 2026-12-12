"""The NimBLE glue (firmware/xiao_esp32s3_sense/main/ble_gatt.c) run on the host: firmware/host/ble_gatt_host compiles the real
file over a fake NimBLE controller and host, a single-threaded FreeRTOS and a fake NVS (see the harness's header comment for
its line protocol), on the real link, auth and crypto cores.  The phone side is tests/dp_phone.py (real X25519 pairing,
sessions and sealed frames).

What it pins: connect, disconnect with every reason, the unauthenticated deadline, two links, MTU / parameter / subscribe /
encryption events, refused notifications (ENOMEM, no mbuf), advertising start failures, a host reset and resync, a reboot
while connected, both forget directions, the setup hold's grace, NVS failures, the start's failure paths; and, for each
Bluetooth stuck-state candidate of build_orch/map/ble-app.md, its verdict (see the class docstrings).  Skipped without a C
compiler, the mbedTLS tree or the cryptography package."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.ble_host_build import ROOT
from tests.test_ble_proto import ref_decode, ref_encode

try:
    from tests import dp_phone as dp
except ImportError:   # pragma: no cover
    dp = None

SCRIPT = ROOT / "firmware/host/ble_gatt_host/build.sh"
BIN = ROOT / "firmware/host/build/ble_gatt_host"
MAC = bytes.fromhex("f412fa0c9e01")
_BUILT: list[Path] = []


def build() -> Path:
    if _BUILT:
        return _BUILT[0]
    if os.environ.get("BLE_GATT_HOST_BIN"):   # another build of the harness (e.g. over an older ble_gatt.c: before/after a fix)
        _BUILT.append(Path(os.environ["BLE_GATT_HOST_BIN"]))
        return _BUILT[0]
    if not shutil.which("bash") or not (shutil.which("cc") or shutil.which("gcc")):
        raise unittest.SkipTest("no bash or C compiler")
    r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=900)
    if r.returncode == 3:
        raise unittest.SkipTest(f"ble_gatt_host build: {r.stdout.strip()} {r.stderr.strip()}")
    if r.returncode != 0:
        raise AssertionError(f"ble_gatt_host build failed ({r.returncode}): {r.stdout}{r.stderr}")
    _BUILT.append(BIN)
    return BIN


def frame(name: str, **fields) -> bytes:
    return ref_encode(name, fields)


HELLO = frame("COMMAND", op=7, arg=0)
FORGET = frame("COMMAND", op=4, arg=0)
ADD_PHONE = frame("COMMAND", op=3, arg=0)
DONE = frame("COMMAND", op=8, arg=0)
REASONS = (0x208, 0x213, 0x216, 0x23E, 0x222, 0x23B, 0x8)   # supervision timeout, the phone, local, failed, LL timeout, params, raw
BLE_HS_ENOMEM, BLE_HS_EALREADY, HCI_CMD_DISALLOWED = 6, 2, 0x20C


class Rng:
    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)

    def __call__(self, n: int) -> bytes:
        return self.r.randbytes(n)


def phone(seed: int, paired: bool = True):
    rng = Rng(seed)
    ph = dp.Phone(rng)
    if paired:
        ph.k_pair = rng(32)
    return ph


class Host:
    """one run of the harness; send() returns the lines the commands printed"""

    def __init__(self, nvs: Path, *args: str, phones=(), boot: str = "9e3779b9") -> None:
        argv = [str(build()), "--nvs", str(nvs), "--boot-id", boot]
        for p in phones:
            argv += ["--phone", f"{p.id_p.hex()}:{p.k_pair.hex()}"]
        self.p = subprocess.Popen(argv + list(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lines: list[str] = []
        self.phone_of: dict[int, object] = {}
        self.boot = self._until("READY")

    def _until(self, sentinel: str) -> list[str]:
        out = []
        while True:
            ln = self.p.stdout.readline()
            assert ln, f"the harness exited: {out[-30:]}"
            ln = ln.rstrip("\n")
            assert not ln.startswith("DEADLOCK"), out[-30:] + [ln]
            if ln == sentinel:
                break
            out.append(ln)
        self.lines += out
        return out

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.stdin.write("Q\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)

    def send(self, *lines: str) -> list[str]:
        for ln in lines:
            self.p.stdin.write(ln + "\n")
        self.p.stdin.write("PING\n")
        self.p.stdin.flush()
        return self._until("PONG")

    def stat(self) -> tuple[dict, dict]:
        out = self.send("STAT")
        st = json.loads([x for x in out if x.startswith("STAT ")][0][5:])["ble"]
        fk = json.loads([x for x in out if x.startswith("FAKE ")][0][5:])
        return st, fk

    # --- GATT ---
    def info(self, c: int) -> dict:
        (ln,) = [x for x in self.send(f"INFO {c}") if x.startswith(f"INFO {c} ")]
        return dp.parse_info(bytes.fromhex(ln.split()[3]))

    def aw(self, c: int, data: bytes) -> list[str]:
        return self.send(f"AW {c} {data.hex()}", "R")

    def ar(self, c: int) -> bytes:
        (ln,) = [x for x in self.send(f"AR {c}") if x.startswith(f"AR {c} ")]
        parts = ln.split()
        return bytes.fromhex(parts[3]) if len(parts) > 3 else b""

    def pair(self, c: int, ph) -> str:
        p = ph.pair_open(MAC, self.info(c)["nc"])
        self.aw(c, p.req)
        resp = self.ar(c)
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME[resp[2]]
        fin = ph.open_fin(p, resp)
        assert fin is not None
        self.aw(c, fin)
        return dp.R3_NAME[self.ar(c)[2]]

    def session(self, c: int, ph) -> str:
        req, np = ph.session_req(MAC, self.info(c)["nc"])
        self.aw(c, req)
        resp = self.ar(c)
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME[resp[2]]
        fin, keys = ph.session_fin(MAC, np, resp)
        self.aw(c, fin)
        v = dp.R3_NAME[self.ar(c)[2]]
        if v == "R_OK":
            ph.up(keys)
            self.phone_of[c] = ph
        return v

    def rx(self, c: int, plain: bytes, run: bool = True) -> list[str]:
        cmd = [f"RX {c} {self.phone_of[c].sealer.seal(plain).hex()}"]
        return self.send(*(cmd + (["R"] if run else [])))

    def up(self, c: int, ph, mtu: int = 247) -> list[str]:
        out = self.send(f"C {c}", f"MTU {c} {mtu}", "R")
        assert f"CONN {c}" in out, out
        assert self.session(c, ph) == "R_OK"
        return self.rx(c, HELLO)

    def setup(self, c: int, ph, commit: bool = True) -> list[str]:
        out = self.send(f"C {c}", f"MTU {c} 247", "R")
        assert f"CONN {c}" in out, out
        assert self.pair(c, ph) == "R_OK"
        assert self.session(c, ph) == "R_OK"
        out = self.rx(c, HELLO)
        return out + (self.rx(c, DONE) if commit else [])

    def tx(self, lines: list[str], c: int) -> list[tuple]:
        """the TX notifications to c in lines, opened by its phone and decoded"""
        got = []
        for ln in lines:
            parts = ln.split()
            if parts[:3] == ["NTF", str(c), "tx"]:
                plain = self.phone_of[c].sealer.open(bytes.fromhex(parts[3]))
                assert isinstance(plain, bytes), plain
                got.append(ref_decode(plain, "tx"))
        return got


def term_calls(lines: list[str], c: int) -> list[int]:
    return [int(x.split()[2]) for x in lines if x.startswith(f"TERM {c} ")]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if dp is None:
            raise unittest.SkipTest("the cryptography package is not installed")
        build()

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ble_gatt_host_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.nvs = self.tmp / "nvs.bin"

    def host(self, *args, **kw) -> Host:
        h = Host(self.nvs, *args, **kw)
        self.addCleanup(h.close)
        return h

    def assertAdvertising(self, h: Host, uuid: str | None = None, itvl: int | None = None) -> dict:
        st, fk = h.stat()
        self.assertEqual(fk["adv"], 1, fk)
        if uuid:
            self.assertEqual(fk["uuid"], uuid)
        if itvl:
            self.assertEqual(fk["itvl"], itvl)
        return fk


# ---- the glue's ordinary behaviour (pinned before any fix) -----------------------------------------------------------

class Glue(Base):
    def test_boot_with_no_phone_advertises_pairing_fast(self):
        h = self.host()
        self.assertIn("START 0 running ", h.boot)
        self.assertAdvertising(h, "00f0", 32)
        st, _ = h.stat()
        self.assertEqual((st["phones"], st["window_open"]), (0, 1))

    def test_boot_with_a_phone_fast_then_slow(self):
        h = self.host(phones=[phone(1)])
        self.assertAdvertising(h, "0001", 32)               # 20 ms for 30 s after boot
        h.send("T 31000")
        self.assertAdvertising(h, "0001", 244)              # 152.5 ms idle

    def test_setup_commit_stores_the_phone_and_asks_for_parameters(self):
        h = self.host()
        a = phone(2, False)
        out = h.setup(1, a)
        self.assertTrue(any(x.startswith("NVS set 0") for x in out), out)
        self.assertIn({"op": 8, "code": 0, "bond_count": 1}, [f for n, f in h.tx(out, 1) if n == "SETUP_RESULT"])
        self.assertTrue(any(x.startswith("PARAMS 1 0 12 24 0 600") for x in h.lines))   # 15-30 ms, latency 0, 6 s
        h.send("T 40000")
        self.assertAdvertising(h, "0001", 1636)             # one phone connected: 1022.5 ms
        self.assertTrue(self.nvs.exists())

    def test_disconnect_every_reason_frees_the_slot_and_advertises_fast(self):
        a = phone(3)
        h = self.host(phones=[a])
        h.send("T 40000")
        for r in REASONS:
            with self.subTest(reason=hex(r)):
                h.up(1, a)
                out = h.send(f"D 1 {r:x}", "R")
                self.assertIn(f"DISC 1 {r:x}", out)
                st, fk = h.stat()
                self.assertEqual((st["links"], fk["glue_conns"], fk["conns"]), ([], 0, []))
                self.assertAdvertising(h, "0001", 32)   # 30 s of 20 ms after a disconnect

    def test_unauthenticated_link_ends_after_5_s(self):
        """candidate 9: a phone slower than 5 s is dropped and can come straight back (slow, not stuck)"""
        a = phone(4)
        h = self.host(phones=[a])
        h.send("C 1", "R")
        self.assertEqual(term_calls(h.send("T 5990"), 1), [])
        out = h.send("T 6000", "R")
        self.assertEqual(term_calls(out, 1), [0])
        self.assertIn("DISC 1 216", out)
        self.assertAdvertising(h, "0001", 32)
        h.up(1, a)                                          # straight back, and up
        st, _ = h.stat()
        self.assertEqual(st["links"][0]["authorized"], 1)

    def test_two_links_stop_advertising_and_one_leaving_restarts_it(self):
        a, b = phone(5), phone(6)
        h = self.host(phones=[a, b])
        h.up(1, a)
        h.up(2, b)
        _, fk = h.stat()
        self.assertEqual((fk["adv"], fk["conns"]), (0, [1, 2]))
        self.assertIn("CONN 3 refused", " ".join(h.send("C 3")))
        h.send("D 2 213", "R")
        self.assertAdvertising(h)

    def test_gap_events_mtu_params_subscribe_encryption(self):
        a = phone(7)
        h = self.host(phones=[a])
        h.up(1, a, mtu=185)
        out = h.send("CU 1 12 0 600", "SUB 1 1", "SUB 1 0", "ENC 1 0", "NTX 1", "R")
        self.assertIn("LOG I conn 1 parameters: interval 15.00 ms, latency 0, supervision timeout 6000 ms", out)
        st, _ = h.stat()
        self.assertEqual((st["links"][0]["mtu"], st["links"][0]["timeout_ms"]), (185, 6000))

    def test_refused_notifications_are_retried(self):
        a = phone(8)
        h = self.host(phones=[a])
        h.send("C 1", "MTU 1 247", "R")
        self.assertEqual(h.session(1, a), "R_OK")
        out = h.send("NTFFAIL 1 3") + h.rx(1, HELLO) + h.send("T +200")
        self.assertEqual(sum(x == "NTF 1 fail 6" for x in out), 3)
        self.assertIn("HELLO", [n for n, f in h.tx(out, 1)])
        st, _ = h.stat()
        self.assertGreaterEqual(st["counters"]["notify_failed"], 3)
        out = h.send("MBUF 0") + h.rx(1, HELLO) + h.send("T +200")        # no mbuf: nothing goes, nothing is lost
        self.assertFalse([x for x in out if x.startswith("NTF 1 tx")])
        st2, _ = h.stat()
        self.assertGreater(st2["counters"]["notify_failed"], st["counters"]["notify_failed"])
        out = h.send("MBUF -1", "T +200")
        self.assertIn("HELLO", [n for n, f in h.tx(out, 1)])

    def test_advertising_start_failure_heals(self):
        h = self.host("--no-sync")
        out = h.send("ADVFAIL 3 6", "SYNC", "T +200")
        self.assertEqual(sum(x == "ADV fail 6" for x in out), 3)
        self.assertAdvertising(h, "00f0")

    def test_host_reset_with_two_links(self):
        a, b = phone(9), phone(10)
        h = self.host(phones=[a, b])
        h.up(1, a)
        h.up(2, b)
        out = h.send("RESET 12", "R")
        self.assertIn("DISC 1 c", out)
        self.assertIn("DISC 2 c", out)
        st, fk = h.stat()
        self.assertEqual((st["links"], fk["glue_conns"]), ([], 0))
        self.assertAdvertising(h, "0001", 32)
        h.up(1, a)

    def test_host_reset_waits_for_sync(self):
        h = self.host()
        h.send("RESET 12 nosync", "T +500")
        _, fk = h.stat()
        self.assertEqual(fk["adv"], 0)
        h.send("SYNC", "R")
        self.assertAdvertising(h, "00f0")

    def test_reboot_while_connected(self):
        a = phone(11, False)
        h = self.host()
        h.setup(1, a)
        h.close()
        h2 = self.host(boot="12345678")
        self.assertAdvertising(h2, "0001")
        out = h2.up(1, a)
        hello = [f for n, f in h2.tx(out, 1) if n == "HELLO"]
        self.assertEqual(hello[0]["boot_id"], 0x12345678)

    def test_device_forgets_every_phone(self):
        a = phone(12)
        h = self.host(phones=[a])
        h.up(1, a)
        out = h.send("UNPAIR", "R")
        self.assertIn("TERM 1 0", out)
        self.assertFalse(self.nvs.exists())                  # erased
        self.assertAdvertising(h, "00f0")
        h.send("C 2", "MTU 2 247", "R")
        self.assertEqual(h.session(2, a), "R_UNKNOWN_PHONE")

    def test_phone_forgets_device_the_record_stays(self):
        a = phone(13)
        h = self.host(phones=[a])
        h.send("T 700000")                                   # window closed long ago
        h.up(1, a)
        before = self.nvs.read_bytes()
        h.send("D 1 213", "C 1", "MTU 1 247", "R")
        self.assertEqual(h.pair(1, phone(14, False)), "R_NOT_NOW")   # re-pairing needs the window
        self.assertEqual(self.nvs.read_bytes(), before)

    def test_out_of_range_during_the_setup_hold(self):
        h = self.host()
        a = phone(15, False)
        h.setup(1, a, commit=False)
        h.send("D 1 208", "T +59000")
        st, _ = h.stat()
        self.assertEqual(st["hold"]["live"], 1)
        out = h.send("T +2000")
        self.assertIn("LOG W setup undone (its phone away 60 s)", out)
        self.assertAdvertising(h, "00f0")
        self.assertFalse(self.nvs.exists())

    def test_start_failures_leave_bluetooth_off(self):
        """candidate 4: a failed start is final for the boot by design (RAM floor); every control is a no-op"""
        for args, why in ((("--heap-before", "1000"), "not enough internal RAM"), (("--nimble-init-rc", "0x101"), "nimble_port_init"),
                          (("--heap-after", "1000"), "too little internal RAM left")):
            with self.subTest(why=why):
                h = self.host(*args)
                self.assertTrue(any(x.startswith("START -1 failed") and why in x for x in h.boot), h.boot)
                h.send("PRESS5", "PAIR", "UNPAIR", "PRESS10", "STOP", "T +1000")
                st, fk = h.stat()
                self.assertEqual((st["state"], fk["adv"], fk["link_task"]), ("failed", 0, 0))
                h.close()

    def test_save_records_writes_under_the_lock(self):
        """candidate 10: the NVS write runs with s_lock held (latency for the other callers, never a deadlock: the harness
        aborts on a second take)"""
        h = self.host()
        out = h.setup(1, phone(16, False))
        self.assertTrue(any(x.startswith("NVS set 0 lock=1") for x in out))


# ---- the stuck-state candidates (build_orch/map/ble-app.md) ---------------------------------------------------------

def bad_frames(h: Host, c: int, n: int) -> None:
    """n RX writes that do not open (the 32nd bad frame ends the link: the host task decides it)"""
    h.send(*[f"RX {c} {(bytes([i]) * 30).hex()}" for i in range(n)])


class StuckStates(Base):
    """One test (or more) per candidate.  Verdicts: 1 STUCK (fixed), 2 PRODUCT DECISION (pinned), 3 STUCK (fixed),
    4 PRODUCT DECISION (Glue.test_start_failures_leave_bluetooth_off), 5 STUCK (fixed), 6 PRODUCT DECISION (pinned),
    7 NOT STUCK (bounded at 10 min), 8 STUCK (fixed: the disconnect race, a full queue, a failed NVS write),
    9 NOT STUCK (Glue.test_unauthenticated_link_ends_after_5_s), 10 NOT STUCK (latency; Glue.test_save_records_writes_under_the_lock)."""

    # 1: a terminate that fails is never retried
    def test_c1_a_failed_terminate_is_retried(self):
        h = self.host(phones=[phone(20)])
        h.send("C 1", "R", "TERMFAIL 1 524")                      # an HCI error (0x20c): nothing sent, no DISCONNECT will come
        self.assertEqual(term_calls(h.send("T 6000", "R"), 1), [HCI_CMD_DISALLOWED])
        out = h.send("T 9000")
        self.assertIn(0, term_calls(out, 1))
        self.assertIn("DISC 1 216", out)
        _, fk = h.stat()
        self.assertEqual((fk["conns"], fk["glue_conns"]), ([], 0))

    def test_c1_two_stuck_strangers_do_not_end_advertising(self):
        h = self.host(phones=[phone(21)])
        h.send("C 1", "R", "C 2", "R", "TERMFAIL 2 524", "T 6000", "R")
        h.send("T 10000")
        _, fk = h.stat()
        self.assertEqual(fk["conns"], [])
        self.assertAdvertising(h)

    def test_c1_a_terminate_in_progress_is_not_repeated_often(self):
        h = self.host(phones=[phone(22)])
        h.send("C 1", "R", "TERMDELAY 7000")                       # the phone is gone: the controller waits it out
        out = h.send("T 6000", "R") + h.send("T 13100")
        calls = term_calls(out, 1)
        self.assertEqual(calls[0], 0)
        self.assertTrue(set(calls[1:]) <= {BLE_HS_EALREADY} and len(calls) <= 5, calls)
        self.assertIn("DISC 1 216", out)

    def test_c1_a_terminate_dropped_by_a_full_queue(self):
        a = phone(23)
        h = self.host(phones=[a])
        h.up(1, a)
        h.send("STALL 1", "QFILL")
        bad_frames(h, 1, 32)
        out = h.send("STALL 0", "T +3000")
        self.assertIn(0, term_calls(out, 1))
        _, fk = h.stat()
        self.assertEqual(fk["conns"], [])

    def test_c1_a_terminate_for_an_old_handle_spares_the_new_link(self):
        a = phone(24)
        h = self.host(phones=[a])
        h.up(1, a)
        h.send("STALL 1")
        bad_frames(h, 1, 32)                                       # terminate decided, not yet sent
        h.send("D 1 213", "C 1")                                   # gone; a new phone gets the same handle
        out = h.send("STALL 0", "R", "T +1000")
        self.assertEqual(term_calls(out, 1), [])
        _, fk = h.stat()
        self.assertEqual(fk["conns"], [1])

    # 2: the pairing window with two links up (product decision: pinned as it is)
    def test_c2_two_links_block_pairing_pinned(self):
        a, b = phone(25), phone(26)
        h = self.host(phones=[a, b])
        h.up(1, a)
        h.up(2, b)
        h.send("PRESS5", "T +200")
        st, fk = h.stat()
        self.assertEqual((st["window_open"], st["adv"], fk["adv"]), (1, "00f2", 0))   # open, and nobody can see it
        self.assertIn("CONN 3 refused", " ".join(h.send("C 3")))
        h.rx(1, ADD_PHONE)                                         # COMMAND 3 from a phone: the same
        self.assertEqual(h.stat()[1]["adv"], 0)

    # 3: on_sync without an identity address
    def test_c3_a_failed_sync_is_retried(self):
        h = self.host("--no-sync")
        h.send("ADDRFAIL 1", "SYNC", "T +1500")
        st, fk = h.stat()
        self.assertEqual(st["state"], "running")
        self.assertEqual(fk["adv"], 1)

    def test_c3_after_a_host_reset(self):
        h = self.host()
        h.send("ADDRFAIL 2", "RESET 12", "T +3000")
        self.assertAdvertising(h, "00f0")

    # 5: the pairing worker
    def test_c5_worker_without_memory_comes_back(self):
        h = self.host("--callocfail", "1")
        self.assertIn("TASK ble_auth deleted", h.boot)
        h.send("C 1", "MTU 1 247", "R")
        self.assertEqual(h.pair(1, phone(27, False)), "R_NOT_NOW")
        h.send("D 1 213", "T +11000")
        _, fk = h.stat()
        self.assertEqual((fk["worker_task"], fk["worker_ok"]), (1, 1))
        h.send("C 2", "MTU 2 247", "R")
        self.assertEqual(h.pair(2, phone(28, False)), "R_OK")

    def test_c5_worker_not_created_comes_back(self):
        h = self.host("--taskfail", "ble_auth:1")
        self.assertIn("TASK ble_auth failed", h.boot)
        h.send("T +11000")
        h.send("C 1", "MTU 1 247", "R")
        self.assertEqual(h.pair(1, phone(29, False)), "R_OK")

    # 6: the last phone forgets itself after the boot window (product decision: pinned as it is)
    def test_c6_last_phone_forgetting_itself_opens_the_no_phone_window(self):
        """candidate 6 (fixed): COMMAND 4 from the last phone leaves no phone paired: the window of a device with none opens,
        as at boot (open_no_phone_window: 10 minutes, source boot)"""
        a = phone(30)
        h = self.host(phones=[a])
        h.send("T 700000")                                           # past the boot window's 10 minutes
        h.up(1, a)
        h.rx(1, FORGET)
        h.send("T +2000")
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["window_open"], fk["uuid"], fk["adv"]), (0, 1, "00f0", 1))
        self.assertGreaterEqual(st["window_left_s"], 597)
        self.assertIn("CONN 3", h.send("C 3"))                       # a new phone can connect and pair

    def test_c6_the_same_window_as_a_boot_with_no_phone(self):
        h = self.host("--t0", "0")
        st, _ = h.stat()
        self.assertEqual((st["window_open"], st["window_left_s"]), (1, 600))   # the boot rule: 600 s from boot (uptime 0)
        h.send("T 700000")
        self.assertEqual(h.stat()[0]["window_open"], 0)

    def test_c6_forget_carried_out_at_the_disconnect_opens_it_too(self):
        a = phone(31)
        h = self.host(phones=[a])
        h.send("T 700000")
        h.up(1, a)
        h.rx(1, FORGET, run=False)
        h.send("D 1 213", "R", "T +200")                             # the link drops before the ble_link task ran
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["window_open"], fk["uuid"]), (0, 1, "00f0"))

    def test_c6_forget_during_another_phones_setup_reopens_after_it(self):
        """The last phone forgets itself while a second phone's setup hold runs: the hold is not undone, and when it is
        (here its phone walks away for 60 s) the no-phone window goes on until 10 minutes after the forget (it was left
        shut before: no phone paired and no window)."""
        a, b = phone(35), phone(36, False)
        h = self.host(phones=[a])
        h.send("T 700000")
        h.up(1, a)
        h.send("PAIR", "R")                                          # the owner opens the window for a second phone
        h.setup(2, b, commit=False)                                  # its setup hold
        h.rx(1, FORGET)
        h.send("T +2000")
        st, _ = h.stat()
        self.assertEqual((st["phones"], st["hold"]["live"]), (0, 1))
        h.send("D 2 208", "T +61000")                                # the second phone walks away: undone at 60 s
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["hold"]["live"], st["window_open"], fk["uuid"]), (0, 0, 1, "00f0"))
        h.send("T +200000")                                          # past the undo's reopen: still the no-phone window
        st, _ = h.stat()
        self.assertEqual(st["window_open"], 1)
        h.send("T +340000")                                          # 10 minutes after the forget: shut
        self.assertEqual(h.stat()[0]["window_open"], 0)

    def test_c6_a_phone_left_keeps_the_window_shut(self):
        a, b = phone(32), phone(33)
        h = self.host(phones=[a, b])
        h.send("T 700000")
        h.up(1, a)
        h.rx(1, FORGET)
        h.send("T +2000")
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["window_open"], fk["uuid"]), (1, 0, "0001"))

    def test_c6_unpair_leaves_the_no_phone_window(self):
        h = self.host(phones=[phone(34)])
        h.send("T 700000", "UNPAIR", "T +200")
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["window_open"], fk["uuid"]), (0, 1, "00f0"))
        self.assertGreaterEqual(st["window_left_s"], 118)            # "ble unpair"'s own 120 s (console) first ...
        h.send("T +120000")
        st, fk = h.stat()
        self.assertEqual((st["phones"], st["window_open"], fk["uuid"]), (0, 1, "00f0"))
        self.assertGreaterEqual(st["window_left_s"], 478)            # ... then silent until 600 s after the unpair
        h.send("T +480000")
        st, _ = h.stat()
        self.assertEqual(st["window_open"], 0)

    # 7: NVS fails at the commit
    def test_c7_store_failure_holds_at_most_10_minutes(self):
        h = self.host()
        a = phone(31, False)
        h.setup(1, a, commit=False)
        out = h.send("NVSFAIL commit -1") + h.rx(1, DONE)
        self.assertIn({"op": 8, "code": 8, "bond_count": 0}, [f for n, f in h.tx(out, 1) if n == "SETUP_RESULT"])
        st, _ = h.stat()
        self.assertEqual(st["hold"]["live"], 1)
        out = h.send("T +600500")
        self.assertIn("LOG W setup undone (10 minutes passed)", out)
        st, _ = h.stat()
        self.assertEqual((st["hold"]["live"], st["phones"]), (0, 0))

    # 8: a forget that is lost
    def _two(self):
        a, b = phone(32), phone(33)
        h = self.host(phones=[a, b])
        h.up(1, a)
        return h, a, b

    def _records(self) -> int:
        return self.nvs.read_bytes()[1] if self.nvs.exists() else 0

    def test_c8_forget_then_disconnect_before_the_link_task_runs(self):
        h, a, b = self._two()
        h.rx(1, FORGET, run=False)
        h.send("D 1 213", "R")
        self.assertEqual(self._records(), 1)
        h.close()
        h2 = self.host()
        h2.send("C 1", "MTU 1 247", "R")
        self.assertEqual(h2.session(1, a), "R_UNKNOWN_PHONE")

    def test_c8_forget_with_a_full_queue(self):
        h, a, b = self._two()
        h.send("STALL 1", "QFILL")
        h.rx(1, FORGET, run=False)
        out = h.send("STALL 0", "R", "T +500")
        self.assertEqual(self._records(), 1)
        self.assertIn(0, term_calls(out, 1))

    def test_c8_forget_with_a_failed_nvs_write(self):
        h, a, b = self._two()
        h.send("NVSFAIL commit 1")
        h.rx(1, FORGET)
        self.assertEqual(self._records(), 2)                        # not stored yet
        h.send("T +6000")
        self.assertEqual(self._records(), 1)                        # stored on a retry

    # the global controls (button, console, stop) dropped by a full queue
    def test_controls_survive_a_full_queue(self):
        a = phone(34)
        h = self.host(phones=[a])
        h.send("T 700000")
        h.send("STALL 1", "QFILL", "PRESS5", "STALL 0", "T +200")
        self.assertEqual(h.stat()[0]["window_open"], 1)
        h.up(1, a)
        h.send("STALL 1", "QFILL", "PRESS10", "STALL 0", "T +200")
        st, _ = h.stat()
        self.assertEqual((st["phones"], st["window_open"]), (0, 1))
        self.assertFalse(self.nvs.exists())

    def test_stop_with_a_full_queue(self):
        h = self.host()
        out = h.send("QFILL", "STOP")
        self.assertIn("STOPPED stopped", out)

    # observability
    def test_status_reports_what_the_radio_does(self):
        a, b = phone(35), phone(36)
        h = self.host(phones=[a, b])
        st, _ = h.stat()
        self.assertEqual((st["synced"], st["adv_active"], st["worker_ok"], st["nvs_fail"]), (1, 1, 1, 0))
        h.up(1, a)
        h.up(2, b)
        st, _ = h.stat()
        self.assertEqual((st["adv"], st["adv_active"]), ("0001", 0))   # adv: what it would advertise; adv_active: whether it does
        h.send("NVSFAIL commit 1")
        h.rx(1, FORGET)
        st, _ = h.stat()
        self.assertEqual(st["nvs_fail"], 1)
        h.send("RESET 12 nosync")
        st, _ = h.stat()
        self.assertEqual((st["synced"], st["adv_active"]), (0, 0))


class Fuzz(Base):
    """random event sequences; after each step and a 2.5 s settle: no deadlock, the glue's links are the controller's,
    advertising runs whenever the host is synced and a connection is free, and no stranger stays connected past its
    deadline (30 s in an open window), the settle and a slow controller's disconnect"""

    def run_seed(self, seed: int, steps: int = 150) -> None:
        r = random.Random(seed)
        h = self.host(phones=[phone(40)])
        since: dict[int, int] = {}
        ops = ["C", "C", "C", "D", "T", "T", "TERMFAIL", "ADVFAIL", "RESET", "NTFFAIL", "MBUF", "PRESS5", "QFILL", "NVS", "ADDR",
               "TERMDELAY"]
        for i in range(steps):
            op = r.choice(ops)
            hh = r.randint(1, 4)
            cmd = {"C": [f"C {hh}"], "D": [f"D {hh} {r.choice(REASONS):x}"], "T": [f"T +{r.randint(10, 6000)}"],
                   "TERMFAIL": [f"TERMFAIL {r.randint(1, 3)} {r.choice([524, 6, 30])}"], "ADVFAIL": [f"ADVFAIL {r.randint(1, 3)} 6"],
                   "RESET": ["RESET 12"], "NTFFAIL": [f"NTFFAIL {hh} 2"], "MBUF": [f"MBUF {r.choice([0, -1])}"], "PRESS5": ["PRESS5"],
                   "QFILL": ["QFILL"], "NVS": ["NVSFAIL commit 1"], "ADDR": ["ADDRFAIL 1", "RESET 12"],
                   "TERMDELAY": [f"TERMDELAY {r.choice([0, 0, 2000, 8000])}"]}[op]
            out = h.send(*cmd, "R", "T +2500", "MBUF -1")
            st, fk = h.stat()
            now = fk["now_ms"]
            for ln in out:
                p = ln.split()
                if p[0] == "CONN" and len(p) == 2:
                    since[int(p[1])] = now
                if p[0] == "DISC":
                    since.pop(int(p[1]), None)
            ctx = (seed, i, cmd, fk)
            self.assertEqual(fk["glue_conns"], len(fk["conns"]), ctx)
            self.assertEqual(sorted(since), sorted(fk["conns"]), ctx)
            if fk["synced"] and len(fk["conns"]) < 2:
                self.assertEqual(fk["adv"], 1, ctx)
            for t in since.values():
                self.assertLess(now - t, 31000 + 2600 + 8000 + 2100, ctx)

    def test_fuzz(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self.run_seed(seed)


def state_frame(boot: int = 0x9E3779B9) -> bytes:
    return frame("STATE", flags=0x05, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=boot, ack_seq=0)


def ntf_times(lines: list[str], c: int) -> list[int]:
    """the clock (ms, from the CLOCK lines the caller interleaves) of each TX notification to c"""
    t, out = 0, []
    for ln in lines:
        if ln.startswith("CLOCK "):
            t = int(ln.split()[1])
        elif ln.startswith(f"NTF {c} tx"):
            out.append(t)
    return out


class AppQuestions(Base):
    """the phone app's questions (coordinator, M4): what a session guarantees, the unauthenticated deadline, a silent phone"""

    def _clocked(self, h: Host, cmds: list[str]) -> list[str]:
        out = []
        for c in cmds:
            o = h.send(c, "STAT")
            now = json.loads([x for x in o if x.startswith("FAKE ")][0][5:])["now_ms"]
            out += [x for x in o if not x.startswith(("STAT ", "FAKE "))] + [f"CLOCK {now}"]
        return out

    def test_hello_is_answered_at_once(self):
        a = phone(50)
        h = self.host(phones=[a])
        h.send("C 1", "MTU 1 247", "R")
        self.assertEqual(h.session(1, a), "R_OK")
        out = h.rx(1, HELLO)                                       # one ble_link turn, no clock movement
        self.assertEqual([n for n, f in h.tx(out, 1)][:2], ["HELLO", "STATUS"])

    def test_status_every_2_s_while_the_phone_sends_state(self):
        a = phone(51)
        h = self.host(phones=[a])
        h.up(1, a)
        cmds = []
        for _ in range(20):                                         # STATE every 1 s for 20 s, the clock in 100 ms steps
            cmds += [f"RX {1} {a.sealer.seal(state_frame()).hex()}"] + ["T +100"] * 10
        t = ntf_times(self._clocked(h, cmds), 1)
        gaps = [b - x for x, b in zip(t, t[1:])]
        self.assertLessEqual(max(gaps), 2100, gaps)                 # STATUS every BLE_STATUS_PERIOD_MS (2 s) while STATE is fresh

    def test_a_quiet_session_has_no_heartbeat(self):
        a = phone(52)
        h = self.host(phones=[a])
        h.up(1, a)
        h.rx(1, state_frame())
        t0 = h.stat()[1]["now_ms"]
        t = ntf_times(self._clocked(h, ["T +500"] * 120), 1)        # no STATE for 60 s
        t = [x for x in t if x >= t0]
        self.assertGreaterEqual(len(t), 3, t)                       # STATUS every 2 s while the STATE is fresh ...
        self.assertLessEqual(max(t), t0 + 10500, t)                 # ... and nothing once it is 10 s old

    def test_the_deadline_counts_from_the_connect_event(self):
        """5 s from BLE_GAP_EVENT_CONNECT (no encryption, a subscribe changes nothing); a SESSION_REQ accepted before it
        moves it to 10 s from the connect"""
        a = phone(55)
        h = self.host(phones=[a])
        h.send("T 700000", "C 1", "MTU 1 247", "SUB 1 1", "T +4900")
        req, np = a.session_req(MAC, h.info(1)["nc"])
        h.aw(1, req)
        resp = h.ar(1)
        h.send("T +4900")                                          # 9.8 s after the connect
        fin, keys = a.session_fin(MAC, np, resp)
        h.aw(1, fin)
        self.assertEqual(dp.R3_NAME[h.ar(1)[2]], "R_OK")
        h.send("R")
        params = [x for x in h.lines if x.startswith("PARAMS 1")]
        self.assertEqual(len(params), 1)                           # the parameter request comes only with the first session

    def test_no_parameter_request_before_the_session(self):
        a = phone(56)
        h = self.host(phones=[a])
        h.send("C 1", "MTU 1 247", "T +4000")
        self.assertFalse([x for x in h.lines if x.startswith("PARAMS")])
        out = h.send("T +1100")
        self.assertIn("DISC 1 216", out)


COMMAND_VIEW_ON = frame("COMMAND", op=10, arg=1)
PARKED = frame("STATE", flags=0x01, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=0x9E3779B9, ack_seq=0)   # can_play, no drive


class IdleDrop(Base):
    """candidate 11 (fixed): device.ble_idle_drop_s.  While both connections are taken, the authenticated link silent
    longest (its last opened frame older than N s) is ended, the primary link and the aiming stream's link never; one
    link is never ended; N = 0 in config.json (-1 here, as main.cpp passes it) never ends any."""

    def terms(self, h: Host, lines: list[str]) -> set[int]:
        return {c for c in (1, 2, 3) if term_calls(lines, c)}

    def two_silent(self, *args: str, seed: int = 60):
        a, b = phone(seed), phone(seed + 1)
        self.nvs.unlink(missing_ok=True)                                # each run its own phones
        h = self.host(*args, phones=[a, b])
        h.up(1, a)
        h.up(2, b)
        return h, h.stat()[1]["now_ms"]

    def primary_conn(self, h: Host) -> int:
        st, _ = h.stat()
        t = [ln["conn"] for ln in st["links"] if ln["primary"]]
        return t[0] if t else -1

    def test_the_default_is_600_s(self):
        h = self.host()
        self.assertEqual(h.stat()[0]["idle_drop_s"], 600)

    def test_two_silent_phones_free_a_slot_within_n_plus_the_retry(self):
        for fail in (0, 1):
            with self.subTest(termfail=fail):
                h, t0 = self.two_silent("--idle-drop-s", "60", seed=60 + 2 * fail)
                primary = self.primary_conn(h)
                out = h.send("T +59000")
                self.assertEqual(self.terms(h, out), set())             # within N: nothing
                self.assertIn("CONN 3 refused", " ".join(h.send("C 3")))
                if fail:
                    h.send("TERMFAIL 1 12")                             # the first terminate refused: retried 2 s later
                out = h.send(f"T {t0 + 60000 + 2000 + 100}")            # N + the 2 s retry + a link task turn (50 ms) or two
                ended = self.terms(h, out)
                self.assertEqual(len(ended), 1, out)
                self.assertNotIn(primary, ended)                        # never the primary link
                st, fk = h.stat()
                self.assertEqual((fk["adv"], st["counters"]["idle_drops"]), (1, 1))
                self.assertIn("CONN 3", h.send("C 3"))
                self.assertIn("DISC", " ".join(out))

    def test_a_phone_sending_state_is_never_dropped(self):
        a, b = phone(64), phone(65)
        h = self.host("--idle-drop-s", "60", phones=[a, b])
        h.up(1, a)
        h.up(2, b)
        ended = set()
        for _ in range(60):                                             # 5 minutes: phone 1 sends STATE every 5 s
            ended |= self.terms(h, h.send(f"RX 1 {a.sealer.seal(state_frame()).hex()}", "T +5000"))
        self.assertEqual(ended, {2})                                    # the silent one went, the live one stays
        st, fk = h.stat()
        self.assertEqual(sorted(fk["conns"]), [1])

    def test_one_link_is_never_dropped(self):
        a = phone(66)
        h = self.host("--idle-drop-s", "1", phones=[a])
        h.up(1, a)
        out = h.send("T +600000")
        self.assertEqual(self.terms(h, out), set())
        self.assertEqual(h.stat()[1]["conns"], [1])

    def test_off_never_drops(self):
        h, _ = self.two_silent("--idle-drop-s", "-1", seed=67)
        out = h.send("T +3600000")
        self.assertEqual(self.terms(h, out), set())
        st, fk = h.stat()
        self.assertEqual((sorted(fk["conns"]), fk["adv"], st["idle_drop_s"]), ([1, 2], 0, 0))
        self.assertIn("CONN 3 refused", " ".join(h.send("C 3")))

    def test_the_primary_link_is_never_dropped(self):
        h, _ = self.two_silent("--idle-drop-s", "1", seed=70)
        primary = self.primary_conn(h)
        self.assertIn(primary, (1, 2))
        out = h.send("SOUND 1")                                         # an alert: on the buzzer, nothing to the phones
        self.assertIn("SOUND 1", out)
        self.assertEqual([n for c in (1, 2) for n, f in h.tx(out, c) if n.startswith("ALERT")], [])
        out = h.send("T +1200")
        ended = self.terms(h, out)
        self.assertEqual(ended, {3 - primary})
        out = h.send("T +600000")
        self.assertEqual(self.terms(h, out), set())
        self.assertEqual(h.stat()[1]["conns"], [primary])

    def test_the_streaming_link_is_never_dropped(self):
        a, b = phone(72), phone(73)
        h = self.host("--idle-drop-s", "1", phones=[a, b])
        h.up(2, b)                                                      # b first: the primary
        h.rx(2, PARKED)
        h.up(1, a)
        h.rx(1, PARKED)
        out = h.rx(1, COMMAND_VIEW_ON)
        self.assertEqual(h.stat()[0]["view"]["link"], 1, h.tx(out, 1))
        self.assertNotEqual(self.primary_conn(h), 1)
        ended = set()
        for _ in range(16):                                             # a: STATE every 2.5 s (the stream's 3 s), b: every 0.5 s
            cmds = [f"RX 1 {a.sealer.seal(PARKED).hex()}"] + [f"RX 2 {b.sealer.seal(PARKED).hex()}", "T +500"] * 5
            ended |= self.terms(h, h.send(*cmds))
        self.assertEqual(ended, set())
        st, fk = h.stat()
        self.assertEqual((st["view"]["link"], sorted(fk["conns"])), (1, [1, 2]))

    def test_a_config_json_value_takes_effect(self):
        """device.ble_idle_drop_s reaches the glue: main.cpp passes it (0 in config.json = never: -1 here), and a value
        given that way (120 s) is the one the glue runs (the loader side: test_fw_console.test_bluetooth_idle_drop_setting)"""
        src = (ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp").read_text()
        self.assertIn("const ble_gatt_config_t bc = {s_boot_id, dev->alert_sounds, "
                      "dev->ble_idle_drop_s > 0 ? dev->ble_idle_drop_s : -1};", src)
        h, t0 = self.two_silent("--idle-drop-s", "120", seed=74)
        self.assertEqual(h.stat()[0]["idle_drop_s"], 120)
        self.assertEqual(self.terms(h, h.send(f"T {t0 + 119000}")), set())
        self.assertEqual(len(self.terms(h, h.send(f"T {t0 + 120000 + 200}"))), 1)


VIEW_ACK = lambda fr: frame("COMMAND", op=11, arg=fr)   # noqa: E731
JPEG_N = 3000                                            # BLE_VIEW_JPEG_TARGET 3072: 14 records at MTU 247


class Stream(Base):
    """the aiming stream at the vision board's 12 and 30 pictures a second against phones of every speed, an old app
    included: what the device holds stays bounded (4 images unacknowledged, no TX queue, no heap block or mbuf left), a
    picture that finds no credit waits and a newer one replaces it, link frames go before pictures, compact pictures, and the
    stream's diagnostics in the status"""

    def streaming(self, seed: int = 80):
        a = phone(seed)
        h = self.host(phones=[a])
        h.up(1, a)
        h.rx(1, PARKED)
        h.rx(1, COMMAND_VIEW_ON)
        self.assertEqual(h.stat()[0]["view"]["link"], 1)
        return h, a

    def run_stream(self, h: Host, a, ms: int, ack_ms: int | None, offer_ms: int = 83, sample: bool = True,
                   offer: str = f"VOFFER {JPEG_N}", asm=None) -> dict:
        """ms of stream in 10 ms steps: a picture offered every offer_ms, STATE every 900 ms, each picture ACKed ack_ms
        after its last record (None: never); asm: a dp.ViewAssembler that reassembles every record too"""
        t0 = h.stat()[1]["now_ms"]
        t, next_offer, next_state, acks = 0, 0, 900, {}
        got, done, offers = {}, [], 0
        worst = {"unacked": 0, "queued": 0, "heap": set(), "mbufs": 0}
        while t < ms:
            cmds = []
            if t >= next_offer:
                cmds.append(offer)
                offers += 1
                next_offer += offer_ms
            if t >= next_state:
                cmds.append(f"RX 1 {a.sealer.seal(PARKED).hex()}")
                next_state += 900
            cmds += [f"RX 1 {a.sealer.seal(VIEW_ACK(f)).hex()}" for f in acks.pop(t, [])]
            out = h.send(*cmds, "T +10")
            t += 10
            for ln in out:
                p = ln.split()
                if p[:3] == ["NTF", "1", "view"]:
                    rec = a.sealer.open_view(bytes.fromhex(p[3]))
                    if asm is not None:
                        asm.put(rec)
                    f, total = rec[2], int.from_bytes(rec[4:6], "little")
                    got[f] = got.get(f, 0) + len(rec) - 8
                    if got[f] >= total:
                        got.pop(f)
                        done.append(t0 + t)
                        if ack_ms is not None:
                            acks.setdefault(t + ack_ms, []).append(f)
            if sample and t % 100 == 0:
                st, fk = h.stat()
                worst["unacked"] = max(worst["unacked"], st["view"]["unacked"])
                worst["queued"] = max([worst["queued"]] + [ln["queued"] for ln in st["links"]])
                worst["heap"].add(fk["heap_live"])
                worst["mbufs"] = max(worst["mbufs"], fk["mbufs_live"])
        rate = (len(done) - 1) * 1000 / (done[-1] - done[0]) if len(done) > 1 else 0.0
        return {"rate": rate, "pictures": len(done), "offers": offers, **worst}

    def assertBounded(self, r: dict, heap: int, all_sent: bool = False) -> None:
        self.assertLessEqual(r["unacked"], 4, r)                               # the window of 4
        self.assertEqual((r["queued"], r["mbufs"], r["heap"]), (0, 0, {heap}), r)   # no queue, no mbuf, the heap flat
        if not all_sent:
            self.assertLess(r["pictures"], r["offers"], r)                    # the rest replaced while they waited

    def test_a_fast_phone_gets_the_vision_rate(self):
        h, a = self.streaming()
        r = self.run_stream(h, a, 10000, ack_ms=40)
        self.assertGreater(r["rate"], 11.0, r)                                 # 12/s offered (10 ms steps: 80 / 90 ms)
        self.assertLessEqual(r["unacked"], 4, r)
        self.assertEqual((r["queued"], r["mbufs"]), (0, 0), r)

    def test_a_fast_phone_gets_30_pictures_a_second(self):
        h, a = self.streaming(seed=84)
        r = self.run_stream(h, a, 10000, ack_ms=20, offer_ms=33)           # WE2_VIEW_RATE 30, the gate 28 ms
        self.assertGreater(r["rate"], 27.0, r)
        self.assertLessEqual(r["unacked"], 4, r)
        self.assertEqual((r["queued"], r["mbufs"]), (0, 0), r)

    def test_the_stream_asks_for_a_fast_link_and_gives_it_back(self):
        a = phone(85)
        h = self.host(phones=[a])
        h.up(1, a)
        h.rx(1, PARKED)
        out = h.rx(1, COMMAND_VIEW_ON) + h.send("T +100")
        self.assertIn("PARAMS 1 0 12 12 0 600", out)                         # 15 ms exactly while streaming
        self.assertIn("DLEN 1 251 2120", out)
        self.assertIn("PHY 1 2 2 0", out)                                    # the 2M PHY
        out = h.rx(1, frame("COMMAND", op=10, arg=0)) + h.send("T +100")
        self.assertIn("PARAMS 1 0 12 24 0 600", out)                         # stopped: 15-30 ms again

    def test_an_old_app_acking_late_is_paced_by_the_window(self):
        for ack, lo, hi in ((300, 11.0, 12.5), (1000, 3.6, 4.2)):   # 300 ms: 4 credits keep up with 12/s
            with self.subTest(ack_ms=ack):
                self.nvs.unlink(missing_ok=True)
                h, a = self.streaming(seed=81 + ack % 7)
                heap = h.stat()[1]["heap_live"]
                r = self.run_stream(h, a, 15000, ack_ms=ack)
                self.assertTrue(lo <= r["rate"] <= hi, r)                      # 4 images per (ACK delay + sending)
                self.assertBounded(r, heap, all_sent=ack == 300)
                self.assertEqual(h.stat()[0]["view"]["lost"], 0)

    def test_a_phone_that_stops_acking_loses_images_and_recovers(self):
        h, a = self.streaming(seed=83)
        heap = h.stat()[1]["heap_live"]
        self.run_stream(h, a, 3000, ack_ms=40, sample=False)
        r = self.run_stream(h, a, 15000, ack_ms=None)
        self.assertTrue(2.3 <= r["rate"] <= 3.0, r)                            # 4 credits freed every 1.5 s (lost)
        self.assertBounded(r, heap)
        st = h.stat()[0]["view"]
        self.assertEqual(st["on"], 1)
        self.assertGreater(st["lost"], 10)
        r = self.run_stream(h, a, 5000, ack_ms=40)                             # ACKs again: full rate, nothing stuck
        self.assertGreater(r["rate"], 11.0, r)

    def test_a_disconnect_mid_picture_leaves_nothing(self):
        h, a = self.streaming(seed=84)
        heap = h.stat()[1]["heap_live"]
        self.run_stream(h, a, 2000, ack_ms=40, sample=False)
        h.send("T +100")
        out = h.send(f"VOFFER {JPEG_N}", "T +10")
        self.assertTrue(0 < sum(ln.startswith("NTF 1 view") for ln in out) < 14, out)   # part of a picture out
        out = h.send("D 1 213", "R", "T +200")
        self.assertIn("VIEWWIPE", out)
        st, fk = h.stat()
        self.assertEqual((st["view"]["on"], st["view"]["unacked"], fk["heap_live"], fk["mbufs_live"], fk["queue"]),
                         (0, 0, heap, 0, 0))
        h.up(1, a)                                                             # the phone comes back and streams again
        h.rx(1, PARKED)
        h.rx(1, COMMAND_VIEW_ON)
        r = self.run_stream(h, a, 3000, ack_ms=40)
        self.assertGreater(r["rate"], 11.0, r)

    def test_link_frames_go_before_pictures(self):
        """a sound while pictures stream: its STATUS (bit 5, the buzzer sounds it; no ALERT goes to a phone) is the first
        notification after it, ahead of any further picture record, in the link task's first turn (on the host one 10 ms step; on the device the kick wakes the task at once,
        and drain_view checks for a waiting TX frame before every record)"""
        h, a = self.streaming(seed=85)
        live = f"RX 1 {a.sealer.seal(PARKED).hex()}"

        def quiet(ms: int) -> None:                                            # STATE kept fresh; unACKed pictures lost: credits back
            for _ in range(ms // 500):
                h.send(f"RX 1 {a.sealer.seal(PARKED).hex()}", "T +500")

        def views(lines: list[str]) -> int:
            return sum(ln.startswith("NTF 1 view") for ln in lines)

        self.run_stream(h, a, 1000, ack_ms=40, sample=False)
        for phase in range(0, 40, 10):                                         # every point of a picture's 30 ms burst
            with self.subTest(phase=phase):
                quiet(2000)
                before = h.send(live, f"VOFFER {JPEG_N}", *(["T +10"] * (phase // 10)))
                out = h.send("SOUND 3", "T +10")
                after = h.send("T +30")
                self.assertEqual(views(before + out + after), 14)              # the picture streamed around it, whole
                ntf = [ln.split()[2] for ln in out if ln.startswith("NTF 1 ")]
                frames = h.tx(out, 1)
                self.assertTrue([f for n, f in frames if n == "STATUS"][0]["flags"] & 0x20, out)
                self.assertEqual([n for n, f in frames if n.startswith("ALERT")], [])
                self.assertEqual(ntf[0], "tx", ntf)                            # no picture record before it
                h.send("SOUND 0", "T +10")
        with self.subTest(mbufs=9):                                            # NimBLE short of mbufs: pictures wait, alerts not
            quiet(2000)
            h.send("MBUF 9")                                                   # below BLE_VIEW_MSYS_FREE_MIN (10)
            out = h.send(live, f"VOFFER {JPEG_N}", "SOUND 3", "T +10", "T +10", "T +10")
            self.assertIn("STATUS", [n for n, f in h.tx(out, 1)], out)
            self.assertEqual(views(out), 0, out)
            out = h.send("MBUF -1", "T +50")                                   # mbufs back: the picture goes out
            self.assertEqual(views(out), 14, out)


    def test_compact_pictures_and_the_stream_diagnostics(self):
        """COMMAND 10 arg 3 at 24 pictures a second of 128 x 128 size (a 600-byte header, 300 bytes of body): the first whole
        (4 records at MTU 247), the next compact (2 records), at least every 16th whole; every picture reassembled by the
        Python phone; the status's view counters and its run object"""
        a = phone(86)
        h = self.host(phones=[a])
        h.up(1, a)
        h.rx(1, PARKED)
        h.rx(1, frame("COMMAND", op=10, arg=3))
        asm = dp.ViewAssembler()
        r = self.run_stream(h, a, 5000, ack_ms=30, offer_ms=42, offer="VOFFERJ 900 600 5", asm=asm)
        self.assertGreater(r["rate"], 22.0, r)
        self.assertLessEqual(r["unacked"], 4, r)
        n = len(asm.images)
        self.assertEqual(asm.kinds[:18], [1] + [2] * 15 + [1, 2])
        self.assertEqual(asm.no_header, 0)
        self.assertEqual({len(img) for _, img in asm.images}, {900})
        st = h.stat()[0]["view"]
        run = st["run"]
        self.assertEqual((st["whole"], st["compact"]), (asm.kinds.count(1), asm.kinds.count(2)))
        self.assertEqual(st["hdr_saved_kb"], asm.kinds.count(2) * 600 // 1024)
        self.assertEqual((run["on"], run["compact_mode"], run["mtu"], run["whole"], run["compact"]), (1, 1, 247, st["whole"], st["compact"]))
        self.assertEqual((run["whole_mean_b"], run["compact_mean_b"], run["hdr_saved"]), (900, 300, 600 * st["compact"]))
        self.assertTrue(20 <= run["rec_x10"] <= 22, run)                     # 2 records a compact picture, 5 a whole one
        self.assertEqual(run["sent"], n)
        self.assertLessEqual(run["sent"] - run["acked"], 4)
        self.assertEqual((run["lost"], run["no_mbuf"], run["notify_failed"], run["busy"]), (0, 0, 0, 0))
        self.assertTrue(220 <= run["fps5_x10"] <= 250, run)
        self.assertTrue(run["offered"] >= run["taken"] >= run["sent"], run)
        self.assertEqual(run["dur_s"], 5)
        h.rx(1, frame("COMMAND", op=10, arg=0))
        h.send("T +1000")
        run2 = h.stat()[0]["view"]["run"]
        self.assertEqual((run2["on"], run2["sent"], run2["dur_s"]), (0, run["sent"], 5))   # the last stream's, kept after its stop

    def test_a_record_held_for_mbufs_is_retried_at_the_next_step(self):
        """a record held back for mbufs: the link task's next turn comes within 2 ms (here: the next 10 ms step), not after
        the streaming 10 ms or the idle 50 ms"""
        h, a = self.streaming(seed=87)
        h.send("MBUF 9")
        out = h.send(f"VOFFER {JPEG_N}", "T +10")
        self.assertEqual(sum(ln.startswith("NTF 1 view") for ln in out), 0)
        h.send("MBUF -1")
        out = h.send("T +10")
        self.assertEqual(sum(ln.startswith("NTF 1 view") for ln in out), 6)    # BLE_VIEW_BURST, the rest in the next turns
        out = h.send("T +10", "T +10")
        self.assertEqual(sum(ln.startswith("NTF 1 view") for ln in out), 8)
        self.assertGreater(h.stat()[0]["view"]["run"]["no_mbuf"], 0)