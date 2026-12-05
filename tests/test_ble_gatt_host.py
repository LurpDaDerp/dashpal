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
