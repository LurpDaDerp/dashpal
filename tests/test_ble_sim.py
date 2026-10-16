"""The BLE link simulator (firmware/host/ble_sim.c, docs/BLE_PROTOCOL.md section 9): the line protocol the
cross-repository test drives, end to end on the real ble_link.c / ble_proto.c."""

from __future__ import annotations

import subprocess
import unittest

from tests.test_ble_proto import build_ble_sim, ref_decode, ref_encode

BOOT = 0x9E3779B9


def frame(name: str, **fields) -> str:
    return ref_encode(name, fields).hex()


def run(lines: list[str], *args: str) -> list[str]:
    exe = build_ble_sim()
    out = subprocess.run([str(exe), *args], input="\n".join(lines + ["Q"]) + "\n", capture_output=True, text=True, timeout=30, check=True)
    return out.stdout.splitlines()


def after(lines: list[str], steps_before: list[str], steps_after: list[str], *args: str) -> list[str]:
    """The output lines the steps_after produce (the simulator is deterministic for a fixed --boot-id)."""
    a = run(steps_before, *args)
    b = run(steps_before + steps_after, *args)
    assert b[:len(a)] == a
    return b[len(a):]


def tx(lines: list[str], conn: int | None = None) -> list[tuple[str, dict]]:
    got = []
    for line in lines:
        parts = line.split()
        if parts[0] == "TX" and (conn is None or int(parts[1]) == conn):
            got.append(ref_decode(bytes.fromhex(parts[2]), "tx"))
    return got


STATE = frame("STATE", flags=0x05, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0)
HELLO_CMD = frame("COMMAND", op=7, arg=0)


class Simulator(unittest.TestCase):
    def test_boot_line_and_boot_id(self):
        self.assertEqual(run([], "--boot-id", "9e3779b9")[0], "BOOT 9e3779b9")
        a, b = run([])[0], run([])[0]
        self.assertRegex(a, r"^BOOT [0-9a-f]{8}$")
        self.assertNotEqual(a, "BOOT 00000000")

    def test_pairing_flow(self):
        out = run(["T 1000", "C 1 0 0", "ID 1 1", "T 2000", "BOND 1", "RX 1 " + HELLO_CMD, "RX 1 " + frame("COMMAND", op=5, arg=0),
                   "T 40000"], "--boot-id", "9e3779b9", "--bonds", "0")
        self.assertEqual(out[1], "WINDOW 1")                        # zero bonds: the window is open from boot
        i = out.index("ID 1 ok")
        self.assertEqual(out[i - 1:i + 2], ["PLAY once 7", "ID 1 ok", "CLAIM 1"])   # the identify sound, the setup claim
        j = out.index("PLAY once 6")                                # the bond chime ...
        self.assertEqual(out[j + 1:j + 3], ["WINDOW 0", "CLAIM -"])  # ... closes the window and uses the claim up
        self.assertEqual(out.count("PLAY once 6"), 1)               # COMMAND 5 right after: no second chime
        names = [n for n, _ in tx(out, 1)]
        self.assertEqual(names[:2], ["HELLO", "STATUS"])
        self.assertIn("PAIRED", names)
        self.assertEqual([f for n, f in tx(out, 1) if n == "PAIRED"][0]["bond_count"], 1)
        self.assertNotIn("TERM 1 auth", out)

    def test_identify_busy_and_bond_without_claim(self):
        out = run(["T 1000", "C 1 0 0", "C 2 0 0", "ID 1 1", "ID 2 1", "ID 2 0", "BOND 2", "T 1500"], "--boot-id", "9e3779b9",
                  "--bonds", "0")
        self.assertEqual([l for l in out if l.startswith(("ID", "CLAIM", "TERM", "PLAY", "WINDOW"))],
                         ["WINDOW 1", "PLAY once 7", "ID 1 ok", "CLAIM 1", "ID 2 busy", "ID 2 busy", "TERM 2 unpair"])
        # the claimant still pairs; its bond closes the window
        out = run(["T 1000", "C 1 0 0", "C 2 0 0", "ID 1 1", "BOND 2", "D 2", "BOND 1"], "--boot-id", "9e3779b9", "--bonds", "0")
        self.assertEqual([l for l in out if l.startswith(("CLAIM", "TERM", "WINDOW")) or l == "PLAY once 6"],
                         ["WINDOW 1", "CLAIM 1", "TERM 2 unpair", "PLAY once 6", "WINDOW 0", "CLAIM -"])

    def test_identify_closed_and_claim_expiry(self):
        out = run(["T 0", "C 3 0 0", "ID 3 1"], "--boot-id", "1", "--bonds", "1")
        self.assertEqual(out[-1], "ID 3 closed")                    # the window is closed
        self.assertNotIn("PLAY once 7", out)
        out = run(["T 0", "C 3 0 0", "T 20000", "ID 3 1", "T 199990", "T 200000"], "--boot-id", "1", "--bonds", "0")
        self.assertEqual(out[-2:], ["TERM 3 auth", "CLAIM -"])     # 180 s after the identify, not 30 s after connecting
        self.assertEqual(out.count("TERM 3 auth"), 1)
        out = run(["T 0", "C 3 0 0", "ID 3 1", "D 3"], "--boot-id", "1", "--bonds", "0")
        self.assertEqual(out[-1], "CLAIM -")                        # a disconnect ends it

    def test_unknown_phone_terminated(self):
        out = run(["T 0", "C 4 0 1", "RX 4 " + HELLO_CMD, "T 1990", "T 2000"], "--boot-id", "1", "--bonds", "1")
        self.assertEqual(tx(out), [])
        self.assertEqual(out[-1], "TERM 4 auth")

    def test_backfill_and_routed_alert(self):
        lines = ["T 0"] + [f"EV 3 2 1 0 {1000 * i} 35 35" for i in range(3)] + [
            "T 5000", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + frame("RESUME", boot_id=BOOT, next_seq=1), "RX 1 " + STATE,
            "SND 1 2 0"]
        out = run(lines, "--boot-id", "9e3779b9")
        frames = tx(out, 1)
        self.assertEqual([f["seq"] for n, f in frames if n == "EVENT"], [1, 2])
        alert = [f for n, f in frames if n == "ALERT"][-1]
        self.assertEqual((alert["route"], alert["sound"]), (1, 1))
        self.assertNotIn("PLAY cont 1 0", out)                     # on the phone: the buzzer is silent
        # no acknowledgement: the buzzer at 750 ms, with ALERT_FALLBACK cause 1
        new = after(out, lines + ["T 5749"], ["T 5750"], "--boot-id", "9e3779b9")
        self.assertNotIn("PLAY cont 1 0", run(lines + ["T 5749"], "--boot-id", "9e3779b9"))
        self.assertIn("TX 1 " + frame("ALERT_FALLBACK", alert_id=alert["alert_id"], cause=1), new)
        self.assertIn("PLAY cont 1 0", new)
        # acknowledged: the buzzer stays silent while the phone keeps sending (never joined) ...
        ack = "RX 1 " + frame("ALERT_ACK", alert_id=alert["alert_id"], outcome=1)
        steps = [ack] + [s for k in range(1, 12) for s in (f"T {5000 + 900 * k}", "RX 1 " + STATE)] + ["T 17900"]   # last STATE 14900
        held = run(lines + steps, "--boot-id", "9e3779b9")
        self.assertNotIn("PLAY cont 1 0", held)
        self.assertNotIn("ALERT_FALLBACK", [n for n, _ in tx(held, 1)])
        # ... and takes it once the phone has sent nothing for more than 3 s (the quiet guard, cause 3)
        new = after(held, lines + steps, ["T 17901"], "--boot-id", "9e3779b9")
        self.assertIn("TX 1 " + frame("ALERT_FALLBACK", alert_id=alert["alert_id"], cause=3), new)
        self.assertIn("PLAY cont 1 0", new)

    def test_no_face_alert(self):
        """SND 6: routed to a live phone with the buzzer silent; the buzzer plays it only after a
        can't-play fallback (PLAY cont 6 0); a disconnect stops it on both outputs; with no phone it never plays."""
        lines = ["T 0", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + STATE, "SND 6 2 0"]
        out = run(lines, "--boot-id", "9e3779b9")
        alert = [f for n, f in tx(out, 1) if n == "ALERT"][-1]
        self.assertEqual((alert["route"], alert["sound"], alert["tier"]), (1, 6, 2))
        ack = "RX 1 " + frame("ALERT_ACK", alert_id=alert["alert_id"], outcome=1)
        steps = [s for k in range(1, 12) for s in (f"T {900 * k}", "RX 1 " + STATE)]
        confirmed = run(lines + [ack] + steps, "--boot-id", "9e3779b9")
        self.assertFalse([l for l in confirmed if l.startswith("PLAY cont")])   # 10 s on the phone, never joined
        self.assertNotIn(frame("ALERT_FALLBACK", alert_id=alert["alert_id"], cause=4), " ".join(confirmed))
        # the phone cannot play (a call): the buzzer takes it
        cannot = frame("STATE", flags=0x04, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0)
        new = after(None, lines + [ack], ["T 500", "RX 1 " + cannot], "--boot-id", "9e3779b9")
        self.assertIn("PLAY cont 6 0", new)
        self.assertIn("TX 1 " + frame("ALERT_FALLBACK", alert_id=alert["alert_id"], cause=3), new)
        # a disconnect: silent on both outputs, then as long as no phone is back
        gone = run(lines + [ack, "T 500", "D 1", "T 5000"], "--boot-id", "9e3779b9")
        self.assertFalse([l for l in gone if l.startswith("PLAY cont")])
        # no phone at all: never on the buzzer
        alone = run(["T 0", "SND 6 2 0", "T 10000"], "--boot-id", "9e3779b9")
        self.assertFalse([l for l in alone if l.startswith(("PLAY", "TX"))])

    def test_critical_and_mute(self):
        """A critical alert is routed like any other: the buzzer waits up to 400 ms for the phone, then plays it (here no
        ALERT_ACK); a level step on the buzzer; mute stops it; unmuting starts a new alert, routed again; a phone that
        acknowledges in time and keeps sending STATE plays it alone."""
        lines = ["T 0", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + STATE, "SND 3 3 0", "T 399", "T 400", "SND 3 3 2", "MUTE 1",
                 "MUTE 0", "T 799", "T 800", "SNDOFF"]
        out = run(lines, "--boot-id", "9e3779b9")
        plays = [l for l in out if l.startswith(("PLAY", "STOP"))]
        self.assertEqual(plays, ["PLAY cont 3 0", "PLAY cont 3 2", "STOP", "PLAY cont 3 2", "STOP"])
        self.assertFalse([l for l in run(lines[:6], "--boot-id", "9e3779b9") if l.startswith("PLAY")])   # waits for the phone
        self.assertFalse([l for l in run(lines[:10], "--boot-id", "9e3779b9")[len(run(lines[:9], "--boot-id", "9e3779b9")):]
                          if l.startswith("PLAY")])                               # unmuted: routed again, silent
        alerts = [f for n, f in tx(out, 1) if n == "ALERT"]
        self.assertEqual([(f["route"], f["tier"]) for f in alerts[:1]], [(1, 3)])
        self.assertEqual([f["cause"] for n, f in tx(out, 1) if n == "ALERT_FALLBACK"], [1, 1])   # 400 ms, before and after the mute
        self.assertEqual([f["reason"] for n, f in tx(out, 1) if n == "ALERT_STOP"], [2, 0])
        aid = alerts[0]["alert_id"]
        ok = ["T 0", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + STATE, "SND 3 3 0", "T 100",
              "RX 1 " + frame("ALERT_ACK", alert_id=aid, outcome=1)] + [s for k in range(1, 20) for s in (f"T {450 * k}", "RX 1 " + STATE)]
        played = run(ok, "--boot-id", "9e3779b9")
        self.assertFalse([l for l in played if l.startswith("PLAY cont")])
        self.assertEqual([n for n, _ in tx(played, 1) if n == "ALERT_FALLBACK"], [])

    def test_one_shot_fallback(self):
        steps = ["T 0", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + STATE, "ONCE 5", "T 749"]
        self.assertNotIn("PLAY once 5", run(steps, "--boot-id", "9e3779b9"))
        new = after(None, steps, ["T 750"], "--boot-id", "9e3779b9")
        self.assertIn("PLAY once 5", new)
        self.assertIn("TX 1 " + frame("ALERT_FALLBACK", alert_id=1, cause=1), new)

    def test_no_one_shot_on_the_buzzer_during_a_critical(self):
        """While the requested continuous sound is critical, gated or not, the buzzer sounds no one-shot and no identify
        sound (alerts.c), so neither prints PLAY once: a one-shot with no phone, a held one-shot that falls back while the
        phone plays the critical, and an identify.  The paired chime still sounds, and once the critical ends a one-shot
        plays again."""
        alone = run(["T 100", "SND 3 3 0", "T 200", "ONCE 5", "T 300", "SNDOFF", "ONCE 5"], "--boot-id", "9e3779b9")
        self.assertEqual([l for l in alone if l.startswith(("PLAY", "STOP"))], ["PLAY cont 3 0", "STOP", "PLAY once 5"])
        steps = ["T 0", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + STATE, "SND 3 3 0", "T 100"]
        aid = [f for n, f in tx(run(steps, "--boot-id", "9e3779b9"), 1) if n == "ALERT"][-1]["alert_id"]
        steps += ["RX 1 " + frame("ALERT_ACK", alert_id=aid, outcome=1), "T 200", "ONCE 5", "T 400", "RX 1 " + STATE,
                  "RX 1 " + frame("COMMAND", op=1, arg=0), "T 900", "RX 1 " + STATE, "T 1000"]
        gated = run(steps, "--boot-id", "9e3779b9")
        self.assertEqual([f["cause"] for n, f in tx(gated, 1) if n == "ALERT_FALLBACK"], [1])   # the one-shot fell back at 950
        self.assertEqual([l for l in gated if l.startswith(("PLAY", "STOP"))], [])
        chime = run(["T 0", "C 1 0 0", "SND 3 3 0", "ID 1 1", "BOND 1"], "--boot-id", "9e3779b9", "--bonds", "0")
        self.assertEqual([l for l in chime if l.startswith("PLAY once")], ["PLAY once 6"])

    def test_context(self):
        st = frame("STATE", flags=0x0D, ttl_ds=30, speed_cms=2500, local_min=600, boot_id=BOOT, ack_seq=0)
        out = run(["T 0", "CTXQ", "C 1 1 1", "RX 1 " + HELLO_CMD, "RX 1 " + st, "CTXQ", "T 60000", "CTXQ"], "--boot-id", "9e3779b9")
        ctx = [l for l in out if l.startswith("CTX")]
        self.assertEqual(ctx, ["CTX nan nan", "CTX 90.000 600.000", "CTX nan 601.000"])

    def test_bad_input(self):
        out = run(["T 10", "T 5", "RX 1 zz", "RX 1 abc", "SND 9 2 0", "FOO", "EV 1", "ID 1", "ID 1 256"], "--boot-id", "1")
        self.assertEqual([l for l in out if l.startswith("ERR")],
                         ["ERR time", "ERR rx", "ERR rx", "ERR sound", "ERR unknown command", "ERR event", "ERR identify", "ERR identify"])

    def test_block_simulates_enomem(self):
        out = run(["T 0", "C 1 1 1", "BLOCK 1 1", "RX 1 " + HELLO_CMD, "EV 3 2 1 0 0 0 0", "T 100", "BLOCK 1 0", "T 200"],
                  "--boot-id", "9e3779b9")
        i = out.index("T 200") if "T 200" in out else None
        self.assertIsNone(i)
        self.assertEqual([n for n, _ in tx(out, 1)][:2], ["HELLO", "STATUS"])


if __name__ == "__main__":
    unittest.main()
