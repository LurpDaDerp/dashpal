"""The files the RoadWise app's compatibility rests on stay byte-identical (docs/rewrite/ARCHITECTURE.md section 8): the BLE
link cores, the pairing and crypto code, the self-test, the re-aim flag and the aim score. Their SHA-256 values are the ones
of DashPal firmware 3.6; a change to any of them must be a deliberate decision, made together with the RoadWise app.

ble_gatt.c / ble_gatt.h are not pinned: firmware 4.0 changed their firmware version and the aiming picture's source only
(checked in tests/test_ble_gatt_auth.py and tests/test_fw_aim.py)."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = "firmware/xiao_esp32s3_sense/main/"
CORE = "firmware/components/dms_core/"

PINNED = {
    # ble_proto.c / ble_proto.h re-pinned for the user's request of 2026-12-11 (re-aim severity levels in the app): STATUS
    # gains a trailing aim_level u8 (12 bytes); a receiver still accepts the 11-byte STATUS of older firmware and reads
    # aim_level as 0 (frame_t.n_opt, ble_frame_min_len).  Every other frame unchanged.
    MAIN + "ble_proto.c": "e71aed3d6d6f2aa0197a4bddf5a0372809178b047859b7d77d8cc4201dbb5589",
    MAIN + "ble_proto.h": "f7a8151878507f2224d885f4e96e86566fc10341b6f1b4e7bb66149d9a37d5a3",
    # Re-pinned for the user's request of 2026-12-08 ("pressing the button once while in pairing mode exits from it", and
    # a pairing sound while the window is open): two calls added, ble_link_end_window (the window's time ends now, as at
    # its timeout) and ble_link_window_gen (a count of the window's openings, for the tick's period).  No frame, field,
    # rule or timing of the link changed.
    # Re-pinned for the user's request of 2026-12-09 ("also beep on DashPal" off but the dashcam still beeps; track only in
    # a drive; pairing solid): while a phone is present (a fresh STATE) without buzzer_too the buzzer plays no engine alert,
    # also after a fallback (ALERT / ALERT_FALLBACK / ALERT_STOP unchanged); ble_link_drive_state for the tracking gate; the
    # no-phone window (ble_link_no_phone_window) with its face count new at every boot window; COMMAND 4 ends its link.
    # No frame or field changed.
    # Re-pinned for the user's request of 2026-12-09 ("when pairing, the image is very very low FPS and laggy still"), made
    # together with the RoadWise app: COMMAND 10 arg 3 starts the aiming stream as arg 1 does and lets its pictures go
    # compact (ble_view_start_mode). No other frame, field or rule of the link changed.
    # Re-pinned for the user's request of 2026-12-10 ("play everything on the buzzer and nothing on the phone. remove the
    # app setting for that as well"): every engine alert plays on the buzzer; the link sends no ALERT, ALERT_STOP or
    # ALERT_FALLBACK (their type numbers stay reserved, ble_proto.c unchanged), ignores STATE bits 0 and 1 (can_play,
    # buzzer_too) and counts a received ALERT_ACK in rx_ack_ignored.  The routing target, acknowledgement deadlines,
    # fallbacks, the quiet guard, held one-shots, the buzzer_too hold and the 500-ms STATUS went with them; the gate now
    # only holds the no-face alert silent while no phone is live; the primary's second rule is any fresh STATE.
    # ble_link_on_sound takes the continuous alert sound code alone; ble_link_config_t lost ack_ms.  Every other frame,
    # field and rule (STATUS, EVENT, HELLO / RESUME, time sync, pairing, the drive state, the aiming stream) unchanged.
    # Re-pinned for the user's request of 2026-12-10 ("theres a weird "stop the car to aim dashpal" indicator in app. remove
    # that"): the aiming picture has no speed gate.  A phone's STATE with speed_valid, at any speed, without drive_active,
    # neither refuses nor stops it; VIEW_STATE reason 2 (BLE_VIEW_R_MOVING) stays reserved and is never sent; the gates'
    # `moving` input and BLE_AIM_MOVING_CMS went.  The drive refusal (reason 3) is unchanged; ble_link_moving (the button's
    # power-off refusal) keeps its 5 km/h threshold as BLE_MOVING_CMS in ble_link.h.
    # Re-pinned for the user's request of 2026-12-11 (remove the no-face alert everywhere): the gate went with it
    # (BLE_DO_GATE, update_gate, ble_link_gate, ble_link_stats_t.gate; callback values 1 and 2 unused), ble_link_on_sound
    # returns nothing, STATUS bit 5 is the continuous sound on and not muted, and alert sound code 6 (BLE_SOUND_NO_FACE)
    # is reserved, never sent.  ble_link_phone_live (the engine's phone_live input) and every frame, field and other rule
    # unchanged.
    # Re-pinned for the same request of 2026-12-11 (re-aim severity levels): ble_link_set_aim_level, sent as STATUS
    # aim_level while the re-aim flag is set (0 otherwise); a change of it sends STATUS like a change of flags.
    MAIN + "ble_link.c": "0d4beffa19a7a2d093c672571e794422b18a281c60882c5e83b3d092f427e7e7",
    MAIN + "ble_link.h": "d491422eabf39f7ef81762309cb221c85927caa12201c24c3b29cbde385fc09c",
    # ble_view.c / ble_view.h re-pinned for the user's request of 2026-12-08 (the aiming stream faster and steadier): the
    # VIEW record's byte 3 carries the picture's quarter turns (0x80 | k, 0 unknown; receivers ignore it, BLE_PROTOCOL.md
    # section 2), BLE_VIEW_MIN_PERIOD_MS 70 -> 28 ms (the vision board's 30/s sets the rate), and a running stream rides out
    # NO_STATE or CAMERA for BLE_VIEW_GRACE_MS 5 s (every other gate still stops it at once).  The protocol version (3), the
    # window of 2 (BLE_VIEW_CREDITS) and the AIM format are unchanged.
    # ble_view.c / ble_view.h re-pinned for the user's request of 2026-12-09 ("when pairing, the image is very very low FPS
    # and laggy still"), made together with the RoadWise app: compact pictures (VIEW kind 0x02, the JPEG without the header
    # of the last whole picture, for a stream started with COMMAND 10 arg 3; the first and at least every 16th picture
    # whole), BLE_VIEW_CREDITS 2 -> 4, a picture waiting for a credit replaced by the newer one under its number, and the
    # stream's diagnostics (ble_view_run_info).  Kind 0x01 records, the protocol version (3), the AIM format, the gates and
    # the 28 ms gate are unchanged.
    # ble_view.c / ble_view.h re-pinned for the user's request of 2026-12-10 ("theres a weird "stop the car to aim dashpal" indicator in app. remove
    # that"): the aiming picture has no speed gate.  A phone's STATE with speed_valid, at any speed, without drive_active,
    # neither refuses nor stops it; VIEW_STATE reason 2 (BLE_VIEW_R_MOVING) stays reserved and is never sent; the gates'
    # `moving` input and BLE_AIM_MOVING_CMS went.  The drive refusal (reason 3) is unchanged; ble_link_moving (the button's
    # power-off refusal) keeps its 5 km/h threshold as BLE_MOVING_CMS in ble_link.h.
    MAIN + "ble_view.c": "cb3f2c2429b00b99e1894846534c3b6279160f2b5339b3a5770e4b0690cfee61",
    # Re-pinned by the orchestrator's decision of 2026-12-05, on the user's request "make sure the fps of the stream is as
    # high as possible while running whatever needed then", made together with the RoadWise app side: only
    # BLE_VIEW_MIN_PERIOD_MS changed, 250 -> 70 ms, so the vision board's 12 pictures a second (83 ms) set the rate. It is
    # 70 and not 83 on purpose: a gate equal to or just above the vision period aliases (80 ms pictures against an 83 ms
    # gate gave 6.2/s in the ble_gatt_host harness), so the gate must sit clearly below it. The VIEW and AIM formats, the
    # protocol version (3) and the window of 2 (BLE_VIEW_CREDITS) are unchanged; ble_view.c is byte-identical (its pin stays).
    # (and again for a comment that names the button's gestures: BLE_AIM_BUDGET_MS's)
    # (and again for the user's request of 2026-12-10, above: no speed gate)
    MAIN + "ble_view.h": "3507cb88b48f1730ce53f339e79069a9833d8830ad0b6a5b9a03ceaacfef2632",
    MAIN + "ble_auth.c": "2ebcb04aa1fc6b23457b996d4431b70571ead4fba6aade4dd2c7254198749c20",
    MAIN + "ble_auth.h": "e07e98b64df8226fdf4cb9d38d8fbb72b2c21ade159786c5a6d46fd93b4b513a",
    MAIN + "ble_crypto.h": "8e5fd6d113e091ba40b0f0df6a2100e1ef7390c2fc7b4d69c2472cb31c355286",
    MAIN + "ble_crypto_mbedtls.c": "e5075f6092c22ae56cdecbc9da696b6ecaf0aa936ca23ad4ee72448b9358b0f8",
    MAIN + "ble_selftest.c": "30b8d0cb1ced816807402514601aa7de640ea64d7e0521d268fdf4a3e95e5d75",
    MAIN + "ble_selftest.h": "0365526244a1a539e400ee87c43362e89216810ebe27b80d15b6bb8325943cc4",
    # aim_flag.c / aim_flag.h re-pinned for the user's request of 2026-12-11 (re-aim severity levels in the app): the flag
    # keeps the engine's aim_level with it (set at the raise, following the engine while the flag is set, 0 when clear; an
    # out-of-range level counts as 2), and the NVS byte stores it (0 clear, 0x11-0x13 the flag with level 1-3). Backward
    # compatible: a byte from older firmware (1, or any other nonzero value) loads as the flag with level 2.
    MAIN + "aim_flag.c": "808a894c0caab0ecee186acf18893552b9897d2e95823253928118994d74ff03",
    MAIN + "aim_flag.h": "b15659ae100fd021e38a734ee9ae9910430855cb0427b53cd0c29cfd9df7fc42",
    CORE + "src/dms_aim.c": "3dc3711dfabd89f19f8cddc2e08b56f98e3503445fa1736727955549d2608451",
    CORE + "include/dms_aim.h": "fb59496260a0bdcb3de363f5f51a450f3fdeda90390c729f9728206e6bf2a3cc",
}


class Frozen(unittest.TestCase):
    def test_byte_identical(self):
        for rel, want in PINNED.items():
            with self.subTest(file=rel):
                self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), want)

    def test_they_are_in_the_build(self):
        cm = (ROOT / MAIN / "CMakeLists.txt").read_text(encoding="utf-8")
        for rel in PINNED:
            if rel.startswith(MAIN) and rel.endswith(".c"):
                with self.subTest(file=rel):
                    self.assertIn(f'"{Path(rel).name}"', cm)


if __name__ == "__main__":
    unittest.main()
