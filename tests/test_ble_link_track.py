"""ble_link.c on the host: the parts the tracking gate and the buzzer rule rest on, and the pairing windows that must never
leave the dashcam stuck.

- ble_link_drive_state: the phone's drive state for the tracking gate (DRIVE, IDLE, or NONE = no phone answer).
- the buzzer rule: every engine alert plays on the buzzer whatever the phone's STATE says (can_play and buzzer_too ignored);
  no alert frame goes to a phone.
- the no-phone window (ble_link_no_phone_window): source boot, its face count new at every opening, giving way to a
  deliberate window, a claim or a hold and going on after them, ended by a single press or a paired phone.
- the forget / re-pair audit: COMMAND 4 ends its link, so no pairing can start on it before the record is gone."""

from __future__ import annotations

import unittest

from tests.test_ble_link import (BOOT, BUSY, BUZZER_TOO, CAN_PLAY, CLAIM_MS, CLOSED, DRIVE, DROWSY, GLANCE, NO_FACE, OK, PHONE, SF_BUZZER,
                                 TERM_FORGET, UNDO_WIPE, WAKE, WSRC_BOOT, WSRC_BUTTON, WSRC_COMMAND, Dashcam, with_phone)

DRIVE_NONE, DRIVE_IDLE, DRIVE_ACTIVE = 0, 1, 2
WINDOW_BOOT_MS, WINDOW_MS, FACE_CLOSE_MS = 600_000, 120_000, 300_000


def drive(d: Dashcam) -> int:
    return d.L.ble_link_drive_state(d.mem, d.t)


def src(d: Dashcam) -> int:
    return d.L.ble_link_window_src(d.mem)


def is_open(d: Dashcam) -> bool:
    return bool(d.L.ble_link_window_open(d.mem, d.t))


class DriveState(unittest.TestCase):
    def test_no_phone_is_none(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        self.assertEqual(drive(d), DRIVE_NONE)
        d.connect(1, resume=0)                                                   # connected, no STATE yet: no answer
        self.assertEqual(drive(d), DRIVE_NONE)

    def test_drive_while_fresh_then_none(self):
        d = with_phone()                                                         # STATE can_play | drive_active
        self.assertEqual(drive(d), DRIVE_ACTIVE)
        t = d.t
        d.at(t + 9_999)
        self.assertEqual(drive(d), DRIVE_ACTIVE)
        d.at(t + 10_000)                                                         # 10 s without a STATE in a drive: no answer
        self.assertEqual(drive(d), DRIVE_NONE)
        d.state(1)
        self.assertEqual(drive(d), DRIVE_ACTIVE)

    def test_idle_at_any_age(self):
        d = with_phone()
        d.state(1, flags=CAN_PLAY)                                               # the drive ended
        self.assertEqual(drive(d), DRIVE_IDLE)
        d.at(d.t + 3_600_000)                                                    # an hour later, no STATE since: still idle
        self.assertEqual(drive(d), DRIVE_IDLE)

    def test_disconnect_is_none_at_once(self):
        for flags in (CAN_PLAY | DRIVE, CAN_PLAY):
            with self.subTest(flags=flags):
                d = with_phone()
                d.state(1, flags=flags)
                d.disconnect(1)
                self.assertEqual(drive(d), DRIVE_NONE)

    def test_a_forgetting_phone_counts_no_more(self):
        d = with_phone()
        d.rx(1, "COMMAND", op=4, arg=0)
        self.assertEqual(drive(d), DRIVE_NONE)

    def test_two_phones(self):
        d = with_phone(bonds=2)
        d.state(1, flags=CAN_PLAY)
        d.connect(2, resume=0)
        d.state(2, flags=CAN_PLAY | DRIVE)
        self.assertEqual(drive(d), DRIVE_ACTIVE)                                 # any phone in a drive
        d.state(2, flags=CAN_PLAY)
        self.assertEqual(drive(d), DRIVE_IDLE)
        d.state(2, flags=CAN_PLAY | DRIVE)
        d.at(d.t + 10_000)                                                       # the drive phone went quiet: no answer
        self.assertEqual(drive(d), DRIVE_NONE)


class BuzzerRule(unittest.TestCase):
    """Every engine alert plays on the buzzer: with a phone connected whose STATE has can_play, with and without
    buzzer_too, with a phone that cannot play, with a stale phone and with no phone.  No ALERT, ALERT_STOP or
    ALERT_FALLBACK goes to any link, and the STATE bits change neither the drive state nor the primary."""

    FLAGS = (CAN_PLAY | DRIVE, CAN_PLAY | DRIVE | BUZZER_TOO, DRIVE, DRIVE | BUZZER_TOO, CAN_PLAY, CAN_PLAY | BUZZER_TOO, 0)

    def no_alert_frames(self, d: Dashcam) -> None:
        self.assertEqual([n for _, _, n, _ in d.sent if n.startswith("ALERT")], [])

    def test_a_connected_phone_never_takes_an_alert(self):
        for flags in self.FLAGS:
            for sound, tier in ((GLANCE, 2), (DROWSY, 2), (PHONE, 2), (WAKE, 3)):
                with self.subTest(flags=flags, sound=sound):
                    d = with_phone()
                    d.state(1, flags=flags)
                    self.assertEqual(d.sound(sound, tier), 0)                    # the buzzer plays it
                    d.run_to(d.t + 3_000, phones=((1, 900, {"flags": flags}),))
                    self.assertEqual(d.gate, 0)
                    self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
                    d.sound(0)
                    self.assertFalse(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
                    self.no_alert_frames(d)

    def test_no_phone_and_a_stale_phone(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        self.assertEqual(d.sound(GLANCE, 2), 0)                                  # no phone
        d.sound(0)
        d.connect(1, resume=0)
        self.assertEqual(d.sound(WAKE, 3), 0)                                    # connected, no STATE
        d.sound(0)
        d.state(1)
        d.at(d.t + 20_000)                                                       # its STATE is stale
        self.assertEqual(d.sound(DROWSY, 2), 0)
        self.no_alert_frames(d)

    def test_switching_buzzer_too_mid_alert_changes_nothing(self):
        d = with_phone()
        self.assertEqual(d.sound(WAKE, 3), 0)
        for flags in (DRIVE | BUZZER_TOO, DRIVE, CAN_PLAY | DRIVE, 0, CAN_PLAY | DRIVE | BUZZER_TOO):
            c = len(d.calls)
            d.state(1, flags=flags)
            self.assertEqual(d.gate, 0, flags)
            self.assertNotIn("GATE", [x[0] for x in d.calls[c:]], flags)
        d.sound(0)
        self.no_alert_frames(d)

    def test_the_bits_change_neither_drive_state_nor_primary(self):
        for extra in (0, CAN_PLAY, BUZZER_TOO, CAN_PLAY | BUZZER_TOO):
            with self.subTest(extra=extra):
                d = with_phone()
                d.state(1, flags=DRIVE | extra)
                self.assertEqual((drive(d), d.stats().primary), (DRIVE_ACTIVE, 0))
                d.state(1, flags=extra)
                self.assertEqual((drive(d), d.stats().primary), (DRIVE_IDLE, 0))

    def test_alert_acks_are_ignored(self):
        d = with_phone()
        d.sound(GLANCE, 2)
        n = d.stats().rx_ack_ignored
        d.rx(1, "ALERT_ACK", alert_id=1, outcome=1)
        d.rx(1, "ALERT_ACK", alert_id=1, outcome=0)
        self.assertEqual(d.stats().rx_ack_ignored, n + 2)
        self.assertEqual(d.gate, 0)
        self.no_alert_frames(d)

    def test_no_face_alert_unchanged_without_a_phone(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        self.assertEqual(d.sound(NO_FACE, 2), 1)                                 # no live phone: silent as before
        self.assertEqual(d.sound(GLANCE, 2), 0)                                  # any other alert: the buzzer


class NoPhoneWindow(unittest.TestCase):
    def test_boot_window_for_ten_minutes(self):
        d = Dashcam(bonds=0)
        self.assertTrue(is_open(d))
        self.assertEqual(src(d), WSRC_BOOT)
        self.assertEqual(d.L.ble_link_no_phone_left_ms(d.mem, 0), WINDOW_BOOT_MS)
        d.at(WINDOW_BOOT_MS - 10)
        self.assertTrue(is_open(d))
        d.at(WINDOW_BOOT_MS)
        self.assertFalse(is_open(d))
        d.at(WINDOW_BOOT_MS + 60_000)
        self.assertFalse(is_open(d))                                             # not reopened after its time

    def test_face_count_new_at_every_boot_window(self):
        """The cause of "cannot pair again after forgetting it": a boot window that had seen 5 minutes of face closed the
        next boot window at its first tracked face."""
        d = Dashcam(bonds=0)
        d.at(1000)
        d.L.ble_link_note_face(d.mem, d.t, FACE_CLOSE_MS)                        # a driver: the window closes
        self.assertFalse(is_open(d))
        d.L.ble_link_set_bonds(d.mem, d.t, 1)                                    # a phone paired later (the button)
        d.at(400_000)
        d.L.ble_link_set_bonds(d.mem, d.t, 0)                                    # and forgotten
        d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)
        self.assertTrue(is_open(d))
        d.L.ble_link_note_face(d.mem, d.t, 1000)                                 # a face: the new window stays
        self.assertTrue(is_open(d))
        d.L.ble_link_note_face(d.mem, d.t, FACE_CLOSE_MS - 1001)
        self.assertTrue(is_open(d))
        d.L.ble_link_note_face(d.mem, d.t, 1)
        self.assertFalse(is_open(d))

    def test_wipe_keeps_the_button_source_then_goes_on_silent(self):
        d = Dashcam(bonds=0)
        d.at(700_000)                                                            # past the boot window
        d.open_window(WSRC_BUTTON, WINDOW_MS)                                    # the 10-s hold: ticks for 120 s
        d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)
        self.assertEqual(src(d), WSRC_BUTTON)
        d.at(700_000 + WINDOW_MS - 10)
        self.assertEqual(src(d), WSRC_BUTTON)
        d.at(700_000 + WINDOW_MS)
        self.assertTrue(is_open(d))
        self.assertEqual(src(d), WSRC_BOOT)                                      # silent, until 10 min after the wipe
        d.at(700_000 + WINDOW_BOOT_MS - 10)
        self.assertTrue(is_open(d))
        d.at(700_000 + WINDOW_BOOT_MS)
        self.assertFalse(is_open(d))

    def test_a_single_press_ends_it(self):
        for at in (10_000, 200_000):                                             # in the BUTTON part, in the silent part
            with self.subTest(at=at):
                d = Dashcam(bonds=0)
                d.at(700_000)
                d.open_window(WSRC_BUTTON, WINDOW_MS)
                d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)
                d.at(700_000 + at)
                d.L.ble_link_end_window(d.mem, d.t)
                self.assertFalse(is_open(d))
                d.run_to(700_000 + WINDOW_BOOT_MS, step=1000)
                self.assertFalse(is_open(d))
                self.assertEqual(d.L.ble_link_no_phone_left_ms(d.mem, d.t), 0)

    def test_a_paired_phone_ends_it(self):
        d = Dashcam(bonds=0)
        d.at(1000)
        d.L.ble_link_set_bonds(d.mem, d.t, 1)
        self.assertEqual(d.L.ble_link_no_phone_left_ms(d.mem, d.t), 0)
        d.L.ble_link_close_window(d.mem, d.t)
        d.run_to(60_000, step=1000)
        self.assertFalse(is_open(d))

    def test_never_shortened(self):
        d = Dashcam(bonds=0)
        d.at(100_000)
        d.L.ble_link_no_phone_window(d.mem, d.t, 1000)                           # a shorter ask: the 10 min stay
        self.assertEqual(d.L.ble_link_no_phone_left_ms(d.mem, d.t), WINDOW_BOOT_MS - 100_000)
        d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)                 # a longer one: the open window runs on
        d.at(100_000 + WINDOW_BOOT_MS - 10)
        self.assertTrue(is_open(d))

    def test_goes_on_after_a_claim_that_outlived_the_window(self):
        """Stuck state found in the audit: the window timed out while a claim was live (or a claim was dropped by a forget)
        and no phone was paired: nothing reopened it."""
        d = Dashcam(bonds=0)
        d.at(1000)
        d.open_window(WSRC_COMMAND, 5000)                                        # a short deliberate window over the boot one
        d.L.ble_link_on_connect(d.mem, d.t, 3)
        self.assertEqual(d.take(3), OK)
        d.at(6000 + 10)                                                          # the deliberate window is over, the claim not
        d.at(1000 + CLAIM_MS + 10)                                               # the claim ends (its link dropped)
        self.assertTrue(is_open(d))
        self.assertEqual(src(d), WSRC_BOOT)
        d.L.ble_link_on_connect(d.mem, d.t, 4)
        self.assertEqual(d.check(4), OK)                                         # pairable again at once

    def test_goes_on_after_an_abandoned_hold(self):
        d = Dashcam(bonds=0)
        d.at(1000)
        d.held(1)
        d.disconnect(1)                                                          # the phone walks away mid-setup
        t = d.t
        d.run_to(t + 60_000 + 20, step=100)                                      # the 60-s grace: undone, the window reopens
        self.assertTrue(is_open(d))
        d.run_to(t + 60_000 + WINDOW_MS + 100, step=1000)
        self.assertTrue(is_open(d))                                              # and the no-phone window goes on after
        self.assertEqual(src(d), WSRC_BOOT)
        d.run_to(WINDOW_BOOT_MS + 1000, step=1000)
        self.assertFalse(is_open(d))

    def test_wipe_during_a_setup_hold(self):
        d = Dashcam(bonds=0)
        d.at(1000)
        d.held(1)
        d.L.ble_link_undo(d.mem, d.t, UNDO_WIPE)                                 # the 10-s hold mid-setup
        d.open_window(WSRC_BUTTON, WINDOW_MS)
        d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)
        self.assertEqual(d.hold().live, 0)
        self.assertEqual(src(d), WSRC_BUTTON)
        d.L.ble_link_on_connect(d.mem, d.t, 2)
        self.assertEqual(d.check(2), OK)


class ForgetAndPairAgain(unittest.TestCase):
    def test_forget_ends_the_link_and_refuses_a_pairing_on_it(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        d.connect(1, resume=0)
        d.rx(1, "COMMAND", op=4, arg=0)
        self.assertEqual(d.did("FORGET"), [("FORGET", 1, 0)])
        d.L.ble_link_set_bonds(d.mem, d.t, 0)                                    # the device task: record gone, last phone
        d.L.ble_link_no_phone_window(d.mem, d.t, WINDOW_BOOT_MS)
        self.assertTrue(is_open(d))
        self.assertEqual(d.check(1), CLOSED)                                     # the forgetting link: never
        d.at(d.t + 1000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_FORGET)])
        d.disconnect(1)
        d.L.ble_link_on_connect(d.mem, d.t, 2)                                   # the same phone, a new connection
        self.assertEqual(d.take(2), OK)

    def test_forget_one_of_two_opens_no_window(self):
        d = with_phone(bonds=2)
        d.connect(2, resume=0)
        d.rx(1, "COMMAND", op=4, arg=0)
        d.L.ble_link_set_bonds(d.mem, d.t, 1)
        self.assertFalse(is_open(d))
        d.rx(2, "COMMAND", op=3, arg=0)                                          # the other phone opens one
        self.assertTrue(is_open(d))
        self.assertEqual(src(d), WSRC_COMMAND)

    def test_two_phones_racing_for_the_claim(self):
        d = Dashcam(bonds=0)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 1)
        d.L.ble_link_on_connect(d.mem, d.t, 2)
        self.assertEqual(d.take(1), OK)
        self.assertEqual(d.check(2), BUSY)

    def test_window_closing_during_a_claim(self):
        """A single press mid-claim: the claim keeps its fixed end (its phone can finish), nothing else can start, and
        nothing reopens after it.  An explicit close ("ble close"): the claim ends at once."""
        d = Dashcam(bonds=0)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 1)
        d.L.ble_link_on_connect(d.mem, d.t, 2)
        self.assertEqual(d.take(1), OK)
        d.L.ble_link_end_window(d.mem, d.t)
        self.assertEqual(d.check(1), OK)
        self.assertEqual(d.check(2), CLOSED)
        d.at(1000 + CLAIM_MS + 10)
        self.assertEqual(d.check(2), CLOSED)
        self.assertFalse(is_open(d))
        e = Dashcam(bonds=0)
        e.at(1000)
        e.L.ble_link_on_connect(e.mem, e.t, 1)
        self.assertEqual(e.take(1), OK)
        e.L.ble_link_close_window(e.mem, e.t)
        self.assertEqual(e.check(1), CLOSED)
        e.run_to(60_000, step=1000)
        self.assertFalse(is_open(e))


if __name__ == "__main__":
    unittest.main()
