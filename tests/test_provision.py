"""tools/provision_dashpal.py against a fake board on the console protocol (the per-frame lines interleaved, as the USB port
does): the command order (ble, ble keygen confirm, ble label, ble label), --print-only never burning, a board with phones
paired or Bluetooth off never touched, a board with a code already printed, the label round trip (the PNG's QR decodes to
the link; the QR is at least 18 mm), a decode mismatch or a changed second label writing nothing, the link domain from the
firmware or --domain (and a conflict refused), and no file but the two labels.  Skipped without segno, zxing-cpp or Pillow."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAC = "f412fa0c9e01"
NAME = "DashPal-9E01"


def tool():
    spec = importlib.util.spec_from_file_location("provision_dashpal", ROOT / "tools/provision_dashpal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeBoard:
    """the console's answers to ble, ble keygen confirm and ble label, with frame lines before each"""

    def __init__(self, phones: int = 0, state: str = "running", keyed: bool = False, fw_domain: str | None = None,
                 second_code: str | None = None, reports_domain: bool = True) -> None:
        from tests import dp_phone as dp
        self.dp = dp
        self.S = bytes(range(16, 32))
        self.phones, self.state, self.keyed, self.fw_domain, self.second_code = phones, state, keyed, fw_domain, second_code
        self.reports_domain = reports_domain   # the ble status carries link_domain (False: a build without the field)
        self.sent: list[str] = []
        self.queue: list[str] = []
        self.labels = 0

    def code(self) -> str:
        return self.dp.code_text(self.S)

    def link(self, domain: str) -> str:
        return f"https://{domain}/dashpal#d={MAC}&k={self.code().replace('-', '')}"

    def label(self) -> dict:
        if self.phones:
            return {"error": "phones are paired: press the button 10 times (forgets every phone) or use Add another phone", "cmd": "ble label"}
        if not self.keyed:
            return {"error": "no pairing code", "hint": "ble keygen confirm", "cmd": "ble label"}
        self.labels += 1
        code = self.second_code if self.second_code and self.labels == 2 else self.code()
        out = {"name": NAME, "code": code, "link": None}
        if self.fw_domain:
            out["link"] = f"https://{self.fw_domain}/dashpal#d={MAC}&k={code.replace('-', '')}"
        return out

    def write_line(self, line: str) -> None:
        self.sent.append(line)
        self.queue.append('{"t":12.34,"q":"TRACKING","fps":17.5}')            # the per-frame output in between
        self.queue.append("I (1234) ble: a log line")
        if line == "ble":
            ans = {"ble": {"state": self.state, "phones": self.phones, "keyed": int(self.keyed), "addr": ":".join(MAC[i:i + 2] for i in range(0, 12, 2))}}
            if self.reports_domain:
                ans["ble"]["link_domain"] = self.fw_domain
        elif line == "ble keygen confirm":
            if self.keyed:
                ans = {"error": "block not blank", "cmd": "ble keygen", "write_protected": 1, "block": "a pairing code (see ble label)"}
            else:
                self.keyed = True
                ans = self.label()
                self.labels = 0
        elif line == "ble label":
            ans = self.label()
        else:
            ans = {"error": "unknown command"}
        self.queue.append(json.dumps(ans))

    def read_line(self, timeout: float) -> str | None:
        return self.queue.pop(0) if self.queue else None


class Provision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for mod in ("segno", "zxingcpp", "PIL", "cryptography"):
            if importlib.util.find_spec(mod) is None:
                raise unittest.SkipTest(f"{mod} is not installed (pip install segno zxing-cpp pillow cryptography)")
        cls.T = tool()

    def run_tool(self, board: FakeBoard, **kw):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in tmp.glob("*")] and None)
        try:
            paths = self.T.provision(board, tmp, log=lambda *_: None, **kw)
        except self.T.ProvisionError as exc:
            return tmp, None, exc
        return tmp, paths, None

    def test_a_new_board(self):
        board = FakeBoard()
        tmp, paths, err = self.run_tool(board, domain="pair.example.com")
        self.assertIsNone(err)
        self.assertEqual(board.sent, ["ble", "ble keygen confirm", "ble label", "ble label"])
        self.assertEqual(sorted(p.name for p in tmp.iterdir()), [f"{NAME}.png", f"{NAME}.svg"])   # nothing else
        from PIL import Image
        img = Image.open(paths[1])
        self.assertEqual(self.T.decode_png(img), [board.link("pair.example.com")])
        svg = paths[0].read_text(encoding="utf-8")
        self.assertIn(NAME, svg)
        groups = board.code().split("-")
        self.assertIn(" ".join(groups[:4]), svg)
        self.assertIn(" ".join(groups[4:]), svg)
        self.assertIn("Pairing code: scan with your phone", svg)
        self.assertIn("to set up. Keep this.", svg)

    def test_print_only_never_burns(self):
        board = FakeBoard(keyed=True)
        _, paths, err = self.run_tool(board, print_only=True, domain="pair.example.com")
        self.assertIsNone(err)
        self.assertNotIn("ble keygen confirm", board.sent)
        self.assertEqual(board.sent, ["ble", "ble label", "ble label"])
        board = FakeBoard(keyed=False)
        tmp, paths, err = self.run_tool(board, print_only=True, domain="pair.example.com")
        self.assertIn("no pairing code", str(err))                                    # nothing to print, nothing burned
        self.assertNotIn("ble keygen confirm", board.sent)
        self.assertEqual(list(tmp.iterdir()), [])

    def test_never_touches_a_board_with_phones_or_bluetooth_off(self):
        for board, why in ((FakeBoard(phones=1, keyed=True), "phone(s) paired"), (FakeBoard(state="failed"), "must be running")):
            with self.subTest(why=why):
                tmp, paths, err = self.run_tool(board, domain="pair.example.com")
                self.assertIn(why, str(err))
                self.assertEqual(board.sent, ["ble"])
                self.assertEqual(list(tmp.iterdir()), [])

    def test_block_not_blank_prints_the_code_it_has(self):
        board = FakeBoard(keyed=True)
        _, paths, err = self.run_tool(board, domain="pair.example.com")
        self.assertIsNone(err)
        self.assertEqual(board.sent, ["ble", "ble keygen confirm", "ble label", "ble label"])

    def test_a_decode_mismatch_writes_nothing(self):
        board = FakeBoard()
        real = self.T.decode_png
        self.T.decode_png = lambda img: real(img) if "k=0000" in real(img)[0] else ["https://pair.example.com/dashpal#d=000000000000&k=X"]
        try:
            tmp, paths, err = self.run_tool(board, domain="pair.example.com")
        finally:
            self.T.decode_png = real
        self.assertIn("rendered QR code does not decode", str(err))                   # the board's label, after the test label
        self.assertIn("ble keygen confirm", board.sent)
        self.assertEqual(list(tmp.iterdir()), [])

    def test_a_second_label_that_differs_writes_nothing(self):
        board = FakeBoard(second_code=FakeBoard().dp.code_text(bytes(range(40, 56))))
        tmp, paths, err = self.run_tool(board, domain="pair.example.com")
        self.assertIn("differs", str(err))
        self.assertEqual(list(tmp.iterdir()), [])

    def test_the_link_domain(self):
        board = FakeBoard(fw_domain="pair.example.com")                            # from the firmware build
        _, paths, err = self.run_tool(board)
        self.assertIsNone(err)
        board = FakeBoard(fw_domain="pair.example.com")
        _, _, err = self.run_tool(board, domain="other.example.com")               # a conflict: refused before the burn
        self.assertIn("is not the firmware's", str(err))
        self.assertEqual(board.sent, ["ble"])
        board = FakeBoard()
        tmp, _, err = self.run_tool(board)                                          # none anywhere: refused before the burn
        self.assertIn("no link domain", str(err))
        self.assertEqual(board.sent, ["ble"])
        self.assertEqual(list(tmp.iterdir()), [])
        board = FakeBoard(fw_domain="pair.example.com", reports_domain=False)       # a build whose status has no link_domain
        _, _, err = self.run_tool(board)
        self.assertIn("no link domain", str(err))
        self.assertEqual(board.sent, ["ble"])
        board = FakeBoard(fw_domain="pair.example.com", reports_domain=False)
        _, _, err = self.run_tool(board, domain="other.example.com")               # its label still catches a conflict
        self.assertIn("differ", str(err))

    def test_rendering_is_checked_before_the_burn(self):
        for broken in ("missing", "decode"):
            with self.subTest(broken=broken):
                board = FakeBoard()
                real_find, real_decode = self.T.importlib.util.find_spec, self.T.decode_png
                if broken == "missing":
                    self.T.importlib.util.find_spec = lambda name, *a: None if name == "zxingcpp" else real_find(name, *a)
                else:
                    self.T.decode_png = lambda img: []
                try:
                    tmp, _, err = self.run_tool(board, domain="pair.example.com")
                finally:
                    self.T.importlib.util.find_spec, self.T.decode_png = real_find, real_decode
                self.assertIn("nothing burned", str(err))
                self.assertIn("zxing-cpp", str(err))
                self.assertEqual(board.sent, ["ble"])
                self.assertEqual(list(tmp.iterdir()), [])

    def test_qr_is_at_least_18_mm(self):
        m = self.T.qr_matrix(FakeBoard().link("a-rather-long-pairing-domain.example.com"))
        lay = self.T.layout(m)
        self.assertGreaterEqual(lay["qr_px"] / self.T.DPI * 25.4, 18.0)
        m = self.T.qr_matrix(FakeBoard().link("pair.example.com"))
        self.assertLessEqual(len(m), 37)                                             # version 5 at ECC M for a 16-character domain


if __name__ == "__main__":
    sys.exit(unittest.main())
