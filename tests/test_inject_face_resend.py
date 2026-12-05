"""tools/hw/inject_face.py: a garbled console reply resends the still (up to 3 times, logged) instead of stopping the run.
A fake console answers fl / fsum / fstill like dpv_main.c's injected-face commands and garbles chosen reply lines."""
from __future__ import annotations

import io
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "hw"))
import inject_face as IF  # noqa: E402

SD = " ".join(f"{k}=0000{i:04x}/{100 + i}/1" for i, k in enumerate(IF.SD_STAGES))


class FakeBoard:
    """serial-like: write(bytes) queues the replies; readline() pops one ('' when empty, as a read timeout). garble: a set of
    (still number, reply kind) to corrupt once: "sd" (an inj sd CRC), "lm" (a landmark line), "fl" (a chunk reply)."""

    def __init__(self, garble=()):
        self.buf = bytearray(IF.Y_BYTES)
        self.q: list[bytes] = []
        self.stills = 0
        self.garble = set(garble)
        self.lm = np.random.default_rng(1).uniform(0, 1, 478 * 3).astype("<f4")

    def _put(self, s):
        self.q.append((s + "\n").encode())

    def write(self, data: bytes):
        for line in data.decode().splitlines():
            t = line.split()
            if t[0] == "fl":
                off, part = int(t[1]), bytes.fromhex(t[2])
                self.buf[off:off + len(part)] = part
                if (self.stills, "fl") in self.garble and off == 4096:
                    self.garble.discard((self.stills, "fl"))
                    self._put("fl o\x07k 40#6")
                else:
                    self._put(f"fl ok {off}")
            elif t[0] == "fsum":
                self._put(f"fsum crc={zlib.crc32(bytes(self.buf)) & 0xFFFFFFFF:08x}")
            elif t[0] == "fdbg":
                self._put("fdbg on")
            elif t[0] == "fstill":
                self._put("fstill on")
                for feed in range(3):
                    sd = SD
                    if (self.stills, "sd") in self.garble and feed == 1:
                        self.garble.discard((self.stills, "sd"))
                        sd = sd.replace("00000004", "3cnj0004")
                    self._put("tim n=1 fps=4.0")             # other console text in between
                    self._put("inj sd " + sd)
                self._put("inj n=3 face_at=1 flags=0x07ff why=0 det=3f7434ee iod=430998e6")
                h = [f"{struct.unpack('<I', v.tobytes())[0]:08x}" for v in self.lm]
                for i in range(0, len(h), 32):
                    line = f"inj lm {i} " + ",".join(h[i:i + 32])
                    if (self.stills, "lm") in self.garble and i == 64:
                        self.garble.discard((self.stills, "lm"))
                        line = line[:40] + "zz" + line[42:]
                    self._put(line)
                self._put(f"inj end crc={zlib.crc32(self.lm.tobytes()) & 0xFFFFFFFF:08x}")
                self.stills += 1

    def readline(self) -> bytes:
        return self.q.pop(0) if self.q else b""


def _y(seed):
    return np.random.default_rng(seed).integers(0, 256, (IF.H, IF.W), dtype=np.uint8)


@pytest.mark.parametrize("kind", ["sd", "lm", "fl"])
def test_garbled_reply_resends_the_still(kind):
    board = FakeBoard(garble={(0, kind)})
    log, notes = io.StringIO(), []
    con = IF.Console(board, log, timeout_s=0.5)
    r, resent, attempts = IF.send_still(con, _y(0), (1.0,) * 9, note=notes.append)
    assert attempts == 2 and len(notes) == 1 and "resending" in notes[0] and "# inject_face: attempt 1" in log.getvalue()
    assert r["face"] == 1 and r["lm_crc_ok"] == 1 and r["n"] == 3
    r2, _, attempts2 = IF.send_still(con, _y(1), (1.0,) * 9, note=notes.append)     # the next still is clean
    assert attempts2 == 1 and r2["face"] == 1


def test_stages_parse_and_persistent_garbling_gives_up():
    board = FakeBoard()
    con = IF.Console(board, None, timeout_s=0.5)
    r, _, _ = IF.send_still(con, _y(2), (1.0,) * 9)
    assert len(r["sd"]) == 3 and r["sd"][0]["lmk_in"] == [4, 104, 1]
    board = FakeBoard(garble={(k, "sd") for k in range(4)})
    board.garble = {(k, "sd") for k in range(4)}
    con = IF.Console(board, None, timeout_s=0.5)
    with pytest.raises(ValueError):
        IF.send_still(con, _y(3), (1.0,) * 9, retries=3, note=lambda m: None)
    assert board.stills == 4                                                         # 1 + 3 resends, then it stops


def test_tdump_parse_checks_every_chunk():
    rng = np.random.default_rng(4)
    ti = rng.integers(0, 256, 3000, dtype=np.uint8).tobytes()
    to = rng.integers(0, 256, 2868, dtype=np.uint8).tobytes()

    def lines(tag, b):
        return [f"inj {tag} {o} {b[o:o + 1024].hex()} {zlib.crc32(b[o:o + 1024]) & 0xFFFFFFFF:08x}" for o in range(0, len(b), 1024)]
    crc = zlib.crc32(ti) & 0xFFFFFFFF
    ls = ([f"inj ti src=tensor bytes=3000 crc={crc:08x} sd={crc:08x}"] + lines("ti", ti)
          + [f"inj to 0 bytes=2868 crc={zlib.crc32(to) & 0xFFFFFFFF:08x}"] + lines("to", to))
    d = IF.parse_tdump(ls)
    assert d["ti"] == ti and d["to"][0]["data"] == to and d["ti_src"] == "tensor"
    bad = list(ls)
    bad[2] = bad[2][:30] + ("0" if bad[2][30] != "0" else "1") + bad[2][31:]
    with pytest.raises(ValueError):
        IF.parse_tdump(bad)


def test_gate_paired_interval_and_pass_rule():
    rng = np.random.default_rng(5)
    n = 200
    lab = rng.normal(size=(n, 3))
    lab /= np.linalg.norm(lab, axis=1, keepdims=True)

    def tilt(v, deg):
        k = np.cross(v, [0.0, 0.0, 1.0])
        k /= np.linalg.norm(k)
        a = np.radians(deg)
        return v * np.cos(a) + np.cross(k, v) * np.sin(a)
    tw = np.stack([tilt(lab[i], 5.0) for i in range(n)])
    twin = dict(flags=np.full(n, 3), gaze=tw, label=lab)
    dev = [dict(index=i, flags=3, gaze=tilt(lab[i], 5.1).tolist()) for i in range(n)]
    g = IF.gate(twin, dev)
    assert g["n"] == n and g["pass"] and abs(g["mean_diff_deg"] - 0.1) < 1e-6 and g["ci95_deg"][0] - 1e-9 <= 0.1 <= g["ci95_deg"][1] + 1e-9
    dev = [dict(index=i, flags=3, gaze=tilt(lab[i], 5.5).tolist()) for i in range(n)]
    assert not IF.gate(twin, dev)["pass"]
