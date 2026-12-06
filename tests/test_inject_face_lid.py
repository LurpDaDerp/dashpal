"""tools/hw/inject_face.py and the console inj line's eye fields (dpv_main.c con_still_end: ' lid=<r>,<l> r_drowsy=<v>' in
float32 hex bits): parse_inj gives lid as a list of 2 and r_drowsy as a number (bit for bit, NaN kept), send keeps them in its
records, and compare reports board vs twin |lid| / |r_drowsy| and the EYE_OK bits' agreement."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "hw"))
sys.path.insert(0, str(ROOT / "tests"))
import inject_face as IF  # noqa: E402
from test_inject_face_pre import PRE, PreBoard, _args, _twin  # noqa: E402


def h(v):
    return f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}"


LID = (0.287109375, 0.3125)
RD = 0.5 * (LID[0] + LID[1])
LINE = (f"inj n=3 face_at=1 flags=0x07ff why=0 det={h(0.95)} pres={h(0.9)} gaze={h(0.1)},{h(-0.2)},{h(-0.97)} "
        f"ypr={h(1.0)},{h(2.0)},{h(3.0)} iod={h(70.0)} lid={h(LID[0])},{h(LID[1])} r_drowsy={h(RD)}")


def test_parse_inj_lid_and_r_drowsy():
    r = IF.parse_inj([LINE, "inj end none"])
    assert r["lid"] == list(LID) and r["r_drowsy"] == RD
    assert len(r["gaze"]) == 3 and r["iod"] == 70.0
    nan = IF.parse_inj([LINE.replace(f"lid={h(LID[0])}", "lid=7fc00000"), "inj end none"])
    assert np.isnan(nan["lid"][0]) and nan["lid"][1] == LID[1]
    old = IF.parse_inj([LINE.split(" lid=")[0], "inj end none"])     # an image before the field: no key
    assert "lid" not in old and "r_drowsy" not in old


class LidBoard(PreBoard):
    def _put(self, s):
        if s.startswith("inj n="):
            s += f" lid={h(LID[0])},{h(LID[1])} r_drowsy={h(RD)}"
        super()._put(s)


def test_send_records_keep_lid(tmp_path, monkeypatch):
    board = LidBoard()
    monkeypatch.setattr(IF, "open_port", lambda a: (board, SimpleNamespace(device="COMX"), "fake"))
    monkeypatch.setattr(IF.hc, "log_row", lambda *a, **k: None)
    assert IF.main(_args(tmp_path, _twin(tmp_path), PRE, True)) == 0
    rows = [json.loads(x) for x in (tmp_path / "dev.jsonl").read_text().splitlines()]
    assert rows and all(r["lid"] == list(LID) and r["r_drowsy"] == RD for r in rows)


def test_compare_ear():
    n = 4
    twin = dict(face=np.ones(n, np.int8), lm=np.zeros((n, 478, 3), np.float32), gaze=np.full((n, 3), np.nan, np.float32),
                lid=np.tile(np.float32(LID), (n, 1)), r_drowsy=np.full(n, RD, np.float32),
                flags=np.array([0x1F, 0x1F, 0x0F, 0x1F]))
    dev = [dict(index=i, face=1, lm=np.zeros((478, 3)).tolist(), lid=[LID[0] + 0.01 * i, LID[1]], r_drowsy=RD + 0.005 * i,
                flags=0x1F) for i in range(n)]
    e = IF.compare(twin, dev)["ear"]
    assert e["lid_abs"]["n"] == 2 * n and abs(e["lid_abs"]["max"] - 0.03) < 1e-6
    assert abs(e["r_drowsy_abs"]["max"] - 0.015) < 1e-6 and e["lid_bit_identical"] == 1
    assert e["eye_ok_stills"] == n and e["eye_ok_agree_right"] == n and e["eye_ok_agree_left"] == n - 1
    del twin["lid"]
    assert IF.compare(twin, dev)["ear"] is None                     # twin files before the lid field
