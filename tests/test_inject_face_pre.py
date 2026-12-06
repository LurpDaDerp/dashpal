"""tools/hw/inject_face.py send --pre / --half and the twin's --pre plan: each console line is sent and acknowledged once, before
the first still; a --half send loads 320 x 240 stills; a twin file prepared with other switches or another frame size is refused;
the host twin maps the board's run-time switches to its own calls and refuses a line it cannot mirror."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "hw"))
sys.path.insert(0, str(ROOT / "tests"))
import inject_face as IF  # noqa: E402
from test_inject_face_resend import FakeBoard  # noqa: E402

PRE = ["x lm 192", "x gz 1", "x gzr 1", "x trk 1", "x roi 0", "cam vts 1312", "cam aec 1308"]


class PreBoard(FakeBoard):
    """FakeBoard with the half-resolution face buffer and replies to 'x' / 'cam' lines; records the order of commands."""

    def __init__(self):
        super().__init__()
        self.buf = bytearray(IF.Y_BYTES // 4)
        self.order: list[str] = []

    def write(self, data: bytes):
        for line in data.decode().splitlines():
            t = line.split()
            if not t:
                continue
            self.order.append(t[0] if t[0] in ("fl", "fsum", "fstill") else line)
            if t[0] == "x" and t[1:] == ["gz", "9"]:
                self._put("x err key or value")
                self._put("x trk=1 roi=0 gz=1 fs=1")
            elif t[0] == "x":
                self._put(f"x trk=1 roi=0 gz={t[2] if t[1] == 'gz' else 1} fs=1")
            elif t[0] == "cam":
                self._put(f"cam {t[1]} vts=1312 changed=0x1")
        super().write(data)

    def close(self):
        pass


def _twin(tmp_path, half=True, pre=PRE, n=2):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 256, (n, IF.H, IF.W), dtype=np.uint8)
    if half:
        y = np.stack([IF.half_view(v) for v in y])
    f = tmp_path / "twin.npz"
    np.savez(f, y=y, lens=np.ones((n, 6), np.float32), half=np.array(half), pre=np.array(pre, dtype=str))
    return f


def _args(tmp_path, twin, pre, half, go=True):
    return ["send", "--in", str(twin), "--out", str(tmp_path / "dev.jsonl"), *(["--go"] if go else []),
            *(["--half"] if half else []), *sum((["--pre", c] for c in pre), [])]


def test_pre_lines_sent_and_acknowledged_before_the_first_still(tmp_path, monkeypatch):
    board = PreBoard()
    monkeypatch.setattr(IF, "open_port", lambda a: (board, SimpleNamespace(device="COMX"), "fake"))
    monkeypatch.setattr(IF.hc, "log_row", lambda *a, **k: None)
    assert IF.main(_args(tmp_path, _twin(tmp_path), PRE, True)) == 0
    first_fl = board.order.index("fl")
    assert board.order[:first_fl] == PRE                 # every switch before any still data, in order
    rep = json.loads((tmp_path / "dev.pre.json").read_text())
    assert rep["pre"] == PRE and len(rep["replies"]) == len(PRE) and rep["replies"][1].startswith("x ")
    rows = [json.loads(x) for x in (tmp_path / "dev.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1] and all(r["face"] == 1 for r in rows)
    assert board.order.count("fstill") == 2 and board.order.count("fl") == 2 * (IF.Y_BYTES // 4 // IF.CHUNK)


def test_a_refused_pre_line_stops_before_any_still(tmp_path, monkeypatch):
    board = PreBoard()
    monkeypatch.setattr(IF, "open_port", lambda a: (board, SimpleNamespace(device="COMX"), "fake"))
    monkeypatch.setattr(IF.hc, "log_row", lambda *a, **k: None)
    pre = ["x lm 192", "x gz 9"]
    assert IF.main(_args(tmp_path, _twin(tmp_path, pre=pre), pre, True)) == 1
    assert "fl" not in board.order and not (tmp_path / "dev.jsonl").read_text()


def test_dry_run_lists_pre_and_refuses_mismatches(tmp_path, capsys):
    twin = _twin(tmp_path)
    assert IF.main(_args(tmp_path, twin, PRE, True, go=False)) == 0
    out = capsys.readouterr().out
    assert all(f"before the first still: {c}" in out for c in PRE) and "dry run" in out
    assert IF.main(_args(tmp_path, twin, PRE, False, go=False)) == 2              # twin prepared with --half
    assert IF.main(_args(tmp_path, twin, ["x lm 192", "x gz 2"], True, go=False)) == 2   # other switches than the twin's
    assert IF.main(_args(tmp_path, twin, [c for c in PRE if not c.startswith("cam")], True, go=False)) == 0   # cam: sensor only


def test_host_pre_plan():
    plan = IF.host_pre_plan(PRE + ["x fs 1", "x lm 256"])
    assert plan[0] == ("dpvh_lm_mode", (192,)) and plan[1] == ("dpvh_gaze_head", (1,))
    assert plan[3] == ("dpvh_track_only", (1, -1, -1.0, -1, -1.0, -1.0, -1.0)) and plan[4] == ("dpvh_track_roi_mode", (0, None))
    assert [p[0] for p in plan].count("skip") == 3 and plan[-2] == ("dpvh_release_early", (1,)) and plan[-1] == ("dpvh_lm_mode", (256,))
    for bad in ("x relief 900", "x hr 1", "x lm 128", "fdbg 1", "x gz"):
        with pytest.raises(ValueError):
            IF.host_pre_plan([bad])


def test_half_view_is_the_boards_upsample():
    y = np.random.default_rng(4).integers(0, 256, (IF.H, IF.W), dtype=np.uint8)
    v = IF.half_view(y)
    assert v.shape == y.shape and (v[0::2, 0::2] == y[::2, ::2]).all() and (v[1::2, 1::2] == y[::2, ::2]).all()
    assert (IF.half_view(v) == v).all()
