"""Camera console twin (DPV_TWIN_CAM): the console's snap / cam lock / cam mode / lrun commands on the host driver
(host/console_host.c built with -DDPV_TWIN_CAM=1), and tools/hw/twin_rec.py's row and snap parsers on synthetic lines
written the way dpv_main.c writes them (con_lrun_row, con_dump_region)."""
from __future__ import annotations

import base64
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
EXE = ROOT / "build_we2app/console_host_twin"
sys.path.insert(0, str(ROOT / "tools/hw"))
import twin_rec as TR  # noqa: E402


@pytest.fixture(scope="module")
def exe() -> Path:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    EXE.parent.mkdir(exist_ok=True)
    subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-DDPV_CONSOLE=1", "-DDPV_TWIN_CAM=1", "-I", str(APP),
                    str(APP / "host/console_host.c"), str(APP / "dpv_console.c"), "-o", str(EXE)], check=True)
    return EXE


def talk(exe: Path, text: str) -> list[str]:
    return subprocess.run([str(exe)], input=text, capture_output=True, text=True, timeout=60, check=True).stdout.splitlines()


def test_snap_regions_and_defaults(exe):
    out = talk(exe, "snap y\nsnap y 10 20 64 32\nsnap y 600 0 64 10\nsnap raw\nsnap raw 1 0 64 64\nsnap raw 0 0 640 482\n"
                    "snap q\nsnap y 1 2 3\n")
    assert out[0:2] == ["stub snap raw=0 0 0 640 480", "snap queued y x=0 y=0 w=640 h=480"]
    assert out[2:4] == ["stub snap raw=0 10 20 64 32", "snap queued y x=10 y=20 w=64 h=32"]
    assert out[4] == "snap err region"                                   # beyond 640
    assert out[5:7] == ["stub snap raw=1 0 0 640 480", "snap queued raw x=0 y=0 w=640 h=480"]
    assert out[7] == "snap err region"                                   # odd x (Bayer phase)
    assert out[8] == "snap err region"                                   # beyond 480 in Mode 1
    assert out[9:11] == ["snap err usage", "snap err usage"]


def test_mode_2_switch_raw_default_and_restore_scope(exe):
    out = talk(exe, "cam vts 1312\ncam mode 2\nsnap raw\nsnap raw 0 0 1280 360\nsnap raw 0 0 1280 362\ncam mode 3\n")
    assert any(ln.startswith("cam vts vts=1312") for ln in out)
    i = out.index("stub cam_mode 2")
    assert out[i + 1].startswith("cam mode ") and "changed=0x0" in out[i + 1]      # a mode switch clears the change mask
    assert out[i + 2] == "cam twin mode=2 lock=0x00 lrun=0"
    assert "stub snap raw=1 320 240 640 480" in out                                # Mode 2 default: the centre 640 x 480
    assert "stub snap raw=1 0 0 1280 360" in out                                   # 460800 B: the largest region
    assert out.count("snap err region") == 1                                       # 1280 x 362 > 460800 B
    assert out[-1] == "cam err usage mode 1|2"


def test_cam_lock_readback(exe):
    out = talk(exe, "cam lock\ncam unlock\n!camlock 3503\ncam lock\n")
    assert [ln for ln in out if ln.startswith("cam twin")] == ["cam twin mode=1 lock=0x03 lrun=0", "cam twin mode=1 lock=0x00 lrun=0",
                                                               "cam twin mode=1 lock=0x00 lrun=0"]
    assert "cam err readback: unlocked" in out


def test_lrun_runs_its_seconds_and_blocks_other_work(exe):
    out = talk(exe, "lrun 2 3\nsnap y\ncam mode 2\nfrun 1\n!advance 1500\n!advance 600\nlrun 0\nlrun 1 31\nlrun 1 0\n")
    assert out[0] == "lrun on k=3"
    assert out[1:3] == ["snap err busy", "cam err busy"]
    assert "lrun off rows=0" in out[3:]
    assert out[-2:] == ["lrun err usage", "lrun err usage"]


def test_cam_reg_read_write_and_errors(exe):
    out = talk(exe, "cam reg 0x3821\ncam reg 3821 03\ncam reg 0x3821 0x05\ncam reg 3821\ncam reg 0x0000 0xFF\ncam reg ffff\n"
                    "!camlock 3820\ncam reg 0x3820 0x01\n"
                    "cam reg 10000\ncam reg 3821 100\ncam reg 3821 -1\ncam reg 0x\ncam reg 38g1\ncam reg 3821 07 1\ncam reg\n"
                    "!camfail 1\ncam reg 3821 07\ncam reg 3821\n!camfail 2\ncam reg 3821\ncam reg 3821 07\n!camfail 0\n"
                    "lrun 2\ncam reg 3821 07\ncam reg 3821\n")
    assert out[0:6] == ["cam reg 0x3821 0x07", "cam reg 0x3821 0x03", "cam reg 0x3821 0x05", "cam reg 0x3821 0x05",
                        "cam reg 0x0000 0xff", "cam reg 0xffff 0x00"]
    assert out[6] == "cam reg 0x3820 0x41"                          # write ignored by the sensor: the read-back value
    assert out[7:12] == ["cam err usage reg <addr> [<value>]"] * 5  # range 16 / 8 bits, sign, bare 0x, not hex
    assert out[12:14] == ["cam err usage", "cam err usage"]         # 5 tokens, no address: not a reg line
    assert out[14:16] == ["cam err write", "cam reg 0x3821 0x05"]   # failed write; reads still work
    assert out[16:18] == ["cam err read", "cam err read"]           # failed read, also as a write's read-back
    assert out[18:21] == ["lrun on k=1", "cam err busy", "cam reg 0x3821 0x07"]   # no write during lrun, reads allowed


def test_help_names_the_twin_commands(exe):
    out = talk(exe, "help\nfclk\n")
    assert out[1] == "twin: snap y|raw [x y w h] | cam lock|unlock | cam mode 1|2 | cam reg <addr> [<val>] | lrun <s> [k]"


# ---------------------------------------------------------------------------------------------- recorder parsers
def f32(v: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}"


def lr_line(row: int, frame: int, lm: np.ndarray | None = None, per: int = 73500) -> str:
    body = (f"lr {row} {frame} {1000 + 73 * row} {per} 0003 0 1 g={f32(0.1)},{f32(-0.2)},{f32(0.97)} ypr={f32(1)},{f32(2)},{f32(3)}"
            f" iod={f32(62.5)} lid={f32(0.31)},{f32(0.29)} pres={f32(0.99)}")
    if lm is not None:
        q = np.clip(np.round(lm * 16), -32768, 32767).astype("<i2")
        body += " lm=" + base64.b64encode(q.tobytes()).decode()
    return body + f" c={zlib.crc32(body.encode()) & 0xFFFFFFFF:08x}"


def test_lr_rows_parse_and_refuse_bad_crc():
    rng = np.random.default_rng(1)
    lm = rng.uniform(0, 640, (478, 2)).astype(np.float32)
    r = TR.parse_lr(lr_line(0, 10, lm))
    assert r["row"] == 0 and r["frame"] == 10 and r["flags"] == 3 and r["eye_ok"] == 1
    assert np.allclose(r["g"], [0.1, -0.2, 0.97], atol=1e-7) and abs(r["iod"][0] - 62.5) < 1e-6
    assert np.abs(r["lm"] - lm).max() <= 1 / 32 + 1e-6                     # 1/16 px quantisation
    bad = lr_line(1, 11).replace(" 0003 ", " 0001 ")
    with pytest.raises(TR.Refused, match="crc"):
        TR.parse_lr(bad)


def test_run_gaps_are_refused():
    rows = [TR.parse_lr(lr_line(i, 100 + i)) for i in range(5)]
    TR.check_run(rows, 5)
    with pytest.raises(TR.Refused, match="row 2 missing"):
        TR.check_run(rows[:2] + rows[3:], 4)
    with pytest.raises(TR.Refused, match="unprocessed"):
        TR.check_run([TR.parse_lr(lr_line(0, 5)), TR.parse_lr(lr_line(1, 7))], 2)
    with pytest.raises(TR.Refused, match="the board sent"):
        TR.check_run(rows, 6)
    a = TR.rows_to_arrays(rows)
    assert a["gaze"].shape == (5, 3) and np.isnan(a["lm"]).all()


def snap_lines(kind: str, img: np.ndarray, x: int = 0, y: int = 0) -> list[str]:
    data = img.tobytes()
    out = [f"snap {kind} mode=1 x={x} y={y} w={img.shape[1]} h={img.shape[0]} frame=9 t_ms=1234"]
    tag = "sy" if kind == "y" else "sr"
    for off in range(0, len(data), 1024):
        c = data[off:off + 1024]
        out.append(f"inj {tag} {off} {c.hex()} {zlib.crc32(c) & 0xFFFFFFFF:08x}")
    out.append(f"snap end bytes={len(data)} crc={zlib.crc32(data) & 0xFFFFFFFF:08x}")
    return out


def test_snap_round_trip_and_damage():
    img = np.random.default_rng(2).integers(0, 256, (37, 90), dtype=np.uint8)
    h, got = TR.parse_snap(["noise"] + snap_lines("raw", img, 4, 6))
    assert (got == img).all() and h["w"] == 90 and h["x"] == 4 and h["kind"] == "raw"
    ln = snap_lines("y", img)
    with pytest.raises(TR.Refused, match="offset"):
        TR.parse_snap(ln[:2] + ln[3:])
    dmg = list(ln)
    dmg[1] = dmg[1][:20] + ("0" if dmg[1][20] != "0" else "1") + dmg[1][21:]
    with pytest.raises(TR.Refused, match="chunk crc"):
        TR.parse_snap(dmg)
    with pytest.raises(TR.Refused, match="snap err raw"):
        TR.parse_snap(["snap err raw (no frame in 2 s)"])
