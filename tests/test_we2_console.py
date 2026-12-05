"""Track L items 6 and 7: the UART0 console (dpv_console.c, DPV_CONSOLE builds only) on the host driver
(host/console_host.c), and tools/hw/inject_face.py's sender over a loopback to that driver."""
from __future__ import annotations

import queue
import random
import shutil
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
EXE = ROOT / "build_we2app/console_host"
sys.path.insert(0, str(ROOT / "tools/hw"))
import inject_face as IF  # noqa: E402


@pytest.fixture(scope="module")
def exe() -> Path:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    EXE.parent.mkdir(exist_ok=True)
    subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-DDPV_CONSOLE=1", "-I", str(APP),
                    str(APP / "host/console_host.c"), str(APP / "dpv_console.c"), "-o", str(EXE)], check=True)
    return EXE


def talk(exe: Path, text: str) -> list[str]:
    r = subprocess.run([str(exe)], input=text, capture_output=True, text=True, timeout=60, check=True)
    return r.stdout.splitlines()


def fl(off: int, data: bytes, crc: int | None = None) -> str:
    return f"fl {off} {data.hex()} {(zlib.crc32(data) if crc is None else crc) & 0xFFFFFFFF:08x}\n"


LENS = "43fa0000 43fa0000 43a00000 43700000 00000000 00000000"


def test_load_and_checksums(exe):
    data = bytes(range(256)) * 4
    out = talk(exe, fl(0, data) + fl(1024, data[:10]) + fl(5, b"\x01", crc=0x12345678) + "fl 7 0g ffffffff\n"
               + fl(640 * 480 - 2, b"abc") + "fl 1 abc 00000000\n" + "fl x 00 00000000\n" + "fsum\n")
    assert out[:7] == ["fl ok 0", "fl ok 1024", "fl err 5 crc", "fl err 7 hex", f"fl err {640 * 480 - 2} range",
                       "fl err 1 format", "fl err ? usage"]
    y = bytearray(640 * 480)
    y[0:1024] = data
    y[1024:1034] = data[:10]
    assert out[7] == f"fsum crc={zlib.crc32(bytes(y)):08x}"      # refused lines never touched the buffer


def test_a_line_over_the_limit_is_refused_whole(exe):
    out = talk(exe, "fl 0 " + "00" * 1200 + " 00000000\n" + "fsum\n")
    assert out[0] == "err line too long" and out[1] == f"fsum crc={zlib.crc32(bytes(640 * 480)):08x}"


def test_flash_clock_guard(exe):
    out = talk(exe, "fclk\nfclk set 3 1\nfclk arm\n!advance 10001\nfclk set 3 1\nfclk arm\nfclk set 3 1\nfclk set 3 2\n")
    assert out[0] == "fclk src=1 div=0 qspi_hz=96000000 spi_hz=48000000 changed=0"
    assert out[1].startswith("fclk err not armed")
    assert out[3].startswith("fclk err not armed")                # the arm lasts 10 s
    assert out[5].startswith("fclk before n=20") and out[6] == "stub fclk_set 3 1 0"
    assert out[7].startswith("fclk now src=3 div=1") and out[8].startswith("fclk after hash_ok=1 n=20")
    assert out[9].startswith("fclk err not armed")                # one set per arm


def test_flash_clock_wrong_reads_restore_at_once(exe):
    out = talk(exe, "!hash 0\nfclk arm\nfclk set 3 0 120000000\nfclk\n")
    assert "stub fclk_set 3 0 120000000" in out and "stub fclk_restore" in out
    assert any(s.startswith("fclk hash_ok=0") for s in out)
    assert out[-1].startswith("fclk src=1 div=0") and out[-1].endswith("changed=0")


def test_still_follows_the_device_path_rule(exe):
    # 3 feeds, more while no face, at most 8
    out = talk(exe, f"fstill 3 8 {LENS}\n" + "!frame 0\n" * 4 + "!frame 1\n" + "!frame 1\n")
    assert out[0] == "stub still_begin 500 500 320 240 0 0" and out[1] == "fstill on"
    assert out.count("stub frame injected") == 5 and out[-1] == "stub frame camera"
    assert any(s.startswith("inj n=5 face_at=5") for s in out)
    out = talk(exe, f"fstill 3 8 {LENS}\n" + "!frame 0\n" * 9)
    assert any(s.startswith("inj n=8 face_at=-1") for s in out) and out.count("stub frame injected") == 8
    out = talk(exe, f"fstill 3 8 {LENS}\nfstill 3 8 {LENS}\nfrun 5\nfclk arm\nfclk set 1 0\n")
    assert "fstill err busy" in out and "frun err busy" in out and "fclk err injection running" in out
    assert talk(exe, "fstill 0 8 " + LENS + "\nfstill 3 2 " + LENS + "\nfstill 3 8 1 2 3 4 5 6\n") == \
        ["fstill err usage", "fstill err usage", "fstill err lens"]


def test_frun_lasts_its_seconds(exe):
    out = talk(exe, "frun 2\n!frame 1\n!advance 1999\n!frame 1\n!advance 1\n!frame 1\nfrun 0\n")
    assert out == ["stub run_hist 1", "frun on", "stub frame injected", "stub frame injected", "frun off", "stub run_hist 0",
                   "stub frame camera", "frun off"]          # histograms on at the start, printed at the end; frun 0 idle: no hook


def test_default_build_has_no_console():
    sh = (ROOT / "firmware/we2/tools/build.sh").read_text()
    assert '-DDPV_CONSOLE=1' in sh and 'OPT_TAG="${OPT_TAG}_co"' in sh
    cfg = (APP / "dpv_config.h").read_text()
    assert "#define DPV_CONSOLE 0" in cfg
    src = (APP / "dpv_console.c").read_text()
    assert src.index("#if defined(DPV_CONSOLE) && DPV_CONSOLE") < src.index("uint32_t dpv_crc32")
    main = (APP / "dpv_main.c").read_text()
    assert main.count("#if DPV_CONSOLE") >= 4 and "console_init();" in main
    assert '#error "DPV_CONSOLE uses SRAM2' in main
    # never at boot: the clock commands only run from a console line
    assert "con_fclk_set(" not in main.split("static void console_init(void)")[1].split("static void console_poll")[0]


def test_camera_state_line_in_lines_and_microseconds(exe):
    out = talk(exe, "cam\n")
    # the board's boot values: VTS 1968, AEC 60 Hz maximum 0x3d80 = 984 lines (1/16 line), exposure 984 lines = 31.2 ms
    assert out[0] == ("cam vts=1968 hts=2700 frame_us=62482 aec60=0x3d80/984 aec50=0x0e40/228 aec_max_us=31241 night=0 "
                      "expo=0x03d80/984/31241 gain_x16=32 luma=77 frames=100 changed=0x0")


def test_camera_switches_one_change_each_with_readback(exe):
    out = talk(exe, "cam vts 984\ncam aec 980\ncam night 1\ncam\n!advance 3000\ncam restore\ncam\n")
    assert out[0].startswith("cam vts vts=984 ") and out[0].endswith("changed=0x1")
    assert out[1].startswith("cam aec ") and "aec60=0x3d40/980 aec50=0x3d40/980" in out[1] and out[1].endswith("changed=0x3")
    assert out[2].startswith("cam night ") and "night=1" in out[2] and out[2].endswith("changed=0x7")
    assert out[4].startswith("cam settled ")                           # the state again once frames came under it
    assert out[5] == "cam restored"
    assert "vts=1968 " in out[-1] and "aec60=0x3d80/984 aec50=0x0e40/228" in out[-1] and "night=0" in out[-1]
    assert out[-1].endswith("changed=0x0")


def test_camera_switch_ranges_and_failed_readback(exe):
    out = talk(exe, "cam vts 900\ncam vts 2000\ncam aec 1966\ncam aec 3\ncam night 2\ncam fps 32\n")
    assert out == ["cam err range vts 984..1968", "cam err range vts 984..1968", "cam err range aec 4..vts-4",
                   "cam err range aec 4..vts-4", "cam err usage", "cam err usage"]
    out = talk(exe, "!camlock 380f\ncam vts 984\n")
    assert out[0] == "cam err readback: restored" and "vts=1968 " in out[1] and out[1].endswith("changed=0x0")


def test_camera_boot_line_from_the_console(exe):
    main = (APP / "dpv_main.c").read_text()
    init = main.split("static void console_init(void)")[1].split("static void console_poll")[0]
    assert 'dpv_console_line(&g_con, "cam");' in init and "dpv_console_poll(&g_con);" in main
    # the switches are console commands only: nothing at boot writes the sensor in a console build
    assert "cam_wr(" not in init


# ------------------------------------------------------------------------------------------------ sender loopback
class Loop:
    """A serial-like pipe to console_host: a still's camera frames are played after "fstill on" (face from the 2nd), and
    the chunk at corrupt_off has one hex digit flipped the first time it is sent."""

    def __init__(self, exe: Path, corrupt_off: int | None = None):
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.q: queue.Queue = queue.Queue()
        self.corrupt_off = corrupt_off
        self.writes = 0
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line)
            if line.startswith("fstill on"):
                self.p.stdin.write("!frame 0\n!frame 1\n!frame 1\n")
                self.p.stdin.flush()

    def write(self, b: bytes):
        s = b.decode()
        self.writes += 1
        if self.corrupt_off is not None and s.startswith(f"fl {self.corrupt_off} "):
            t = s.split()
            t[2] = ("1" if t[2][0] != "1" else "2") + t[2][1:]
            s = " ".join(t) + "\n"
            self.corrupt_off = None
        self.p.stdin.write(s)
        self.p.stdin.flush()

    def readline(self) -> bytes:
        try:
            return self.q.get(timeout=5).encode()
        except queue.Empty:
            return b""

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


def test_sender_loads_resends_and_reads_the_result(exe):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 256, (480, 640), np.uint8)
    loop = Loop(exe, corrupt_off=2048)
    try:
        con = IF.Console(loop)
        assert con.load(y) == 1                                   # the corrupted chunk was refused once and resent
        r = con.still([500.0, 500.0, 320.0, 240.0, 0.0, 0.0])
        assert r["n"] == 3 and r["face_at"] == 2 and r["face"] == 0
        assert r["crc"] == f"{zlib.crc32(y.tobytes()):08x}"       # the stub reports the CRC of the buffer it holds
        assert loop.writes == 1 + 300 + 1 + 1 + 1                 # a fresh line, 300 chunks, one resend, fsum, fstill
    finally:
        loop.close()


def test_parse_and_compare():
    lm = np.random.default_rng(1).random((478, 3)).astype(np.float32)
    flat = lm.reshape(-1)
    lines = ["inj n=3 face_at=1 flags=0x07ff why=0 det=" + IF.f32_hex(0.9) + " pres=" + IF.f32_hex(0.99) + " gaze="
             + ",".join(IF.f32_hex(v) for v in (0.0, 0.0, -1.0)) + " ypr=" + ",".join(IF.f32_hex(v) for v in (1, 2, 3))
             + " iod=" + IF.f32_hex(40.0)]
    for i in range(0, len(flat), 32):
        lines.append(f"inj lm {i} " + ",".join(IF.f32_hex(v) for v in flat[i:i + 32]))
    lines.append(f"inj end crc={zlib.crc32(flat.astype('<f4').tobytes()):08x}")
    r = IF.parse_inj(lines)
    assert r["face"] == 1 and r["lm_crc_ok"] == 1 and r["flags"] == 0x7FF and r["n"] == 3
    assert np.array_equal(np.asarray(r["lm"], np.float32), lm) and r["gaze"] == [0.0, 0.0, -1.0]
    r["index"] = 0
    lm2 = lm.copy()
    lm2[:, 0] += 1.0 / 640                                         # one device pixel in x
    g = np.array([[0.0, np.sin(np.radians(2)), -np.cos(np.radians(2))]], np.float32)
    rep = IF.compare(dict(face=np.array([1]), lm=lm2[None], gaze=g), [r])
    assert rep["face_both"] == 1 and rep["lm_bit_identical"] == 0
    assert abs(rep["lm_mean_px"]["mean"] - 1.0) < 1e-3 and abs(rep["gaze_deg"]["mean"] - 2.0) < 1e-3
    rep = IF.compare(dict(face=np.array([1]), lm=lm[None], gaze=np.array([[0.0, 0.0, -1.0]], np.float32)), [r])
    assert rep["lm_bit_identical"] == 1 and rep["gaze_deg"]["max"] < 1e-3


def test_chunks_cover_the_plane():
    y = np.arange(640 * 480, dtype=np.uint32).astype(np.uint8).reshape(480, 640)
    ch = IF.chunk_lines(y)
    assert len(ch) == 300 and all(len(s) <= 2200 for _, s in ch)
    back = b"".join(bytes.fromhex(s.split()[2]) for _, s in ch)
    assert back == y.tobytes()
    assert IF.still_line([500, 500, 320, 240, 0, 0]) == f"fstill 3 8 {LENS}\n"
    assert struct.unpack("<f", bytes.fromhex(IF.f32_hex(1.5))[::-1])[0] == 1.5
    random.seed(0)
