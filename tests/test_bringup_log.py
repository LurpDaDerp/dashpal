"""tools/bringup_log.py reads the lines the two boards print (docs/BRINGUP.md): the WE2 timing line (direct
or relayed by the XIAO), the XIAO status line, events, state changes and WE2 boot lines. The line formats are
taken from the firmware sources, so a format change there breaks this test."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bringup_log", ROOT / "tools/bringup_log.py")
bl = importlib.util.module_from_spec(spec)
sys.modules["bringup_log"] = bl
spec.loader.exec_module(bl)

XIAO_LOG = """\
10:00:00.000\tI (512) dms: DashPal XIAO ESP32-S3, dms-core 4.0.0: 2 cores, rev 2, reset power-on, wake undefined
10:00:01.000\tI (1500) we2: vision board: dashpal_vision 4.0.0
10:00:02.000\tI (2500) dms: state: booting -> no face
10:00:10.000\tI (10000) dms: status: up 10 s | no face | 40 frames in 10 s | vision board up, 6.2 fps, 41 C, 40 frames, 0 resets | link rx 120 packets, 0 CRC errors | Bluetooth advertising | free RAM 190 KB internal, 6200 KB PSRAM
10:00:15.000\tI (15000) we2: vision board: tim n=63 fps=6.3 wait=37.0 det=16.0 crop=14.0 lmk=93.0 meas=3.5 gA=4.5 mm=4.0 gB=5.5 tx=0.1 jpg=0.0 per=160.0 pmax=170.0 gz=63 dw=60/3/0
10:00:20.000\tI (20000) dms: state: no face -> calibrating
10:00:20.100\t{"event":"CALIBRATED","id":20,"t":50.00,"t_start":20.00,"value":30,"detail":"","tier":0,"audible":0}
10:00:20.200\t{"event":"LONG_GLANCE","id":3,"t":55.00,"t_start":51.50,"value":3.5,"detail":"left","tier":2,"audible":1}
10:00:20.300\tE (20300) we2: CONTROL 3 not acknowledged after 3 sends
10:00:25.000\tI (25000) we2: vision board: tim n=60 fps=6.0 wait=40.0 det=19.0 crop=15.0 lmk=150.0 meas=3.5 gA=4.5 mm=4.0 gB=5.5 tx=0.1 jpg=8.0 per=166.0 pmax=180.0 gz=60 dw=60/10/2
10:00:30.000\tI (30000) dms: status: up 30 s | monitoring | 61 frames in 20 s | vision board up, 6.0 fps, 83 C, 101 frames, 1 resets | link rx 300 packets, 3 CRC errors | Bluetooth connected | free RAM 180 KB internal, 6100 KB PSRAM
"""

WE2_CONSOLE = """\
dashpal_vision 4.0.0
landmark variant a16w8; SRAM plan 1889088 of 1970176 B
detector: arena used 787599 B, 12 ops (12 ethos-u, 0 DP_PRELU)
gaze graph arena use 2000000 B exceeds 1083392 B: gaze off
"""


def test_line_formats_match_the_firmware_sources():
    core = (ROOT / "firmware/we2/app/dashpal_vision/dpv_core.c").read_text()
    assert '"tim n=%lu fps=%lu.%lu"' in core and '" pmax=%lu.%lu gz=%lu"' in core and '" dw=%lu/%lu/%lu"' in core
    for stage in ("wait", "det", "crop", "lmk", "meas", "gA", "mm", "gB", "tx", "jpg", "per"):
        assert f'"{stage}"' in core
    main = (ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp").read_text()
    assert '"status: up %.0f s | %s | %" PRIu32 " frames in %.0f s | vision board %s, %.1f fps, %d C, %" PRIu32 " frames, %" PRIu32' in main
    assert '" resets | link rx %" PRIu32 " packets, %" PRIu32 " CRC errors | Bluetooth %s | free RAM %u KB internal, %u KB PSRAM"' in main
    states = re.search(r"STATE_TXT\[\] = \{([^}]*)\}", main).group(1)
    assert tuple(re.findall(r'"([^"]+)"', states)) == bl.STATES
    assert 'ESP_LOGI(TAG, "vision board: %.*s"' in (ROOT / "firmware/xiao_esp32s3_sense/main/app_link.c").read_text()
    assert '"{\\"event\\":\\"%s\\",\\"id\\":%d,' in (ROOT / "firmware/xiao_esp32s3_sense/main/serial_io.c").read_text()


def test_parse_and_summarise_a_xiao_capture():
    rec = bl.parse_lines(XIAO_LOG.splitlines())
    assert len(rec["timing"]) == 2 and len(rec["status"]) == 2 and len(rec["events"]) == 2
    assert rec["timing"][0]["stages"]["lmk"] == 93.0 and rec["timing"][0]["dw"] == [60, 3, 0]
    assert rec["status"][0]["state"] == "no face" and rec["status"][1]["temp_c"] == 83
    assert [c["to"] for c in rec["state_changes"]] == ["no face", "calibrating"]
    assert len(rec["errors"]) == 1
    s = bl.summarise(rec, "a16w8")
    t = s["timing"]
    assert t["frames"] == 123 and t["fps_min"] == 6.0 and t["pmax_ms"] == 180.0
    assert t["detector_runs"] == {"full": 120, "face_window": 13, "acquisition": 2, "per_frame": round(135 / 123, 3)}
    assert t["stages"]["lmk"]["median_ms"] == 121.5 and t["stages"]["lmk"]["vs_estimate"] == "above"
    assert t["stages"]["gA"]["vs_estimate"] == "below"
    assert "jpg" in t["stages"] and "vs_estimate" not in t["stages"]["jpg"]   # no estimate for the JPEG encode
    x = s["xiao"]
    assert x["crc_errors"] == 3 and x["rx_packets"] == 180 and x["we2_resets"] == 1 and x["temp_c_max"] == 83
    assert s["events"] == {"CALIBRATED": 1, "LONG_GLANCE": 1} and s["events_audible"] == {"LONG_GLANCE": 1}
    joined = "; ".join(s["flags"])
    assert "3 link CRC errors" in joined and "1 WE2 reset pulses" in joined and "83 C" in joined and "stage lmk" in joined


def test_estimates_scale_the_detector_parts_with_runs_per_frame():
    one = bl.estimate_ranges("a16w8", 1.0)
    two = bl.estimate_ranges("a16w8", 2.0)
    assert abs(two["det"][0] - 2 * one["det"][0]) < 1e-9
    assert two["lmk"] == one["lmk"]
    assert one["crop"][0] < two["crop"][0] < 2 * one["crop"][0]   # the landmark crop runs once, the letterbox per run
    assert 150 < one["per"][0] < one["per"][1] < 260                # the 'every frame' a16w8 period estimate
    assert bl.estimate_ranges("qat8")["lmk"][0] < one["lmk"][0]


def test_we2_console_boot_lines_and_failure_flag():
    s = bl.summarise(bl.parse_lines(WE2_CONSOLE.splitlines()))
    assert s["we2_boot"][0] == "dashpal_vision 4.0.0" and any("arena used" in b for b in s["we2_boot"])
    assert "WE2 boot reported a failure" in s["flags"]


def test_report_command_runs(tmp_path):
    f = tmp_path / "x.log"
    f.write_text(XIAO_LOG)
    out = tmp_path / "s.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools/bringup_log.py"), "report", str(f), "--json", str(out)],
                       capture_output=True, text=True, check=True)
    assert "WE2 timing: 2 windows" in r.stdout and "CRC errors" in r.stdout and out.exists()


def _link_stream():
    from dms import dp_link as L
    fr = L.Frame(frame_id=7, t_cap_us=1_000_000, flags=0b10000000011 | (1 << 9), iod_px=52.5, orient_k=2, proc_ms=160,
                 scene_luma=40, gaze=(0.1, 0.0, 0.99))
    fr2 = L.Frame(frame_id=8, t_cap_us=1_160_000, flags=0, iod_px=float("nan"), orient_k=2, proc_ms=150)
    secret = bytes(range(200)) * 5
    parts = [b"ESP-ROM boot text\r\n", L.encode(L.Hello(4, 0, 0, 1, b"\x01" * 8, b"\x02" * 8, b"\x03" * 8), 0),
             L.encode(fr, 1), L.encode(L.View(pic_id=3, chunk=0, nchunks=1, frame_id=7, data=secret), 2),
             L.encode(L.Health(temp_c=55, fps_x10=62, orient_k=2, orient_locked=1, uptime_s=9), 3),
             L.encode(L.Log(b"tim n=10 fps=6.2 det=16.0 lmk=93.0 per=160.0 pmax=170.0 gz=10 dw=10/2/0"), 4)]
    bad = bytearray(L.encode(fr, 5))
    bad[-1] ^= 0xFF                     # a CRC error
    parts += [bytes(bad), L.encode(fr2, 6)]
    return b"".join(parts), secret


def test_sniff_decodes_the_link_and_never_keeps_picture_bytes(tmp_path):
    data, secret = _link_stream()
    recs, stats = bl.link_records(data)
    kinds = [r["link"] for r in recs]
    assert kinds == ["hello", "frame", "view", "health", "log", "frame"]
    assert stats["err_crc"] == 1
    fr = recs[1]
    assert fr["iod_px"] == 52.5 and fr["orient_k"] == 2 and set(fr["flags"]) == {"face", "gaze", "infrared", "gaze_ran"}
    assert recs[5]["iod_px"] is None
    assert recs[2] == {"link": "view", "pic_id": 3, "chunk": 0, "nchunks": 1, "bytes": 1000}
    raw = tmp_path / "link.bin"
    raw.write_bytes(data)
    out = tmp_path / "link.jsonl"
    subprocess.run([sys.executable, str(ROOT / "tools/bringup_log.py"), "sniff", "--raw", str(raw), "--out", str(out)], check=True)
    text = out.read_text()
    assert secret[:64].hex() not in text and str(list(secret[:16]))[1:-1] not in text
    s = bl.summarise(bl.parse_lines(text.splitlines()))
    lk = s["link"]
    assert lk["frames"] == 2 and lk["face_share"] == 0.5 and lk["infrared_share"] == 0.5 and lk["iod_px_p5_p50_p95"] == [52.5] * 3
    assert lk["orient_k"] == {2: 2} or lk["orient_k"] == {"2": 2}
    assert lk["fps"] == 6.25 and lk["view_pictures"] == 1 and lk["view_bytes_max"] == 1000 and lk["health_temp_c_max"] == 55
    assert lk["hello"]["fw"] == "4.0.0" and lk["decoder"]["err_crc"] == 1
    assert s["timing"]["windows"] == 1                          # the timing line inside a sniffed LOG is read too
    assert "1 CRC errors on the sniffed link" in s["flags"]
