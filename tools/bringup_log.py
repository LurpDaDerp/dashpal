#!/usr/bin/env python3
"""Capture and read the bring-up logs of DashPal 4.0 (docs/BRINGUP.md).

Two serial consoles matter at bring-up:

- the XIAO's USB console (tools/dms_device.py talks to it): ESP-IDF log lines such as the 10 s
  ``status: up ...`` line and every ``vision board: ...`` line the WE2 sent as a LOG packet, plus the
  JSON lines ``{"event": ...}``, ``{"status": ...}`` and ``{"we2": ...}`` (the ``we2 health`` reply);
- the WE2's own USB console (UART0, 921600 baud): boot lines (``dashpal_vision x.y.z``, ``... arena used ...``,
  failures) and the same text it sends as LOG packets, such as the 10 s timing line
  ``tim n=63 fps=6.3 wait=37.0 det=16.0 ... per=160.0 pmax=160.0 gz=63 dw=60/3/0``.

A third source helps where the consoles say too little (face size at the seat, the infrared flag, the mount
quarter-turn, per-frame processing time): a USB-UART adapter whose RX listens on the vision board's TX net (WE2 PB7 to
XIAO D7, 921600 8N1, plus GND; listen only, never drive the line). ``sniff`` decodes that byte stream with the
project's own codec (``dms/dp_link.py``) and writes one JSON line per HELLO, FRAME (selected fields), HEALTH, LOG
and ACK. Aiming-picture (VIEW) chunks are counted by size only: their bytes are never written anywhere.

``capture`` writes every line with the host time in front (``HH:MM:SS.mmm<TAB>line``) and can send a command
at a fixed interval (for example ``we2 health`` every 60 s during the 30 min heat test). ``report`` reads one
or more captured files (or plain logs without the host time) and prints what the bring-up plan checks: the
per-stage times of the timing line against the Vela estimates, frame rate, detector runs per frame, the
link's packet, CRC-error and reset counts, temperatures, free RAM, STATUS states and the events.

    tools/bringup_log.py capture --port /dev/ttyACM0 --out runs/xiao_boot.log
    tools/bringup_log.py capture --port COM5 --baud 921600 --out we2.log           (the WE2 console)
    tools/bringup_log.py capture --port COM3 --send "we2 health" --every 60 --out heat.log
    tools/bringup_log.py sniff --port /dev/ttyUSB0 --out link.jsonl              (the WE2 -> XIAO line, listen only)
    tools/bringup_log.py sniff --raw link.bin --out link.jsonl                     (a raw byte capture instead)
    tools/bringup_log.py report xiao_boot.log we2.log link.jsonl [--variant a16w8] [--json out.json]

The board figures this compares against are estimates (tools/we2/results/frame_time_estimate.json); the report
says which stages fall outside their estimated range, it does not decide a pass on its own.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ESTIMATE_JSON = ROOT / "tools/we2/results/frame_time_estimate.json"

HOST_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d(?:\.\d+)?)\t")
TIMING = re.compile(r"\btim n=(\d+) fps=([\d.]+)((?: [A-Za-z]+=[\d.]+)*) pmax=([\d.]+) gz=(\d+)(?: dw=(\d+)/(\d+)/(\d+))?")
STAGE = re.compile(r" ([A-Za-z]+)=([\d.]+)")
STATES = ("booting", "no face", "calibrating", "monitoring", "limited", "paused", "camera error")
XIAO_STATUS = re.compile(
    r"status: up (\d+) s \| (" + "|".join(STATES) + r") \| (\d+) frames in ([\d.]+) s \| vision board (up|not heard), "
    r"([\d.]+) fps, (-?\d+) C, (\d+) frames, (\d+) resets \| link rx (\d+) packets, (\d+) CRC errors \| Bluetooth (.*?) \| "
    r"free RAM (\d+) KB internal, (\d+) KB PSRAM")
STATE_CHANGE = re.compile(r"state: (" + "|".join(STATES) + r") -> (" + "|".join(STATES) + r")")
ESP_LEVEL = re.compile(r"^(?:\x1b\[[0-9;]*m)?([EW]) \((\d+)\) ([\w-]+): (.*)")
WE2_BOOT = re.compile(r"(dashpal_vision \d+\.\d+\.\d+|reset cause: .*|.*arena used .*|.*load failed.*|.*init failed.*|"
                      r"landmark variant .*|landmark crop: .*|.*exceeds.*|gaze stage off.*|UART1 open failed|"
                      r"camera stall.*|camera dead.*)")

# The timing line's stages and the estimate stages each one contains (track T10 section 2 item 8):
# det = detector Invoke + decode + NMS + projection; crop = letterbox + landmark crop (+ aiming picture, lumas);
# meas = landmark decode, geometry, measurements and the gaze C side.
STAGE_FROM_ESTIMATE = {
    "det": ("det_npu", "det_post"),
    "crop": ("det_letterbox", "lmk_crop"),
    "lmk": ("lmk_npu_{variant}",),
    "meas": ("meas", "gaze_handover_cside"),
    "gA": ("gaze_npu_a",),
    "mm": ("gaze_cpu_matmul",),
    "gB": ("gaze_npu_b",),
    "tx": ("tx",),
}


# Parts that run once per detector Invoke (the timing line sums them over a frame's detector runs).
PER_DETECTOR_RUN = ("det_npu", "det_post", "det_letterbox")


def estimate_ranges(variant: str, det_runs: float = 1.0, path: Path = ESTIMATE_JSON) -> dict[str, tuple[float, float]]:
    """Low and high estimate (ms) per timing-line stage for det_runs detector runs per frame, and the frame
    period of the 'every frame' cases (one detector run)."""
    data = json.loads(path.read_text())
    stages = data["stages_ms"]
    out: dict[str, tuple[float, float]] = {}
    for name, parts in STAGE_FROM_ESTIMATE.items():
        lo = hi = 0.0
        for part in parts:
            a, b = stages[part.format(variant=variant)]
            k = det_runs if part in PER_DETECTOR_RUN else 1.0
            lo, hi = lo + k * a, hi + k * b
        out[name] = (lo, hi)
    frames = data.get("frames", {})
    per = [frames[k]["period_ms"] for k in (f"{variant}/every/low", f"{variant}/every/high") if k in frames and "period_ms" in frames[k]]
    if len(per) == 2:
        out["per"] = (min(per), max(per))
    return out


def _host_seconds(line: str) -> tuple[float | None, str]:
    m = HOST_TIME.match(line)
    if not m:
        return None, line
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), line[m.end():]


def parse_lines(lines) -> dict:
    """Collect every recognised record from log lines (captured or plain)."""
    rec: dict = {"timing": [], "status": [], "events": [], "state_changes": [], "we2_json": [], "status_json": [],
                 "errors": [], "warnings": [], "we2_boot": [], "lines": 0}
    for raw in lines:
        raw = raw.rstrip("\r\n")
        if not raw:
            continue
        rec["lines"] += 1
        host_t, line = _host_seconds(raw)
        m = TIMING.search(line)
        if m:
            stages = {k: float(v) for k, v in STAGE.findall(m.group(3))}
            t = {"host_t": host_t, "n": int(m.group(1)), "fps": float(m.group(2)), "stages": stages,
                 "pmax": float(m.group(4)), "gz": int(m.group(5))}
            if m.group(6) is not None:
                t["dw"] = [int(m.group(6)), int(m.group(7)), int(m.group(8))]
            rec["timing"].append(t)
            continue
        m = XIAO_STATUS.search(line)
        if m:
            rec["status"].append({
                "host_t": host_t, "up_s": int(m.group(1)), "state": m.group(2), "frames": int(m.group(3)),
                "window_s": float(m.group(4)), "we2": m.group(5), "we2_fps": float(m.group(6)), "temp_c": int(m.group(7)),
                "we2_frames": int(m.group(8)), "resets": int(m.group(9)), "rx_packets": int(m.group(10)),
                "crc_errors": int(m.group(11)), "ble": m.group(12), "ram_internal_kb": int(m.group(13)),
                "ram_psram_kb": int(m.group(14))})
            continue
        m = STATE_CHANGE.search(line)
        if m:
            rec["state_changes"].append({"host_t": host_t, "from": m.group(1), "to": m.group(2)})
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                if "link" in obj:
                    rec.setdefault("link", []).append(obj)
                    continue
                if "event" in obj:
                    rec["events"].append(dict(obj, host_t=host_t))
                elif "we2" in obj:
                    rec["we2_json"].append({"host_t": host_t, "we2": obj["we2"]})
                elif "status" in obj and isinstance(obj["status"], dict):
                    rec["status_json"].append({"host_t": host_t, "status": obj["status"]})
                continue
        m = ESP_LEVEL.match(line)
        if m:
            rec["errors" if m.group(1) == "E" else "warnings"].append(line)
        m = WE2_BOOT.search(line)
        if m:
            rec["we2_boot"].append(m.group(1))
    return rec


def _med(xs):
    return statistics.median(xs) if xs else None


def summarise(rec: dict, variant: str = "a16w8", estimates: dict | None = None) -> dict:
    out: dict = {"lines": rec["lines"], "variant": variant, "estimates_are": "Vela and CPU-model estimates, not measurements"}
    tim = [t for t in rec["timing"] if t["n"] > 0]
    dw = [t["dw"] for t in tim if "dw" in t]
    runs = 1.0
    if dw:
        runs = sum(map(sum, dw)) / sum(t["n"] for t in tim if "dw" in t)
    est = estimates if estimates is not None else estimate_ranges(variant, max(runs, 1.0))
    if tim:
        stages: dict = {}
        for name in sorted({k for t in tim for k in t["stages"]}):
            vals = [t["stages"][name] for t in tim if name in t["stages"] and t["stages"][name] > 0]
            if not vals:
                continue
            s = {"median_ms": round(_med(vals), 2), "max_ms": max(vals), "windows": len(vals)}
            if name in est:
                lo, hi = est[name]
                s["estimate_ms"] = [round(lo, 2), round(hi, 2)]
                s["vs_estimate"] = "below" if s["median_ms"] < lo else "above" if s["median_ms"] > hi else "within"
            stages[name] = s
        frames = sum(t["n"] for t in tim)
        out["timing"] = {
            "windows": len(tim), "frames": frames, "fps_median": _med([t["fps"] for t in tim]),
            "fps_min": min(t["fps"] for t in tim), "pmax_ms": max(t["pmax"] for t in tim),
            "gaze_ran_share": round(sum(t["gz"] for t in tim) / frames, 3), "stages": stages}
        if dw:
            dw_frames = sum(t["n"] for t in tim if "dw" in t)
            full, face, acq = (sum(d[i] for d in dw) for i in range(3))
            out["timing"]["detector_runs"] = {"full": full, "face_window": face, "acquisition": acq,
                                              "per_frame": round((full + face + acq) / dw_frames, 3)}
    st = rec["status"]
    if st:
        first, last = st[0], st[-1]
        span_s = last["up_s"] - first["up_s"]
        crc = last["crc_errors"] - first["crc_errors"]
        packets = last["rx_packets"] - first["rx_packets"]
        out["xiao"] = {
            "status_lines": len(st), "span_s": span_s, "states": dict(Counter(s["state"] for s in st)),
            "we2_fps_median": _med([s["we2_fps"] for s in st if s["we2"] == "up"]),
            "engine_fps_median": _med([s["frames"] / s["window_s"] for s in st if s["window_s"] > 0]),
            "temp_c_min": min(s["temp_c"] for s in st), "temp_c_max": max(s["temp_c"] for s in st),
            "rx_packets": packets, "crc_errors": crc,
            "crc_errors_per_10k_packets": round(crc * 1e4 / packets, 3) if packets > 0 else None,
            "we2_resets": last["resets"] - first["resets"], "we2_resets_total": last["resets"],
            "ram_internal_kb_min": min(s["ram_internal_kb"] for s in st), "ram_psram_kb_min": min(s["ram_psram_kb"] for s in st),
            "ble_last": last["ble"]}
    if rec["events"]:
        out["events"] = dict(Counter(e.get("event", "?") for e in rec["events"]))
        out["events_audible"] = dict(Counter(e.get("event", "?") for e in rec["events"] if e.get("audible")))
    if rec["state_changes"]:
        out["state_changes"] = [f"{c['from']} -> {c['to']}" for c in rec["state_changes"]]
    if rec["we2_json"]:
        out["we2_health_last"] = rec["we2_json"][-1]["we2"]
    if rec.get("link"):
        out["link"] = summarise_link(rec["link"])
    out["we2_boot"] = rec["we2_boot"]
    out["errors"] = len(rec["errors"])
    out["warnings"] = len(rec["warnings"])
    flags = []
    x = out.get("xiao", {})
    if x.get("crc_errors"):
        flags.append(f"{x['crc_errors']} link CRC errors")
    if x.get("we2_resets"):
        flags.append(f"{x['we2_resets']} WE2 reset pulses")
    if x.get("temp_c_max", -999) >= 80:
        flags.append(f"vision board reached {x['temp_c_max']} C (overheat pause at 80 C)")
    lk = out.get("link", {})
    if lk.get("decoder", {}).get("err_crc"):
        flags.append(f"{lk['decoder']['err_crc']} CRC errors on the sniffed link")
    if lk.get("view_bytes_max", 0) > 6144:
        flags.append(f"an aiming picture of {lk['view_bytes_max']} bytes (limit 6144)")
    if "camera error" in x.get("states", {}):
        flags.append("STATUS camera error seen")
    for name, s in out.get("timing", {}).get("stages", {}).items():
        if s.get("vs_estimate") == "above":
            flags.append(f"stage {name} median {s['median_ms']} ms above its estimate {s['estimate_ms']}")
    if any("load failed" in b or "init failed" in b or "exceeds" in b or "gaze stage off" in b for b in rec["we2_boot"]):
        flags.append("WE2 boot reported a failure")
    out["flags"] = flags
    return out


def print_report(s: dict) -> None:
    print(f"{s['lines']} lines read; landmark variant {s['variant']}; estimates are {s['estimates_are']}")
    t = s.get("timing")
    if t:
        print(f"\nWE2 timing: {t['windows']} windows, {t['frames']} frames, fps median {t['fps_median']} (min {t['fps_min']}), "
              f"longest period {t['pmax_ms']} ms, gaze model ran on {t['gaze_ran_share']:.0%} of frames")
        if "detector_runs" in t:
            d = t["detector_runs"]
            print(f"  detector runs: {d['per_frame']} per frame (full frame {d['full']}, face window {d['face_window']}, "
                  f"acquisition {d['acquisition']})")
        print(f"  {'stage':6s} {'median ms':>10s} {'max ms':>8s}  estimate ms     verdict")
        for name, st in t["stages"].items():
            e = st.get("estimate_ms")
            print(f"  {name:6s} {st['median_ms']:>10.1f} {st['max_ms']:>8.1f}  "
                  f"{(f'{e[0]:.1f}-{e[1]:.1f}' if e else '-'):14s}  {st.get('vs_estimate', '-')}")
    x = s.get("xiao")
    if x:
        print(f"\nXIAO status lines: {x['status_lines']} over {x['span_s']} s; states {x['states']}")
        print(f"  vision board fps median {x['we2_fps_median']}, engine frames/s median "
              f"{None if x['engine_fps_median'] is None else round(x['engine_fps_median'], 2)}")
        print(f"  link: {x['rx_packets']} packets, {x['crc_errors']} CRC errors ({x['crc_errors_per_10k_packets']} per 10k), "
              f"{x['we2_resets']} WE2 reset pulses in this capture ({x['we2_resets_total']} since boot)")
        print(f"  vision board temperature {x['temp_c_min']} to {x['temp_c_max']} C; free RAM min {x['ram_internal_kb_min']} KB internal, "
              f"{x['ram_psram_kb_min']} KB PSRAM; Bluetooth {x['ble_last']}")
    if s.get("events"):
        print(f"\nevents: {s['events']}\n  audible: {s.get('events_audible', {})}")
    if s.get("state_changes"):
        print(f"\nstate changes: {len(s['state_changes'])}: " + "; ".join(s["state_changes"][:20]))
    if s.get("we2_boot"):
        print("\nWE2 boot and fault lines:\n  " + "\n  ".join(s["we2_boot"][:40]))
    lk = s.get("link")
    if lk:
        print(f"\nsniffed link: {json.dumps(lk)}")
    print(f"\nESP-IDF error lines {s['errors']}, warning lines {s['warnings']}")
    print("\nflags: " + ("; ".join(s["flags"]) if s["flags"] else "none"))


FRAME_FLAGS = ("face", "gaze", "head_R", "eye_ok_r", "eye_ok_l", "lid", "r_drowsy", "head_pitch", "det_ran", "infrared",
               "gaze_ran", "mirrored")


def _num(x):
    return None if x != x or x in (float("inf"), float("-inf")) else round(float(x), 4)


def link_records(data: bytes, decoder=None) -> tuple[list[dict], dict]:
    """Decode a raw WE2 -> XIAO byte stream into JSON-ready records. VIEW chunks keep only their size."""
    from dms import dp_link  # noqa: PLC0415
    dec = decoder or dp_link.StreamDecoder()
    out = []
    for pkt in dec.feed(data):
        try:
            m = dp_link.decode(pkt)
        except dp_link.DecodeError as exc:
            out.append({"link": "bad", "type": pkt.type, "err": str(exc)})
            continue
        if isinstance(m, dp_link.Frame):
            out.append({"link": "frame", "id": m.frame_id, "t_us": m.t_cap_us,
                        "flags": [n for i, n in enumerate(FRAME_FLAGS) if m.flags >> i & 1],
                        "iod_px": _num(m.iod_px), "gaze": [_num(v) for v in m.gaze], "head_ypr_deg": [_num(v) for v in m.head_ypr_deg],
                        "lid": [_num(v) for v in m.lid], "mar": _num(m.mar), "presence": _num(m.presence), "det_score": _num(m.det_score),
                        "face_luma": m.face_luma, "scene_luma": m.scene_luma, "orient_k": m.orient_k, "proc_ms": m.proc_ms,
                        "img": [m.img_w, m.img_h]})
        elif isinstance(m, dp_link.Health):
            out.append(dict({"link": "health"}, **{k: getattr(m, k) for k, *_ in dp_link.Health.LAYOUT}))
        elif isinstance(m, dp_link.Hello):
            out.append({"link": "hello", "fw": f"{m.fw_major}.{m.fw_minor}.{m.fw_patch}", "link_ver": m.link_ver,
                        "hash_det": m.hash_det.hex(), "hash_lm": m.hash_lm.hex(), "hash_gaze": m.hash_gaze.hex(),
                        "img": [m.img_w, m.img_h], "caps": m.caps})
        elif isinstance(m, dp_link.View):
            out.append({"link": "view", "pic_id": m.pic_id, "chunk": m.chunk, "nchunks": m.nchunks, "bytes": len(m.data)})
        elif isinstance(m, dp_link.Log):
            out.append({"link": "log", "text": m.text.decode("utf-8", "replace")})
        elif isinstance(m, dp_link.Ack):
            out.append({"link": "ack", "ack_seq": m.ack_seq, "status": m.status})
    return out, dict(dec.stats)


def sniff(port: str | None, raw: Path | None, out: Path | None, baud: int, duration: float | None) -> int:
    from dms import dp_link  # noqa: PLC0415
    dec = dp_link.StreamDecoder()
    fh = out.open("a", encoding="utf-8") if out else sys.stdout

    def emit(recs):
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.flush()

    try:
        if raw is not None:
            recs, stats = link_records(raw.read_bytes(), dec)
            emit(recs)
        else:
            import serial  # noqa: PLC0415
            ser = serial.Serial(port, baud, timeout=0.05)
            t0 = time.monotonic()
            try:
                while duration is None or time.monotonic() - t0 < duration:
                    chunk = ser.read(8192)
                    if chunk:
                        emit(link_records(chunk, dec)[0])
                    else:
                        dec.idle()
            except KeyboardInterrupt:
                pass
            finally:
                ser.close()
            stats = dict(dec.stats)
        fh.write(json.dumps({"link": "stats", **stats}) + "\n")
    finally:
        if out:
            fh.close()
    return 0


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None


def summarise_link(recs: list[dict]) -> dict:
    frames = [r for r in recs if r.get("link") == "frame"]
    out: dict = {"frames": len(frames)}
    if frames:
        face = [r for r in frames if "face" in r["flags"]]
        iod = [r["iod_px"] for r in face if r["iod_px"]]
        out.update({
            "face_share": round(len(face) / len(frames), 3),
            "infrared_share": round(sum("infrared" in r["flags"] for r in frames) / len(frames), 3),
            "gaze_valid_share_of_face": round(sum("gaze" in r["flags"] for r in face) / len(face), 3) if face else None,
            "gaze_ran_share": round(sum("gaze_ran" in r["flags"] for r in frames) / len(frames), 3),
            "iod_px_p5_p50_p95": [_pct(iod, 0.05), _pct(iod, 0.5), _pct(iod, 0.95)] if iod else None,
            "orient_k": dict(Counter(r["orient_k"] for r in frames)),
            "proc_ms_p50_p95_max": [_pct([r["proc_ms"] for r in frames], 0.5), _pct([r["proc_ms"] for r in frames], 0.95),
                                    max(r["proc_ms"] for r in frames)],
            "scene_luma_p50": _pct([r["scene_luma"] for r in frames], 0.5)})
        ts = [r["t_us"] for r in frames]
        if len(ts) > 1 and ts[-1] > ts[0]:
            out["fps"] = round((len(ts) - 1) / ((ts[-1] - ts[0]) * 1e-6), 2)
    hello = [r for r in recs if r.get("link") == "hello"]
    if hello:
        out["hello"] = hello[-1]
    health = [r for r in recs if r.get("link") == "health"]
    if health:
        out["health_temp_c_max"] = max(h["temp_c"] for h in health)
        out["health_err_flags"] = sorted({h["err_flags"] for h in health})
    views = [r for r in recs if r.get("link") == "view"]
    if views:
        sizes: dict = {}
        for v in views:
            sizes[v["pic_id"]] = sizes.get(v["pic_id"], 0) + v["bytes"]
        out["view_pictures"] = len(sizes)
        out["view_bytes_max"] = max(sizes.values())
    stats = [r for r in recs if r.get("link") == "stats"]
    if stats:
        out["decoder"] = {k: v for k, v in stats[-1].items() if k != "link"}
    return out


def capture(port: str, baud: int, out: Path | None, send: str | None, every: float, duration: float | None) -> int:
    import serial  # noqa: PLC0415  (pyserial; only needed for capture)
    ser = serial.Serial(port, baud, timeout=0.2)
    fh = out.open("a", encoding="utf-8") if out else None
    t0 = time.monotonic()
    next_send = t0 if send else None
    buf = b""
    try:
        while duration is None or time.monotonic() - t0 < duration:
            if next_send is not None and time.monotonic() >= next_send:
                ser.write((send + "\n").encode())
                next_send += every
            buf += ser.read(4096)
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                now = time.time()
                stamp = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"
                text = raw.decode("utf-8", "replace").rstrip("\r")
                line = f"{stamp}\t{text}"
                print(line, flush=True)
                if fh:
                    fh.write(line + "\n")
                    fh.flush()
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        if fh:
            fh.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture", help="write a serial console to a file, each line with the host time")
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=115200, help="115200 for the XIAO (USB, any value works), 921600 for the WE2 console")
    p.add_argument("--out", type=Path)
    p.add_argument("--send", help="a console command to send at a fixed interval, e.g. \"we2 health\"")
    p.add_argument("--every", type=float, default=60.0, help="seconds between two --send commands")
    p.add_argument("--duration", type=float, help="stop after this many seconds (default: until Ctrl-C)")
    p = sub.add_parser("sniff", help="decode the WE2 -> XIAO link from a listen-only USB-UART adapter (or a raw capture)")
    p.add_argument("--port")
    p.add_argument("--raw", type=Path, help="a file of raw link bytes instead of a port")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--out", type=Path)
    p.add_argument("--duration", type=float)
    p = sub.add_parser("report", help="summarise captured logs")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--variant", choices=("a16w8", "qat8"), default="a16w8")
    p.add_argument("--json", type=Path, help="also write the summary as JSON")
    args = ap.parse_args(argv)
    if args.cmd == "capture":
        return capture(args.port, args.baud, args.out, args.send, args.every, args.duration)
    if args.cmd == "sniff":
        if (args.port is None) == (args.raw is None):
            ap.error("sniff needs exactly one of --port and --raw")
        return sniff(args.port, args.raw, args.out, args.baud, args.duration)
    lines: list[str] = []
    for f in args.files:
        lines += f.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = summarise(parse_lines(lines), args.variant)
    print_report(summary)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
