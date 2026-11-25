#!/usr/bin/env python3
"""Hardware-in-the-loop dataset replay: the real firmware (pipeline + gaze + engine) on dataset video.

Frames of a Look Both Ways session (or any video / image folder) are shaped like the XIAO's VGA
RGB565 camera frame (tools/hil_frames.py), streamed over the board's USB-serial-JTAG console with
the dataset's timestamps (tools/hil_proto.py; firmware main/hil.c), and the device's per-frame result
lines (landmarks, gaze, openness, zone, calibration, sound, events, timings) are collected with the
labels into results.jsonl / frames.csv / events.jsonl plus summary.json (gaze error against the label,
before and after the per-session offset the road-centre calibration absorbs; time to calibration;
alerts per hour, each distraction alert classified against the labelled gaze; label-derived off-road
glances the engine did not alert on).

The engine runs in dataset time: every frame carries its dataset timestamp, so the temporal rules
see the dataset's timeline however slowly the frames travel.

Modes
  --port COM3     the board (firmware with the HIL hook, HIL_INTEGRATION.md)
  --host          the same frames through the host twin (tools/hil_twin.py: LiteRT compact models +
                  the device's own C back end); Linux / WSL
  --dry-run       the protocol against a Python mock of the device (fake results; --twin: the host twin)
  --compare A B   parity report between two results.jsonl (device vs host)

Examples
  python tools/hil_replay.py lbw:Subject03_1_data --port COM3 --out artifacts/hil/s03_device
  python tools/hil_replay.py lbw:Subject03_1_data --host --out artifacts/hil/s03_host      (WSL)
  python tools/hil_replay.py --compare artifacts/hil/s03_device artifacts/hil/s03_host
  python tools/hil_replay.py lbw:Subject03_1_data --dry-run --count 50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import hil_frames as hf  # noqa: E402
import hil_proto as hp  # noqa: E402

DISTRACTION = ("LONG_GLANCE", "VATS", "PHONE_PATTERN")
EYE_IDX = sorted(set(range(468, 478)) | {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                                         263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466})
CSV_FIELDS = ["seq", "t", "frame_id", "face", "pres", "trk", "det", "q", "gaze_ran", "gv_yaw", "gv_pitch", "g_yaw", "g_pitch",
              "label_yaw", "label_pitch", "err_deg", "head_yaw", "head_pitch", "head_roll", "rel_yaw", "rel_pitch", "zone", "cal", "calp",
              "open", "closed", "perclos", "sound", "events", "luma", "sharp", "ms_crop", "ms_face", "ms_eye", "ms_det", "ms_gaze",
              "ms_core", "ms_rx", "ms_dec", "img_crc", "img_crc_host"]


# ------------------------------------------------------------------------------------- helpers
def angles(v) -> tuple[float, float]:
    return hf.angles_deg(np.asarray(v, dtype=np.float64))


def vec(yaw: float, pitch: float) -> np.ndarray:
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)])


def ang_err(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def stats(v, nd: int = 3) -> dict | None:
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], dtype=np.float64)
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": round(float(v.mean()), nd), "median": round(float(np.median(v)), nd),
            "p90": round(float(np.percentile(v, 90)), nd), "max": round(float(v.max()), nd)}


class Producer:
    """Frames prepared and encoded ahead on a thread (the dataset share is slow to read)."""

    def __init__(self, src: hf.Source, codec: str, jpeg_quality: int, jpeg_444: bool, depth: int = 8, start: int = 0):
        self.src, self.codec, self.jq, self.j444, self.start = src, codec, jpeg_quality, jpeg_444, start
        self.q: queue.Queue = queue.Queue(depth)
        self.error: BaseException | None = None
        threading.Thread(target=self._run, daemon=True, name="hil-producer").start()

    def _run(self) -> None:
        try:
            for i in range(self.start, len(self.src)):
                canvas = self.src.canvas(i)
                payload = hp.encode(self.codec, canvas, self.jq, self.j444)
                frame = hp.decode(self.codec, payload) if self.codec == "jpeg" else hp.rgb_to_rgb565_be(canvas)
                self.q.put((i, payload, frame))
        except BaseException as exc:   # surfaced to the consumer
            self.error = exc
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                if self.error:
                    raise self.error
                return
            yield item


# ------------------------------------------------------------------------------------- runs
def meta_row(seq: int, m: hf.FrameMeta) -> dict:
    row = {"seq": seq, "t": round(m.t, 6), "src_index": m.index}
    if m.frame_id is not None:
        row["frame_id"] = m.frame_id
    if m.label is not None:
        row["label_v"] = [round(float(x), 6) for x in m.label]
        row["label"] = [round(a, 3) for a in angles(m.label)]
    if m.teacher is not None:
        row["_teacher"] = m.teacher
    return row


def run_link(args, src: hf.Source, transport, mock=None) -> tuple[list[dict], dict]:
    """Stream the source over a link (the board or the mock); returns (rows, run info)."""
    results: dict[int, dict] = {}
    got = threading.Event()
    device_lines: list[dict] = []

    def on_result(r: dict) -> None:
        results[int(r["seq"])] = r
        got.set()

    link = hp.Link(transport, on_result=on_result, on_line=device_lines.append, echo_log=args.echo_log)
    client = hp.HilClient(link, ack_timeout=args.ack_timeout, chunk=args.chunk)
    rows: dict[int, dict] = {}
    error = None
    first_seq = 0
    t0 = time.monotonic()
    try:
        if args.mute:
            link.write(b"\nmute\n")   # shadow mode: alerts computed and reported, the buzzer silent
        if args.resume:
            st = client.status()
            if not st.get("active"):
                raise hp.HilError("--resume: the device has no active replay")
            first_seq = int(st["next_seq"])
            prev = args.out / "results.jsonl"
            if prev.is_file():   # the interrupted run's rows (with their results) are kept
                for r in load_results(prev):
                    if r["seq"] < first_seq:
                        if r.get("res"):
                            results[r["seq"]] = r.pop("res")
                        r.pop("lm_px", None), r.pop("lm_eye_px", None), r.pop("err_deg", None)
                        m = src.metas[r["seq"]] if r["seq"] < len(src) else None
                        if m is not None and m.teacher is not None:
                            r["_teacher"] = m.teacher
                        rows[r["seq"]] = r
            print(f"resuming at seq {first_seq} ({len(rows)} earlier rows from {prev})", flush=True)
        else:
            info = client.start()
            print(f"device: {json.dumps(info)}", flush=True)
        prod = Producer(src, args.codec, args.jpeg_quality, not args.jpeg_420, start=first_seq)
        last_print = 0.0
        n_sent = 0
        for i, payload, frame in prod:
            seq = i
            m = src.metas[i]
            row = meta_row(seq, m)
            row["img_crc_host"] = f"{hp.crc32(frame.tobytes()):08x}"
            row["payload_bytes"] = len(payload)
            rows[seq] = row
            ack = client.send(seq, int(round(m.t * 1e6)), args.codec, payload)
            row["ack"] = {k: v for k, v in ack.items() if k not in ("hil", "seq")}
            n_sent += 1
            now = time.monotonic()
            if now - last_print > 5.0 or i == len(src) - 1:
                el = now - t0
                print(f"  {i + 1}/{len(src)} frames sent, {len(results)} results, {n_sent / el:.2f} fps, "
                      f"{client.stats.bytes / el / 1024:.0f} KB/s, retries {client.stats.retries}", flush=True)
                last_print = now
        # the last frames are still in the pipeline
        last = max(rows) if rows else -1
        end = time.monotonic() + args.settle
        while time.monotonic() < end and (last not in results or len([s for s in rows if s >= first_seq and s not in results]) > 0):
            got.wait(0.2)
            got.clear()
        if not args.keep_active:
            stop = client.stop()
            print(f"device: {json.dumps(stop)}", flush=True)
            if args.mute:
                link.write(b"\nunmute\n")
    except hp.HilError as exc:   # keep what arrived; the device stays in replay mode for --resume
        error = str(exc)
        print(f"ERROR: {exc}\n  partial results are written; continue with --resume --out {args.out}", flush=True)
        time.sleep(1.0)
    except KeyboardInterrupt:
        error = "interrupted"
        print(f"\ninterrupted: partial results are written; continue with --resume --out {args.out}", flush=True)
    finally:
        wall = time.monotonic() - t0
        link.close()
        if mock is not None:
            mock.close()
    for seq, r in results.items():
        if seq in rows:
            rows[seq]["res"] = r
    info = {"wall_s": round(wall, 2), "send": vars(client.stats), "start": client.start_info, "error": error, "first_seq": first_seq,
            "device_lines": len(device_lines), "log_tail": link.log_lines[-50:]}
    _write_device_lines(args.out, device_lines, link.log_lines)
    return [rows[s] for s in sorted(rows)], info


def _write_device_lines(out: Path, lines: list[dict], log: list[str]) -> None:
    with open(out / "device_lines.jsonl", "w", encoding="utf-8") as f:
        for d in lines:
            f.write(json.dumps(d) + "\n")
    (out / "device_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def run_host(args, src: hf.Source) -> tuple[list[dict], dict]:
    from hil_twin import TwinDevice

    twin = TwinDevice(src.geometry.focal_scale if args.geometry == "roi" else args.device_focal, parse_overrides(args.config_set),
                      gaze_every_n=args.gaze_every_n)
    rows = []
    t0 = time.monotonic()
    for i, payload, frame in Producer(src, args.codec, args.jpeg_quality, not args.jpeg_420):
        m = src.metas[i]
        row = meta_row(i, m)
        row["img_crc_host"] = f"{hp.crc32(frame.tobytes()):08x}"
        row["payload_bytes"] = len(payload)
        r = twin(frame, {"seq": i, "t": round(m.t * 1e6) * 1e-6, "first": int(i == 0)})
        row["res"] = {"hil": "r", "seq": i, "t": round(m.t, 3), **r}
        rows.append(row)
        if (i + 1) % 200 == 0 or i == len(src) - 1:
            print(f"  {i + 1}/{len(src)} frames, {(i + 1) / (time.monotonic() - t0):.1f} fps", flush=True)
    return rows, {"wall_s": round(time.monotonic() - t0, 2), "twin_focal_scale": twin.back.focal_scale}


def parse_overrides(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = float(v)
    return out


# ------------------------------------------------------------------------------------- outputs + summary
def finish_rows(rows: list[dict]) -> None:
    """Per-frame derived values: gaze error, landmark error against the reference landmarks."""
    for row in rows:
        r = row.get("res")
        teacher = row.pop("_teacher", None)
        if not r:
            continue
        gv = r.get("gv")
        if gv and "label_v" in row:
            row["err_deg"] = round(ang_err(gv, row["label_v"]), 4)
        if r.get("lm") and teacher is not None:
            lm = hp.decode_landmarks(r["lm"])
            d = np.linalg.norm((lm[:, :2] - teacher[:, :2]) * (hp.W, hp.H), axis=1)
            row["lm_px"] = round(float(d.mean()), 3)
            row["lm_eye_px"] = round(float(d[EYE_IDX].mean()), 3)


def write_outputs(out: Path, rows: list[dict]) -> None:
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    with open(out / "events.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            for e in (row.get("res") or {}).get("evt", []):
                f.write(json.dumps({"seq": row["seq"], "type": e[0], "t": e[1], "t_start": e[2], "tier": e[3], "audible": e[4],
                                    "detail": e[5] if len(e) > 5 else ""}) + "\n")
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CSV_FIELDS)
        w.writeheader()
        for row in rows:
            r = row.get("res") or {}
            gv = r.get("gv")
            gy, gp = angles(gv) if gv else (None, None)
            ms = r.get("ms", {})
            lab = row.get("label", [None, None])
            head = r.get("head") or [None] * 3
            w.writerow({"seq": row["seq"], "t": row["t"], "frame_id": row.get("frame_id"), "face": r.get("face"), "pres": r.get("pres"),
                        "trk": r.get("trk"), "det": r.get("det"), "q": r.get("q"), "gaze_ran": r.get("gaze_ran"),
                        "gv_yaw": None if gy is None else round(gy, 3), "gv_pitch": None if gp is None else round(gp, 3),
                        "g_yaw": (r.get("g") or [None, None])[0], "g_pitch": (r.get("g") or [None, None])[1],
                        "label_yaw": lab[0], "label_pitch": lab[1], "err_deg": row.get("err_deg"),
                        "head_yaw": head[0], "head_pitch": head[1], "head_roll": head[2],
                        "rel_yaw": (r.get("rel") or [None, None])[0], "rel_pitch": (r.get("rel") or [None, None])[1],
                        "zone": r.get("zone"), "cal": r.get("cal"), "calp": r.get("calp"), "open": r.get("open"), "closed": r.get("closed"),
                        "perclos": r.get("perclos"), "sound": r.get("sound"), "events": "|".join(r.get("ev", [])),
                        "luma": r.get("luma"), "sharp": r.get("sharp"), "ms_crop": ms.get("crop"), "ms_face": ms.get("face"),
                        "ms_eye": ms.get("eye"), "ms_det": ms.get("det"), "ms_gaze": ms.get("gaze"), "ms_core": ms.get("core"),
                        "ms_rx": ms.get("rx"), "ms_dec": ms.get("dec"), "img_crc": (row.get("ack") or {}).get("img_crc"),
                        "img_crc_host": row.get("img_crc_host")})


def dataset_hours(ts: list[float]) -> float:
    if len(ts) < 2:
        return 0.0
    return float(np.clip(np.diff(ts), 0.0, 0.5).sum()) / 3600.0   # lbw_replay_eval.py: gaps count at most 0.5 s


def summarize(rows: list[dict], label_glance_s: float = 2.0) -> dict:
    from dms.calibration import histogram_mode
    from dms.config import DmsConfig
    from dms.util import reference_rotation
    from dms.zones import ZoneMap, driver_frame_sign

    res = [r for r in rows if r.get("res")]
    s: dict = {"frames": len(rows), "results": len(res), "missing_results": [r["seq"] for r in rows if not r.get("res")][:50]}
    if not res:
        return s
    R = [r["res"] for r in res]
    ts = [r["t"] for r in res]
    hours = dataset_hours(ts)
    s["dataset_s"] = round(ts[-1] - ts[0], 2)
    s["dataset_hours_covered"] = round(hours, 4)
    s["face_share"] = round(float(np.mean([x.get("face", 0) for x in R])), 4)
    s["tracked_share"] = round(float(np.mean([x.get("trk", 0) for x in R])), 4)
    s["detector_frames"] = int(sum(x.get("det", 0) for x in R))
    s["quality_share"] = {k: round(v / len(R), 4) for k, v in Counter(x.get("q") for x in R).items()}
    s["presence"] = stats([x.get("pres") for x in R if x.get("face")])
    crc_rows = [r for r in res if (r.get("ack") or {}).get("img_crc")]
    if crc_rows:
        s["decoded_frame_crc_mismatch"] = int(sum(r["ack"]["img_crc"] != r["img_crc_host"] for r in crc_rows))
    # timings (device)
    ms_keys = ("det", "crop", "face", "eye", "gaze", "core", "rx", "dec")
    s["device_ms_mean"] = {k: round(float(np.mean([x.get("ms", {}).get(k) or 0.0 for x in R])), 2) for k in ms_keys}
    s["detector_ms_when_run"] = stats([x["ms"]["det"] for x in R if x.get("det") and x.get("ms")], 1)
    # gaze against the label
    lab = [(r["res"]["gv"], r["label_v"]) for r in res if r["res"].get("gv") and r.get("label_v")]
    if lab:
        P = np.array([angles(p) for p, _ in lab])
        T = np.array([angles(t) for _, t in lab])
        raw = [ang_err(p, t) for p, t in lab]
        off = np.median(P - T, axis=0)
        cal = [ang_err(vec(*(p - off)), vec(*t)) for p, t in zip(P, T)]
        s["gaze_vs_label"] = {"frames": len(lab), "raw_deg": stats(raw), "after_offset_deg": stats(cal),
                              "offset_yaw_pitch_deg": [round(float(off[0]), 3), round(float(off[1]), 3)],
                              "bias_yaw_pitch_deg": [round(float(np.mean(P[:, 0] - T[:, 0])), 3), round(float(np.mean(P[:, 1] - T[:, 1])), 3)]}
        eng = [(r["res"]["g"], r["label"]) for r in res if r.get("label") and r["res"].get("g") and r["res"]["g"][0] is not None]
        if eng:
            E = np.array([e for e, _ in eng], dtype=float)
            L = np.array([l for _, l in eng], dtype=float)
            eo = np.median(E - L, axis=0)
            s["engine_gaze_vs_label"] = {"frames": len(eng), "raw_deg": stats([ang_err(vec(*e), vec(*l)) for e, l in zip(E, L)]),
                                         "after_offset_deg": stats([ang_err(vec(*(e - eo)), vec(*l)) for e, l in zip(E, L)])}
    lm = [r["lm_px"] for r in res if "lm_px" in r]
    if lm:
        s["landmarks_vs_reference_px"] = {"all": stats(lm), "eye_region": stats([r["lm_eye_px"] for r in res if "lm_eye_px" in r]),
                                          "reference": "MediaPipe single-pass landmarks of the dataset frame, in the device frame"}
    # calibration
    t0 = ts[0]
    cal_t = next((e[1] - t0 for x in R for e in x.get("evt", []) if e[0] == "CALIBRATED"), None)
    face_t = next((x["t"] - t0 for x in R if x.get("face")), None)
    s["calibration"] = {"time_to_calibrated_s": None if cal_t is None else round(cal_t, 2),
                        "first_face_s": None if face_t is None else round(face_t, 2),
                        "calibrated_after_face_s": None if cal_t is None or face_t is None else round(cal_t - face_t, 2),
                        "final": R[-1].get("cal"),
                        "final_progress": R[-1].get("calp"), "share_calibrated": round(float(np.mean([x.get("cal") == "CALIBRATED" for x in R])), 4),
                        "recentred": int(sum(e[0] == "RECENTRED" for x in R for e in x.get("evt", [])))}
    # events / alerts
    evs = [(r, e) for r in res for e in r["res"].get("evt", [])]
    s["events"] = dict(Counter(e[0] for _, e in evs))
    aud = [(r, e) for r, e in evs if e[4]]
    s["audible"] = dict(Counter(e[0] for _, e in aud))
    s["audible_per_hour"] = round(len(aud) / hours, 3) if hours > 0 else None
    s["audible_per_hour_by_type"] = {k: round(v / hours, 3) for k, v in s["audible"].items()} if hours > 0 else None
    s["eyes_closed_share"] = round(float(np.mean([x.get("closed", 0) for x in R])), 4)
    s["sound_share"] = {k: round(v / len(R), 4) for k, v in Counter(x.get("sound") for x in R).items()}
    # distraction alerts against the labelled gaze (tools/lbw_replay_eval.py's classes)
    labelled = [r for r in res if r.get("label")]
    if labelled:
        cfg = DmsConfig()
        zm, sign = ZoneMap(cfg), driver_frame_sign(cfg)
        ly = [r["label"][0] for r in labelled]
        lp = [r["label"][1] for r in labelled]
        mode = histogram_mode(ly, lp, cfg)
        if mode is not None:
            rot = reference_rotation(vec(mode.yaw, mode.pitch)).T
            radius = next((x.get("r") for x in reversed(R) if x.get("r") is not None), None) or 10.0

            def rel(r):
                a = angles(rot @ np.asarray(r["label_v"]))
                return sign * a[0], a[1]

            def zone_of(r):
                y, p = rel(r)
                return zm.info(zm.classify(y, p, radius, 0.0, 0.0, 0.0, -1))

            alerts = []
            for r, e in aud:
                if e[0] not in DISTRACTION:
                    continue
                win = [x for x in labelled if e[2] - 1e-6 <= x["t"] <= e[1]] or [x for x in labelled if abs(x["t"] - e[1]) < 0.5]
                if not win:
                    cls, zname = "unlabelled", None
                else:
                    zs = [zone_of(x) for x in win]
                    on = sum(z.category == "on_road" for z in zs)
                    heads = [x["res"].get("hrel", [None])[0] for x in win if (x["res"].get("hrel") or [None])[0] is not None]
                    hy = float(np.median(heads)) if heads else math.nan
                    zname = Counter(z.name for z in zs).most_common(1)[0][0]
                    if math.isfinite(hy) and hy < -20.0:
                        cls = "label_uncertain"
                    elif on * 2 >= len(zs):
                        cls = "engine"
                    else:
                        cls = "true_offroad"
                alerts.append({"seq": r["seq"], "t": round(e[1], 2), "t_start": round(e[2], 2), "type": e[0], "detail": e[5] if len(e) > 5 else "",
                               "label_zone": zname, "class": cls})
            # label-derived off-road glances: consecutive labelled frames outside the on-road zones
            runs, cur = [], None
            for x in labelled:
                off = zone_of(x).category != "on_road"
                if off and cur and x["t"] - cur[1] <= 1.0:
                    cur[1] = x["t"]
                elif off:
                    cur = [x["t"], x["t"]]
                    runs.append(cur)
                else:
                    cur = None
            long_runs = [r_ for r_ in runs if r_[1] - r_[0] >= label_glance_s]
            hit = [any(a["t"] >= r_[0] - 0.5 and a["t_start"] <= r_[1] + 1.0 for a in alerts) for r_ in long_runs]
            res_t = np.array(ts)

            def calibrated_at(t: float) -> bool:
                k = int(np.clip(np.searchsorted(res_t, t), 0, len(R) - 1))
                return R[k].get("cal") == "CALIBRATED"

            missed = [{"t": [round(a, 2), round(b, 2)], "s": round(b - a, 2), "calibrated": calibrated_at(a)}
                      for (a, b), h in zip(long_runs, hit) if not h]
            s["distraction_alerts"] = {"count": len(alerts), "classes": dict(Counter(a["class"] for a in alerts)),
                                       "engine_errors_per_hour": round(sum(a["class"] == "engine" for a in alerts) / hours, 3) if hours > 0 else None,
                                       "alerts": alerts}
            s["label_offroad_glances"] = {"min_s": label_glance_s, "count": len(long_runs), "alerted": int(sum(hit)),
                                          "not_alerted_while_calibrated": int(sum(m["calibrated"] for m in missed)),
                                          "not_alerted_before_calibration": int(sum(not m["calibrated"] for m in missed)),
                                          "not_alerted": missed[:100],
                                          "note": "runs of labelled gaze outside the on-road zones (label-mode centre); approximate: LBW is "
                                                  "5 Hz with gaps, and the engine's budget (no speed source: 3 s) is longer than min_s"}
    s["event_list"] = [{"seq": r["seq"], "type": e[0], "t": round(e[1], 2), "tier": e[3], "audible": e[4], "detail": e[5] if len(e) > 5 else ""}
                       for r, e in evs if e[0] not in ("GLANCE",)][:500]
    return s


# ------------------------------------------------------------------------------------- parity
def load_results(path: Path) -> list[dict]:
    p = path / "results.jsonl" if path.is_dir() else path
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compare(a_path: Path, b_path: Path) -> dict:
    A = {r["seq"]: r for r in load_results(a_path) if r.get("res")}
    B = {r["seq"]: r for r in load_results(b_path) if r.get("res")}
    common = sorted(set(A) & set(B))
    rep: dict = {"a": str(a_path), "b": str(b_path), "frames_a": len(A), "frames_b": len(B), "common": len(common)}
    if not common:
        return rep
    crc_same = [A[s].get("img_crc_host") == B[s].get("img_crc_host") for s in common]
    rep["same_input_frames"] = round(float(np.mean(crc_same)), 4)
    dev_crc = [s for s in common if (A[s].get("ack") or {}).get("img_crc")]
    if dev_crc:
        rep["device_decode_matches_host_frame"] = round(float(np.mean([A[s]["ack"]["img_crc"] == B[s]["img_crc_host"] for s in dev_crc])), 4)
    face = [(A[s]["res"].get("face", 0), B[s]["res"].get("face", 0)) for s in common]
    rep["face_agreement"] = round(float(np.mean([a == b for a, b in face])), 4)
    rep["face_only_in_a"] = int(sum(a and not b for a, b in face))
    rep["face_only_in_b"] = int(sum(b and not a for a, b in face))
    lm_d, eye_d, gv_d, g_d, op_d, pres_d, cp_d, lm_same = [], [], [], [], [], [], [], []
    bhv_ran, bhv_margin_d, bhv_fired = [], [], [0, 0]
    for s in common:
        ra, rb = A[s]["res"], B[s]["res"]
        if ra.get("face") and rb.get("face"):
            pres_d.append(abs(ra["pres"] - rb["pres"]))
            if ra.get("lm") and rb.get("lm"):
                la, lb = hp.decode_landmarks(ra["lm"]), hp.decode_landmarks(rb["lm"])
                d = np.linalg.norm((la[:, :2] - lb[:, :2]) * (hp.W, hp.H), axis=1)
                lm_d.append(float(d.mean()))
                eye_d.append(float(d[EYE_IDX].mean()))
                lm_same.append(bool(ra["lm"] == rb["lm"]))
            for pa, pb in zip(ra.get("cp") or [], rb.get("cp") or []):
                if pa is not None and pb is not None:
                    cp_d.append(abs(pa - pb))
        ba, bb = ra.get("bhv"), rb.get("bhv")
        if ba and bb:
            bhv_ran.append(ba[0] == bb[0])
            if ba[0] and bb[0]:
                bhv_margin_d.append(abs(ba[1] - bb[1]))
            bhv_fired[0] += int(ba[2])
            bhv_fired[1] += int(bb[2])
        if ra.get("gv") and rb.get("gv"):
            gv_d.append(ang_err(ra["gv"], rb["gv"]))
        if ra.get("g") and rb.get("g") and None not in ra["g"] and None not in rb["g"]:
            g_d.append(ang_err(vec(*ra["g"]), vec(*rb["g"])))
        if ra.get("open") is not None and rb.get("open") is not None:
            op_d.append(abs(ra["open"] - rb["open"]))
    rep["presence_abs_diff"] = stats(pres_d, 4)
    rep["landmark_px_diff"] = {"all": stats(lm_d), "eye_region": stats(eye_d)}
    rep["network_gaze_deg_diff"] = stats(gv_d)
    rep["engine_gaze_deg_diff"] = stats(g_d)
    rep["openness_abs_diff"] = stats(op_d, 4)
    rep["landmarks_identical_frames"] = round(float(np.mean(lm_same)), 4) if lm_same else None
    rep["closed_p_abs_diff"] = stats(cp_d, 4)
    rep["behavior"] = {"runs_same_frames": round(float(np.mean(bhv_ran)), 4) if bhv_ran else None,
                       "margin_abs_diff": stats(bhv_margin_d), "fired_a": bhv_fired[0], "fired_b": bhv_fired[1]}
    for key in ("closed", "zone", "cal", "sound", "q"):
        rep[f"{key}_agreement"] = round(float(np.mean([A[s]["res"].get(key) == B[s]["res"].get(key) for s in common])), 4)
    ev_a = Counter((e[0], s) for s in common for e in A[s]["res"].get("evt", []))
    ev_b = Counter((e[0], s) for s in common for e in B[s]["res"].get("evt", []))
    rep["events_a"] = dict(Counter(k[0] for k in ev_a.elements()))
    rep["events_b"] = dict(Counter(k[0] for k in ev_b.elements()))
    rep["events_same_frame"] = int(sum((ev_a & ev_b).values()))
    first_div = next((s for s in common if A[s]["res"].get("ev") != B[s]["res"].get("ev")), None)
    rep["first_event_divergence_seq"] = first_div
    ca = next((e[1] for s in common for e in A[s]["res"].get("evt", []) if e[0] == "CALIBRATED"), None)
    cb = next((e[1] for s in common for e in B[s]["res"].get("evt", []) if e[0] == "CALIBRATED"), None)
    rep["calibrated_at"] = {"a": ca, "b": cb}
    errs_a = [A[s]["err_deg"] for s in common if "err_deg" in A[s] and "err_deg" in B[s]]
    errs_b = [B[s]["err_deg"] for s in common if "err_deg" in A[s] and "err_deg" in B[s]]
    rep["gaze_err_vs_label_deg"] = {"a": stats(errs_a), "b": stats(errs_b)}
    return rep


# ------------------------------------------------------------------------------------- main
def open_serial(port: str):
    try:
        import serial
    except ImportError as exc:
        raise SystemExit("pyserial is missing: use the Windows dashpal-win venv Python (pip install pyserial)") from exc
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200       # ignored by USB-serial-JTAG
    ser.timeout = 0.05
    ser.write_timeout = 30
    ser.dtr = False             # DTR / RTS low: opening the port never resets the chip
    ser.rts = False
    ser.open()
    if hasattr(ser, "set_buffer_size"):
        ser.set_buffer_size(rx_size=1 << 20, tx_size=1 << 20)   # Windows: room for the result lines
    return ser


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="lbw:<session> | an LBW session directory | a video file | an image folder")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--port", help="the board's serial port (COM3, /dev/ttyACM0)")
    mode.add_argument("--host", action="store_true", help="the host twin instead of the board (Linux / WSL)")
    mode.add_argument("--dry-run", action="store_true", help="the protocol against the Python mock device")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="parity report of two runs (dirs or results.jsonl)")
    mode.add_argument("--summarize", type=Path, metavar="RUN", help="recompute summary.json of a run directory")
    ap.add_argument("--twin", action="store_true", help="--dry-run: the mock device computes with the host twin (Linux)")
    ap.add_argument("--faults", default="", help="--dry-run fault injection, e.g. drop_bytes=0.05,corrupt=0.05,lose_ack=0.02,ring_bytes=4096")
    ap.add_argument("--out", type=Path, help="output directory (default artifacts/hil/<source>_<mode>)")
    ap.add_argument("--codec", choices=hp.CODECS, default="zlib", help="zlib: lossless, ~90-120 KB a frame (default); raw: 614 KB; jpeg: lossy")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--jpeg-420", action="store_true", help="4:2:0 chroma instead of 4:4:4")
    ap.add_argument("--geometry", choices=("focal", "roi", "fit"), default=None, help="hil_frames.py (LBW default focal, video fit)")
    ap.add_argument("--device-focal", type=float, default=hf.DEVICE_FOCAL, help="the device's front_end.focal_scale")
    ap.add_argument("--src-focal", type=float, default=hf.DEVICE_FOCAL, help="video / images: the source camera's fx / width")
    ap.add_argument("--roi-px", type=float, default=270.0)
    ap.add_argument("--fps", type=float, default=None, help="images: frame rate (default 5); video: override")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1, help="every Nth frame (LBW is already 5 Hz, about the device's rate)")
    ap.add_argument("--t-start", type=float, default=None)
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--chunk", type=int, default=0, help="stop-and-wait chunk bytes from the start (0: whole frames; automatic after losses)")
    ap.add_argument("--ack-timeout", type=float, default=20.0)
    ap.add_argument("--settle", type=float, default=20.0, help="seconds to wait for the last result lines")
    ap.add_argument("--resume", action="store_true", help="continue an active replay at the device's next_seq")
    ap.add_argument("--keep-active", action="store_true", help="do not send 'hil stop' at the end")
    ap.add_argument("--mute", action="store_true", help="'mute' (shadow mode: buzzer silent) during the replay, 'unmute' after")
    ap.add_argument("--config-set", action="append", default=[], metavar="KEY=VALUE", help="--host: engine overrides (the device's config.json)")
    ap.add_argument("--gaze-every-n", type=int, default=2,
                    help="--host / --twin: the gaze network on every Nth frame (the device's device.gaze_every_n, default 2)")
    ap.add_argument("--label-glance-s", type=float, default=2.0)
    ap.add_argument("--echo-log", action="store_true", help="print the device's log lines")
    args = ap.parse_args(argv)

    if args.compare:
        rep = compare(*args.compare)
        print(json.dumps(rep, indent=1))
        out = args.out or (args.compare[0] if args.compare[0].is_dir() else args.compare[0].parent)
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "parity.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        return 0
    if args.summarize:
        rows = load_results(args.summarize)
        s = summarize(rows, args.label_glance_s)
        (args.summarize / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in s.items() if k not in ("event_list",)}, indent=1))
        return 0
    if not args.source:
        ap.error("a source is required")
    if not (args.port or args.host or args.dry_run):
        ap.error("choose --port, --host or --dry-run")
    kw = dict(device_focal=args.device_focal, roi_px=args.roi_px, start=args.start, count=args.count, stride=args.stride,
              t_start=args.t_start, t_end=args.t_end, src_focal=args.src_focal)
    if args.fps:
        kw["fps"] = args.fps
    src = hf.open_source(args.source, args.geometry, **kw)
    args.geometry = src.geometry.mode
    mode_name = "device" if args.port else "host" if args.host else "dryrun"
    args.out = args.out or ROOT / "artifacts" / "hil" / f"{src.name}_{mode_name}"
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{src.kind} {src.name}: {len(src)} frames, t {src.metas[0].t:.2f}-{src.metas[-1].t:.2f} s, geometry {src.geometry.as_dict()}", flush=True)
    if abs(src.geometry.focal_scale - args.device_focal) > 0.005:
        print(f"note: the canvas focal scale is {src.geometry.focal_scale:.4f}, the device's {args.device_focal:.4f} "
              f"(device: 'set front_end.focal_scale {src.geometry.focal_scale:.4f}' + reboot to match)", flush=True)
    if args.port:
        rows, info = run_link(args, src, open_serial(args.port))
    elif args.dry_run:
        dev_end, host_end = hp.pipe_pair()
        faults = hp.Faults(**{k: (int(v) if k in ("ring_bytes", "seed") else float(v))
                              for k, v in (kv.split("=") for kv in args.faults.split(",") if kv)})
        proc = hp.fake_processor
        if args.twin:
            from hil_twin import TwinDevice
            proc = TwinDevice(src.geometry.focal_scale if args.geometry == "roi" else args.device_focal, parse_overrides(args.config_set),
                      gaze_every_n=args.gaze_every_n)
        mock = hp.MockDevice(dev_end, proc, faults)
        rows, info = run_link(args, src, host_end, mock)
        info["mock"] = {"engine_resets": mock.engine_resets, **mock.stats}
    else:
        rows, info = run_host(args, src)
    finish_rows(rows)
    write_outputs(args.out, rows)
    s = summarize(rows, args.label_glance_s)
    s["run"] = {"mode": mode_name, "source": args.source, "codec": args.codec, "geometry": src.geometry.as_dict(), "source_info": src.info,
                "stride": args.stride, **{k: v for k, v in info.items() if k != "log_tail"}}
    if s.get("results"):
        s["run"]["frames_per_wall_s"] = round(s["results"] / max(1e-9, info["wall_s"]), 3)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1, default=str) + "\n", encoding="utf-8")
    brief = {k: v for k, v in s.items() if k not in ("event_list", "distraction_alerts", "missing_results")}
    if "distraction_alerts" in s:
        brief["distraction_alerts"] = {k: v for k, v in s["distraction_alerts"].items() if k != "alerts"}
    print(json.dumps(brief, indent=1, default=str))
    print(f"-> {args.out}")
    return 0 if s.get("results") == s.get("frames") else 2


if __name__ == "__main__":
    raise SystemExit(main())
