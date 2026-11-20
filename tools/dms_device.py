#!/usr/bin/env python3
"""Talk to the XIAO ESP32S3 Sense dashcam over its USB cable - the replacement for a microSD card.
Settings, trip logs and event clips live on the board's own flash; this tool edits
the settings and downloads the logs and clips through the board's USB serial console
(firmware/xiao_esp32s3_sense/main/console_fs.h).  Needs pyserial (`pip install pyserial`).

    python tools/dms_device.py config                       # show the stored config.json
    python tools/dms_device.py set driver_side RHD          # change one setting ...
    python tools/dms_device.py set distraction.buffer_highway_s 3.2
    python tools/dms_device.py unset driver_side            # ... or go back to its default
    python tools/dms_device.py push-config my_config.json   # replace the whole file
    python tools/dms_device.py defaults                     # delete config.json (all defaults)
    python tools/dms_device.py reboot                       # apply the settings now
    python tools/dms_device.py ls dms                       # list trips / files
    python tools/dms_device.py pull                         # download every trip and clip -> ./dms_download/
    python tools/dms_device.py pull dms/trip_0012 --dest ~/drives
    python tools/dms_device.py rm dms/trip_0003             # free space (the current trip is protected)
    python tools/dms_device.py stats                        # memory, storage, buzzer pin, mute state
    python tools/dms_device.py beep                         # sound every buzzer sound once (buzzer wiring check)
    python tools/dms_device.py ble                          # Bluetooth: state, phones, routing target, link counters
    python tools/dms_device.py ble pair                     # open the pairing window (120 s) for a new phone
    python tools/dms_device.py ble unpair                   # forget every phone (each must set up again), then pairing opens
    python tools/dms_device.py ble off                      # Bluetooth off / on (device.ble; after `reboot`)
    python tools/dms_device.py monitor                      # print the live per-frame / event lines
    python tools/dms_device.py view                         # live camera window: the gaze demo's driver screen
    python tools/dms_device.py view --engineering           # ... landmarks, face box and the pipeline's numbers instead
    python tools/dms_device.py view --preview               # camera only, fast (monitoring pauses): aim the mount

The port is found automatically (Espressif USB VID 0x303A); pass --port COM7 / /dev/ttyACM0 to pick
one.  Opening the port does not reset the board.  Settings take effect at the next boot (`reboot`).
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import zlib
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 3072                      # console_fs.h CONSOLE_FS_CHUNK
PUT_MAX = 64 * 1024               # console_fs.h CONSOLE_FS_PUT_MAX
ESPRESSIF_VID = 0x303A
DEVICE_KEYS = {"gaze_every_n", "redetect_every_n", "overheat_c", "overheat_clear_c", "clips", "clip_pre_s",
               "clip_post_s", "clip_quality", "clip_fps", "log_features", "serial_frames", "buzzer_gpio", "buzzer_active_low", "buzzer_type",
               "alert_sounds", "behavior", "behavior_margin_q", "ble", "ble_ack_ms"}
ALIASES = {"driver_side": "vehicle.driver_side", "sensitivity": "vehicle.sensitivity", "tz_offset_min": "vehicle.tz_offset_min",
           "units": "vehicle.units", "camera_mirrored": "vehicle.camera_mirrored", "shadow_mode": "alerts.shadow_mode"}


class DeviceError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------- transports
class SerialTransport:
    """The board's USB-Serial-JTAG port.  DTR / RTS stay low so opening it never resets the chip."""

    def __init__(self, port: str | None):
        try:
            import serial  # noqa: PLC0415
            from serial.tools import list_ports  # noqa: PLC0415
        except ImportError as exc:
            raise SystemExit("pyserial is missing: pip install pyserial") from exc
        if not port:
            found = [p.device for p in list_ports.comports() if p.vid == ESPRESSIF_VID]
            if not found:
                raise SystemExit("no ESP32-S3 USB port found: plug the board in, or pass --port")
            if len(found) > 1:
                raise SystemExit(f"several ESP32 ports ({', '.join(found)}): pick one with --port")
            port = found[0]
        self.port = port
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = 115200
        self.ser.timeout = 0.2
        self.ser.dtr = False
        self.ser.rts = False
        try:
            self.ser.open()
        except serial.SerialException as exc:
            if "denied" in str(exc) or "busy" in str(exc).lower():
                raise SystemExit(f"{port} is in use by another program: close the browser flasher tab (webflash, Web Serial), "
                                 "a serial monitor (idf.py monitor, PuTTY, Arduino) or another dms_device.py, then try again") from exc
            raise
        self.buf = b""

    def write_line(self, line: str) -> None:
        self.ser.write(line.encode("ascii") + b"\n")
        self.ser.flush()

    def read_line(self, timeout: float) -> str | None:
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            if time.monotonic() > deadline:
                return None
            self.buf += self.ser.read(self.ser.in_waiting or 1)
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8", "replace").rstrip("\r")

    def close(self) -> None:
        self.ser.close()


class PipeTransport:
    """A local program speaking the same protocol on stdin / stdout (firmware/host/console_host)."""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def write_line(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_line(self, timeout: float) -> str | None:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        return line.rstrip("\n") if line else None

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)
        if self.proc.stdout:
            self.proc.stdout.close()


# ---------------------------------------------------------------------------------- protocol
class Device:
    def __init__(self, transport, timeout: float = 20.0):
        self.t = transport
        self.timeout = timeout

    def request(self, line: str, key: str, timeout: float | None = None) -> dict:
        """Send one command line; return the first JSON reply carrying `key` (other lines - the
        per-frame output, log lines - are skipped).  An error reply for this command raises."""
        cmd = line.split(" ", 1)[0]
        self.t.write_line(line)
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeviceError(f"no reply to {cmd!r} (is the firmware running? is another program using the port?)")
            text = self.t.read_line(remaining)
            if text is None:
                continue
            text = text.strip()
            if not text.startswith("{"):
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "error" in obj and (obj.get("cmd") == cmd or ("line" in obj and "cmd" not in obj)):
                raise DeviceError(f"{cmd}: {obj['error']}")
            if key in obj:
                return obj

    # files
    def ls(self, path: str = "") -> dict:
        return self.request(f"ls {path}".strip(), "ls")

    def get(self, path: str, retries: int = 4) -> bytes:
        out = bytearray()
        size = None
        while size is None or len(out) < size:
            for attempt in range(retries):
                try:
                    r = self.request(f"get {path} {len(out)} {CHUNK}", "get")
                    data = base64.b64decode(r["b64"])
                    if r["off"] != len(out) or len(data) != r["n"] or f"{zlib.crc32(data):08x}" != r["crc"]:
                        raise DeviceError("chunk check failed")
                    break
                except (DeviceError, ValueError, KeyError) as exc:
                    if attempt == retries - 1 or "no such" in str(exc) or "directory" in str(exc):
                        raise
            size = r["size"]
            if not data and len(out) < size:
                raise DeviceError(f"{path}: file shrank while reading")
            out += data
        return bytes(out)

    def put(self, path: str, data: bytes) -> dict:
        if len(data) > PUT_MAX:
            raise DeviceError(f"{path}: {len(data)} bytes (the limit is {PUT_MAX})")
        self.request(f"put {path} {len(data)} {zlib.crc32(data):08x}", "put")
        for off in range(0, len(data), CHUNK):
            chunk = data[off:off + CHUNK]
            r = self.request(f"pd {off} {base64.b64encode(chunk).decode('ascii')}", "pd")
            if r["n"] != len(chunk):
                raise DeviceError("upload chunk rejected")
        return self.request("pend", "put")

    def rm(self, path: str) -> dict:
        return self.request(f"rm {path}", "rm")

    def walk(self, path: str = "") -> list[tuple[str, int]]:
        files = []
        for e in self.ls(path)["entries"]:
            child = f"{path}/{e['name']}" if path else e["name"]
            if e.get("dir"):
                files += self.walk(child)
            else:
                files.append((child, int(e["size"])))
        return files

    # settings
    def config(self) -> dict:
        return self.request("config", "config")["config"]

    def set(self, key: str, value: str) -> dict:
        return self.request(f"set {key} {value}", "set")

    def unset(self, key: str) -> dict:
        return self.request(f"unset {key}", "unset")

    def defaults(self) -> dict:
        return self.request("defaults", "defaults")

    def reboot(self) -> dict:
        return self.request("reboot", "ok")


def check_config(data: dict) -> list[str]:
    """Problems the device would report at boot, found here first (engine keys against dms/config.py)."""
    problems = []
    if not isinstance(data, dict):
        return ["config.json must be a JSON object"]
    engine = {}
    for k, v in data.items():
        if k == "device":
            if not isinstance(v, dict):
                problems.append("'device' must be an object")
                continue
            problems += [f"unknown device key: device.{dk}" for dk in v if dk not in DEVICE_KEYS]
        elif k.startswith("device."):
            if k[7:] not in DEVICE_KEYS:
                problems.append(f"unknown device key: {k}")
        else:
            engine[ALIASES.get(k, k)] = v
    try:
        sys.path.insert(0, str(ROOT))
        from dms.config import DmsConfig  # noqa: PLC0415
    except ImportError:
        return problems
    try:
        cfg = DmsConfig()
        cfg.update(engine)
        cfg.validate()
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(f"engine settings: {exc}")
    return problems


# ---------------------------------------------------------------------------------- commands
# ---------------------------------------------------------------------------------- live viewer
STREAM_KEEPALIVE_S = 3.0          # the board stops streaming 10 s after the last command
LEFT_IRIS, RIGHT_IRIS = 468, 473  # MediaPipe 478: the two iris centres


def decode_frame(line: str):
    """One {"frame":...} line -> (BGR image, its "frame" header dict), or None if cut / corrupt."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    try:
        msg = json.loads(line)
        jpeg = base64.b64decode(msg["jpeg"])
    except (ValueError, KeyError):
        return None
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return (img, msg["frame"], jpeg) if img is not None else None


def landmarks_norm(ov: dict):
    """The frame's 478 landmarks as (478, 2) floats in 0..1 of the picture."""
    import numpy as np  # noqa: PLC0415
    raw = base64.b64decode(ov["lm"])
    return np.frombuffer(raw, dtype="<u2").reshape(-1, 2).astype(np.float32) / 65535.0


def landmarks_px(ov: dict, w: int, h: int):
    import numpy as np  # noqa: PLC0415
    return landmarks_norm(ov) * np.array([w, h], dtype=np.float32)


def draw_overlay(img, head: dict, show_landmarks: bool, stream_fps: float) -> None:
    import math  # noqa: PLC0415

    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    h, w = img.shape[:2]
    ov = head.get("ov")
    lines = [f"{head.get('mode', '?')}  frame {head.get('seq')}  t {head.get('t', 0):.1f} s  "
             f"{head.get('w')}x{head.get('h')}  {head.get('bytes', 0) / 1024:.0f} KB  view {stream_fps:.1f} fps"]
    if ov:
        g, hd = ov.get("gaze") or [None, None], ov.get("head") or [None, None, None]
        fmt = lambda v: "-" if v is None else f"{v:+.1f}"  # noqa: E731
        lines += [f"face {'yes' if ov.get('face') else 'no'} ({ov.get('presence', 0):.2f})  {ov.get('q', '')}  "
                  f"pipeline {ov.get('fps') or 0:.2f} fps, {ov.get('frame_ms') or 0:.0f} ms/frame",
                  f"gaze yaw {fmt(g[0])} pitch {fmt(g[1])}   head yaw {fmt(hd[0])} pitch {fmt(hd[1])} roll {fmt(hd[2])}",
                  f"eyes {'CLOSED' if ov.get('closed') else 'open'} ({ov.get('open') if ov.get('open') is not None else '-'})"
                  f"   zone {ov.get('zone') or '-'}   calibration {ov.get('cal', '')} {100 * (ov.get('cal_progress') or 0):.0f}%"
                  f"   sound {ov.get('sound', '')}"]
        if ov.get("lm"):
            pts = landmarks_px(ov, w, h)
            face = pts[:468]
            (x0, y0), (x1, y1) = face.min(0), face.max(0)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 200, 0), 1)
            if show_landmarks:
                for x, y in face:
                    cv2.circle(img, (int(x), int(y)), 1, (0, 220, 0), -1, cv2.LINE_AA)
            eye_col = (0, 0, 255) if ov.get("closed") else (0, 255, 255)
            for i in (LEFT_IRIS, RIGHT_IRIS):
                cv2.circle(img, (int(pts[i][0]), int(pts[i][1])), 3, eye_col, -1, cv2.LINE_AA)
            if g[0] is not None and g[1] is not None:
                yaw, pitch = math.radians(g[0]), math.radians(g[1])
                mid = (pts[LEFT_IRIS] + pts[RIGHT_IRIS]) / 2.0
                length = 0.8 * (x1 - x0)          # camera frame: + yaw = image right, + pitch = up
                tip = mid + length * np.array([math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
                cv2.arrowedLine(img, (int(mid[0]), int(mid[1])), (int(tip[0]), int(tip[1])), (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.15)
                cv2.circle(img, (int(mid[0]), int(mid[1])), 3, (0, 0, 255), -1, cv2.LINE_AA)
    elif head.get("mode") == "preview":
        lines.append("PREVIEW: camera only - monitoring is paused while this window is open")
    band = img[: 8 + 18 * len(lines)]
    band[:] = (band * 0.45).astype(band.dtype)          # darken behind the text
    y = 18
    for text in lines:
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18


def engine_config(dev: Device):
    """The board's engine settings (dms.config.DmsConfig with its config.json applied): the zone
    table and install settings the driver screen draws with.  Defaults when they cannot be read."""
    sys.path.insert(0, str(ROOT))
    from dms.config import DmsConfig  # noqa: PLC0415
    try:
        stored = dev.request("config", "config", timeout=5.0)["config"]
    except DeviceError as exc:
        print(f"note: the board's settings could not be read ({exc}); the screen uses the defaults", flush=True)
        return DmsConfig()
    engine = {ALIASES.get(k, k): v for k, v in (stored or {}).items() if k != "device" and not k.startswith("device.")}
    try:
        return DmsConfig().update(engine)
    except (KeyError, ValueError, TypeError) as exc:
        print(f"note: the board's settings do not apply here ({exc}); the screen uses the defaults", flush=True)
        return DmsConfig()


FRAME_LINE_WAIT_S = 0.5           # a camera frame waits this long for the board's {"t"} line about the same frame
PULSE_REDRAW_S = 0.05             # a critical alert pulses even while the pipeline is slow


def cmd_view(dev: Device, preview: bool, full: bool, record: Path | None, engineering: bool, mirror: bool) -> int:
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit("the viewer needs OpenCV: pip install opencv-python numpy") from exc
    import driver_screen as ds  # noqa: PLC0415
    transport = dev.t
    screen = ds.DriverScreen(engine_config(dev))
    mode = "preview" if preview else "on"
    size = "full" if full else "half"
    window = "XIAO ESP32S3 driver monitor  (q quit, e engineering view, c recalibrate, f fullscreen, p preview, l landmarks, s snapshot)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *ds.CANVAS)
    display = np.zeros((ds.CANVAS[1], ds.CANVAS[0], 3), np.uint8)
    ds.put_centered(display, "waiting for the board's first frame ...", ds.CANVAS[0] / 2, ds.CANVAS[1] / 2, 0.9, ds.GREY)
    cv2.imshow(window, display)
    out = record.open("ab") if record else None
    last_cmd, last_draw, shown, show_lm, fullscreen = 0.0, 0.0, [], True, False
    snap_n = 0
    latest = None                 # (img, head) on screen
    pending = None                # (img, head, received): a frame waiting for its {"t"} line
    seen_t: deque = deque(maxlen=32)   # board times of the {"t"} lines already applied to the screen
    last_tline = time.monotonic()  # when the last {"t"} line came (none for 5 s: the board's device.serial_frames is 0)

    def frame_key(head: dict) -> float:
        return round(float(head.get("t") or 0.0), 2)

    def render(img, head) -> None:
        nonlocal display, last_draw
        ov = head.get("ov")
        if engineering or not ov:
            stream_fps = (len(shown) - 1) / (shown[-1] - shown[0]) if len(shown) > 1 else 0.0
            display = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) if img.shape[1] < 640 else img.copy()
            draw_overlay(display, head, show_lm, stream_fps)
        else:
            lm = landmarks_norm(ov) if ov.get("face") and ov.get("lm") else None
            display = ds.compose(img, screen, lm, mirror=mirror, t_wall=time.perf_counter())
        cv2.imshow(window, display)
        last_draw = time.monotonic()

    def show_unpaired(img, head) -> None:
        """A frame whose {"t"} line did not come: its own overlay advances the screen."""
        if frame_key(head) not in seen_t:
            screen.update(ds.from_overlay(float(head.get("t") or 0.0), head["ov"]))
        show(img, head)

    def show(img, head) -> None:
        nonlocal latest, shown
        now = time.monotonic()
        shown = [t for t in shown if now - t < 5.0] + [now]
        latest = (img, head)
        render(img, head)

    print(f"streaming ({mode}, {size}); close with q.  Board lines follow:", flush=True)
    try:
        while True:
            now = time.monotonic()
            if now - last_cmd >= STREAM_KEEPALIVE_S:
                transport.write_line(f"stream {mode} {size}")
                last_cmd = now
            line = transport.read_line(0.05)
            if line is not None:
                if line.startswith('{"frame"'):
                    got = decode_frame(line)
                    if got:
                        img, head, jpeg = got
                        if out:
                            out.write(jpeg)
                        ov = head.get("ov")
                        if not ov or frame_key(head) in seen_t:
                            show(img, head)
                        elif now - last_tline > 5.0:   # no per-frame lines (device.serial_frames 0)
                            show_unpaired(img, head)
                        else:
                            if pending:
                                show_unpaired(*pending[:2])
                            pending = (img, head, now)
                elif line.startswith('{"t"'):
                    try:
                        frame_line = json.loads(line)
                    except json.JSONDecodeError:
                        frame_line = None
                    if isinstance(frame_line, dict):
                        last_tline = now
                        f = ds.from_frame_line(frame_line)
                        screen.update(f)
                        seen_t.append(round(f.t, 2))
                        if pending and frame_key(pending[1]) in seen_t:
                            show(*pending[:2])
                            pending = None
                elif line.startswith('{"event"'):
                    try:
                        screen.event(json.loads(line))
                    except (json.JSONDecodeError, AttributeError):
                        pass
                    print(line, flush=True)
                elif not line.startswith('{"ok":"stream"'):
                    print(line, flush=True)   # logs, replies (the per-frame JSON is left out)
            if pending and now - pending[2] > FRAME_LINE_WAIT_S:
                show_unpaired(*pending[:2])
                pending = None
            elif (latest and not engineering and screen.alert and screen.alert.level == ds.CRITICAL
                  and now - last_draw >= PULSE_REDRAW_S):
                render(*latest)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("p"):
                mode = "on" if mode == "preview" else "preview"
                last_cmd = 0.0
                print(f"-> {mode}", flush=True)
            elif key == ord("e"):
                engineering = not engineering
                if latest:
                    render(*latest)
            elif key == ord("l"):
                show_lm = not show_lm
            elif key == ord("c"):
                transport.write_line("calib")
                print("-> recalibrating: look at the road ahead", flush=True)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key == ord("s") and latest:
                snap_n += 1
                name = f"dms_snapshot_{time.strftime('%Y%m%d_%H%M%S')}_{snap_n}.png"
                cv2.imwrite(name, display)
                print(f"saved {name}", flush=True)
    finally:
        transport.write_line("stream off")
        cv2.destroyAllWindows()
        if out:
            out.close()
    return 0



def cmd_pull(dev: Device, paths: list[str], dest: Path) -> int:
    targets = []
    for p in paths or ["config.json", "dms"]:
        p = p.strip("/")
        entries = None
        try:
            parent, _, name = p.rpartition("/")
            listing = dev.ls(parent)["entries"]
            entries = [e for e in listing if e["name"] == name]
        except DeviceError:
            pass
        if not entries:
            print(f"skipped {p}: not on the device", file=sys.stderr)
            continue
        if entries[0].get("dir"):
            targets += dev.walk(p)
        else:
            targets.append((p, int(entries[0]["size"])))
    total = sum(s for _, s in targets)
    done = 0
    t0 = time.monotonic()
    for path, size in targets:
        local = dest / path
        if path.endswith(".mjpg") and local.is_file() and local.stat().st_size == size:
            done += size
            continue   # a finished clip, already downloaded (logs change: always fetched)
        data = dev.get(path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        done += size
        print(f"{path:48s} {len(data):>9,} B   [{done / max(total, 1):4.0%}]")
    rate = done / max(time.monotonic() - t0, 1e-3) / 1024
    print(f"{len(targets)} files, {done:,} bytes -> {dest} ({rate:.0f} KB/s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: the only Espressif USB port)")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds to wait for a reply (engine commands wait for the next frame)")
    ap.add_argument("--host-sim", help=argparse.SUPPRESS)   # tests: a firmware/host console_host command line
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config", help="print the stored config.json")
    p = sub.add_parser("set", help="set one setting (checked by the device)")
    p.add_argument("key")
    p.add_argument("value")
    p = sub.add_parser("unset", help="remove a setting (back to its default)")
    p.add_argument("key")
    sub.add_parser("defaults", help="delete config.json: every setting at its default")
    p = sub.add_parser("push-config", help="upload a whole config.json")
    p.add_argument("file", type=Path)
    p.add_argument("--force", action="store_true", help="upload even if the local check finds problems")
    p = sub.add_parser("pull-config", help="download config.json")
    p.add_argument("file", type=Path)
    p = sub.add_parser("ls", help="list a directory")
    p.add_argument("path", nargs="?", default="")
    p = sub.add_parser("pull", help="download files / directories (default: config.json and everything under dms/)")
    p.add_argument("paths", nargs="*")
    p.add_argument("--dest", type=Path, default=Path("dms_download"))
    p = sub.add_parser("get", help="download one file")
    p.add_argument("path")
    p.add_argument("dest", type=Path, nargs="?")
    p = sub.add_parser("rm", help="delete a file or an old trip directory")
    p.add_argument("path")
    sub.add_parser("beep", help="play every buzzer sound once (passive ~21 s / active ~13 s typed, ~5 s tiers): checks the buzzer wiring")
    p = sub.add_parser("ble", help="the Bluetooth link to the RoadWise app: status, or pair / unpair / on / off")
    p.add_argument("action", nargs="?", choices=("pair", "unpair", "on", "off"))
    sub.add_parser("reboot", help="restart the board (applies config changes)")
    sub.add_parser("stats", help="memory, storage, buzzer pin, mute state")
    sub.add_parser("summary", help="the current trip summary")
    sub.add_parser("log", help="replay the board's progress log since power-up (boot steps, errors, status lines)")
    p = sub.add_parser("view", help="live camera window: the gaze demo's driver screen (needs opencv-python)")
    p.add_argument("--preview", action="store_true",
                   help="camera only, as fast as USB allows; monitoring pauses while the window is open (aiming the mount)")
    p.add_argument("--half", dest="full", action="store_false",
                   help="320x240 instead of 640x480 (the default: as fast on the board while it monitors, ~24 KB a frame)")
    p.add_argument("--record", type=Path, help="also append every frame to this MJPEG file (ffplay -f mjpeg, VLC)")
    p.add_argument("--engineering", action="store_true",
                   help="start on the engineering view (landmarks, face box, status text) instead of the driver screen")
    p.add_argument("--no-mirror", dest="mirror", action="store_false", help="un-mirrored driver screen (default: mirrored, like the demo)")
    p = sub.add_parser("monitor", help="replay the progress log since power-up, then print the board's output lines live")
    p.add_argument("--events", action="store_true", help="only event lines")
    sub.add_parser("ports", help="list serial ports")
    args = ap.parse_args(argv)

    if args.cmd == "ports":
        from serial.tools import list_ports  # noqa: PLC0415
        for port in list_ports.comports():
            tag = "  <- ESP32-S3" if port.vid == ESPRESSIF_VID else ""
            print(f"{port.device:20s} {port.description}{tag}")
        return 0

    transport = PipeTransport(args.host_sim.split()) if args.host_sim else SerialTransport(args.port)
    dev = Device(transport, timeout=args.timeout)
    try:
        if args.cmd == "config":
            print(json.dumps(dev.config(), indent=2))
        elif args.cmd == "set":
            r = dev.set(args.key, args.value)
            print(f"{r['set']} = {json.dumps(r['value'])}   (takes effect after `reboot`)")
        elif args.cmd == "unset":
            r = dev.unset(args.key)
            print(f"{r['unset']}: {'removed' if r['removed'] else 'was not set'}   (takes effect after `reboot`)")
        elif args.cmd == "defaults":
            dev.defaults()
            print("config.json deleted: every setting at its default after `reboot`")
        elif args.cmd == "push-config":
            raw = args.file.read_bytes()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{args.file}: not valid JSON ({exc})") from exc
            problems = check_config(data)
            for msg in problems:
                print(f"warning: {msg}", file=sys.stderr)
            if problems and not args.force:
                raise SystemExit("not uploaded (fix the file or pass --force)")
            r = dev.put("config.json", raw)
            print(f"config.json uploaded ({r['bytes']} bytes)   (takes effect after `reboot`)")
        elif args.cmd == "pull-config":
            args.file.write_bytes(dev.get("config.json"))
            print(f"-> {args.file}")
        elif args.cmd == "ls":
            r = dev.ls(args.path)
            for e in sorted(r["entries"], key=lambda e: e["name"]):
                print(f"{e['name']}/" if e.get("dir") else f"{e['name']:40s} {e['size']:>9,} B")
            if "total" in r:
                print(f"-- flash storage: {(r['total'] - r['used']) / 1024:.0f} KB free of {r['total'] / 1024:.0f} KB")
        elif args.cmd == "pull":
            return cmd_pull(dev, args.paths, args.dest)
        elif args.cmd == "get":
            data = dev.get(args.path.strip("/"))
            dest = args.dest or Path(Path(args.path).name)
            dest.write_bytes(data)
            print(f"{args.path} -> {dest} ({len(data):,} bytes)")
        elif args.cmd == "rm":
            dev.rm(args.path.strip("/"))
            print(f"deleted {args.path}")
        elif args.cmd == "beep":
            r = dev.request("beep", "ok")
            print(f"buzzer GPIO{r['buzzer_gpio']}: {r['note']}" if r["buzzer_gpio"] >= 0 else r["note"])
        elif args.cmd == "ble":
            if not args.action:
                print(json.dumps(dev.request("ble", "ble")["ble"], indent=2))
            elif args.action in ("on", "off"):
                r = dev.request(f"ble {args.action}", "set")
                print(f"{r['set']} = {json.dumps(r['value'])}   (takes effect after `reboot`)")
            else:
                r = dev.request(f"ble {args.action}", "ok")
                if r["state"] != "running":
                    print(f"Bluetooth is {r['state']}: nothing done")
                elif args.action == "pair":
                    print(f"pairing window open for {r['window_s']} s: set up the DashPal in the RoadWise app now")
                else:
                    print(f"every phone forgotten: each phone must set up again in the RoadWise app (pairing open for {r.get('window_s', 120)} s)")
        elif args.cmd == "reboot":
            dev.reboot()
            print("rebooting")
        elif args.cmd in ("stats", "summary"):
            r = dev.request(args.cmd, args.cmd, timeout=max(args.timeout, 30.0))
            print(json.dumps(r[args.cmd], indent=2))
        elif args.cmd == "log":
            transport.write_line("log")
            deadline = time.monotonic() + args.timeout
            started = False
            while time.monotonic() < deadline:
                line = transport.read_line(1.0)
                if line is None:
                    continue
                if line.startswith('{"log_begin"'):
                    started = True
                elif line.startswith('{"log_end"'):
                    return 0
                elif started:
                    print(line, flush=True)
            raise DeviceError("no complete log reply (firmware older than 2.5?)")
        elif args.cmd == "view":
            return cmd_view(dev, args.preview, args.full, args.record, args.engineering, args.mirror)
        elif args.cmd == "monitor":
            if not args.events:
                transport.write_line("log")   # first everything since power-up, then the live lines
            while True:
                line = transport.read_line(1.0)
                if line is None or line.startswith(('{"log_begin"', '{"log_end"', '{"frame"')):
                    continue
                if not args.events or line.startswith('{"event"'):
                    print(line, flush=True)
    except DeviceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        transport.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
