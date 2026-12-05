"""Injected-face debug mode (track L item 7): still faces into the WE2's UART0 console (DPV_CONSOLE build, output_co.img), and
the comparison with the host twin.

  prepare  (WSL, .venv-models)   validation stills rendered to the device frame as the host device path renders them
                                 (tools/gaze_eval/devpath.py), turned grey (Y of BT.601 full range, U = V = 128: the board holds
                                 only the Y plane), and run through the host twin (build_we2app/libdpv_host.so + LiteRT) with the
                                 same per-still procedure the console's fstill runs:
      python tools/hw/inject_face.py prepare --n 200 --out build_hw/inject/val200.npz
  send     (Windows venv, the Grove on USB)  each still: Y in 1024-byte chunks with a CRC-32 each (fl), the whole-buffer CRC
                                 (fsum), then fstill 3 8 <lens>; the inj lines are saved as JSON lines. Dry run unless --go:
      python tools/hw/inject_face.py send --in build_hw/inject/val200.npz --out build_hw/inject/device.jsonl --go
  run      (Windows) one still held for --seconds (frun): the board's tim lines give gaze, measurement and matmul times:
      python tools/hw/inject_face.py run --in build_hw/inject/val200.npz --index 0 --seconds 300 --out build_hw/inject/run.log --go
  compare  (anywhere)            device against host twin: face agreement, landmark error in device pixels, gaze angle in degrees
      python tools/hw/inject_face.py compare --twin build_hw/inject/val200.npz --device build_hw/inject/device.jsonl

The port is chosen by USB VID:PID and USB serial (tools/hw/hwcommon.py; refused unless exactly one port matches) and opened
with DTR/RTS released (no reset). Nothing is written to flash: the console has no flash-writing command. One row per send/run
goes to build_orch/HARDWARE_LOG.md. Every number from the board is "on device" only once the coordinator has run it.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import hwcommon as hc  # noqa: E402

W, H = 640, 480
Y_BYTES = W * H
CHUNK = 1024                 # bytes per fl line (2048 hex digits, the console's limit)
WINDOW_BYTES = 40000         # line bytes in flight (the board's receive ring holds 65536)
DEF_VID_PID, DEF_SERIAL, BAUD = "1A86:55D3", "5C85060175", 921600
FEEDS, FEEDS_MAX = 3, 8      # devpath's per-still rule


# ------------------------------------------------------------------------------------------------ wire format
def f32_hex(v: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def hex_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def chunk_lines(y: np.ndarray) -> list[tuple[int, str]]:
    """(offset, line) for the whole Y plane."""
    b = np.ascontiguousarray(y, np.uint8).tobytes()
    assert len(b) == Y_BYTES
    out = []
    for off in range(0, Y_BYTES, CHUNK):
        part = b[off:off + CHUNK]
        out.append((off, f"fl {off} {part.hex()} {zlib.crc32(part) & 0xFFFFFFFF:08x}\n"))
    return out


def still_line(lens) -> str:
    return f"fstill {FEEDS} {FEEDS_MAX} " + " ".join(f32_hex(v) for v in lens) + "\n"


def parse_inj(lines: list[str]) -> dict:
    """The inj lines of one still (dpv_main.c con_still_end) as numbers."""
    out: dict = {"face": 0}
    lm = np.full(478 * 3, np.nan, np.float32)
    for ln in lines:
        t = ln.split()
        if len(t) >= 2 and t[0] == "inj" and t[1] == "lm":
            i = int(t[2])
            vals = [hex_f32(h) for h in t[3].split(",")]
            lm[i:i + len(vals)] = vals
        elif len(t) >= 2 and t[0] == "inj" and t[1] == "end":
            if t[2].startswith("crc="):
                out["face"] = 1
                out["lm_crc_ok"] = int((zlib.crc32(lm.astype("<f4").tobytes()) & 0xFFFFFFFF) == int(t[2][4:], 16))
        elif t and t[0] == "inj":
            for kv in t[1:]:
                k, _, v = kv.partition("=")
                if k in ("n", "face_at", "why"):
                    out[k] = int(v)
                elif k == "flags":
                    out[k] = int(v, 16)
                elif k == "crc":
                    out[k] = v
                else:
                    vals = [hex_f32(h) for h in v.split(",")] if v and all(len(h) == 8 for h in v.split(",")) else []
                    out[k] = vals if len(vals) > 1 else (vals[0] if vals else None)
    if out["face"]:
        out["lm"] = lm.reshape(478, 3).tolist()
    return out


# ------------------------------------------------------------------------------------------------ talking to the console
class Console:
    """Line I/O over a serial-like object (write(bytes), readline() -> bytes, '' on timeout)."""

    def __init__(self, ser, log=None, timeout_s: float = 10.0):
        self.ser, self.log, self.timeout_s = ser, log, timeout_s
        self.other: list[str] = []      # lines that are not replies (tim, LOG text): kept for the log

    def write(self, line: str) -> None:
        self.ser.write(line.encode("ascii"))

    def read(self) -> str | None:
        raw = self.ser.readline()
        if not raw:
            return None
        s = raw.decode("ascii", "replace").strip()
        if self.log:
            self.log.write(s + "\n")
        return s

    def wait_for(self, prefixes: tuple[str, ...]) -> str:
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.timeout_s:
            s = self.read()
            if s is None:
                continue
            if s.startswith(prefixes):
                return s
            self.other.append(s)
        raise TimeoutError(f"no reply starting with {prefixes}")

    def load(self, y: np.ndarray, retries: int = 3) -> int:
        """Sends the Y plane with at most WINDOW_BYTES of lines in flight; resends a chunk the board refuses. Returns the
        number of resent chunks. Checks the board's whole-buffer CRC at the end."""
        lines = dict(chunk_lines(y))
        todo = list(lines)
        inflight: dict[int, int] = {}
        resent, tries = 0, {off: 0 for off in lines}
        while todo or inflight:
            while todo and sum(inflight.values()) + len(lines[todo[0]]) <= WINDOW_BYTES:
                off = todo.pop(0)
                self.write(lines[off])
                inflight[off] = len(lines[off])
            r = self.wait_for(("fl ok", "fl err", "err "))
            t = r.split()
            if t[0] == "err":
                raise RuntimeError(f"console: {r}")
            off = int(t[2]) if t[2].isdigit() else -1
            if off not in inflight:
                raise RuntimeError(f"unexpected reply {r!r}")
            del inflight[off]
            if t[1] == "err":
                tries[off] += 1
                if tries[off] > retries:
                    raise RuntimeError(f"chunk {off} refused {tries[off]} times: {r}")
                todo.insert(0, off)
                resent += 1
        self.write("fsum\n")
        r = self.wait_for(("fsum",))
        want = zlib.crc32(np.ascontiguousarray(y, np.uint8).tobytes()) & 0xFFFFFFFF
        if r != f"fsum crc={want:08x}":
            raise RuntimeError(f"buffer CRC differs: board {r!r}, want {want:08x}")
        return resent

    def still(self, lens) -> dict:
        self.write(still_line(lens))
        r = self.wait_for(("fstill on", "fstill err"))
        if r != "fstill on":
            raise RuntimeError(r)
        got = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30.0:
            s = self.read()
            if s is None:
                continue
            if s.startswith("inj"):
                got.append(s)
                if s.startswith("inj end"):
                    return parse_inj(got)
            else:
                self.other.append(s)
        raise TimeoutError("no inj end within 30 s")


def open_port(a):
    vid, pid = hc.parse_vid_pid(a.vid_pid)
    port = hc.select_port(hc.list_ports(), vid, pid, a.usb_serial)
    import serial  # pyserial, Windows venv
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port.device, BAUD, 0.2
    s.dtr = False       # released before opening: no reset of the WE2
    s.rts = False
    s.open()
    return s, port, f"{vid:04X}:{pid:04X}, {port.serial_number}"


# ------------------------------------------------------------------------------------------------ prepare (host twin)
def twin_still(s, WL, L, y: np.ndarray, lens, fid: int) -> tuple[dict, int]:
    """devpath._still's procedure on the grey frame (the console's fstill does the same on the board)."""
    buf = np.concatenate([y.reshape(-1), np.full(Y_BYTES // 2, 128, np.uint8)])
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    last, n, face_at = None, 0, -1
    while True:
        s.frame(buf, W, H, fid, 1)
        fid += 1
        n += 1
        fr = [m for t, _, m in s.take() if t == L.T_FRAME]
        if fr:
            last = fr[-1]
        face = last is not None and bool(last.flags & L.FF_FACE)
        if face and face_at < 0:
            face_at = n
        s.advance(66.7)
        s.poll()
        if n >= FEEDS and (face or n >= FEEDS_MAX):
            break
    out = dict(n=n, face_at=face_at, face=int(last is not None and bool(last.flags & L.FF_FACE)))
    if last is not None:
        out.update(flags=int(last.flags), why=int(s.gaze_state()["why"]), det=float(last.det_score), pres=float(last.presence),
                   gaze=list(map(float, last.gaze)), ypr=list(map(float, last.head_ypr_deg)), iod=float(last.iod_px))
    out["lm"] = s.landmarks().copy() if out["face"] else np.full((478, 3), np.nan, np.float32)
    return out, fid


def cmd_prepare(a) -> int:
    sys.path.insert(0, str(REPO))
    import tools.gaze_eval as GE
    from tools.gaze_eval import adapters as A
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import geometry as G
    subj = GE.subjects(a.set, "validation")
    per = int(np.ceil(a.n / len(subj)))
    frames, lenses, srcs = [], [], []
    for sj in subj:
        d = A.load(a.set, [sj])
        rows = np.linspace(0, len(d["subject"]) - 1, min(per, len(d["subject"]))).round().astype(int)
        jobs, _ = D.plan_rows(d, rows)
        for j in jobs:
            if j.get("skip") or len(frames) >= a.n:
                continue
            img = A.read_src(j["set"], j["src"])
            frame = G.render(img, j["K"], j["dist"], G.Similarity(*j["sim"]))
            import tests.we2app_lib as WL
            i420 = WL.i420_from_rgb(frame)
            frames.append(i420[:Y_BYTES].reshape(H, W))
            lenses.append(np.asarray(j["lens"], np.float32))
            srcs.append(f"{sj}:{j['src']}")
        print(f"{a.set} {sj}: {len(frames)} stills so far")
    D._init(D.SHIPPED)
    s, WL, L = D._W["s"], D._W["WL"], D._W["L"]
    fid, res = 0, []
    for k, (y, lens) in enumerate(zip(frames, lenses)):
        r, fid = twin_still(s, WL, L, y, lens, fid)
        res.append(r)
    keys = ("flags", "why", "det", "pres", "iod", "n", "face_at", "face")
    out = dict(y=np.stack(frames), lens=np.stack(lenses), src=np.array(srcs), lm=np.stack([r["lm"] for r in res]).astype(np.float32),
               gaze=np.array([r.get("gaze", [np.nan] * 3) for r in res], np.float32),
               ypr=np.array([r.get("ypr", [np.nan] * 3) for r in res], np.float32))
    for k in keys:
        out[k] = np.array([r.get(k, -1 if k in ("flags", "why") else np.nan) for r in res])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"{len(res)} stills, {int(out['face'].sum())} with a face (host twin) -> {a.out}")
    return 0


# ------------------------------------------------------------------------------------------------ send / run
def cmd_send(a) -> int:
    z = np.load(a.inp)
    n = len(z["y"]) if a.limit is None else min(a.limit, len(z["y"]))
    print(f"{n} stills from {a.inp}: {n * Y_BYTES * 2 // 1024} KiB of hex at {BAUD} Bd (about {n * 7} s), "
          f"then fstill {FEEDS} {FEEDS_MAX} each")
    if not a.go:
        print("dry run (add --go)")
        return 0
    try:
        ser, port, ids = open_port(a)
    except hc.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = "ok"
    with open(a.out, "w") as out, open(a.out.with_suffix(".log"), "w") as log:
        con = Console(ser, log)
        try:
            for i in range(n):
                resent = con.load(z["y"][i])
                r = con.still(z["lens"][i])
                r.update(index=i, resent=resent)
                out.write(json.dumps(r) + "\n")
                out.flush()
                print(f"{i}: face={r['face']} n={r.get('n')} resent={resent}")
        except Exception as e:  # noqa: BLE001  (logged and reported)
            result = f"stopped: {e}"
            print(result, file=sys.stderr)
        finally:
            ser.close()
    hc.log_row(port.device, ids, "Grove Vision AI V2", "console inject (fl/fstill, no flash write)", str(a.inp), "-", "-", result)
    return 0 if result == "ok" else 1


def cmd_run(a) -> int:
    z = np.load(a.inp)
    print(f"still {a.index} of {a.inp} held for {a.seconds} s (frun); console lines -> {a.out}")
    if not a.go:
        print("dry run (add --go)")
        return 0
    try:
        ser, port, ids = open_port(a)
    except hc.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = "ok"
    with open(a.out, "w") as log:
        con = Console(ser, log)
        try:
            con.load(z["y"][a.index])
            if a.run_pipeline:
                con.write("run\n")
                con.wait_for(("run ",))
            con.write(f"frun {a.seconds}\n")
            con.wait_for(("frun on",))
            t0 = time.monotonic()
            while time.monotonic() - t0 < a.seconds + 5:
                con.read()
        except Exception as e:  # noqa: BLE001
            result = f"stopped: {e}"
            print(result, file=sys.stderr)
        finally:
            ser.close()
    hc.log_row(port.device, ids, "Grove Vision AI V2", f"console frun {a.seconds} s (no flash write)", str(a.inp), "-", "-", result)
    return 0 if result == "ok" else 1


# ------------------------------------------------------------------------------------------------ compare
def angle_deg(u, v) -> float:
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if not (np.isfinite(nu) and np.isfinite(nv)) or nu == 0 or nv == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def compare(twin: dict, device: list[dict]) -> dict:
    """Landmark error in device pixels (x, y; landmarks are held normalised to the 640 x 480 frame) and gaze angle."""
    lm_mean, lm_max, gz, exact = [], [], [], 0
    both = dev_only = twin_only = none = 0
    for r in device:
        i = r["index"]
        tf, df = int(twin["face"][i]), int(r["face"])
        if tf and df:
            both += 1
            a = np.asarray(r["lm"], np.float32)
            b = np.asarray(twin["lm"][i], np.float32)
            d = np.linalg.norm((a[:, :2] - b[:, :2]) * [W, H], axis=1)
            lm_mean.append(float(d.mean()))
            lm_max.append(float(d.max()))
            exact += int(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
            if r.get("gaze") is not None and np.isfinite(twin["gaze"][i]).all():
                gz.append(angle_deg(r["gaze"], twin["gaze"][i]))
        elif df:
            dev_only += 1
        elif tf:
            twin_only += 1
        else:
            none += 1

    def stats(x):
        x = np.asarray([v for v in x if np.isfinite(v)])
        if not len(x):
            return None
        return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max()))
    return dict(stills=len(device), face_both=both, face_device_only=dev_only, face_twin_only=twin_only, face_neither=none,
                lm_bit_identical=exact, lm_mean_px=stats(lm_mean), lm_max_px=stats(lm_max), gaze_deg=stats(gz))


def cmd_compare(a) -> int:
    z = np.load(a.twin)
    dev = [json.loads(x) for x in Path(a.device).read_text().splitlines() if x.strip()]
    rep = compare({k: z[k] for k in ("face", "lm", "gaze")}, dev)
    print(json.dumps(rep, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--set", default="mpiifacegaze")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", type=Path, required=True)
    for name in ("send", "run"):
        p = sp.add_parser(name)
        p.add_argument("--in", dest="inp", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--go", action="store_true")
        p.add_argument("--vid-pid", default=DEF_VID_PID)
        p.add_argument("--usb-serial", default=DEF_SERIAL)
        if name == "send":
            p.add_argument("--limit", type=int)
        else:
            p.add_argument("--index", type=int, default=0)
            p.add_argument("--seconds", type=int, default=300)
            p.add_argument("--run-pipeline", action="store_true", help="send the console's run first (no XIAO attached)")
    p = sp.add_parser("compare")
    p.add_argument("--twin", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "send": cmd_send, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
