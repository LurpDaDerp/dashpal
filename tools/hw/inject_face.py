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
                                 --pre '<console line>' (repeatable): sent and acknowledged once before the first still (run-time
                                 switches such as 'x lm 192', 'x gz 1'; the replies go to <out>.pre.json); --half: the F4 /
                                 split-frame console's 320 x 240 face (the board upsamples it 2 x 2, nearest)
  F4 twin  prepare --f4 --half --lib <host lib> --pre 'x lm 192' --pre 'x gz 1' ...: the R192 parts + E64m eye net (devseq.F4's
                                 models), the same --pre lines applied to the host twin once ('x lm|gz|trk|roi|fs|gzr'; 'cam ...'
                                 lines only change the sensor, whose frame the injected Y replaces, so the twin skips them), and
                                 each still as the board sees it after --half (320 x 240, upsampled 2 x 2)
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
import re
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
HALF_WINDOW_BYTES = 6000     # the split-frame console build's ring holds 8192
DEF_VID_PID, DEF_SERIAL, BAUD = "1A86:55D3", "5C85060175", 921600
FEEDS, FEEDS_MAX = 3, 8      # devpath's per-still rule
# the F4 twin's models (tools/gaze_eval/devseq.py F4, the pool_k_f4 caches): R192 parts a / b / h and the E64m eye net
F4_PARTS = dict(a="build_models/student/export/parts/R192_float_a16w8_a.tflite",
                b="build_models/student/export/parts/R192_float_a16w8_b.tflite",
                h="build_models/student/export/parts/R192_float_a16w8_h.tflite",
                eye="build_models/eye/train/E64m/E64m_a16w8_minmax.tflite", fs=1)


def host_pre_plan(lines) -> list[tuple[str, tuple]]:
    """The host twin calls for console --pre lines: 'x lm 192|256', 'x gz <n>', 'x trk 0|1', 'x roi 0|1', 'x fs 0|1', 'x fit 0|1'
    map to dpvh_lm_mode / dpvh_gaze_head / dpvh_track_only / dpvh_track_roi_mode / dpvh_release_early / dpvh_fit_every; 'x gzr 1' needs nothing (each
    still runs at the every-frame rate on both sides); 'cam ...' is skipped (sensor registers: the injected Y replaces the
    captured plane). Anything else raises ValueError, so the twin never silently differs from the board."""
    plan = []
    for ln in lines or []:
        t = ln.split()
        if not t:
            continue
        if t[0] == "cam":
            plan.append(("skip", (ln.strip(),)))
            continue
        if t[0] != "x" or len(t) != 3 or not t[2].lstrip("-").isdigit():
            raise ValueError(f"--pre {ln!r}: the twin knows 'x <key> <int>' and 'cam ...' lines only")
        k, v = t[1], int(t[2])
        if k == "lm" and v in (192, 256):
            plan.append(("dpvh_lm_mode", (v,)))
        elif k == "gz" and v >= 0:
            plan.append(("dpvh_gaze_head", (v,)))
        elif k == "trk" and v in (0, 1):
            plan.append(("dpvh_track_only", (v, -1, -1.0, -1, -1.0, -1.0, -1.0)))
        elif k == "roi" and v in (0, 1):
            plan.append(("dpvh_track_roi_mode", (v, None)))
        elif k == "fs" and v in (0, 1):
            plan.append(("dpvh_release_early", (v,)))
        elif k == "fit" and v in (0, 1):
            plan.append(("dpvh_fit_every", (v,)))
        elif k == "gzr" and v == 1:
            plan.append(("skip", (ln.strip(),)))
        else:
            raise ValueError(f"--pre {ln!r}: no host twin equivalent")
    return plan


def half_view(y: np.ndarray) -> np.ndarray:
    """What the half-resolution console face becomes on the board: every second pixel, upsampled 2 x 2 (nearest)."""
    q = np.ascontiguousarray(y[::2, ::2])
    return np.repeat(np.repeat(q, 2, 0), 2, 1)


# ------------------------------------------------------------------------------------------------ wire format
def f32_hex(v: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def hex_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def chunk_lines(y: np.ndarray) -> list[tuple[int, str]]:
    """(offset, line) for the whole Y plane: 640 x 480, or 320 x 240 for the half-resolution console face (--half)."""
    b = np.ascontiguousarray(y, np.uint8).tobytes()
    if len(b) not in (Y_BYTES, Y_BYTES // 4):
        raise ValueError(f"Y plane of {len(b)} bytes: want {Y_BYTES} (640 x 480) or {Y_BYTES // 4} (320 x 240, --half)")
    out = []
    for off in range(0, len(b), CHUNK):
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


SD_STAGES = ("y", "uv", "det_in", "det_out", "lmk_in", "lmk_out", "lm", "meas", "gz_in", "gz_out", "gaze")   # dpv_stagedbg.h


def parse_sd(line: str) -> dict:
    """One "inj sd" line (fdbg 1): stage -> [crc32, bytes, calls]. A garbled line (a stage missing, a field that is not a
    number) raises ValueError."""
    out = {}
    for kv in line.split()[2:]:
        k, _, v = kv.partition("=")
        c, b, n = v.split("/")
        out[k] = [int(c, 16), int(b), int(n)]
    if set(out) != set(SD_STAGES):
        raise ValueError(f"garbled inj sd line: stages {sorted(out)}")
    return out


def parse_tdump(lines: list[str]) -> dict:
    """fdump's lines (dpv_console.h): the landmark input tensor and the raw outputs, every 1024-byte chunk CRC-checked; a
    garbled or missing chunk raises ValueError."""
    out: dict = {"to": {}}
    bufs: dict = {}
    cur = None
    for ln in lines:
        t = ln.split()
        if len(t) < 2 or t[0] != "inj":
            continue
        if t[1] == "ti" and t[2].startswith("src="):
            kv = dict(x.split("=", 1) for x in t[2:])
            out.update(ti_src=kv["src"], ti_bytes=int(kv["bytes"]), ti_crc=int(kv["crc"], 16), sd=int(kv["sd"], 16))
            cur = "ti"
            bufs[cur] = bytearray(out["ti_bytes"])
        elif t[1] == "to" and len(t) >= 4 and t[3].startswith("bytes="):
            kv = dict(x.split("=", 1) for x in t[3:])
            cur = int(t[2])
            out["to"][cur] = dict(bytes=int(kv["bytes"]), crc=int(kv["crc"], 16))
            bufs[cur] = bytearray(int(kv["bytes"]))
        elif t[1] in ("ti", "to") and cur is not None and len(t) == 5:
            off, data = int(t[2]), bytes.fromhex(t[3])
            if zlib.crc32(data) & 0xFFFFFFFF != int(t[4], 16):
                raise ValueError(f"fdump chunk {t[1]} {off}: CRC differs")
            bufs[cur][off:off + len(data)] = data
    if "ti" not in bufs or zlib.crc32(bytes(bufs["ti"])) & 0xFFFFFFFF != out["ti_crc"]:
        raise ValueError("fdump input incomplete or garbled")
    out["ti"] = bytes(bufs["ti"])
    for k, v in out["to"].items():
        if zlib.crc32(bytes(bufs[k])) & 0xFFFFFFFF != v["crc"]:
            raise ValueError(f"fdump output {k} incomplete or garbled")
        v["data"] = bytes(bufs[k])
    return out


TIM_RE = re.compile(r"\btim n=(\d+) fps=([\d.]+)((?: [A-Za-z]+=[\d.]+)*) pmax=([\d.]+) gz=(\d+)(?: dw=(\d+)/(\d+)/(\d+))?")
TIM_STAGE = re.compile(r" ([A-Za-z]+)=([\d.]+)")


def parse_tim(line: str) -> dict | None:
    """One 10 s timing line (dpv_core.c dpv_core_timing_line): frames, fps, stage means and the period maximum in ms."""
    m = TIM_RE.search(line)
    if not m:
        return None
    out = dict(n=int(m[1]), fps=float(m[2]), stages={k: float(v) for k, v in TIM_STAGE.findall(m[3])}, pmax_ms=float(m[4]),
               gz=int(m[5]))
    if m[6] is not None:
        out["dw"] = [int(m[6]), int(m[7]), int(m[8])]
    sk = re.search(r" sk=(\d+)", line)       # DPV_TIM_AGE builds: frames whose gaze graphs the rate skipped
    if sk:
        out["sk"] = int(sk[1])
    return out


def hist_quant(bins: dict[int, int], bin_us: int, q: float, ceil_us: int | None = None) -> float | str:
    """Quantile in ms from a histogram (upper edge of the bin where the count reaches it, as the board computes it). A
    quantile in the overflow bin (at or above ceil_us) is the string ">= <ceiling ms>", never a number."""
    n = sum(bins.values())
    need, acc = max(1, int(np.ceil(n * q - 1e-9))), 0
    for i in sorted(bins):
        acc += bins[i]
        if acc >= need:
            if ceil_us is not None and i * bin_us >= ceil_us:
                return f">= {ceil_us / 1000.0:g}"
            return (i + 1) * bin_us / 1000.0
    return float("nan")


def parse_fh(lines: list[str]) -> dict:
    """frun's histogram lines (dpv_console.h): per name the board's n / p50 / p95 / max, the bins, and p50 / p95 / p99
    recomputed from the bins (ms). Raises ValueError when the board's and the host's counts differ."""
    out: dict = {}
    for ln in lines:
        t = ln.split()
        if len(t) < 2 or t[0] != "fh":
            continue
        if t[1].startswith("frames="):
            out.update({k: int(v) for k, v in (x.split("=", 1) for x in t[1:])})
        elif len(t) >= 3 and t[2] == "b":
            d = out.setdefault(t[1], {}).setdefault("bins", {})
            for x in t[3].split(","):
                i, c = x.split(":")
                d[int(i)] = d.get(int(i), 0) + int(c)
        elif len(t) >= 3 and t[2].startswith("n="):
            out.setdefault(t[1], {}).update({k: int(v) for k, v in (x.split("=", 1) for x in t[2:])})
    for name, v in out.items():
        if not isinstance(v, dict):
            continue
        b = v.setdefault("bins", {})
        if sum(b.values()) != v.get("n", -1):
            raise ValueError(f"fh {name}: bins sum {sum(b.values())}, board n {v.get('n')}")
        c = v.get("ceil")
        v["ms"] = dict(p50=hist_quant(b, v["bin"], 0.5, c), p95=hist_quant(b, v["bin"], 0.95, c),
                       p99=hist_quant(b, v["bin"], 0.99, c), max=v["max"] / 1000.0,
                       over_ceiling=v.get("ovf"), ceiling=None if c is None else c / 1000.0) if b else None
    return out


def timing_report(tims: list[tuple[float, dict]], fh: dict, seconds: int) -> dict:
    """Frames delivered over time (per 10 s window) and the per-frame figures; the first window and the last may be partial
    (the run starts and ends between two timing lines)."""
    win = [dict(t_s=round(t, 1), **r) for t, r in tims]
    full = win[1:-1] if len(win) > 2 else win
    rep = dict(seconds=seconds, label="board (console build, one injected still held, frun)", windows=win,
               frames_histogram=fh.get("frames"), frames_staged=fh.get("staged"),
               fps_full_windows=dict(n=len(full), median=float(np.median([w["fps"] for w in full])) if full else None,
                                     min=min((w["fps"] for w in full), default=None),
                                     max=max((w["fps"] for w in full), default=None)),
               frames_in_full_windows=sum(w["n"] for w in full),
               gaze_ran_in_full_windows=sum(w["gz"] for w in full),
               gaze_not_run_in_full_windows=sum(w["n"] - w["gz"] for w in full),   # with a face on every frame: rate skips
               gaze_skipped_sk_in_full_windows=(sum(w["sk"] for w in full) if full and all("sk" in w for w in full) else None),
               period_ms=fh.get("per", {}).get("ms"),
               stages_ms={k: v["ms"] for k, v in fh.items() if isinstance(v, dict) and k != "per" and v.get("n")},
               stage_means_ms_full_windows={k: float(np.mean([w["stages"][k] for w in full if k in w["stages"]]))
                                            for k in sorted({k for w in full for k in w["stages"]})})
    return rep


def first_diff(board: dict, twin: dict) -> str:
    """The first stage (pipeline order) whose CRC, byte or call count differs; "none" when all agree."""
    for k in SD_STAGES:
        if board.get(k) != twin.get(k):
            return k
    return "none"


# ------------------------------------------------------------------------------------------------ talking to the console
class Console:
    """Line I/O over a serial-like object (write(bytes), readline() -> bytes, '' on timeout)."""

    def __init__(self, ser, log=None, timeout_s: float = 10.0):
        self.ser, self.log, self.timeout_s = ser, log, timeout_s
        self.other: list[str] = []      # lines that are not replies (tim, LOG text): kept for the log
        self.in_still = False           # between "fstill on" and "inj end"
        self.load_events: list[str] = []   # why the last load resent chunks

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

    def load(self, y: np.ndarray, retries: int = 3, rounds: int = 8, window_bytes: int = WINDOW_BYTES) -> int:
        """Sends the Y plane with at most WINDOW_BYTES of lines in flight and checks the board's whole-buffer CRC (fsum).
        Lost or garbled console bytes do not stop it: a reply that does not parse or names no chunk in flight ("fl err ?
        usage" from a truncated or merged line, "err unknown command") is logged and ignored, a read timeout ends the round,
        and every chunk not acknowledged is sent again in the next round, with the window halved and a pause that grows
        (0.5 s, 1 s, 2 s, ...), up to `rounds` rounds; "fl err <off> ..." resends that chunk (at most `retries` + rounds
        times in all); a whole-buffer CRC that differs sends everything again. Each failure is a '# inject_face: load ...'
        line in the log. Returns the number of chunk resends (self.load_events has the reasons)."""
        lines = dict(chunk_lines(y))
        want = zlib.crc32(np.ascontiguousarray(y, np.uint8).tobytes()) & 0xFFFFFFFF
        acked: set[int] = set()
        tries = {off: 0 for off in lines}
        resent, window, pause = 0, window_bytes, 0.5
        self.load_events = []

        def event(msg):
            self.load_events.append(msg)
            if self.log:
                self.log.write(f"# inject_face: load {msg}\n")

        self.write("\n")                 # ends any partial line the board holds from an interrupted run
        self.drain(max_s=5.0)
        for rnd in range(rounds + 1):
            todo = [o for o in lines if o not in acked]
            inflight: dict[int, int] = {}
            timed_out = False
            while todo or inflight:
                while todo and sum(inflight.values()) + len(lines[todo[0]]) <= window:
                    off = todo.pop(0)
                    self.write(lines[off])
                    inflight[off] = len(lines[off])
                try:
                    r = self.wait_for(("fl ok", "fl err", "err "))
                except TimeoutError:
                    timed_out = True
                    break
                t = r.split()
                off = int(t[2]) if len(t) >= 3 and t[2].isdigit() else -1
                if t[0] == "err" or off not in inflight:
                    event(f"round {rnd}: reply {r[:60]!r} names no chunk in flight (lost or garbled bytes); ignored")
                    continue
                del inflight[off]
                if t[1] == "ok":
                    acked.add(off)
                else:                           # the board named the chunk: send it again at once
                    tries[off] += 1
                    if tries[off] > retries:
                        raise RuntimeError(f"chunk {off} refused {tries[off]} times: {r}")
                    event(f"round {rnd}: chunk {off} refused: {r[:60]!r}; resent")
                    todo.insert(0, off)
                    resent += 1
            missing = [o for o in lines if o not in acked]
            if not missing:
                self.write("fsum\n")
                try:
                    r = self.wait_for(("fsum",))
                except TimeoutError:
                    r = "(no fsum reply)"
                if r == f"fsum crc={want:08x}":
                    return resent
                event(f"round {rnd}: buffer CRC differs: board {r!r}, want {want:08x}; sending everything again")
                acked.clear()
                missing = list(lines)
            elif timed_out:
                event(f"round {rnd}: no reply for {self.timeout_s:g} s with {len(inflight)} chunks in flight")
            if rnd == rounds:
                break
            resent += len(missing)
            window = max(window // 2, 2 * (len(next(iter(lines.values()))) + 8))
            event(f"round {rnd}: resending {len(missing)} chunks after {pause:g} s, window {window} B")
            time.sleep(pause)
            pause = min(pause * 2, 8.0)
            self.write("\n")
            self.drain(max_s=5.0)
        raise RuntimeError(f"Y plane not loaded after {rounds} resend rounds ({len(self.load_events)} events)")

    def still(self, lens) -> dict:
        self.write(still_line(lens))
        r = self.wait_for(("fstill on", "fstill err"))
        if r != "fstill on":
            raise RuntimeError(r)
        self.in_still = True
        got, sds = [], []
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30.0:
            s = self.read()
            if s is None:
                continue
            if s.startswith("inj sd "):
                sds.append(parse_sd(s))
            elif s.startswith("inj"):
                got.append(s)
                if s.startswith("inj end"):
                    self.in_still = False
                    r = parse_inj(got)
                    if r["face"] and not r.get("lm_crc_ok"):
                        raise ValueError("landmark lines garbled (lm crc differs)")
                    if sds:
                        r["sd"] = sds
                    return r
            else:
                self.other.append(s)
        raise TimeoutError("no inj end within 30 s")

    def tdump(self, retries: int = 3) -> dict:
        """fdump after a still: the landmark input and raw outputs (parse_tdump); a garbled dump is asked for again."""
        for attempt in range(1, retries + 2):
            self.write("fdump\n")
            r = self.wait_for(("fdump on", "fdump err", "fdump unavailable"))
            if r != "fdump on":
                raise RuntimeError(r)
            got, t0 = [], time.monotonic()
            while time.monotonic() - t0 < 60.0:
                ln = self.read()
                if ln is None:
                    continue
                if ln.startswith("inj tdump end"):
                    break
                if ln.startswith("inj t"):
                    got.append(ln)
                else:
                    self.other.append(ln)
            try:
                return parse_tdump(got)
            except (ValueError, KeyError, IndexError) as e:
                if attempt > retries:
                    raise
                if self.log:
                    self.log.write(f"# inject_face: fdump attempt {attempt} failed ({e}); asking again\n")
        raise AssertionError("unreachable")

    def drain(self, max_s: float = 35.0) -> int:
        """After a failed still: read to the end of a still in progress ("inj end"), then until the line is quiet (two read
        timeouts), so the next command starts clean. Returns the lines dropped."""
        n, quiet, t0 = 0, 0, time.monotonic()
        while time.monotonic() - t0 < max_s:
            s = self.read()
            if s is None:
                if not self.in_still:
                    quiet += 1
                    if quiet >= 2:
                        break
                continue
            quiet = 0
            n += 1
            if s.startswith("inj end"):
                self.in_still = False
        self.in_still = False
        return n


RETRY_ERRORS = (ValueError, IndexError, KeyError, RuntimeError, TimeoutError)


def send_still(con: Console, y: np.ndarray, lens, retries: int = 3, note=print, window_bytes: int = WINDOW_BYTES) -> tuple[dict, int, int]:
    """Loads one still and runs it (fstill). A reply that fails to parse, a refused or garbled transfer, or a timeout resends
    the whole still, up to `retries` more times, each logged (note() and the console log); then the error is raised.
    Returns (result, resent chunks, attempts)."""
    for attempt in range(1, retries + 2):
        try:
            resent = con.load(y, window_bytes=window_bytes)
            r = con.still(lens)
            return r, resent, attempt
        except RETRY_ERRORS as e:
            if attempt > retries:
                raise
            dropped = con.drain()
            msg = f"inject_face: attempt {attempt} failed ({type(e).__name__}: {e}); {dropped} lines drained; resending the still"
            note(msg)
            if con.log:
                con.log.write("# " + msg + "\n")
    raise AssertionError("unreachable")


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
def twin_still(s, WL, L, y: np.ndarray, lens, fid: int, sd: bool = False) -> tuple[dict, int]:
    """devpath._still's procedure on the grey frame (the console's fstill does the same on the board). sd: the stage CRCs of
    every feed (dpvh_sd_*, as the board's fdbg 1) in out["sd"]."""
    buf = np.concatenate([y.reshape(-1), np.full(Y_BYTES // 2, 128, np.uint8)])
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    last, n, face_at, sds = None, 0, -1, []
    if sd:
        import ctypes as C
        s.lib.dpvh_sd_on(1)
        crc, nb, nc = (C.c_uint32 * len(SD_STAGES))(), (C.c_uint32 * len(SD_STAGES))(), (C.c_uint32 * len(SD_STAGES))()
    while True:
        s.frame(buf, W, H, fid, 1)
        if sd:
            s.lib.dpvh_sd_get(crc, nb, nc)
            sds.append({k: [int(crc[i]), int(nb[i]), int(nc[i])] for i, k in enumerate(SD_STAGES)})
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
    if sd:
        s.lib.dpvh_sd_on(0)
    out = dict(n=n, face_at=face_at, face=int(last is not None and bool(last.flags & L.FF_FACE)))
    if sd:
        out["sd"] = sds
    if last is not None:
        out.update(flags=int(last.flags), why=int(s.gaze_state()["why"]), det=float(last.det_score), pres=float(last.presence),
                   gaze=list(map(float, last.gaze)), ypr=list(map(float, last.head_ypr_deg)), iod=float(last.iod_px),
                   lid=list(map(float, last.lid)), r_drowsy=float(last.r_drowsy), mar=float(last.mar))
    out["lm"] = s.landmarks().copy() if out["face"] else np.full((478, 3), np.nan, np.float32)
    out["lm_mesh"] = np.full((478, 3), np.nan, np.float32)
    if out["face"] and getattr(s, "_f4", False):   # F4: the mesh's own landmarks before the eye-network merge
        import ctypes as C
        lmm, cnt = np.zeros((478, 3), np.float32), np.zeros(6, np.uint32)
        s.lib.dpvh_eye_last(None, None, None, lmm.ctypes.data_as(C.POINTER(C.c_float)), cnt.ctypes.data_as(C.POINTER(C.c_uint32)))
        out["lm_mesh"] = lmm
    return out, fid


PREPARE_HOOK = None   # in-process tests: called as PREPARE_HOOK(sim, index, record) after each twin still


def shift_still(y: np.ndarray, dx: int, dy: int = 0, fill: int = 16) -> np.ndarray:
    """The grey still moved by (dx, dy) pixels; the uncovered border is filled with grey level fill (a face pushed partly out
    of the frame)."""
    out = np.full_like(y, fill)
    h, w = y.shape
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    cw, ch = w - abs(dx), h - abs(dy)
    if cw > 0 and ch > 0:
        out[yd:yd + ch, xd:xd + cw] = y[ys:ys + ch, xs:xs + cw]
    return out


def cmd_prepare(a) -> int:
    sys.path.insert(0, str(REPO))
    import tools.gaze_eval as GE
    from tools.gaze_eval import adapters as A
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import geometry as G
    subj = GE.subjects(a.set, "validation")
    per = int(np.ceil(a.n / len(subj)))
    frames, lenses, srcs, labels = [], [], [], []
    for sj in subj:
        d = A.load(a.set, [sj])
        rows = np.linspace(0, len(d["subject"]) - 1, min(per, len(d["subject"]))).round().astype(int)
        jobs, _ = D.plan_rows(d, rows)
        for j, row in zip(jobs, rows):
            if j.get("skip") or len(frames) >= a.n:
                continue
            labels.append(np.asarray(d["label"][row], np.float64))
            img = A.read_src(j["set"], j["src"])
            frame = G.render(img, j["K"], j["dist"], G.Similarity(*j["sim"]))
            import tests.we2app_lib as WL
            i420 = WL.i420_from_rgb(frame)
            frames.append(i420[:Y_BYTES].reshape(H, W))
            lenses.append(np.asarray(j["lens"], np.float32))
            srcs.append(f"{sj}:{j['src']}")
        print(f"{a.set} {sj}: {len(frames)} stills so far")
    if getattr(a, "shift", None):   # the face pushed partly out of the frame (twin experiments; the board gets the same bytes)
        frames = [shift_still(y, int(a.shift[0]), int(a.shift[1])) for y in frames]
    if a.half:   # the board's view of a --half still
        frames = [half_view(y) for y in frames]
    v = dict(D.SHIPPED, lib=str(Path(a.lib).resolve())) if a.lib else dict(D.SHIPPED)
    if a.f4:
        v["f4"] = {k: (str(REPO / p) if isinstance(p, str) else p) for k, p in F4_PARTS.items()}
    plan = host_pre_plan(a.pre)
    D._init(v)
    s, WL, L = D._W["s"], D._W["WL"], D._W["L"]
    s._f4 = bool(a.f4) and not any(c.split()[:3] == ["x", "lm", "256"] for c in (a.pre or []))
    import ctypes as C
    s.lib.dpvh_track_only.argtypes = [C.c_int, C.c_int, C.c_float, C.c_int, C.c_float, C.c_float, C.c_float]
    s.lib.dpvh_track_roi_mode.argtypes = [C.c_int, C.c_void_p]
    for fn, args in plan:
        if fn == "skip":
            print(f"twin: skipped --pre {args[0]!r} (no effect on an injected still)")
            continue
        rc = getattr(s.lib, fn)(*args)
        if fn in ("dpvh_lm_mode", "dpvh_gaze_head") and rc != 0:
            raise RuntimeError(f"twin: {fn}{args} refused (rc {rc}): the host library lacks it")
        print(f"twin: {fn}{args}")
    fid, res = 0, []
    for k, (y, lens) in enumerate(zip(frames, lenses)):
        r, fid = twin_still(s, WL, L, y, lens, fid)
        if PREPARE_HOOK is not None:
            PREPARE_HOOK(s, k, r)
        res.append(r)
    keys = ("flags", "why", "det", "pres", "iod", "n", "face_at", "face")
    out = dict(y=np.stack(frames), lens=np.stack(lenses), src=np.array(srcs), label=np.stack(labels),
               twin_lib=str(Path(a.lib).resolve()) if a.lib else str(D.SHIPPED["lib"]), pre=np.array(list(a.pre or []), dtype=str),
               half=np.array(bool(a.half)), f4=np.array(json.dumps(v.get("f4", {}))), lm=np.stack([r["lm"] for r in res]).astype(np.float32),
               gaze=np.array([r.get("gaze", [np.nan] * 3) for r in res], np.float32),
               ypr=np.array([r.get("ypr", [np.nan] * 3) for r in res], np.float32),
               lid=np.array([r.get("lid", [np.nan] * 2) for r in res], np.float32),
               r_drowsy=np.array([r.get("r_drowsy", np.nan) for r in res], np.float32),
               mar=np.array([r.get("mar", np.nan) for r in res], np.float32),
               lm_mesh=np.stack([r["lm_mesh"] for r in res]).astype(np.float32))
    for k in keys:
        out[k] = np.array([r.get(k, -1 if k in ("flags", "why") else np.nan) for r in res])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(a.out)
    print(f"{len(res)} stills, {int(out['face'].sum())} with a face (host twin) -> {a.out}")
    return 0


# ------------------------------------------------------------------------------------------------ send / run
def cmd_send(a) -> int:
    z = np.load(a.inp)
    n = len(z["y"]) if a.limit is None else min(a.limit, len(z["y"]))
    pre = [c.strip() for c in (a.pre or []) if c.strip()]
    if "half" in z.files and bool(z["half"]) != bool(a.half):
        print(f"REFUSED: the twin file was prepared with half={bool(z['half'])}, send has --half={bool(a.half)}", file=sys.stderr)
        return 2
    if "pre" in z.files:   # the twin's switches must be the board's ('cam' lines change only the sensor)
        tw = [c for c in z["pre"].tolist() if not c.startswith("cam")]
        if tw != [c for c in pre if not c.startswith("cam")]:
            print(f"REFUSED: twin --pre {tw} differs from send --pre {pre}", file=sys.stderr)
            return 2
    kib = n * Y_BYTES * 2 // 1024 // (4 if a.half else 1)
    print(f"{n} stills from {a.inp}: {kib} KiB of hex at {BAUD} Bd{' (320 x 240, --half)' if a.half else ''}, "
          f"then fstill {FEEDS} {FEEDS_MAX} each")
    for c in pre:
        print(f"before the first still: {c}")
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
            pre_replies = []
            for c in pre:   # run-time switches, each acknowledged before the first still
                con.write(c + "\n")
                pre_replies.append(con.wait_for((c.split()[0] + " ",)))
                print(f"pre {c!r}: {pre_replies[-1]}")
                if re.search(r"\berr\b|unavailable", pre_replies[-1]):   # e.g. "x err key or value": the board refused it
                    raise RuntimeError(f"--pre {c!r} refused by the board: {pre_replies[-1]}")
            a.out.with_suffix(".pre.json").write_text(json.dumps(dict(pre=pre, replies=pre_replies), indent=1) + "\n")
            if a.stages:
                con.write("fdbg 1\n")
                if con.wait_for(("fdbg ",)) != "fdbg on":
                    raise RuntimeError("fdbg not available on this image")
            for i in range(n):
                y = np.ascontiguousarray(z["y"][i][::2, ::2]) if a.half else z["y"][i]
                r, resent, attempts = send_still(con, y, z["lens"][i], note=lambda m, i=i: print(f"{i}: {m}"),
                                                 window_bytes=HALF_WINDOW_BYTES if a.half else WINDOW_BYTES)
                r.update(index=i, resent=resent, attempts=attempts)
                out.write(json.dumps(r) + "\n")
                out.flush()
                print(f"{i}: face={r['face']} n={r.get('n')} resent={resent} attempts={attempts}")
        except Exception as e:  # noqa: BLE001  (logged and reported)
            result = f"stopped: {e}"
            print(result, file=sys.stderr)
        finally:
            ser.close()
    hc.log_row(port.device, ids, "Grove Vision AI V2", "console inject (fl/fstill, no flash write)", str(a.inp), "-", "-", result)
    return 0 if result == "ok" else 1


def cmd_timing(a) -> int:
    """One still held for --seconds (frun) on a console build: tim lines and the per-frame histograms -> <out>.json, the
    console lines -> <out>.log."""
    z = np.load(a.inp)
    print(f"still {a.index} of {a.inp} held for {a.seconds} s (frun), per-frame histograms at the end -> {a.out}")
    if not a.go:
        print("dry run (add --go)")
        return 0
    try:
        ser, port, ids = open_port(a)
    except hc.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result, tims, fh_lines = "ok", [], []
    with open(a.out.with_suffix(".log"), "w") as log:
        con = Console(ser, log)
        try:
            y = z["y"][a.index]
            if a.half:   # split-frame console build (DPV_CON_HALF): a 320 x 240 face, upsampled 2 x 2 on the board
                y = np.ascontiguousarray(y[::2, ::2])
            load_resent = con.load(y, window_bytes=HALF_WINDOW_BYTES if a.half else WINDOW_BYTES)
            if a.run_pipeline:
                con.write("run\n")
                con.wait_for(("run ",))
            pre_replies = []
            for cmd in a.pre or []:   # run-time switches before the run, e.g. "x trk 1", "x gz 1", "x fs 1", "cam vts 1312"
                con.write(cmd.strip() + "\n")
                pre_replies.append(con.wait_for((cmd.split()[0] + " ",)))
            con.write(f"frun {a.seconds}\n")
            con.wait_for(("frun on",))
            t0 = time.monotonic()
            done = False
            while time.monotonic() - t0 < a.seconds + 60 and not done:
                ln = con.read()
                if ln is None:
                    continue
                r = parse_tim(ln)
                if r is not None:
                    tims.append((time.monotonic() - t0, r))
                elif ln.startswith("fh "):
                    fh_lines.append(ln)
                    done = ln.startswith("fh end")
            if not done:
                raise TimeoutError("no 'fh end' (is this a console build with the frun histograms?)")
            rep = timing_report(tims, parse_fh(fh_lines), a.seconds)
            rep.update(still=int(a.index), inp=str(a.inp), load_resent_chunks=load_resent, load_events=con.load_events,
                       half=bool(a.half), pre=list(a.pre or []), pre_replies=pre_replies)
            con.write("x\n")   # switch state and counters after the run (tracker re-detects, upsample time)
            try:
                rep["x_after"] = con.wait_for(("x ",))
            except TimeoutError:
                rep["x_after"] = None
            a.out.write_text(json.dumps(rep, indent=1) + "\n")
            pm = rep["period_ms"] or {}
            print(f"frames {rep['frames_histogram']}, fps (full 10 s windows) median {rep['fps_full_windows']['median']} "
                  f"min {rep['fps_full_windows']['min']}; period ms p50 {pm.get('p50')} p95 {pm.get('p95')} max {pm.get('max')}")
            print(f"gaze graphs ran {rep['gaze_ran_in_full_windows']}, not run {rep['gaze_not_run_in_full_windows']} "
                  f"(of {rep['frames_in_full_windows']} frames in full windows); load resends {load_resent}")
            for k, v in rep["stages_ms"].items():
                print(f"  {k:5s} p50 {v['p50']}  p95 {v['p95']}  max {v['max']} ms")
        except Exception as e:  # noqa: BLE001
            result = f"stopped: {e}"
            print(result, file=sys.stderr)
        finally:
            ser.close()
    hc.log_row(port.device, ids, "Grove Vision AI V2", f"console frun {a.seconds} s timing (no flash write)", str(a.inp), "-", "-",
               result)
    return 0 if result == "ok" else 1


def cmd_dump(a) -> int:
    """One still (fdbg 1, fstill), then fdump: the board's landmark input bytes and raw outputs to <out>.npz."""
    z = np.load(a.inp)
    print(f"still {a.index} of {a.inp}: fstill, then fdump of the landmark input and outputs -> {a.out}")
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
    with open(a.out.with_suffix(".log"), "w") as log:
        con = Console(ser, log)
        try:
            con.write("fdbg 1\n")
            if con.wait_for(("fdbg ",)) != "fdbg on":
                raise RuntimeError("fdbg not available on this image")
            r, resent, attempts = send_still(con, z["y"][a.index], z["lens"][a.index])
            d = con.tdump()
            sd_last = r["sd"][-1]["lmk_in"][0] if r.get("sd") else -1
            outs = {f"to{k}": np.frombuffer(v["data"], np.uint8) for k, v in d["to"].items()}
            np.savez(a.out, ti=np.frombuffer(d["ti"], np.uint8), ti_src=d["ti_src"], sd=d["sd"], sd_still=sd_last,
                     index=a.index, board=json.dumps(r), **outs)
            print(f"dump: input {len(d['ti'])} B src={d['ti_src']} crc={d['ti_crc']:08x} stage crc={d['sd']:08x} "
                  f"(still's last feed {sd_last:08x}); outputs " + ", ".join(f"{k}:{v['bytes']} B" for k, v in d["to"].items()))
            if d["ti_src"] == "none":
                result = "dump: no buffer holds the bytes the Invoke read"
        except Exception as e:  # noqa: BLE001
            result = f"stopped: {e}"
            print(result, file=sys.stderr)
        finally:
            ser.close()
    hc.log_row(port.device, ids, "Grove Vision AI V2", "console fdump (no flash write)", str(a.inp), "-", "-", result)
    return 0 if result == "ok" else 1


def cmd_dumpref(a) -> int:
    """The host reference on exactly the board's landmark input bytes (LiteRT, AUTO and BUILTIN_REF kernels), each output
    against the board's: max / mean |difference| in output steps, and the landmark output's in crop pixels (256 x 256)."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    d = np.load(a.dump)
    model = str(REPO / "firmware/we2/models/face_landmarks_v2_dp_a16w8.tflite")
    rep = dict(dump=str(a.dump), model=model, ti_src=str(d["ti_src"]), kernels={})
    for kind in ("AUTO", "BUILTIN_REF"):
        it = Interpreter(model, experimental_op_resolver_type=getattr(OpResolverType, kind))
        it.allocate_tensors()
        di = it.get_input_details()[0]
        it.set_tensor(di["index"], d["ti"].view(di["dtype"]).reshape(di["shape"]))
        it.invoke()
        res = {}
        for k, od in enumerate(it.get_output_details()):
            host = it.get_tensor(od["index"]).reshape(-1)
            key = f"to{k}"
            board = d[key].view(host.dtype) if key in d.files else None
            if board is None or board.size != host.size:
                res[od["name"]] = "no board output of this size at this index"
                continue
            diff = board.astype(np.int64) - host.astype(np.int64)
            e = dict(n=int(host.size), max_abs_steps=int(np.abs(diff).max()), mean_abs_steps=float(np.abs(diff).mean()),
                     equal_share=float((diff == 0).mean()), scale=float(od["quantization"][0]))
            if host.size == 1434:
                xy = (np.abs(diff).reshape(478, 3)[:, :2] * od["quantization"][0])
                e.update(max_abs_crop_px=float(xy.max()), mean_abs_crop_px=float(xy.mean()))
            res[od["name"]] = e
        rep["kernels"][kind] = res
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0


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
                lm_bit_identical=exact, lm_mean_px=stats(lm_mean), lm_max_px=stats(lm_max), gaze_deg=stats(gz),
                ear=compare_ear(twin, device))


FF_EYE_OK = (0x0008, 0x0010)   # FRAME EYE_OK_R, EYE_OK_L


def compare_ear(twin: dict, device: list[dict]) -> dict | None:
    """Board vs twin eye fields on stills where both found a face: |lid| (EAR per eye, both eyes pooled) and |r_drowsy|
    differences (median / p95 / max; where both are finite), and agreement of the FRAME EYE_OK_R / EYE_OK_L bits. None if
    the twin file or the board lines carry no lid (twin files before 1e20209, console images before the inj lid field)."""
    if "lid" not in twin or not any("lid" in r for r in device):
        return None
    dl, dr, agree, n_ok, bit_exact = [], [], [0, 0], 0, 0
    for r in device:
        i = r["index"]
        if not (int(twin["face"][i]) and int(r["face"])) or r.get("lid") is None:
            continue
        a, b = np.asarray(r["lid"], np.float64).reshape(2), np.asarray(twin["lid"][i], np.float64).reshape(2)
        dl += [float(v) for v in np.abs(a - b) if np.isfinite(v)]
        bit_exact += int(np.array_equal(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32)))
        if r.get("r_drowsy") is not None and np.isfinite(r["r_drowsy"]) and np.isfinite(twin["r_drowsy"][i]):
            dr.append(abs(float(r["r_drowsy"]) - float(twin["r_drowsy"][i])))
        if "flags" in twin and "flags" in r:
            n_ok += 1
            for e in (0, 1):
                agree[e] += int(bool(int(r["flags"]) & FF_EYE_OK[e]) == bool(int(twin["flags"][i]) & FF_EYE_OK[e]))

    def st(x):
        x = np.asarray(x)
        return dict(n=int(len(x)), median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max())) if len(x) else None
    return dict(lid_abs=st(dl), r_drowsy_abs=st(dr), lid_bit_identical=bit_exact, eye_ok_stills=n_ok,
                eye_ok_agree_right=agree[0], eye_ok_agree_left=agree[1])


GATE_DEG = 0.3


def gate(twin: dict, device: list[dict]) -> dict:
    """Board vs twin gaze error on the same stills: per still where both give a valid gaze (FRAME bit 1), the angle to the
    label for each; the paired difference board - twin with its mean and t-based 95 % interval; the board-vs-twin gaze angle.
    Pass: |mean difference| <= GATE_DEG."""
    eb, et, dd, bt = [], [], [], []
    for r in device:
        i = r["index"]
        if not (int(r.get("flags", 0)) & 2 and int(twin["flags"][i]) & 2) or r.get("gaze") is None:
            continue
        lab = twin["label"][i]
        b, t = angle_deg(r["gaze"], lab), angle_deg(twin["gaze"][i], lab)
        if not (np.isfinite(b) and np.isfinite(t)):
            continue
        eb.append(b)
        et.append(t)
        dd.append(b - t)
        bt.append(angle_deg(r["gaze"], twin["gaze"][i]))
    n = len(dd)
    if n < 2:
        return dict(n=n, pass_=False, why="fewer than 2 stills valid on both")
    d = np.asarray(dd)
    from scipy import stats as st
    half = float(st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    a = np.asarray(bt)
    out = dict(n=n, board_error_deg=float(np.mean(eb)), twin_error_deg=float(np.mean(et)), mean_diff_deg=float(d.mean()),
               ci95_deg=[float(d.mean() - half), float(d.mean() + half)],
               board_vs_twin_angle_deg=dict(median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max())),
               valid_board_only=sum(1 for r in device if int(r.get("flags", 0)) & 2 and not int(twin["flags"][r["index"]]) & 2),
               valid_twin_only=sum(1 for r in device if not int(r.get("flags", 0)) & 2 and int(twin["flags"][r["index"]]) & 2),
               gate_deg=GATE_DEG, label="board (injected grey stills) vs host twin, same stills")
    out["pass"] = bool(abs(out["mean_diff_deg"]) <= GATE_DEG)
    return out


def cmd_gate(a) -> int:
    z = np.load(a.twin)
    if "label" not in z.files:
        print("the twin file has no labels: run prepare again (it stores label and the twin library)", file=sys.stderr)
        return 2
    dev = [json.loads(x) for x in Path(a.device).read_text().splitlines() if x.strip()]
    rep = gate({k: z[k] for k in ("flags", "gaze", "label")}, dev)
    rep["twin_lib"] = str(z["twin_lib"]) if "twin_lib" in z.files else "?"
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep.get("pass") else 1


def stages_report(twin_sd: list, device: list[dict]) -> dict:
    """Per still and feed, the first stage where board and twin part (twin_sd[i] = the twin's per-feed stage CRCs of still i)."""
    first, per = {}, []
    for r in device:
        i = r["index"]
        b, t = r.get("sd", []), twin_sd[i]
        fd = [first_diff(x, y) for x, y in zip(b, t)]
        if len(b) != len(t):
            fd.append("feeds")
        k = next((x for x in fd if x != "none"), "none")
        first[k] = first.get(k, 0) + 1
        per.append(dict(index=i, first=k, per_feed=fd))
    return dict(stills=len(per), first_stage_counts=first, stills_detail=per)


def cmd_stages(a) -> int:
    import ctypes as C
    sys.path.insert(0, str(REPO))
    from tools.gaze_eval import devpath as D
    z = np.load(a.twin)
    dev = [json.loads(x) for x in Path(a.device).read_text().splitlines() if x.strip()]
    D._init(D.SHIPPED)
    s, WL, L = D._W["s"], D._W["WL"], D._W["L"]
    s.lib.dpvh_sd_on.argtypes = [C.c_int]
    fid, tw = 0, []
    for i in range(max(r["index"] for r in dev) + 1):
        r, fid = twin_still(s, WL, L, z["y"][i], z["lens"][i], fid, sd=True)
        tw.append(r["sd"])
    rep = stages_report(tw, dev)
    print(json.dumps({k: v for k, v in rep.items() if k != "stills_detail"}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0


def cmd_compare(a) -> int:
    z = np.load(a.twin)
    dev = [json.loads(x) for x in Path(a.device).read_text().splitlines() if x.strip()]
    rep = compare({k: z[k] for k in ("face", "lm", "gaze", "lid", "r_drowsy", "flags") if k in z.files}, dev)
    print(json.dumps(rep, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--set", default="mpiifacegaze")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lib", default="", help="the twin's host library (default: the shipped build's); for a ridge image "
                                            "the host lib built with -DDPV_GAZE_RIDGE=1 and the same weights header")
    p.add_argument("--f4", action="store_true", help="wire the F4 models (R192 parts + E64m eye net) into the twin")
    p.add_argument("--half", action="store_true", help="each still as the half-resolution console face (320 x 240, 2 x 2 up)")
    p.add_argument("--pre", action="append", help="console line the board gets before the stills, repeatable; applied to the twin")
    p.add_argument("--shift", type=int, nargs=2, metavar=("DX", "DY"), help="move every still by DX, DY full-frame pixels")
    for name in ("send", "run"):
        p = sp.add_parser(name)
        p.add_argument("--in", dest="inp", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--go", action="store_true")
        p.add_argument("--vid-pid", default=DEF_VID_PID)
        p.add_argument("--usb-serial", default=DEF_SERIAL)
        if name == "send":
            p.add_argument("--limit", type=int)
            p.add_argument("--stages", action="store_true", help="fdbg 1: stage CRCs per injected frame (console builds with it)")
            p.add_argument("--pre", action="append", help="console line before the first still, repeatable (e.g. 'x lm 192')")
            p.add_argument("--half", action="store_true", help="F4 / split-frame console build: send each still at 320 x 240")
        else:
            p.add_argument("--index", type=int, default=0)
            p.add_argument("--seconds", type=int, default=300)
            p.add_argument("--run-pipeline", action="store_true", help="send the console's run first (no XIAO attached)")
    p = sp.add_parser("timing", help="one still held (frun): tim lines and per-frame median / p95 / worst")
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-pipeline", action="store_true", help="send the console's run first (no XIAO attached)")
    p.add_argument("--half", action="store_true", help="split-frame console build: send the still at 320 x 240")
    p.add_argument("--pre", action="append", help="console line before the run, repeatable (e.g. 'x trk 1', 'cam vts 1312')")
    p.add_argument("--go", action="store_true")
    p.add_argument("--vid-pid", default=DEF_VID_PID)
    p.add_argument("--usb-serial", default=DEF_SERIAL)
    p = sp.add_parser("dump", help="one still, then fdump: the board's landmark input bytes and raw outputs")
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--go", action="store_true")
    p.add_argument("--vid-pid", default=DEF_VID_PID)
    p.add_argument("--usb-serial", default=DEF_SERIAL)
    p = sp.add_parser("dumpref", help="host LiteRT (AUTO and reference kernels) on the dumped input against the board outputs")
    p.add_argument("--dump", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sp.add_parser("gate", help="board vs twin gaze error, paired 95 %% interval; pass |mean| <= 0.3 deg")
    p.add_argument("--twin", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sp.add_parser("compare")
    p.add_argument("--twin", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    p = sp.add_parser("stages", help="first stage where board and twin part (send --stages output against the twin)")
    p.add_argument("--twin", type=Path, required=True)
    p.add_argument("--device", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "send": cmd_send, "run": cmd_run, "compare": cmd_compare, "stages": cmd_stages,
            "dump": cmd_dump, "dumpref": cmd_dumpref, "gate": cmd_gate, "timing": cmd_timing}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
