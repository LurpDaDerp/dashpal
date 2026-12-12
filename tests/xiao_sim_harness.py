"""End-to-end host simulation of the XIAO app (firmware/host/xiao_sim, docs/rewrite/tracks/T8b.md).

A drive becomes a dp_link byte stream from the vision board (HELLO, one FRAME per frame, HEALTH at 1 Hz) with a modelled
capture-to-UART latency. The simulator runs the XIAO app's own main.cpp, the engine wrapper and dms_engine, the vision-board
link core and the Bluetooth link cores. The independent Python phone of tests/dp_phone.py (stored pairing, a sealed
session) sends its STATE every second and opens every sealed TX frame.

Then the same engine calls (the simulator's ENG trace: every FRAME with its mapped time and context, every tick,
recalibration and tag) go through dms, the Python reference, and what the phone received is checked against what dms's
adapter output says it should have received: EVENT records, STATUS state and flags, no ALERT frame; and what the buzzer
played is checked against the alerts dms gives.
"""
from __future__ import annotations

import math
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from dms import dp_link as DL
from dms.engine import Engine
from dms.frame import Context, Frame
from tests.test_ble_proto import ref_decode, ref_encode

try:
    from tests import dp_phone as dp
except ImportError:   # pragma: no cover
    dp = None

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / "firmware" / "host" / "xiao_sim"
BUILD = ROOT / "firmware" / "host" / "build"
BOOT = 0x9E3779B9
HELLO_CMD = ref_encode("COMMAND", {"op": 7, "arg": 0})

# ble_link.h
BLINK_MIN_S, BLINK_MAX_S, LIVE_S = 0.1, 0.5, 60.0
SF_CALIBRATED, SF_LIVE, SF_REAIM = 0x08, 0x40, 0x80
# dms events: sounds
SOUND_NONE, SOUND_CHIME, SOUND_WARNING, SOUND_CRITICAL = 0, 1, 2, 3   # 4 reserved (the removed no-face sound)
# a tier-1 advisory's one-shot on the buzzer (alerts.h): the chime, or with typed sounds its kind's figure once
# (SOUND_DISTRACTION_ONCE, SOUND_DROWSY_ONCE, SOUND_CAMERA_AIM, SOUND_UNSAFE_ONCE)
CHIME_SOUNDS = (SOUND_CHIME, 12, 13, 14, 15)
PHONE_CONT = {SOUND_WARNING: 1, SOUND_CRITICAL: 3}   # alert_sounds_phone_cont (no tier-2 drowsy warning in dms; code 6 reserved)
CHIME_SILENT = {"MONITORING_LIMITED", "FATIGUE_EARLY", "REPEATED_DISTRACTION"}   # alert_sounds_chimes


def build() -> None:
    r = subprocess.run([str(SIM_DIR / "build.sh")], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"xiao_sim build failed ({r.returncode}): {r.stdout[-2000:]} {r.stderr[-4000:]}")


# ------------------------------------------------------------------------------------------------ the vision board's bytes
def we2_frame(fr: Frame, frame_id: int, t_cap_us: int) -> DL.Frame:
    """The FRAME message the vision board would send for a dms Frame (its fields go over the wire as float32)."""
    f = lambda x: float(x)  # noqa: E731
    return DL.Frame(frame_id=frame_id, t_cap_us=t_cap_us, flags=int(fr.flags), gaze=tuple(map(f, fr.gaze)), ray=tuple(map(f, fr.ray)),
                    head_R=tuple(map(f, fr.head_R)), lid=tuple(map(f, fr.lid)), resid=f(fr.resid), r_drowsy=f(fr.r_drowsy),
                    head_pitch_deg=f(fr.head_pitch_deg), face_box=tuple(map(f, fr.face_box)), eye_px=tuple(map(f, fr.eye_px)),
                    iod_px=f(fr.iod_px), head_ypr_deg=tuple(map(f, fr.head_ypr_deg)), lm_box=tuple(map(f, fr.lm_box)), mar=f(fr.mar),
                    presence=f(fr.presence), det_score=f(fr.det_score), face_luma=0, scene_luma=0, orient_k=int(fr.orient_k), img_w=int(fr.img_w),
                    img_h=int(fr.img_h), proc_ms=80)


def dms_frame(m: DL.Frame, t: float) -> Frame:
    """The dms Frame the C engine sees for a received FRAME (dp_frame_t -> dms_frame_t in app_engine_dms.c)."""
    return Frame(t=t, flags=m.flags, gaze=tuple(m.gaze), ray=tuple(m.ray), head_R=tuple(m.head_R), lid=tuple(m.lid), resid=m.resid,
                 r_drowsy=m.r_drowsy, head_pitch_deg=m.head_pitch_deg, face_box=tuple(m.face_box), eye_px=tuple(m.eye_px), iod_px=m.iod_px,
                 head_ypr_deg=tuple(m.head_ypr_deg), lm_box=tuple(m.lm_box), mar=m.mar, presence=m.presence, det_score=m.det_score,
                 img_w=m.img_w, img_h=m.img_h, frame_id=m.frame_id, orient_k=m.orient_k)


@dataclass
class Drive:
    """A drive as timed inputs: (xiao_us, 'we2', packet bytes) and (xiao_us, 'state', speed_kmh or NaN), (xiao_us, 'line', text)."""
    items: list = field(default_factory=list)
    frames: dict = field(default_factory=dict)      # frame_id -> the FRAME message as decoded from its bytes
    rx_us: dict = field(default_factory=dict)       # frame_id -> XIAO receive time
    end_us: int = 0
    xiao_offset_s: float = 1.5                      # the timing make_drive used (input_mismatches checks the glue against it)
    latency_ms: float = 80.0
    jitter_ms: float = 20.0
    hello_us: int = 0
    states: list = field(default_factory=list)      # [(xiao_us, speed_kmh or NaN)]: the phone's STATEs, in time order


def make_drive(frames, *, xiao_offset_s=1.5, latency_ms=80.0, jitter_ms=20.0, seed=7, speed_fn=None, extra=(), health_err_fn=None):
    """frames: [(t_s WE2 capture time, dms Frame)], in time order. The XIAO receives each FRAME latency + jitter after its
    capture; its clock runs xiao_offset_s ahead of the vision board's. speed_fn(t_xiao_s) -> km/h (NaN: no speed) for the
    phone's STATE every second; extra: [(t_xiao_s, line)] simulator lines (CMD, BTN); health_err_fn(t_xiao_s) -> the HEALTH
    err_flags (default 0)."""
    rnd = random.Random(seed)
    d = Drive(xiao_offset_s=xiao_offset_s, latency_ms=latency_ms, jitter_ms=jitter_ms)
    seq = 0
    t0 = frames[0][0]
    hello_us = int((t0 + xiao_offset_s - 0.5) * 1e6)
    hello = DL.Hello(fw_major=4, fw_minor=0, fw_patch=0, img_w=640, img_h=480, caps=DL.CAP_GAZE | DL.CAP_VIEW | DL.CAP_ORIENT | DL.CAP_LENS)
    d.items.append((hello_us, "we2", DL.encode(hello, seq)))
    d.hello_us = hello_us
    seq += 1
    last_rx = hello_us
    for i, (t, fr) in enumerate(frames):
        t_cap_us = int(round(t * 1e6))
        rx = t_cap_us + int(xiao_offset_s * 1e6) + int(latency_ms * 1000) + rnd.randrange(int(jitter_ms * 1000) + 1)
        rx = max(rx, last_rx + 200)             # the UART delivers in order
        last_rx = rx
        m = we2_frame(fr, i + 1, t_cap_us)
        raw = DL.encode(m, seq & 0xFF)
        seq += 1
        d.items.append((rx, "we2", raw))
        d.frames[m.frame_id] = DL.Frame.unpack(raw[DL.HDR_LEN:-DL.CRC_LEN])
        d.rx_us[m.frame_id] = rx
    end_us = last_rx + 2_000_000
    k = 0
    t_h = hello_us + 400_000
    while t_h < end_us:
        h = DL.Health(temp_c=48, fps_x10=150, t_det_x10=114, t_lm_x10=360, t_gaze_x10=295, uptime_s=k + 1,
                      err_flags=int(health_err_fn(t_h * 1e-6)) if health_err_fn else 0)
        d.items.append((t_h, "we2", DL.encode(h, seq & 0xFF)))
        seq += 1
        k += 1
        t_h += 1_000_000
    if speed_fn is not None:
        t_s = hello_us + 100_000
        while t_s < end_us:
            d.items.append((t_s, "state", speed_fn(t_s * 1e-6)))
            d.states.append((t_s, speed_fn(t_s * 1e-6)))
            t_s += 1_000_000
    for t, line in extra:
        d.items.append((int(t * 1e6), "line", line))
    d.items.sort(key=lambda x: (x[0], 0 if x[1] == "state" else 1))
    d.end_us = end_us
    return d


def state_frame(speed_kmh) -> bytes:
    if speed_kmh is None or not math.isfinite(speed_kmh):
        return ref_encode("STATE", dict(flags=0x05, ttl_ds=30, speed_cms=0, local_min=0xFFFF, boot_id=BOOT, ack_seq=0))
    return ref_encode("STATE", dict(flags=0x0D, ttl_ds=30, speed_cms=int(round(speed_kmh / 0.036)), local_min=0xFFFF, boot_id=BOOT, ack_seq=0))


# ------------------------------------------------------------------------------------------------ the simulator
def _phone(seed: int):
    class Rng:
        def __init__(self, s):
            self.r = random.Random(s)

        def __call__(self, n):
            return self.r.randbytes(n)

    rng = Rng(seed)
    ph = dp.Phone(rng)
    ph.k_pair = rng(32)
    return ph


MAC = bytes.fromhex("f412fa0c9e01")


class XSim:
    """One simulator process with a phone on conn 1 (stored pairing, a session, HELLO)."""

    def __init__(self, binary: str = "xiao_sim", phone_seed: int = 30):
        self.ph = _phone(phone_seed)
        argv = [str(BUILD / binary), "--boot-id", f"{BOOT:08x}", "--seed", "1", "--phone", f"{self.ph.id_p.hex()}:{self.ph.k_pair.hex()}", "--trace"]   # --trace last: ble_sim reads its options in pairs
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.lines: list[str] = []
        self.rx_frames: list[tuple[str, dict]] = []   # every TX frame the phone opened, in order
        self.opened: set[str] = set()
        self.boot = self.send()
        self.send("C 1")
        self._session()
        self.rx(HELLO_CMD)

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.stdin.write("Q\n")
            self.p.stdin.flush()
            self.p.wait(timeout=20)

    def send(self, *lines: str) -> list[str]:
        for ln in lines:
            self.p.stdin.write(ln + "\n")
        self.p.stdin.write("CTXQ\n")
        self.p.stdin.flush()
        out = []
        while True:
            ln = self.p.stdout.readline()
            assert ln, f"the simulator exited: {out[-20:]}"
            ln = ln.rstrip("\n")
            if ln.startswith("CTX "):
                break
            out.append(ln)
        self.lines += out
        self._open(out)
        return out

    def _open(self, lines):
        for ln in lines:
            parts = ln.split()
            if not parts or parts[0] != "TX" or ln in self.opened:
                continue
            self.opened.add(ln)
            wire, plain = bytes.fromhex(parts[2]), bytes.fromhex(parts[3])
            if self.ph.sealer is not None:
                assert self.ph.sealer.open(wire) == plain
            self.rx_frames.append(ref_decode(plain, "tx"))

    def _aw(self, data: bytes):
        self.send(f"AW 1 {data.hex()}")

    def _ar(self) -> bytes:
        (ln,) = [x for x in self.send("AR 1") if x.startswith("AR 1 ")]
        return bytes.fromhex(ln.split()[2])

    def _session(self):
        (ln,) = [x for x in self.send("INFO 1") if x.startswith("INFO")]
        nc = dp.parse_info(bytes.fromhex(ln.split()[2]))["nc"]
        req, np_ = self.ph.session_req(MAC, nc)
        self._aw(req)
        resp = self._ar()
        assert resp[0] != dp.REC_RESULT, resp.hex()
        fin, keys = self.ph.session_fin(MAC, np_, resp)
        self._aw(fin)
        assert dp.R3_NAME[self._ar()[2]] == "R_OK"
        self.ph.up(keys)

    def rx(self, plain: bytes) -> list[str]:
        return self.send(f"RX 1 {self.ph.sealer.seal(plain).hex()}")

    def run(self, drive: Drive) -> None:
        """Feed the drive."""
        for t_us, kind, payload in drive.items:
            if kind == "we2":
                self.send(f"WE2 {t_us} {payload.hex()}")
            elif kind == "state":
                self.send(f"TU {t_us}")
                self.rx(state_frame(payload))
            else:
                self.send(f"TU {t_us}", payload)
        self.send(f"TU {drive.end_us}")
        self.trip = [ln for ln in self.send("TRIPLOG") if ln.startswith(("JL ", "JS "))]


# ------------------------------------------------------------------------------------------------ the ENG trace and dms
@dataclass
class Call:
    kind: str            # f frame, k tick, r recalibrate, g tag
    frame_id: int
    t: float
    now_us: int
    speed: float = math.nan
    live: float = 0.0
    paused: int = 0
    hello: int = 0
    status: int = 0
    camera_ok: int = 1
    sound: int = 0
    chime: int = 0
    level: int = 0
    eyes_closed: int = -1
    aim_state: int = 0
    calibrated: int = 0
    events: list = field(default_factory=list)   # (id, tier, audible, detail, t, t_start, value)
    dropped: int = 0
    aim_level: int = 0


def parse_trace(lines) -> list[Call]:
    calls = []
    for ln in lines:
        if not ln.startswith("ENG "):
            continue
        p = ln.split()
        kind, fid, t, now = p[1], int(p[2]), float(p[3]), int(p[4])
        if kind in "rg":
            calls.append(Call(kind, fid, t, now))
            continue
        bar = p.index("|")
        speed, live, paused, hello = float(p[5]), float(p[6]), int(p[7]), int(p[8])
        o = p[bar + 1:]
        c = Call(kind, fid, t, now, speed, live, paused, hello, status=int(o[0]), camera_ok=int(o[1]), sound=int(o[2]), chime=int(o[3]),
                 level=int(o[4]), eyes_closed=int(o[5]), aim_state=int(o[6]), calibrated=int(o[7]))
        n = int(o[8])
        for e in o[9:9 + n]:
            i, tier, aud, det, et, ets, ev = e.split(",")
            c.events.append((int(i), int(tier), int(aud), "" if det == "-" else det, float(et), float(ets), float(ev)))
        c.dropped = int(o[9 + n + 1])
        if len(o) > 9 + n + 2:
            c.aim_level = int(o[9 + n + 2])
        calls.append(c)
    return calls


def run_dms(calls: list[Call], frames: dict, cfg=None):
    """dms on exactly the simulator's engine calls. Returns [EngineOut or None] aligned with calls (None for r / g)."""
    eng = Engine(cfg)
    outs = []
    for c in calls:
        ctx = Context(speed_kmh=c.speed, phone_live=c.live, muted=False, paused=bool(c.paused), link_up=bool(c.hello))
        if c.kind == "f":
            outs.append(eng.step(dms_frame(frames[c.frame_id], c.t), ctx))
        elif c.kind == "k":
            outs.append(eng.tick(c.t, ctx))
        elif c.kind == "r":
            eng.force_recalibration(c.t)
            outs.append(None)
        else:
            eng.tag_last_alert(c.t)
            outs.append(None)
    return outs


def ev_tuple(e):
    return (e.id, e.tier, int(bool(e.audible)), e.detail or "", float(e.t), float(e.t_start), float(e.value))


def compare_calls(calls, outs, exact=True):
    """Per-call differences between the simulator's engine outputs and dms's: a list of (index, field, sim, dms)."""
    diffs = []
    for i, (c, o) in enumerate(zip(calls, outs)):
        if o is None:
            continue
        pairs = (("status", c.status, o.status), ("camera_ok", c.camera_ok, int(bool(o.camera_ok))), ("sound", c.sound, o.sound),
                 ("chime", c.chime, int(bool(o.chime))), ("level", c.level, o.critical_level), ("eyes_closed", c.eyes_closed, o.eyes_closed),
                 ("aim_state", c.aim_state, o.aim_state), ("aim_level", c.aim_level, o.aim_level),
                 ("calibrated", c.calibrated, int(bool(o.calibrated))),
                 ("dropped", c.dropped, int(bool(o.dropped))))
        for name, a, b in pairs:
            if a != b:
                diffs.append((i, name, a, b))
        ce = c.events
        pe = [ev_tuple(e) for e in o.events]
        if exact:
            if ce != pe:
                diffs.append((i, "events", ce, pe))
        elif [e[:4] for e in ce] != [e[:4] for e in pe]:
            diffs.append((i, "events", ce, pe))
    return diffs


# ------------------------------------------------------------------------------------------------ what the phone should get
def expected_events(calls, outs):
    """The EVENT records the phone should get: every event of monitored output (the WE2 has said hello, nothing pauses),
    as ble_link_make_event builds it (dms Event.ble_record)."""
    exp = []
    for c, o in zip(calls, outs):
        if o is None or not c.hello or c.paused:
            continue
        for e in o.events:
            r = e.ble_record()
            exp.append((r["ev"], r["tier_aud"], r["detail"], r["t_ms"], r["dur_ds"], r["value_x10"]))
    return exp


def got_events(sim):
    seen, out = set(), []
    for name, f in sim.rx_frames:
        if name == "EVENT" and f["seq"] not in seen:
            seen.add(f["seq"])
            out.append((f["ev"], f["tier_aud"], f["detail"], f["t_ms"], f["dur_ds"], f["value_x10"]))
    return out


def expected_buzzer(calls, outs):
    """What the buzzer should audibly play, from dms's sound and chime per output, through the app_sound_set /
    ble_link_on_sound rules: ("cont", code) each time the audible continuous alert changes to a new one (code: the alert
    sound code, alert_sounds_phone_cont), whether or not a phone is live; ("chime",) once per output with a chime.  Nothing
    goes to the phone."""
    exp = []
    audible = 0
    for c, o in zip(calls, outs):
        if o is None:
            continue
        routed = bool(c.hello) and not c.paused
        now = PHONE_CONT.get(o.sound, 0) if routed else 0
        if now != audible and now:
            exp.append(("cont", now))
        audible = now
        if routed and o.chime:
            if any(e.tier == 1 and e.audible and e.type not in CHIME_SILENT for e in o.events):
                exp.append(("chime",))
    return exp


def got_buzzer(sim):
    """ble_sim's PLAY cont lines (what the buzzer audibly plays: the request unless muted) and the engine's chimes (BZ1 1, or
    the advisory's typed one-shot)."""
    out = []
    for ln in sim.lines:
        p = ln.split()
        if ln.startswith("PLAY cont "):
            out.append(("cont", int(p[2])))
        elif ln.startswith("BZ1 ") and int(p[1]) in CHIME_SOUNDS:
            out.append(("chime",))
    return out


def input_mismatches(calls, drive: Drive, tol_s: float = 1e-6):
    """The engine inputs that the glue (main.cpp engine_task, link_clock.c, ble_gatt_context) gave, checked against the
    stream and the phone, independently of the ENG trace that run_dms copies (a time-mapping or context fault would
    otherwise be copied into the reference too):

    - a FRAME's engine time is its capture time on the XIAO clock plus the smallest link delay: capture + xiao_offset_s +
      latency, plus 0 .. jitter (the clock filter keeps the smallest delay seen), and never later than its receive time;
    - speed is the last STATE's speed the phone sent (NaN while it sends none), and phone_live is 1 once the phone has sent
      a STATE (every 1 s, ttl 3 s: always fresh after the first);
    - hello is 1 from the vision board's HELLO on, and paused stays 0 (no aiming stream or overheat in these drives).

    A call at the same microsecond as a STATE may see the STATE before or after it (the simulator advances the clock, then
    reads the STATE): both are accepted. Returns a list of (call, reason); empty when all agree."""
    import bisect
    st_t = [t for t, _ in drive.states]
    bad = []

    def same(a, b):
        return (math.isnan(a) and math.isnan(b)) or (not math.isnan(a) and not math.isnan(b) and abs(a - b) <= 0.05)

    for c in calls:
        if c.kind not in "fk":
            continue
        if c.kind == "f":
            m = drive.frames[c.frame_id]
            base = m.t_cap_us * 1e-6 + drive.xiao_offset_s + drive.latency_ms * 1e-3
            if not (base - tol_s <= c.t <= base + drive.jitter_ms * 1e-3 + tol_s):
                bad.append((c, f"engine t {c.t:.6f} outside capture+offset+latency {base:.6f} .. +{drive.jitter_ms:.0f} ms"))
            if c.t > drive.rx_us[c.frame_id] * 1e-6 + tol_s:
                bad.append((c, "engine t later than the receive time"))
        if bool(c.hello) != (c.now_us >= drive.hello_us):
            bad.append((c, f"hello {c.hello} at {c.now_us} (HELLO at {drive.hello_us})"))
        if c.paused:
            bad.append((c, "paused"))
        ok = False
        for j in {bisect.bisect_right(st_t, c.now_us), bisect.bisect_left(st_t, c.now_us)}:
            speed = drive.states[j - 1][1] if j else math.nan
            speed = math.nan if speed is None else float(speed)
            live = 1.0 if j else 0.0
            if same(c.speed, speed) and c.live == live:
                ok = True
        if not ok:
            bad.append((c, f"speed {c.speed} / phone_live {c.live} at {c.now_us} do not follow the phone's STATEs"))
    return bad


def platform_states(calls, outs, drive: Drive):
    """(now_us, state, flags) after every output, as main.cpp's finish_output sets it: 0 before the hello, 6 after 1 s
    without a FRAME (the link's stall), the engine's state otherwise; flags calibrated and live (ble_live_update)."""
    rx_sorted = sorted(drive.rx_us.values())
    hello_us = min(t for t, k, _ in drive.items if k == "we2")
    res = []
    live_closed, close_t, have_blink, blink_t, live = 0, 0.0, 0, 0.0, False
    import bisect
    for c, o in zip(calls, outs):
        if o is None:
            continue
        hello = c.now_us >= hello_us
        j = bisect.bisect_right(rx_sorted, c.now_us)
        last = rx_sorted[j - 1] if j else 0
        stall = c.now_us - last >= 1_000_000          # we2_link: from the last FRAME (or the boot)
        if not hello:   # booting; after the first RESETN pulse (5 s of silence from boot) a camera error
            st = 6 if c.now_us >= 5_000_000 else 0
        else:
            st = 6 if (stall or not o.camera_ok) else o.status
        monitoring = hello and not c.paused
        upd = None
        if c.kind == "f":
            upd = o.eyes_closed if drive.frames[c.frame_id].flags & DL.FF_FACE else -1
        elif st == 6:
            upd = -1
        if upd is not None:                           # main.cpp: s_es.live = monitoring && ble_live_update(...)
            if monitoring:
                if upd < 0:
                    live_closed = 0
                elif upd and not live_closed:
                    live_closed, close_t = 1, c.t
                elif not upd and live_closed:
                    live_closed = 0
                    dur = c.t - close_t
                    if BLINK_MIN_S - 1e-9 <= dur <= BLINK_MAX_S + 1e-9:
                        have_blink, blink_t = 1, c.t
                live = bool(have_blink and c.t - blink_t <= LIVE_S)
            else:
                live = False
        res.append((c.now_us, st, (SF_CALIBRATED if o.calibrated else 0) | (SF_LIVE if live else 0)))
    return res


def status_mismatches(sim, calls, outs, drive):
    """STATUS frames whose state, calibrated bit or LIVE bit differ from what main.cpp should have set (the last or the
    one-before-last output before the frame went out: a STATUS queued by the link tick in the same 20 ms step carries the
    state from before that step's engine output). Before any output: 0 booting."""
    import bisect
    ps = platform_states(calls, outs, drive)
    nows = [p[0] for p in ps]
    bad = []
    for name, f in sim.rx_frames:
        if name != "STATUS":
            continue
        j = bisect.bisect_right(nows, f["uptime_ms"] * 1000 + 999)
        cands = [ps[k] for k in (j - 1, j - 2) if k >= 0] or [(0, 0, 0)]
        if not any(c[1] == f["state"] and (f["flags"] & (SF_CALIBRATED | SF_LIVE)) == c[2] for c in cands):
            bad.append((f, cands))
    return bad


def lbw_drive(d, sl, sid, speed_kmh=62.0, speed_from_s=20.0):
    """One recorded LBW tune drive (build_engine/streams/lbw_tune.npz, the T4 replay streams) as a FRAME stream: every slot
    with an observation becomes a FRAME (no face: a FRAME with flags 0), slots without one send nothing. The phone sends no
    speed for the first speed_from_s seconds, then speed_kmh."""
    from dms import streams as S
    a, b = sl[sid][0]
    frames = [(fr.t, fr) for k, fr in (S.frame_at(d, i) for i in range(a, b)) if k >= 0]
    return make_drive(frames, speed_fn=lambda t: math.nan if t < speed_from_s else speed_kmh, seed=sid)


def synth_drive():
    """A synthetic 15 fps drive that reaches every alert path: calibration, a 5 s glance (LONG_GLANCE warning), 4.2 s of
    closed eyes (MICROSLEEP, SLEEP: critical, escalating), 9 s out of view at speed (no alert: a face out of view raises
    none), a console tag (NUISANCE_TAG) and a console recalibration. The phone's speed changes every second
    (58-64 km/h: changing readings)."""
    from tests.engine4_synth import Driver, Seg
    dr = Driver(fps=15.0, seed=3)
    dr.segs = [Seg(45), Seg(5, yaw=32), Seg(12), Seg(4.2, closed=True), Seg(12), Seg(9, face=False), Seg(25), Seg(60)]
    frames = [(fr.t, fr) for fr, _ in dr.frames()]
    extra = [(1.5 + 70.0, "CMD tag"), (1.5 + 125.0, "CMD calib")]
    return make_drive(frames, speed_fn=lambda t: 58.0 + (int(t) % 7), extra=extra, seed=11)


def reaim_drive():
    """A synthetic 15 fps drive for the re-aim severity: calibration, then the face slightly clipped at the right edge (gray)
    until the aim watch raises CAMERA_AIM (level 1), then mostly off the frame (red: past the vision board's gaze and head
    cut-offs, so gaze, eye, lid and head bits clear) until the level turns 3, then back in the frame, and a console "status". The phone
    reports 58-64 km/h (the watch observes)."""
    from tests.engine4_synth import Driver, Seg, clipped_box
    from dms.frame import F_EYE_OK_L, F_EYE_OK_R, F_GAZE, F_HEAD_PITCH, F_HEAD_R, F_LID, F_R_DROWSY
    cut = F_GAZE | F_EYE_OK_R | F_EYE_OK_L | F_LID | F_R_DROWSY | F_HEAD_R | F_HEAD_PITCH
    dr = Driver(fps=15.0, seed=5)
    dr.segs = [Seg(45), Seg(130, lm_box=clipped_box("right", 0.04)), Seg(100, lm_box=clipped_box("right", 0.30), gaze_ran=True, flags_off=cut),
               Seg(10)]
    frames = [(fr.t, fr) for fr, _ in dr.frames()]
    return make_drive(frames, speed_fn=lambda t: 58.0 + (int(t) % 7), extra=[(1.5 + 282.0, "CMD status")], seed=13)
