"""The PC as a RoadWise phone, on the air: one-tap pairing, sessions, the aiming stream and "forget me" against a real DashPal
(docs/BLE_PROTOCOL.md sections 2.2, 3, 4), over bleak, with the repository's independent Python phone (tests/dp_phone.py)
for every key and seal.  Run with the Windows venv (bleak + cryptography), the repo reached over \\\\wsl$:

    python tools/hw/ble_phone.py pair      --key K.json --out R.json [--stream-s 60]   # setup: pair, session, PAIRED, setup stream, commit
    python tools/hw/ble_phone.py reconnect --key K.json --out R.json [--stream-s 60]   # session with the stored key, re-aim stream
    python tools/hw/ble_phone.py forget    --key K.json --out R.json                   # session, COMMAND 4, then INFO shows the phone gone

The pairing window must be open (console `ble pair`).  No Windows pairing or bonding is made: the link has none.  Each run
appends one JSON record to --out: what was checked, every verdict, the times, and for a stream the image arrival times,
sizes, rate and losses (pictures are counted and sized, never kept).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests import dp_phone as dp  # noqa: E402

from bleak import BleakClient, BleakScanner  # noqa: E402

NAME = "DashPal-4D5E"
MAC = bytes.fromhex("68ee8f4f4d5e")


def uuid(x: str) -> str:
    return f"d5a1{x}-7b3e-4c8a-9f21-0c6e5a7d2b10"


C_INFO, C_TX, C_RX, C_AUTH, C_VIEW = (uuid(x) for x in ("0002", "0004", "0005", "0006", "0007"))
VEC = json.loads((ROOT / "tests/ble_vectors.json").read_text())
SCHEMA = {**VEC["schema"], **VEC["v3"]["schema"]}
FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "u64": "Q"}


def enc(name: str, **f) -> bytes:
    s = SCHEMA[name]
    return bytes([s["type"], 1]) + b"".join(struct.pack("<" + FMT[k], 0 if n == "rsv" else f[n]) for n, k in s["fields"])


def dec(raw: bytes, direction: str = "tx"):
    for name, s in SCHEMA.items():
        if s["type"] == raw[0] and s["dir"] == direction and len(raw) >= s["len"]:
            pos, out = 2, {}
            for n, k in s["fields"]:
                (v,) = struct.unpack_from("<" + FMT[k], raw, pos)
                pos += struct.calcsize("<" + FMT[k])
                if n != "rsv":
                    out[n] = v
            return name, out
    return "?", {"hex": raw.hex()}


class Link:
    def __init__(self, phone: dp.Phone, rec: dict) -> None:
        self.phone, self.rec = phone, rec
        self.client: BleakClient | None = None
        self.frames: list[tuple[float, str, dict]] = []
        self.asm = dp.ViewAssembler()
        self.acked = 0
        self.img_t: list[float] = []
        self.img_n: list[int] = []
        self.view_bad = 0
        self.tx_bad = 0
        self.disc_t: float | None = None
        self.boot_id = 0
        self.t0 = time.monotonic()
        self._keep: asyncio.Task | None = None

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    def log(self, msg: str) -> None:
        print(f"[{self.now():8.3f}] {msg}", flush=True)
        self.rec.setdefault("log", []).append(f"{self.now():.3f} {msg}")

    async def connect(self) -> None:
        addr = ":".join(f"{b:02X}" for b in MAC)   # the name rides in the scan response, which a weak signal often loses
        dev = await BleakScanner.find_device_by_filter(
            lambda d, adv: d.address.upper() == addr or (adv.local_name or d.name) == NAME, timeout=40.0)
        if dev is None:
            raise SystemExit(f"{NAME} not found in 40 s")
        t = self.now()
        self.client = BleakClient(dev, disconnected_callback=self._on_disc)
        await self.client.connect(timeout=20.0)
        self.rec.setdefault("connect_s", []).append(round(self.now() - t, 3))
        self.rec["mtu"] = self.client.mtu_size
        self.log(f"connected {dev.address} mtu {self.client.mtu_size}")

    def _on_disc(self, _c) -> None:
        self.disc_t = self.now()
        self.log("disconnected")

    async def info(self) -> dict:
        i = dp.parse_info(bytes(await self.client.read_gatt_char(C_INFO)))
        self.log(f"INFO proto {i['proto_min']}-{i['proto_max']} fw {i['fw']} phones {i['bond_count']} flags {i['flags']:#04x}")
        assert i["mac"] == MAC, i["mac"].hex()
        return i

    async def aw(self, data: bytes) -> None:
        await self.client.write_gatt_char(C_AUTH, data, response=True)

    async def ar(self) -> bytes:
        for _ in range(30):
            r = bytes(await self.client.read_gatt_char(C_AUTH))
            if r and r[0] != dp.REC_PENDING:
                return r
            await asyncio.sleep(0.1)
        raise SystemExit("AUTH stayed pending for 3 s")

    async def pair(self) -> str:
        i = await self.info()
        p = self.phone.pair_open(MAC, i["nc"])
        await self.aw(p.req)
        resp = await self.ar()
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME.get(resp[2], str(resp[2]))
        fin = self.phone.open_fin(p, resp)
        if fin is None:
            return "PROOF_D_BAD"
        await self.aw(fin)
        r = await self.ar()
        return dp.R3_NAME.get(r[2], str(r[2]))

    async def session(self) -> str:
        t = self.now()
        i = await self.info()
        req, np = self.phone.session_req(MAC, i["nc"])
        await self.aw(req)
        resp = await self.ar()
        if resp[0] == dp.REC_RESULT:
            return dp.R3_NAME.get(resp[2], str(resp[2]))
        got = self.phone.session_fin(MAC, np, resp)
        if got is None:
            return "PROOF_D_BAD"
        fin, keys = got
        await self.aw(fin)
        r = await self.ar()
        v = dp.R3_NAME.get(r[2], str(r[2]))
        if v == "R_OK":
            self.phone.up(keys)
            self.rec.setdefault("session_s", []).append(round(self.now() - t, 3))
            await self.client.start_notify(C_TX, self._on_tx)
            await self.client.start_notify(C_VIEW, self._on_view)
        return v

    def _on_tx(self, _ch, data: bytearray) -> None:
        got = self.phone.sealer.open(bytes(data))
        if isinstance(got, str):
            self.tx_bad += 1
            return
        name, f = dec(got)
        self.frames.append((self.now(), name, f))
        if name == "HELLO" and "boot_id" in f:
            self.boot_id = f["boot_id"]
        if name not in ("STATUS", "AIM", "TIME_ECHO"):
            self.log(f"TX {name} {f}")

    view_n = 0
    view_err = ""

    def _on_view(self, _ch, data: bytearray) -> None:
        self.view_n += 1
        try:
            self._on_view2(data)
        except Exception as e:   # a callback's exception is otherwise lost inside bleak
            if not self.view_err:
                self.view_err = repr(e)
                self.log(f"VIEW callback failed: {e!r}")

    def _on_view2(self, data: bytearray) -> None:
        rec = self.phone.sealer.open_view(bytes(data))
        if isinstance(rec, str):
            self.view_bad += 1
            return
        n_img = len(self.asm.images)
        self.asm.put(rec)
        if len(self.asm.images) > n_img:
            self.img_t.append(self.now())
            self.img_n.append(len(self.asm.images[-1][1]))
            self.asm.images.clear()   # counted and sized only; the picture is not kept
        while self.acked < len(self.asm.acks):
            f = self.asm.acks[self.acked]
            self.acked += 1
            asyncio.get_running_loop().create_task(self.send(enc("COMMAND", op=11, arg=f), quiet=True))

    async def send(self, frame: bytes, quiet: bool = False) -> None:
        if not quiet:
            self.log(f"RX {dec(frame, 'rx')}")
        await self.client.write_gatt_char(C_RX, self.phone.sealer.seal(frame), response=not quiet)

    async def wait(self, name: str, timeout: float = 3.0, pred=lambda f: True, since: int | None = None) -> dict | None:
        start = len(self.frames) if since is None else since
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for _t, n, f in self.frames[start:]:
                if n == name and pred(f):
                    return f
            await asyncio.sleep(0.05)
        return None

    async def keepalive(self) -> None:
        while True:
            if self.state_flags >= 0:   # -1: the phone goes quiet (connected, no STATE)
                self._kn = getattr(self, "_kn", 0) + 1   # a moving phone's speed never repeats exactly
                sp = self.state_speed_cms + (self._kn % 7) * 40 if self.state_speed_cms else 0
                await self.send(enc("STATE", flags=self.state_flags, ttl_ds=30, speed_cms=sp, local_min=0xFFFF,
                                    boot_id=self.boot_id, ack_seq=0), quiet=True)
            await asyncio.sleep(0.9)

    compact = False        # ask for compact pictures (COMMAND 10 arg 3)
    save_jpeg = ""         # write the stream's last picture here (bench checks of the picture itself)
    state_flags = 0        # STATE flags of the keepalive: 1 can play, 2 buzzer too, 4 drive active, 8 speed valid
    state_speed_cms = 0

    async def phases(self, spec: str) -> list:
        """spec "flags:seconds,flags:seconds,...": the keepalive's STATE flags for each stretch (flags -1 = no STATE);
        returns, per stretch, the STATUS states, ALERTs and EVENTs the dashcam sent in it."""
        out = []
        for part in spec.split(","):
            fl, secs = part.split(":")
            self.state_flags = int(fl, 0)
            self.state_speed_cms = 1500 if self.state_flags > 0 and self.state_flags & 8 else 0
            mark = len(self.frames)
            self.log(f"PHASE flags {fl} for {secs} s")
            await asyncio.sleep(float(secs))
            fr = self.frames[mark:]
            out.append({"flags": int(fl, 0), "s": float(secs),
                        "status_states": [f["state"] for _t, n, f in fr if n == "STATUS"],
                        "status_flags": sorted({f["flags"] for _t, n, f in fr if n == "STATUS"}),
                        "alerts": [(f["sound"], f["tier"], f["route"]) for _t, n, f in fr if n == "ALERT"],
                        "alert_stops": sum(1 for _t, n, _f in fr if n == "ALERT_STOP"),
                        "fallbacks": sum(1 for _t, n, _f in fr if n == "ALERT_FALLBACK"),
                        "events": [f["ev"] for _t, n, f in fr if n == "EVENT"]})
        return out

    def start_keepalive(self) -> None:
        self._keep = asyncio.get_running_loop().create_task(self.keepalive())

    async def stream(self, seconds: float) -> dict:
        self.asm.start()
        self.img_t.clear()
        self.img_n.clear()
        acks0 = len(self.asm.acks)
        mark = len(self.frames)
        self.asm.compact = bool(self.compact)
        await self.send(enc("COMMAND", op=10, arg=3 if self.compact else 1))
        vs = await self.wait("VIEW_STATE", 3.0, since=mark)
        out: dict = {"view_state": vs}
        if not vs or not vs.get("on"):
            return out
        await asyncio.sleep(seconds)
        mark = len(self.frames)
        await self.send(enc("COMMAND", op=10, arg=0))
        out["stop_state"] = await self.wait("VIEW_STATE", 3.0, since=mark)
        t = self.img_t
        if len(t) >= 2:
            gaps = sorted(b - a for a, b in zip(t, t[1:]))
            out.update(images=len(t), rate_per_s=round((len(t) - 1) / (t[-1] - t[0]), 2),
                       gap_ms_p50=round(1000 * statistics.median(gaps), 1),
                       gap_ms_p95=round(1000 * gaps[int(0.95 * (len(gaps) - 1))], 1),
                       gap_ms_max=round(1000 * gaps[-1], 1), bytes_mean=round(statistics.mean(self.img_n)),
                       bytes_max=max(self.img_n))
        out["kinds"] = {k: self.asm.kinds.count(k) for k in sorted(set(self.asm.kinds))}
        out["no_header"] = self.asm.no_header
        out["jpeg_ok"] = sum(1 for _f, j in self.asm.images if j[:2] == b"\xff\xd8" and j[-2:] == b"\xff\xd9")
        out["dims"] = sorted({dp_jpeg_dims(j) for _f, j in self.asm.images})
        if self.save_jpeg and self.asm.images:
            Path(self.save_jpeg).write_bytes(self.asm.images[-1][1])
        out["view_records"], out["view_err"] = self.view_n, self.view_err
        out["acks_sent"] = len(self.asm.acks) - acks0
        out["given_up"] = out["acks_sent"] - len(t)
        out["view_bad"] = self.view_bad
        out["aim_frames"] = sum(1 for _t, n, _f in self.frames if n == "AIM")
        return out


def dp_jpeg_dims(j: bytes):
    """(width, height) from the JPEG's SOF0 segment, or None"""
    i = 2
    while i + 4 <= len(j) and j[i] == 0xFF:
        m, n = j[i + 1], (j[i + 2] << 8) | j[i + 3]
        if m == 0xC0 and i + 9 <= len(j):
            return ((j[i + 7] << 8) | j[i + 8], (j[i + 5] << 8) | j[i + 6])
        if m == 0xDA:
            break
        i += 2 + n
    return None


def save_key(path: Path, ph: dp.Phone) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id_p": ph.id_p.hex(), "k_pair": ph.k_pair.hex()}))


def load_key(path: Path) -> dp.Phone:
    k = json.loads(path.read_text())
    ph = dp.Phone(os.urandom, bytes.fromhex(k["id_p"]))
    ph.k_pair = bytes.fromhex(k["k_pair"])
    return ph


async def run(a) -> dict:
    rec: dict = {"test": a.cmd, "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    ph = dp.Phone(os.urandom) if a.cmd == "pair" else load_key(a.key)
    L = Link(ph, rec)
    L.compact, L.save_jpeg = a.compact, a.save_jpeg
    await L.connect()
    try:
        if a.cmd == "pair":
            i = await L.info()
            rec["window_open"] = bool(i["flags"] & 1)
            rec["pair"] = await L.pair()
            if rec["pair"] != "R_OK":
                return rec
            rec["session"] = await L.session()
            if rec["session"] != "R_OK":
                return rec
            await L.send(enc("COMMAND", op=7, arg=0))
            rec["hello"] = await L.wait("HELLO", 3.0, since=0)
            L.start_keepalive()
            await L.send(enc("COMMAND", op=5, arg=0))
            rec["paired_frame"] = await L.wait("PAIRED", 3.0, since=0)
            if a.stream_s > 0:
                rec["stream"] = await L.stream(a.stream_s)
            mark = len(L.frames)
            await L.send(enc("COMMAND", op=8, arg=0))
            rec["commit"] = await L.wait("SETUP_RESULT", 5.0, lambda f: f.get("op") == 8, since=mark)
            if rec["commit"] and rec["commit"].get("code") == 0:
                save_key(a.key, ph)
                rec["key_saved"] = str(a.key)
        elif a.cmd == "reconnect":
            rec["session"] = await L.session()
            if rec["session"] != "R_OK":
                return rec
            await L.send(enc("COMMAND", op=7, arg=0))
            rec["hello"] = await L.wait("HELLO", 3.0, since=0)
            L.start_keepalive()
            await asyncio.sleep(0.5)   # the first STATE must be in before COMMAND 10 (the stream's own-STATE gate)
            if a.phases:
                rec["phases"] = await L.phases(a.phases)
            elif a.stream_s > 0:
                rec["stream"] = await L.stream(a.stream_s)
        elif a.cmd == "forget":
            rec["session"] = await L.session()
            if rec["session"] != "R_OK":
                return rec
            await L.send(enc("COMMAND", op=7, arg=0))
            rec["hello"] = await L.wait("HELLO", 3.0, since=0)
            t = L.now()
            await L.send(enc("COMMAND", op=4, arg=0))
            for _ in range(100):
                if L.disc_t is not None:
                    break
                await asyncio.sleep(0.1)
            rec["forget_disconnect_s"] = None if L.disc_t is None else round(L.disc_t - t, 3)
            await asyncio.sleep(3.0)
            L2 = Link(ph, rec)
            await L2.connect()
            i = await L2.info()
            rec["phones_after"] = i["bond_count"]
            rec["session_after_forget"] = await L2.session()
            if L2.client.is_connected:
                await L2.client.disconnect()
        rec["tx_bad"] = L.tx_bad
        rec["frames"] = sorted({n for _t, n, _f in L.frames})
    finally:
        if L._keep:
            L._keep.cancel()
        if L.client and L.client.is_connected:
            await L.client.disconnect()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pair", "reconnect", "forget"))
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stream-s", type=float, default=60.0)
    ap.add_argument("--compact", action="store_true", help="ask for compact pictures (COMMAND 10 arg 3)")
    ap.add_argument("--save-jpeg", default="", help="write the stream's last picture to this file")
    ap.add_argument("--phases", default="", help='reconnect only: "flags:seconds,..." STATE flags per stretch (-1 = no STATE)')
    a = ap.parse_args()
    rec = asyncio.run(run(a))
    with a.out.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "log"}, default=str, indent=1))


if __name__ == "__main__":
    main()
