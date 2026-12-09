"""The WE2 <-> XIAO link codec, version 1 (firmware/common/dp_link, docs/LINK_PROTOCOL.md, ARCHITECTURE.md section 6).

Checks the C codec and its Python twin (dms/dp_link.py) against each other and against fixed rules:

- CRC-16/CCITT-FALSE known-answer vectors (C, Python, and Python's binascii.crc_hqx as an independent reference);
- golden whole packets written out by hand (CRC from binascii.crc_hqx) that both encoders and both decoders must match;
- every message type and every CONTROL op round-trips C -> Python and Python -> C, byte for byte;
- the C and Python stream decoders give the same packets, errors and statistics on adversarial streams: random
  garbage, truncated packets, flipped bits, false syncs with large lengths, ESP32-S3 ROM boot text sent at 115200 baud
  and received at 921600, back-to-back packets and maximum-length payloads;
- the C fuzzer (built with -fsanitize=address,undefined) finds no crash, no accepted packet with 1 to 3 flipped bits,
  a false-accept rate for random CRCs that matches 2^-16, and no lost packet that is not explained by an accepted
  damaged packet just before it;
- the decoder wipes every byte it is done with (no aiming-picture bytes stay behind) and the idle rule never drops a
  complete packet;
- the codec compiles warning-free for the Cortex-M55 and the ESP32-S3;
- the byte tables in docs/LINK_PROTOCOL.md (CONTROL included) match the codec's layouts.

The C is built by firmware/host/dp_link/Makefile (make is run once per session; it rebuilds only what changed).
"""

from __future__ import annotations

import binascii
import bisect
import json
import math
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from dms import dp_link as L

ROOT = Path(__file__).resolve().parents[1]
HOST_DIR = ROOT / "firmware/host/dp_link"
BUILD = HOST_DIR / "build"
HOST = BUILD / "dp_link_host"
ASAN = BUILD / "dp_link_host_asan"
DOC = ROOT / "docs/LINK_PROTOCOL.md"


@pytest.fixture(scope="session")
def built() -> Path:
    if not shutil.which("make") or not (shutil.which("cc") or shutil.which("gcc")):
        pytest.skip("no C toolchain")
    subprocess.run(["make", "-s", "-C", str(HOST_DIR), "all"], check=True)
    return HOST


def run(binary: Path, *args: str, data: bytes = b"", timeout: float = 600) -> str:
    r = subprocess.run([str(binary), *args], input=data, capture_output=True, timeout=timeout)
    assert r.returncode == 0, f"{binary.name} {' '.join(args)} failed ({r.returncode}): {r.stderr.decode()[-2000:]}"
    return r.stdout.decode()


def quiet_nan(u: int) -> int:
    """Python turns a signalling NaN into a quiet one when it reads a float (C keeps the bits). Only payloads made of
    random bytes can hold one; senders use quiet NaNs. Applied to C's output before comparing with Python's."""
    return u | 0x400000 if (u >> 23) & 0xFF == 0xFF and u & 0x7FFFFF else u


def _quiet_line(line: dict) -> dict:
    if line.get("type") == L.T_FRAME and "msg" in line:
        m = line["msg"]
        for name, code, n in L.Frame.LAYOUT:
            if code == "f":
                m[name] = [quiet_nan(u) for u in m[name]] if n > 1 else quiet_nan(m[name])
    return line


def c_dump(data: bytes, idle_every: int = 0, flush: bool = False, binary: Path = HOST) -> list[dict]:
    out = run(binary, "dump", str(idle_every), "1" if flush else "0", data=data)
    return [_quiet_line(json.loads(line)) for line in out.splitlines()]


# --------------------------------------------------------------------------------------------- canonical form
# Same form as dp_link_host.c prints: floats as IEEE-754 bit patterns, bytes as lowercase hex.

def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def canonical(msg) -> dict:
    if isinstance(msg, L.Log):
        return {"text": bytes(msg.text).hex()}
    if isinstance(msg, L.View):
        return {"pic_id": msg.pic_id, "chunk": msg.chunk, "nchunks": msg.nchunks, "frame_id": msg.frame_id,
                "data": msg.data.hex()}
    if isinstance(msg, L.Control):
        d = {"op": msg.op}
        if msg.op == L.OP_VIEW_START:
            d["view_rate"] = msg.view_rate
        elif msg.op == L.OP_SET_ORIENT:
            d["orient_k"] = msg.orient_k
        elif msg.op == L.OP_SET_LENS:
            d["lens"] = [f2u(v) for v in msg.lens]
        return d
    d = {}
    for name, code, n in msg.LAYOUT:
        v = getattr(msg, name)
        if code == "s":
            d[name] = bytes(v).hex()
        elif code == "f":
            d[name] = [f2u(x) for x in v] if n > 1 else f2u(v)
        else:
            d[name] = list(v) if n > 1 else v
    return d


def pkt_line(p: L.Packet) -> dict:
    d = {"type": p.type, "seq": p.seq, "len": len(p.payload)}
    try:
        msg = L.decode(p)
    except L.DecodeError as e:
        d["rc"] = e.code
        d["payload"] = p.payload.hex()
        return d
    d["rc"] = 0
    d["msg"] = canonical(msg)
    return d


def py_dump(data: bytes, idle_every: int = 0, flush: bool = False) -> list[dict]:
    """The Python twin of `dp_link_host dump`."""
    dec, vrx, out = L.StreamDecoder(), L.ViewReassembler(), []

    def handle(p: L.Packet) -> None:
        out.append(pkt_line(p))
        if p.type == L.T_VIEW:
            try:
                v = L.View.unpack(p.payload)
            except L.DecodeError:
                return
            rc = vrx.push(v)
            if rc == 1:
                pic, fid, pid = vrx.picture
                out.append({"view_complete": {"pic_id": pid, "frame_id": fid, "data": pic.hex()}})
                vrx.release()
            elif rc < 0:
                out.append({"view_drop": rc})

    step = idle_every if idle_every > 0 else max(1, len(data))
    for i in range(0, len(data), step):
        for p in dec.feed(data[i:i + step]):
            handle(p)
        if idle_every > 0 and i + step <= len(data) and dec.pending:
            dec.idle()
            while (p := dec.poll()) is not None:
                handle(p)
    if flush:
        for p in dec.flush():
            handle(p)
    out.append({"stats": dict(dec.stats), "pending": dec.pending, "view_completed": vrx.completed,
                "view_dropped": vrx.dropped})
    return out


# --------------------------------------------------------------------------------------------- random messages

def rnd_f32(rng: random.Random) -> float:
    c = rng.randrange(10)
    if c < 4:
        return u2f(f2u(rng.uniform(-1000, 1000)))
    if c < 5:
        return u2f(rng.choice([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F7FFFFF, 0x00800000,
                               0x00000001, 0x3F800000]))
    u = rng.getrandbits(32)
    if (u >> 23) & 0xFF == 0xFF and u & 0x7FFFFF:
        u |= 0x400000                                      # quiet NaN (see dms/dp_link.py on signalling NaNs)
    return u2f(u)


def rnd_msg(rng: random.Random, kind: int | None = None):
    kind = rng.choice(list(L.MESSAGES)) if kind is None else kind
    r8, r16, r32 = (lambda: rng.getrandbits(8)), (lambda: rng.getrandbits(16)), (lambda: rng.getrandbits(32))
    if kind == L.T_HELLO:
        return L.Hello(r8(), r8(), r8(), r8(), rng.randbytes(8), rng.randbytes(8), rng.randbytes(8), r16(), r16(), r32())
    if kind == L.T_FRAME:
        kw = {}
        for name, code, n in L.Frame.LAYOUT:
            if code == "f":
                kw[name] = tuple(rnd_f32(rng) for _ in range(n)) if n > 1 else rnd_f32(rng)
            else:
                kw[name] = rng.getrandbits(8 * struct.calcsize(code))
        return L.Frame(**kw)
    if kind == L.T_HEALTH:
        return L.Health(rng.randrange(-128, 128), r16(), r16(), r16(), r16(), r32(), r32(), r8(), r8(), r32())
    if kind == L.T_VIEW:
        n = rng.randrange(1, 256)
        size = L.VIEW_CHUNK_MAX if rng.random() < 0.25 else rng.randrange(1, L.VIEW_CHUNK_MAX + 1)
        return L.View(r16(), rng.randrange(n), n, r32(), rng.randbytes(size))
    if kind == L.T_LOG:
        size = L.MAX_PAYLOAD if rng.random() < 0.25 else rng.randrange(0, L.MAX_PAYLOAD + 1)
        return L.Log(rng.randbytes(size))
    if kind == L.T_ACK:
        return L.Ack(r8(), rng.randrange(4))
    op = rng.randrange(1, 9)
    c = L.Control(op)
    if op == L.OP_VIEW_START:
        c.view_rate = rng.randrange(1, L.VIEW_RATE_MAX + 1)
    elif op == L.OP_SET_ORIENT:
        c.orient_k = rng.choice([0, 1, 2, 3, 255])
    elif op == L.OP_SET_LENS:
        c.lens = tuple(u2f(f2u(v)) for v in (rng.uniform(100, 1100), rng.uniform(100, 1100), rng.uniform(0, 640),
                                             rng.uniform(0, 480), rng.uniform(-1, 1), rng.uniform(-1, 1)))
    return c


# --------------------------------------------------------------------------------------------- ESP32-S3 boot text
# Representative ESP32-S3 ROM and second-stage bootloader output (the format the ROM prints on UART0 TX = GPIO43 at
# every reset). Not captured from this board: the device is not assembled.

ROM_POWERON = (
    b"ESP-ROM:esp32s3-20210327\r\n"
    b"Build:Mar 27 2021\r\n"
    b"rst:0x1 (POWERON),boot:0x8 (SPI_FAST_FLASH_BOOT)\r\n"
    b"SPIWP:0xee\r\n"
    b"mode:DIO, clock div:1\r\n"
    b"load:0x3fce2810,len:0x178c\r\n"
    b"load:0x403c8700,len:0x4\r\n"
    b"load:0x403c8704,len:0xcb8\r\n"
    b"load:0x403cb700,len:0x2db0\r\n"
    b"entry 0x403c8914\r\n"
)
ROM_SWRESET = (
    b"ESP-ROM:esp32s3-20210327\r\n"
    b"Build:Mar 27 2021\r\n"
    b"rst:0xc (RTC_SW_CPU_RST),boot:0x8 (SPI_FAST_FLASH_BOOT)\r\n"
    b"Saved PC:0x40375e7d\r\n"
    b"SPIWP:0xee\r\n"
    b"mode:DIO, clock div:1\r\n"
    b"load:0x3fce2810,len:0x178c\r\n"
    b"entry 0x403c8914\r\n"
)
IDF_BOOTLOADER = (
    b"\x1b[0;32mI (24) boot: ESP-IDF v5.5 2nd stage bootloader\x1b[0m\r\n"
    b"\x1b[0;32mI (24) boot: compile time Nov 29 2026 10:00:00\x1b[0m\r\n"
    b"\x1b[0;32mI (25) boot: Multicore bootloader\x1b[0m\r\n"
    b"\x1b[0;32mI (27) boot: chip revision: v0.2\x1b[0m\r\n"
    b"\x1b[0;32mI (31) boot.esp32s3: Boot SPI Speed : 80MHz\x1b[0m\r\n"
    b"\x1b[0;32mI (45) boot: Enabling RNG early entropy source...\x1b[0m\r\n"
)


def uart_resample(data: bytes, rng: random.Random, src_baud: float = 115200, dst_baud: float = 921600,
                  clock_err: float = 0.0, gap_bits: float = 0.0, rearm: str = "edge") -> bytes:
    """Bytes a UART receiver at dst_baud (8N1, sampling mid-bit) reads from a line driven at src_baud. Bytes with a
    framing error are delivered too (the worst case for the decoder). rearm="edge": after a byte the receiver waits for
    the next high-to-low edge. rearm="level": a receiver that finds the line still low after the stop-bit sample takes
    that as the next start bit at once (many UARTs do this after a framing error), so long low runs give more 0x00."""
    ts = 1.0 / src_baud
    times, levels, t = [0.0], [1], 20 * ts

    def add(level: int, dur: float) -> None:
        nonlocal t
        if levels[-1] != level:
            times.append(t)
            levels.append(level)
        t += dur

    for b in data:
        add(0, ts)
        for k in range(8):
            add((b >> k) & 1, ts)
        add(1, ts * (1 + rng.random() * gap_bits))
    add(1, 20 * ts)
    falls = [times[i] for i in range(1, len(times)) if levels[i] == 0]

    def level(x: float) -> int:
        return levels[bisect.bisect_right(times, x) - 1]

    tb = 1.0 / (dst_baud * (1 + clock_err))
    out, now = bytearray(), rng.random() * tb
    while True:
        if rearm == "level" and out and level(now) == 0:
            t0 = now + rng.random() * tb / 16           # line still low after a framing error: next start at once
        else:
            i = bisect.bisect_left(falls, now)
            if i == len(falls):
                return bytes(out)
            t0 = falls[i] + rng.random() * tb / 16      # start detected at the next 16x sample tick
        if level(t0 + 0.5 * tb):                        # glitch, not a start bit
            now = t0 + 0.5 * tb
            continue
        out.append(sum(level(t0 + (k + 1.5) * tb) << k for k in range(8)))
        now = t0 + 9.5 * tb


def boot_noise(rng: random.Random, rearm: str = "edge") -> bytes:
    text = rng.choice([ROM_POWERON, ROM_SWRESET]) + (IDF_BOOTLOADER if rng.random() < 0.5 else b"")
    return uart_resample(text, rng, clock_err=rng.uniform(-0.03, 0.03), gap_bits=rng.choice([0.0, 0.0, 2.0]),
                         rearm=rearm)


# --------------------------------------------------------------------------------------------- tests

CRC_VECTORS = [(b"123456789", 0x29B1), (b"", 0xFFFF), (b"A", 0xB915), (b"\x00", 0xE1F0), (bytes(range(256)), 0x3FBD),
               (b"\xff" * 4, 0x1D0F)]


def test_crc_known_answers(built):
    for data, want in CRC_VECTORS:
        assert L.crc16(data) == want
        assert binascii.crc_hqx(data, 0xFFFF) == want              # independent implementation of the same CRC
        assert run(built, "crc", data=data).strip() == f"0x{want:04X}"
    rng = random.Random(1)
    for _ in range(200):
        d = rng.randbytes(rng.randrange(0, 1100))
        assert L.crc16(d) == binascii.crc_hqx(d, 0xFFFF)


# Whole packets written out by hand, independent of both codecs: header and payload bytes from the tables in
# docs/LINK_PROTOCOL.md, CRC from binascii.crc_hqx over bytes 2 .. end-2, stored little-endian (checked below).
GOLDEN = [
    # CONTROL seq 7: SET_ORIENT k = 2
    ("a55a01810702000502248d", L.Control(L.OP_SET_ORIENT, orient_k=2), 7),
    # ACK seq 0x2A: ack_seq 7, status 0
    ("a55a01062a02000700abfe", L.Ack(7, L.ACK_OK), 0x2A),
    # HEALTH seq 0xFF: temp -5, fps 15.0, det 11.4 ms, lm 141.5 ms, gaze 29.5 ms, dropped 0x01020304,
    # err 0x80000001, orient 1 locked, uptime 3600 s
    ("a55a0103ff1700" "fb" "9600" "7200" "8705" "2701" "04030201" "01000080" "01" "01" "100e0000" "03aa",
     L.Health(-5, 150, 114, 1415, 295, 0x01020304, 0x80000001, 1, 1, 3600), 0xFF),
]


def test_golden_packets(built):
    c_lines = run(built, "golden").split()
    assert len(c_lines) == len(GOLDEN)
    for (hexs, msg, seq), c_hex in zip(GOLDEN, c_lines):
        raw = bytes.fromhex(hexs)
        assert raw[-2:] == binascii.crc_hqx(raw[2:-2], 0xFFFF).to_bytes(2, "little")   # CRC range and byte order
        assert raw[5] | raw[6] << 8 == len(raw) - 9                                    # len position and value
        assert c_hex == hexs                                                           # C encoder
        assert L.encode(msg, seq) == raw                                               # Python encoder
        pkts = L.StreamDecoder().feed(raw)                                             # Python decoder
        assert len(pkts) == 1 and pkts[0].seq == seq and L.decode(pkts[0]) == msg
        got = c_dump(raw)                                                              # C decoder
        assert got[0] == {"type": msg.TYPE, "seq": seq, "len": len(raw) - 9, "rc": 0, "msg": canonical(msg)}


def test_c_selftest(built):
    assert run(built, "selftest").strip() == "selftest: ok"
    assert run(ASAN, "selftest").strip() == "selftest: ok"


def test_c_to_python_roundtrip(built):
    n = 3000
    bin_path, json_path = BUILD / "roundtrip_c.bin", BUILD / "roundtrip_c.jsonl"   # inside the repo (rules: no /tmp)
    run(built, "gen", "7", str(n), str(bin_path), str(json_path))
    stream = bin_path.read_bytes()
    want = [json.loads(x) for x in json_path.read_text().splitlines()]
    dec = L.StreamDecoder()
    pkts = dec.feed(stream)
    assert len(pkts) == n == len(want)
    assert dec.stats == dict(packets=n, err_ver=0, err_len=0, err_crc=0, err_timeout=0, skipped=0)
    again = bytearray()
    for p, w in zip(pkts, want):
        assert pkt_line(p) == w
        again += L.encode(L.decode(p), p.seq)
    assert bytes(again) == stream                                 # Python encoder gives the C encoder's bytes
    types = {w["type"] for w in want}
    ops = {w["msg"]["op"] for w in want if w["type"] == L.T_CONTROL}
    assert types == set(L.MESSAGES) and ops == set(L.CONTROL_LEN)
    assert any(w["type"] == L.T_LOG and w["len"] == L.MAX_PAYLOAD for w in want)
    assert any(w["type"] == L.T_VIEW and w["len"] == L.VIEW_HDR_LEN + L.VIEW_CHUNK_MAX for w in want)


def test_python_to_c_roundtrip(built):
    rng = random.Random(8)
    msgs = [rnd_msg(rng, t) for t in L.MESSAGES for _ in range(3)]
    msgs += [L.Control(op, view_rate=4, orient_k=255, lens=(500.0, 500.0, 320.0, 240.0, -0.25, 0.0625))
             for op in L.CONTROL_LEN]
    msgs += [L.Log(b"x" * L.MAX_PAYLOAD), L.Log(b""), L.View(1, 0, 1, 2, bytes(range(256)) * 3 + b"\xa5\x5a" * 116)]
    msgs += [rnd_msg(rng) for _ in range(2000)]
    stream = b"".join(L.encode(m, i & 0xFF) for i, m in enumerate(msgs))
    got = c_dump(stream)
    stats = got.pop()
    assert stats["stats"]["packets"] == len(msgs) and stats["stats"]["err_crc"] == 0 and stats["stats"]["skipped"] == 0
    lines = [g for g in got if "type" in g]
    assert len(lines) == len(msgs)
    for i, (m, g) in enumerate(zip(msgs, lines)):
        assert g == {"type": m.TYPE, "seq": i & 0xFF, "len": len(m.pack()), "rc": 0, "msg": canonical(m)}


def test_message_sizes_and_limits():
    assert (L.Hello.size(), L.Frame.size(), L.Health.size(), L.Ack.size()) == (36, 171, 23, 2)
    assert len(L.encode(L.Frame(), 0)) == 180                        # 15 fps -> 2.7 kB/s of FRAME traffic
    assert len(L.encode_packet(L.T_LOG, 0, bytes(1024))) == L.MAX_PACKET
    with pytest.raises(ValueError):
        L.encode_packet(L.T_LOG, 0, bytes(1025))
    with pytest.raises(ValueError):
        L.View(0, 0, 1, 0, bytes(1001)).pack()
    with pytest.raises(ValueError):
        L.view_chunks(bytes(6145), 0, 0)
    assert [len(c.data) for c in L.view_chunks(bytes(6144), 3, 9)] == [1000] * 6 + [144]
    # a header that claims 1025 bytes is refused at once
    dec = L.StreamDecoder()
    assert dec.feed(b"\xa5\x5a\x01\x05\x00\x01\x04") == [] and dec.stats["err_len"] == 1 and dec.pending == 0


def test_control_validation():
    for op, n in L.CONTROL_LEN.items():
        c = L.Control(op, view_rate=1, orient_k=0, lens=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0))
        b = c.pack()
        assert len(b) == n and L.Control.unpack(b).op == op
        with pytest.raises(L.DecodeError) as e:
            L.Control.unpack(b + b"\x00")
        assert e.value.code == L.E_LEN
    bad = [(b"", L.E_LEN), (b"\x00", L.E_OP), (b"\x09", L.E_OP), (b"\x03\x00", L.E_RANGE), (b"\x03\x1f", L.E_RANGE),
           (b"\x05\x04", L.E_RANGE), (b"\x05\xfe", L.E_RANGE), (b"\x03", L.E_LEN),
           (struct.pack("<B6f", 6, 0.0, 1, 1, 1, 0, 0), L.E_RANGE), (struct.pack("<B6f", 6, 1, 1, 1, math.nan, 0, 0), L.E_RANGE),
           (struct.pack("<B6f", 6, 1, 1, math.inf, 1, 0, 0), L.E_RANGE)]
    for payload, code in bad:
        with pytest.raises(L.DecodeError) as e:
            L.Control.unpack(payload)
        assert e.value.code == code, payload
    assert [L.control_ack_status(c) for c in (L.E_OK, L.E_OP, L.E_LEN, L.E_RANGE)] == [0, 1, 2, 2]
    for c in (L.Control(0), L.Control(L.OP_VIEW_START, view_rate=L.VIEW_RATE_MAX + 1), L.Control(L.OP_SET_ORIENT, orient_k=7),
              L.Control(L.OP_SET_ORIENT, orient_k=-1), L.Control(L.OP_SET_LENS, lens=(math.nan, 1, 1, 1, 1, 1)),
              L.Control(L.OP_SET_LENS, lens=(1e-46, 1, 1, 1, 1, 1)),      # 0.0 as float32: refused as C would
              L.Control(L.OP_SET_LENS, lens=(1e39, 1, 1, 1, 1, 1)),       # inf as float32
              L.Control(L.OP_SET_LENS, lens=(1, 1, -1e39, 1, 1, 1))):
        with pytest.raises(ValueError):
            c.pack()
    # what pack accepts, unpack accepts (the checks run on the float32 values that go on the wire)
    c = L.Control(L.OP_SET_LENS, lens=(1e-40, 3e38, 0.1, 0.2, 0.3, 0.4))
    assert L.Control.unpack(c.pack()).lens == tuple(u2f(f2u(v)) for v in c.lens)
    bad_frame = L.Frame()
    bad_frame.resid = 1e39
    for bad in (lambda: bad_frame.pack(), lambda: L.Ack(256, 0).pack(), lambda: L.View(70000, 0, 1, 0, b"x").pack(),
                lambda: L.encode_packet(0x102, 0), lambda: L.encode_packet(1, 300), lambda: L.encode_packet(1, -1)):
        with pytest.raises(ValueError):
            bad()



def test_view_rate_cap_is_thirty(built):
    """VIEW_START: 30 pictures a second is accepted, 31 refused at encode and at decode (ACK BAD_ARG), on both sides."""
    assert L.VIEW_RATE_MAX == 30
    h = (ROOT / "firmware/common/dp_link/dp_link.h").read_text()
    assert "#define DP_VIEW_RATE_MAX 30u" in h
    assert L.Control(L.OP_VIEW_START, view_rate=30).pack() == b"\x03\x1e"
    assert L.Control.unpack(b"\x03\x1e").view_rate == 30
    with pytest.raises(ValueError):
        L.Control(L.OP_VIEW_START, view_rate=31).pack()
    with pytest.raises(L.DecodeError) as e:
        L.Control.unpack(b"\x03\x1f")
    assert L.control_ack_status(e.value.code) == L.ACK_BAD_ARG
    # the C decoder on the same wire bytes (a valid packet around each payload)
    stream = L.encode(L.Control(L.OP_VIEW_START, view_rate=30), 1) + L.encode_packet(L.T_CONTROL, 2, b"\x03\x1f")
    lines = [g for g in c_dump(stream) if "type" in g]
    assert [g["rc"] for g in lines] == [L.E_OK, L.E_RANGE]
    assert lines[0]["msg"]["view_rate"] == 30
    # C encode refusal of 31 and acceptance of 30: the selftest (dp_link_host.c) checks dp_control_pack on both
    assert run(built, "selftest").strip() == "selftest: ok"


def test_c_python_agree_on_bad_payloads(built):
    """Invalid payloads with valid CRCs: both sides report the same error code for every message type."""
    rng = random.Random(9)
    stream = bytearray()
    for i in range(3000):
        t = rng.choice(list(L.MESSAGES) + [0x00, 0x07, 0x80, 0xFF])
        n = rng.choice([0, 1, 2, 3, 8, 9, 22, 23, 24, 25, 26, 35, 36, 37, 170, 171, 172, 1008, 1009, 1024])
        payload = bytearray(rng.randbytes(n))
        if t == L.T_CONTROL and n and rng.random() < 0.7:
            payload[0] = rng.randrange(0, 10)
        stream += L.encode_packet(t, i & 0xFF, bytes(payload))
    assert c_dump(bytes(stream)) == py_dump(bytes(stream))


def adversarial_stream(rng: random.Random, n_events: int) -> tuple[bytes, list[bytes]]:
    """Packets mixed with garbage, false syncs, truncations, bit flips, boot noise and VIEW picture sequences.
    Returns the stream and the intact packets in order."""
    out, intact = bytearray(), []
    pic_id = 0
    for _ in range(n_events):
        r = rng.random()
        if r < 0.08:
            out += rng.randbytes(rng.randrange(0, 80))
        elif r < 0.12:                                             # false sync with a large length
            out += bytes([0xA5, 0x5A, 0x01, rng.getrandbits(8), 0]) + struct.pack("<H", rng.randrange(0, 1100))
        elif r < 0.14:
            out += boot_noise(rng)
        elif r < 0.18:                                             # an aiming picture, sometimes damaged
            pic_id = (pic_id + 1) & 0xFFFF
            chunks = L.view_chunks(rng.randbytes(rng.randrange(1, 6145)), pic_id, rng.getrandbits(32))
            for c in chunks:
                raw = L.encode(c, rng.getrandbits(8))
                if rng.random() < 0.1:
                    continue                                       # chunk lost
                out += raw
                intact.append(raw)
        else:
            raw = bytearray(L.encode(rnd_msg(rng), rng.getrandbits(8)))
            if r < 0.24:
                out += raw[:rng.randrange(len(raw))]               # truncated
            elif r < 0.30:
                for bit in rng.sample(range(16, 8 * len(raw)), rng.randrange(1, 5)):
                    raw[bit // 8] ^= 1 << (bit % 8)                # flipped bits (len may be hit)
                out += raw
            else:
                out += raw
                intact.append(bytes(raw))
    return bytes(out), intact


def match_in_order(got: list[bytes], intact: list[bytes], window: int = 8) -> tuple[int, int]:
    """(missing, extra): intact packets not decoded, and decoded packets that are not the next intact ones."""
    j = missing = extra = 0
    for g in got:
        q = next((k for k in range(j, min(j + window, len(intact))) if intact[k] == g), None)
        if q is None:
            extra += 1
        else:
            missing += q - j
            j = q + 1
    return missing + len(intact) - j, extra


def test_stream_parity_adversarial(built):
    """C and Python decoders: identical packets, VIEW events and statistics on adversarial streams, with and without
    idle calls; every intact packet comes out unless an accepted damaged packet covers it."""
    for seed in range(6):
        rng = random.Random(100 + seed)
        stream, intact = adversarial_stream(rng, 1500)
        for idle_every, flush in ((0, False), (0, True), (97, True)):
            want = py_dump(stream, idle_every, flush)
            assert c_dump(stream, idle_every, flush) == want, (seed, idle_every, flush)
        dec = L.StreamDecoder()
        got = [p.raw() for p in dec.feed(stream)] + [p.raw() for p in dec.flush()]
        missing, extra = match_in_order(got, intact)
        assert missing <= 2 * extra, (seed, missing, extra)
        assert extra <= 3, (seed, extra)                          # damaged packets accepted: rare (CRC 2^-16, 1/256 tail case)
    big = adversarial_stream(random.Random(7), 1500)[0]
    assert c_dump(big, 0, True, binary=ASAN) == py_dump(big, 0, True)


def test_feed_equals_push_poll():
    stream, _ = adversarial_stream(random.Random(5), 400)
    a = L.StreamDecoder()
    via_feed = a.feed(stream)
    b = L.StreamDecoder()
    via_push = []
    for x in stream:
        b.push(x)
        while (p := b.poll()) is not None:
            via_push.append(p)
    assert via_feed == via_push and a.stats == b.stats and a.pending == b.pending


def test_boot_text_resync(built):
    """XIAO resets: its ROM prints boot text at 115200 on the line the WE2 reads at 921600. Every CONTROL sent after
    the noise must arrive, and no packet may be invented."""
    rng = random.Random(42)
    report = []
    for trial in range(40):
        rearm = ("edge", "level")[trial % 2]                       # two UART models, see uart_resample
        noise = boot_noise(rng, rearm)
        assert noise
        assert 0xA5 not in noise, (trial, rearm)                   # 0xA5 needs 1-bit pulses: 115200 text cannot make them
        sent = [L.encode(L.Control(L.OP_HELLO_REQ), 0), L.encode(L.Control(L.OP_SET_ORIENT, orient_k=255), 1),
                L.encode(L.Control(L.OP_SET_LENS, lens=(510.0, 510.0, 320.0, 240.0, -0.1, 0.01)), 2),
                L.encode(L.Control(L.OP_RUN), 3)]
        # a CONTROL cut off by the reset, then the boot noise, then the new boot's controls
        cut = L.encode(L.Control(L.OP_VIEW_START, view_rate=2), 9)
        stream = cut[:rng.randrange(1, len(cut))] + noise + b"".join(sent)
        dec = L.StreamDecoder()
        got = dec.feed(stream)
        hidden = len(got) < len(sent)
        got += dec.flush()                                         # the idle rule frees anything held back
        assert [p.raw() for p in got] == sent, trial
        assert c_dump(stream, 0, True) == py_dump(stream, 0, True)
        report.append((len(noise), hidden, dec.stats["skipped"]))
    # boot noise at the right baud rate (plain ASCII) and raw random line noise are handled the same way
    for noise in (ROM_POWERON + IDF_BOOTLOADER, random.Random(3).randbytes(5000)):
        stream = noise + b"".join(L.encode(L.Control(op), op) for op in L.CONTROL_LEN if L.CONTROL_LEN[op] == 1)
        dec = L.StreamDecoder()
        got = dec.feed(stream) + dec.flush()
        assert [L.decode(p).op for p in got] == [1, 2, 4, 7, 8]


def test_idle_releases_packet_behind_false_sync(built):
    ctrl = L.encode(L.Control(L.OP_PAUSE), 5)
    stream = b"\xa5\x5a\x01\x81\x00\xe8\x03" + ctrl                  # false sync claiming 1000 bytes, then a CONTROL
    dec = L.StreamDecoder()
    assert dec.feed(stream) == [] and dec.pending == len(stream)
    dec.idle()
    p = dec.poll()
    assert p is not None and L.decode(p) == L.Control(L.OP_PAUSE) and dec.stats["err_timeout"] == 1
    c = c_dump(stream, 0, True)
    assert [l["msg"] for l in c if "msg" in l] == [{"op": 2}] and c[-1]["stats"]["err_timeout"] == 1


def test_idle_rules():
    """dp_rx_idle never fails a complete candidate (idle before poll keeps the packet); it does fail a packet that is
    still incomplete, which is why senders write a packet in one piece and the quiet time is real line idle."""
    ack = L.encode(L.Ack(1, 0), 4)
    dec = L.StreamDecoder()
    for b in ack:
        dec.push(b)
    dec.idle()
    p = dec.poll()
    assert p is not None and p.raw() == ack and dec.stats["err_timeout"] == 0
    dec = L.StreamDecoder()
    got = dec.feed(ack[:5])
    dec.idle()
    got += dec.feed(ack[5:]) + dec.flush()
    assert got == [] and dec.stats["err_timeout"] == 1


def test_view_reassembler():
    rng = random.Random(4)
    pic = rng.randbytes(6144)
    v = L.ViewReassembler()
    chunks = L.view_chunks(pic, 7, 99)
    assert [v.push(c) for c in chunks] == [0] * 6 + [1]
    assert v.picture == (pic, 99, 7)
    v.release()
    assert v.picture is None and not any(v.buf)
    # missing chunk -> dropped and wiped; restart mid-picture -> old one dropped
    assert v.push(chunks[0]) == 0 and v.push(chunks[2]) == L.E_ORDER and not any(v.buf) and v.dropped == 1
    assert v.push(chunks[0]) == 0 and v.push(chunks[0]) == 0 and v.dropped == 2
    # over 6144 bytes
    big = [L.View(8, i, 7, 1, bytes([1]) * 1000) for i in range(7)]
    assert [v.push(c) for c in big] == [0] * 6 + [L.E_RANGE] and not any(v.buf)
    # frame_id mismatch, stray chunk, reset wipes
    assert v.push(L.View(9, 0, 2, 5, b"a")) == 0 and v.push(L.View(9, 1, 2, 6, b"b")) == L.E_ORDER
    assert v.push(L.View(9, 1, 2, 5, b"b")) == L.E_ORDER
    assert v.push(L.View(9, 0, 2, 5, b"abc")) == 0 and any(v.buf)
    v.reset()
    assert not any(v.buf) and v.state == 0 and v.picture is None
    # a completed picture is replaced by the next push
    assert v.push(L.View(1, 0, 1, 1, b"x")) == 1 and v.push(L.View(2, 0, 2, 1, b"y")) == 0 and v.picture is None


def test_python_false_accept_rate():
    """Random CRCs behind a valid header: accepted about once in 65536 tries."""
    rng = random.Random(77)
    n, acc = 200_000, 0
    dec = L.StreamDecoder()
    for _ in range(n):
        size = rng.randrange(0, 9)
        dec.reset()
        acc += len(dec.feed(bytes([0xA5, 0x5A, 0x01, rng.getrandbits(8), 0, size, 0]) + rng.randbytes(size + 2)))
    assert acc <= 15                                               # expected 3.05; P(> 15) < 1e-6


def test_c_fuzz_sanitized(built):
    res = json.loads(run(ASAN, "fuzz", "11", "2"))
    check_fuzz(res)


def test_c_fuzz_large(built):
    res = json.loads(run(built, "fuzz", "3", "10"))
    check_fuzz(res)


def check_fuzz(res: dict) -> None:
    assert res["hard_fail"] == 0
    assert res["garbage_accepts"] == 0                             # expected ~1e-14 per byte
    assert res["flip_accepts"] == 0                                # 1-3 flipped bits: always caught (CRC distance 4)
    assert res["trunc_accepts"] == 0
    assert res["view_bad"] == 0
    mean = res["candidates"] / 65536                               # random CRC: 2^-16 per candidate
    assert abs(res["candidate_accepts"] - mean) <= 5 * math.sqrt(mean) + 1, res
    assert res["stream_false_accepts"] <= max(3, 1e-4 * res["stream_corrupt"]), res
    assert res["stream_recovered"] >= 0.999 * res["stream_intact"], res
    assert res["stream_unexplained"] == 0, res                     # every lost packet follows an accepted damaged one
    assert res["stream_missing"] == res["stream_intact"] - res["stream_recovered"], res
    # 4 flipped bits: an even-weight error, which CRC-16/CCITT-FALSE (a multiple of x + 1) misses about 1 time in 2^15
    mean4 = res["flip4_trials"] / 32768
    assert res["flip4_accepts"] <= mean4 + 5 * math.sqrt(mean4) + 2, res


def test_cross_compile(built):
    arm = shutil.which("arm-none-eabi-gcc")
    xt = list(Path.home().glob(".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc"))
    if not arm or not xt:
        pytest.skip("cross compilers not installed")
    subprocess.run(["make", "-s", "-C", str(HOST_DIR), "-B", "cross"], check=True, capture_output=True)
    assert (BUILD / "dp_link_cm55.o").is_file() and (BUILD / "dp_link_esp32s3.o").is_file()


def test_codec_has_no_heap_or_extra_includes():
    src = (ROOT / "firmware/common/dp_link/dp_link.c").read_text()
    hdr = (ROOT / "firmware/common/dp_link/dp_link.h").read_text()
    includes = set(re.findall(r'#include\s+[<"]([^>"]+)[>"]', src + hdr))
    assert includes == {"dp_link.h", "string.h", "stdint.h", "stddef.h"}
    assert not re.search(r"\b(malloc|calloc|realloc|free)\s*\(", src)


def doc_rows(section: str) -> list[tuple[str, int, int, str]]:
    text = DOC.read_text()
    m = re.search(rf"^### {re.escape(section)}\b.*?(?=^### |\Z)", text, re.S | re.M)
    assert m, f"section {section} missing in {DOC.name}"
    rows = re.findall(r"^\| (\d+) \| (\d+) \| ([a-z0-9\[\]]+) \| `(\w+)` \|", m.group(0), re.M)
    return [(name, int(off), int(size), typ) for off, size, typ, name in rows]


def test_doc_tables_match_codec():
    assert doc_rows("0x01 HELLO") == L.layout_table(L.Hello.LAYOUT)
    assert doc_rows("0x02 FRAME") == L.layout_table(L.Frame.LAYOUT)
    assert doc_rows("0x03 HEALTH") == L.layout_table(L.Health.LAYOUT)
    assert doc_rows("0x06 ACK") == L.layout_table(L.Ack.LAYOUT)
    assert doc_rows("0x04 VIEW")[:4] == L.layout_table(L.View.LAYOUT)


def test_doc_control_table_matches_codec():
    text = DOC.read_text()
    m = re.search(r"^### 0x81 CONTROL\b.*?(?=^### |^## |\Z)", text, re.S | re.M)
    assert m
    rows = re.findall(r"^\| (\d+) \| ([A-Z_]+) \| (\d+) \| ([^|]*)\|", m.group(0), re.M)
    assert {int(op) for op, *_ in rows} == set(L.CONTROL_LEN)
    sample = {L.OP_VIEW_START: L.Control(L.OP_VIEW_START, view_rate=3),
              L.OP_SET_ORIENT: L.Control(L.OP_SET_ORIENT, orient_k=2),
              L.OP_SET_LENS: L.Control(L.OP_SET_LENS, lens=(510.5, 511.5, 320.25, 240.75, -0.125, 0.0625))}
    for op_s, name, size_s, args in rows:
        op, size = int(op_s), int(size_s)
        assert getattr(L, f"OP_{name}") == op and L.CONTROL_LEN[op] == size, (op, name)
        payload = (sample.get(op) or L.Control(op)).pack()
        assert len(payload) == size and payload[0] == op
        fields = re.findall(r"(\d+): (u8|f32) ?([a-z0-9]*)", args)
        if op == L.OP_SET_LENS:
            assert [(int(o), t, n) for o, t, n in fields] == [(1 + 4 * i, "f32", n) for i, n in
                                                              enumerate(("fx", "fy", "cx", "cy", "k1", "k2"))]
            for (o, _, _), want in zip(fields, sample[op].lens):
                assert struct.unpack_from("<f", payload, int(o))[0] == want
        elif op in (L.OP_VIEW_START, L.OP_SET_ORIENT):
            assert [(int(o), t) for o, t, _ in fields] == [(1, "u8")]
            assert payload[1] == (3 if op == L.OP_VIEW_START else 2)
        else:
            assert fields == []
