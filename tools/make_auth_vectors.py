#!/usr/bin/env python3
"""Write the link v3 section of the shared Bluetooth vectors (tests/ble_vectors.json, docs/BLE_PROTOCOL.md sections 2.2, 3.3
and 3.4): the advertised pairing services, INFO, a one-tap pairing (PAIR_OPEN, Z, T_pair, K_pair, k_conf, PAIR_RESP,
PAIR_FIN; a replacement proven by the earlier key, and a relay's requests behind that proof; a refused low-order key), the
session that follows it, the result codes v3 adds, the setup and aiming frames (AIM, VIEW_STATE, SETUP_RESULT, COMMAND
8-11) with their refusals, and the aiming stream (an image as VIEW records at three MTUs, sealed in direction 3, and the
refusals).  Every value comes from fixed inputs through tests/dp_phone.py (the cryptography package), so the file is
reproducible byte for byte; the firmware (mbedTLS) and RoadWise (noble) must reproduce every byte.

The vector file is append-only: the section is added as the LAST top-level key "v3" and nothing before it changes.  The
link v2 section "v2" is frozen: it describes link v2 only, and its canonical SHA-256 (json.dumps with sorted keys, no
spaces, UTF-8) is pinned here.  (v3 was regenerated once, before any link v3 firmware or app had shipped, when prev_proof
was bound to the whole PAIR_OPEN; only its pair.replace vectors and the notes changed.)

    python tools/make_auth_vectors.py           # append "v3" (refuses if it is there and differs)
    python tools/make_auth_vectors.py --check   # exit 1 unless the file holds exactly this section and the pinned v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import dp_phone as dp  # noqa: E402

VECTORS = ROOT / "tests/ble_vectors.json"
V2_SHA256 = "59fa278ea76d21e008062f6fe819fa40c5a8c7f7a57ad0e9079e730744873d52"
MAC = bytes.fromhex("f412fa0c9e01")
A_PRIV = bytes(range(0x20, 0x40))
B_PRIV = bytes(range(0x40, 0x60))
NC = bytes(range(0x60, 0x70))
NC2 = bytes(range(0xA0, 0xB0))
NP = bytes(range(0x70, 0x80))
ND = bytes(range(0x80, 0x90))
NP2 = bytes(range(0xB0, 0xC0))
ND2 = bytes(range(0xC0, 0xD0))
ID_P = bytes.fromhex("0102030405060708")
ID_NEW = bytes.fromhex("1112131415161718")
RELAY_PRIV = bytes(range(0xD0, 0xF0))   # a device relaying the DashPal at setup time: its own key pair
NP3 = bytes(range(0xF0, 0x100))         # and its own Np
LOW_ORDER = bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800")   # a point of order 8
BASE_UUID = "d5a1{:04x}-7b3e-4c8a-9f21-0c6e5a7d2b10"


def canonical_sha256(section: dict) -> str:
    return hashlib.sha256(json.dumps(section, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def fixed(*parts: bytes):
    """a rand(n) handing out the given byte strings in order"""
    queue = list(parts)

    def rand(n: int) -> bytes:
        v = queue.pop(0)
        assert len(v) == n, (len(v), n)
        return v
    return rand


def info(desc: str, flags: int, count: int, nc: bytes, proto: int = 3, fw: tuple[int, int] = (3, 5)) -> dict:
    raw = bytes([1, proto, proto, fw[0], fw[1]]) + MAC + bytes([0, count, flags]) + nc
    return {"desc": desc, "hex": raw.hex(),
            "fields": {"ver": 1, "proto_min": proto, "proto_max": proto, "fw_major": fw[0], "fw_minor": fw[1], "mac": MAC.hex(),
                       "peer_bonded": 0, "bond_count": count, "flags": flags, "nc": nc.hex()}}


def pairing(nc: bytes, prev=None, id_p: bytes = ID_P) -> dict:
    ph = dp.Phone(fixed(), id_p=id_p)
    p = ph.pair_open(MAC, nc, prev=prev, a=A_PRIV, np=NP)
    assert len(p.req) == dp.PAIR_OPEN_LEN
    B = dp.x25519_public(B_PRIV)
    z = dp.x25519(B_PRIV, p.req[34:66])
    k = dp.open_keys(MAC, nc, p.req, B, ND, z)
    resp = bytes([dp.REC_PAIR_RESP, 2]) + B + ND + k["proof_d"]
    fin = ph.open_fin(p, resp)
    assert fin is not None and ph.k_pair == k["K_pair"]
    return {"a": A_PRIV.hex(), "A": dp.x25519_public(A_PRIV).hex(), "b": B_PRIV.hex(), "B": B.hex(), "nc": nc.hex(), "np": NP.hex(),
            "nd": ND.hex(), "id_p": id_p.hex(), "mac": MAC.hex(), "pair_open": p.req.hex(), "Z": z.hex(), "T_pair": k["T_pair"].hex(),
            "K_pair": k["K_pair"].hex(), "k_conf": k["k_conf"].hex(), "proof_d": k["proof_d"].hex(), "proof_p": k["proof_p"].hex(),
            "pair_resp": resp.hex(), "pair_fin": fin.hex()}


def frame_vec(desc: str, name: str, **fields) -> dict:
    return {"desc": desc, "dir": "tx", "type": name, "fields": fields, "hex": dp.frame_v3(name, **fields).hex()}


def command_vec(desc: str, op: int, arg: int) -> dict:
    return {"desc": desc, "dir": "rx", "type": "COMMAND", "fields": {"op": op, "arg": arg}, "hex": bytes([0x86, 1, op, arg]).hex()}


def build() -> dict:
    base = pairing(NC)
    k_pair = bytes.fromhex(base["K_pair"])
    rep = pairing(NC, prev=(ID_P, k_pair), id_p=ID_NEW)
    assert rep["pair_open"][36:68] == dp.replace_proof(k_pair, MAC, NC, ID_NEW, ID_P, dp.x25519_public(A_PRIV), NP).hex()
    # the owner's request as a relay saw it, with the relay's own key pair (and Np) behind the owner's prev_proof: the proof binds
    # A and Np, so it is not the proof of that request and the dashcam takes the relay as a new phone (prev_id's record stays)
    captured = bytes.fromhex(rep["pair_open"])
    relay = []
    for desc, np2 in (("the relay's own key pair behind the owner's prev_proof, the owner's Np", NP),
                      ("the relay's own key pair and its own Np behind the owner's prev_proof", NP3)):
        req = captured[:34] + dp.x25519_public(RELAY_PRIV) + np2
        assert req[18:34] == captured[18:34]
        assert dp.replace_proof(k_pair, MAC, NC, ID_NEW, ID_P, req[34:66], req[66:82]) != req[18:34]
        relay.append({"desc": desc, "a": RELAY_PRIV.hex(), "A": dp.x25519_public(RELAY_PRIV).hex(), "np": np2.hex(), "pair_open": req.hex(),
                      "expect": "a new phone: the record of prev_id stays"})
    bad = bytearray(bytes.fromhex(base["pair_open"]))
    bad[34:66] = LOW_ORDER
    try:
        dp.x25519(B_PRIV, LOW_ORDER)
        raise AssertionError("the low-order point must give an all-zero shared secret")
    except ValueError:
        pass
    pair = {**base,
            "replace": {"prev_id": ID_P.hex(), "prev_K_pair": k_pair.hex(), "id_p": ID_NEW.hex(), "prev_proof": rep["pair_open"][36:68],
                        "pair_open": rep["pair_open"], "expect": "replaces at commit", "relay": relay},
            "bad_key": {"A": LOW_ORDER.hex(), "pair_open": bytes(bad).hex(), "expect": "R_BAD_KEY"}}

    # the session on the next connection (its own Nc), under the new pairing's key
    ph = dp.Phone(fixed(), id_p=ID_P)
    ph.k_pair = k_pair
    req, _ = ph.session_req(MAC, NC2, np=NP2)
    sk = dp.session_keys(k_pair, MAC, ID_P, NP2, ND2)
    sresp = bytes([dp.REC_SESSION_RESP, 2]) + ND2 + sk["proof_d"]
    sfin, _ = ph.session_fin(MAC, NP2, sresp)
    session = {"K_pair": k_pair.hex(), "id_p": ID_P.hex(), "mac": MAC.hex(), "nc": NC2.hex(), "np": NP2.hex(), "nd": ND2.hex(),
               "bid": dp.bid(k_pair, MAC, NC2).hex(), "session_req": req.hex(), "T_s": sk["T_s"].hex(), "k_dp": sk["k_dp"].hex(),
               "k_pd": sk["k_pd"].hex(), "k_conf": sk["k_conf"].hex(), "session_resp": sresp.hex(), "session_fin": sfin.hex()}
    k_dp = sk["k_dp"]

    schema = {name: {"type": t, "dir": "tx", "len": 2 + sum({"u8": 1, "i8": 1, "u16": 2}[k] for _, k in spec), "fields": [list(f) for f in spec]}
              for name, (t, spec) in dp.V3_FRAMES.items()}
    valid = [
        frame_vec("AIM good position", "AIM", seq=17, score=96, hint=0, flags=7, iod=60, yaw=-8, pitch=5),
        frame_vec("AIM no face", "AIM", seq=18, score=0, hint=1, flags=0, iod=0, yaw=0, pitch=0),
        frame_vec("AIM camera far to the right, yaw -127", "AIM", seq=255, score=12, hint=8, flags=3, iod=255, yaw=-127, pitch=127),
        frame_vec("AIM yaw +127", "AIM", seq=0, score=40, hint=9, flags=3, iod=31, yaw=127, pitch=-127),
        frame_vec("VIEW_STATE on", "VIEW_STATE", on=1, reason=0, left_s=600),
        *[frame_vec(f"VIEW_STATE refused, reason {r}", "VIEW_STATE", on=0, reason=r, left_s=600 - 37 * r) for r in range(1, 11)],
        frame_vec("VIEW_STATE stopped, nothing left", "VIEW_STATE", on=0, reason=0, left_s=0),
        frame_vec("VIEW_STATE left_s 65535", "VIEW_STATE", on=1, reason=0, left_s=65535),
        frame_vec("SETUP_RESULT commit ok", "SETUP_RESULT", op=8, code=0, bond_count=1),
        frame_vec("SETUP_RESULT commit not stored", "SETUP_RESULT", op=8, code=8, bond_count=1),
        frame_vec("SETUP_RESULT cancel ok", "SETUP_RESULT", op=9, code=0, bond_count=0),
        frame_vec("SETUP_RESULT setup expired", "SETUP_RESULT", op=9, code=11, bond_count=0),
        command_vec("COMMAND 8 setup done", 8, 0), command_vec("COMMAND 9 setup cancel", 9, 0),
        command_vec("COMMAND 10 aim stop", 10, 0), command_vec("COMMAND 10 aim start", 10, 1), command_vec("COMMAND 10 aim query", 10, 2),
        command_vec("COMMAND 11 view ack frame 1", 11, 1), command_vec("COMMAND 11 view ack frame 255", 11, 255),
    ]
    aim = bytes.fromhex(valid[0]["hex"])
    vs = bytes.fromhex(valid[4]["hex"])
    invalid = [
        {"desc": "AIM one byte short (8)", "dir": "tx", "hex": aim[:8].hex(), "reason": "short"},
        {"desc": "VIEW_STATE version 2", "dir": "tx", "hex": (vs[:1] + b"\x02" + vs[2:]).hex(), "reason": "version"},
        {"desc": "TX type 0x0d (unknown)", "dir": "tx", "hex": "0d01000000", "reason": "type"},
        {"desc": "RX 0x88 (link v2's ADD_PHONE, unknown in v3)", "dir": "rx", "hex": "8801" + "00" * 16, "reason": "type"},
    ]

    chunks = []
    for desc, mtu, frame, n, orient in (("3000 B at MTU 247", 247, 1, 3000, 0), ("3000 B at MTU 185", 185, 2, 3000, 0),
                                        ("3000 B at MTU 100", 100, 3, 3000, 0), ("6144 B (the largest) at MTU 247", 247, 255, dp.VIEW_MAX_JPEG, 0),
                                        ("3000 B at MTU 247, made at 3 quarter turns (orient 0x83)", 247, 4, 3000, 0x83),
                                        ("1000 B at MTU 247, made at 0 quarter turns (orient 0x80)", 247, 5, 1000, 0x80)):
        jpeg = dp.jpeg_gen(n, frame)
        recs = dp.view_records(jpeg, frame, mtu, orient)
        a = dp.ViewAssembler()
        for r in recs:
            assert len(r) + 23 <= mtu, (len(r), mtu)
            a.put(r)
        assert a.images == [(frame, jpeg)] and a.acks == [frame]
        chunks.append({"desc": desc, "mtu": mtu, "frame": frame, "orient": orient, "data_max": dp.view_data_max(mtu), "jpeg_len": n, "jpeg": jpeg.hex(),
                       "records": [r.hex() for r in recs]})
    first = dp.view_records(dp.jpeg_gen(3000, 1), 1, 247)
    sealed = [{"desc": f"record {i} of chunks[0], ctr {ctr}", "dir": dp.DIR_VIEW, "key": "k_dp", "ctr": ctr, "record": first[i].hex(),
               "wire": dp.seal(k_dp, dp.DIR_VIEW, ctr, first[i]).hex()} for i, ctr in ((0, 0), (1, 1), (2, 300))]
    good = dp.seal(k_dp, dp.DIR_VIEW, 7, first[3])
    flipped = bytearray(good)
    flipped[-1] ^= 0x01
    sealed_invalid = [
        {"desc": "sealed in direction 1 (TX), opened as VIEW", "dir": 3, "key": "k_dp", "wire": dp.seal(k_dp, dp.DIR_DP, 8, first[3]).hex(),
         "expect": "bad"},
        {"desc": "a flipped tag bit", "dir": 3, "key": "k_dp", "wire": bytes(flipped).hex(), "expect": "bad"},
        {"desc": "a replayed counter", "dir": 3, "key": "k_dp", "accepted": [7], "wire": good.hex(), "expect": "replay"},
    ]
    for v in sealed_invalid:
        win = dp.ReplayWindow()
        for c in v.get("accepted", []):
            assert win.accept(c)
        got = dp.open_sealed(k_dp, dp.DIR_VIEW, bytes.fromhex(v["wire"]))
        outcome = "bad" if got is None else ("ok" if win.accept(got[0]) else "replay")
        assert outcome == v["expect"], v

    compact = []
    for desc, mtu, seed, pics in (("MTU 247: a whole picture, then two compact ones", 247, 5, ((1, 900), (2, 900), (3, 1000))),
                                  ("MTU 185: a whole picture, then two compact ones", 185, 9, ((1, 1200), (2, 700), (3, 650)))):
        a = dp.ViewAssembler()
        images, ctr, sealed_recs = [], 0, []
        for frame, n in pics:
            jpeg = dp.jpeg_gen_h(n, frame, 600, seed)
            whole = frame == 1
            recs = dp.view_records(jpeg, frame, mtu, 0, compact=not whole)
            for r in recs:
                assert len(r) + 23 <= mtu, (len(r), mtu)
                a.put(r)
                sealed_recs.append({"frame": frame, "ctr": ctr, "record": r.hex(), "wire": dp.seal(k_dp, dp.DIR_VIEW, ctr, r).hex()})
                ctr += 1
            assert a.images[-1] == (frame, jpeg) and a.acks[-1] == frame
            h = dp.jpeg_header_len(jpeg)
            images.append({"frame": frame, "kind": dp.VIEW_KIND_JPEG if whole else dp.VIEW_KIND_COMPACT, "jpeg_len": n,
                           "total": n if whole else n - h, "jpeg": jpeg.hex(), "records": [r.hex() for r in recs],
                           "sha256": hashlib.sha256(jpeg).hexdigest()})
        compact.append({"desc": desc, "mtu": mtu, "data_max": dp.view_data_max(mtu), "hdr_len": 600, "hdr_seed": seed,
                        "images": images, "sealed": sealed_recs})
        assert all(v["records"] for v in images)

    return {
        "notes": [
            "Link v3 (docs/BLE_PROTOCOL.md) from fixed inputs through tests/dp_phone.py (tools/make_auth_vectors.py).",
            "v2.session, v2.sealed, v2.sealed_invalid, v2.x25519 apply unchanged to v3; v2.result's codes 0-4 and 7-9 too.",
            "v2.code, v2.link, v2.pair, v2.add_phone and v2.info describe link v2 only; v2 is frozen (sha256 pinned).",
            "schema/valid/invalid follow the top-level notes; a v3 codec knows the top-level schema plus this one.",
            "pair.replace: prev_proof = HMAC(prev_K_pair, 'DPv3 replace' || mac || nc || id_p || prev_id || A || np)[0..16]; its relay entries carry that proof behind another A (and np): unproven, a new phone.",
            "view: VIEW notifications, dir 3 under k_dp of session_after_pair.",
            "view.compact: a stream started with COMMAND 10 arg 3: frame 1 whole (kind 1), then compact pictures (kind 2: the JPEG without its first hdr_len bytes, total and offset over the body); the phone shows the header of the last whole image completed (hdr_len bytes: SOI up to the end of the SOS segment) + the body; sha256 is that of the picture shown (jpeg); sealed: every record of the sequence in order, dir 3 under k_dp, ctr from 0.",
        ],
        "link_version": 3,
        "adv": [{"suffix": s, "uuid": BASE_UUID.format(int(s, 16)), "state": st}
                for s, st in (("0001", "closed"), ("00f0", "new"), ("00f1", "setup"), ("00f2", "open"))],
        "info": {"len": 30, "valid": [info("window open, no phone", 0x01, 0, NC),
                                      info("another link holds the setup hold: 1 phone + the provisional one", 0x03, 2, NC2),
                                      info("window closed, 2 phones", 0x00, 2, NC),
                                      info("an older board (link v2): update its firmware", 0x05, 0, NC, proto=2, fw=(3, 4))]},
        "pair": pair,
        "session_after_pair": session,
        "results": [{"code": c, "name": n, "hex": dp.result_record(c).hex()} for n, c in (("R_BAD_KEY", 10), ("R_EXPIRED", 11))],
        "schema": schema,
        "valid": valid,
        "invalid": invalid,
        "view": {"chunks": chunks, "sealed": sealed, "sealed_invalid": sealed_invalid, "compact": compact},
    }


def render(v3: dict) -> str:
    return ' "v3": ' + json.dumps(v3, indent=1).replace("\n", "\n ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 unless the file holds exactly this section and the pinned v2")
    args = ap.parse_args()
    text = VECTORS.read_bytes().decode("utf-8").replace("\r\n", "\n")
    data = json.loads(text)
    if "v2" not in data or canonical_sha256(data["v2"]) != V2_SHA256:
        print("tests/ble_vectors.json: its v2 section is missing or changed (it is frozen)", file=sys.stderr)
        return 1
    v3 = build()
    if "v3" in data:
        if data["v3"] != v3 or list(data)[-1] != "v3":
            print("tests/ble_vectors.json: its v3 section differs from the generator (the file is append-only)", file=sys.stderr)
            return 1
        print("tests/ble_vectors.json: v2 pinned, v3 up to date")
        return 0
    if args.check:
        print("tests/ble_vectors.json: no v3 section", file=sys.stderr)
        return 1
    body = text.rstrip()
    assert body.endswith("}"), "the vector file must end with its closing brace"
    out = body[:-1].rstrip() + ",\n" + render(v3) + "\n}\n"
    assert json.loads(out)["v3"] == v3 and out.startswith(body[:-1].rstrip())
    VECTORS.write_bytes(out.encode("utf-8"))
    print("tests/ble_vectors.json: v3 appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
