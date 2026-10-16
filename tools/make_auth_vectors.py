#!/usr/bin/env python3
"""Write the link v2 section of the shared Bluetooth vectors (tests/ble_vectors.json, docs/BLE_PROTOCOL.md sections 2.2 and
3.3): the pairing code and its text, the label link, INFO with its Nc, the RFC 7748 exchange, a pairing (PAIR_REQ, Z, T_pair,
K_pair, k_conf, PAIR_RESP, PAIR_FIN; the same request over another Nc; a proven and an unproven prev_id; a request under the
one-time code), a session (bid, SESSION_REQ, T_s, keys, SESSION_RESP, SESSION_FIN), every RESULT record, ADD_PHONE, sealed
frames both ways and the refusals.  Every value comes from fixed inputs through tests/dp_phone.py (the cryptography package),
so the file is reproducible byte for byte; the firmware (mbedTLS) and RoadWise (noble) must reproduce every byte.

The vector file is append-only: the section is added as the LAST top-level key "v2" and nothing before it changes.

    python tools/make_auth_vectors.py           # append "v2" (refuses if it is there and differs)
    python tools/make_auth_vectors.py --check   # exit 1 unless the file holds exactly this section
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
DOMAIN = "pair.example.com"
MAC = bytes.fromhex("f412fa0c9e01")
S = bytes(range(16))
A_PRIV = bytes(range(0x20, 0x40))
B_PRIV = bytes(range(0x40, 0x60))
NC = bytes(range(0x60, 0x70))
NC2 = bytes(range(0xA0, 0xB0))
NP = bytes(range(0x70, 0x80))
ND = bytes(range(0x80, 0x90))
ID_P = bytes.fromhex("0102030405060708")


def once_code() -> bytes:
    """the first SHA-256("DashPal vectors once" || n)[:16] whose text is only 'once'"""
    n = 0
    while True:
        s = hashlib.sha256(b"DashPal vectors once" + bytes([n])).digest()[:16]
        if dp.check_byte(s, dp.LABEL) != dp.check_byte(s, dp.ONCE):
            return s
        n += 1


def fixed(*parts: bytes):
    """a rand(n) handing out the given byte strings in order"""
    queue = list(parts)

    def rand(n: int) -> bytes:
        v = queue.pop(0)
        assert len(v) == n, (len(v), n)
        return v
    return rand


def info(flags: int, count: int, nc: bytes) -> dict:
    raw = bytes([1, 2, 2, 3, 4]) + MAC + bytes([0, count, flags]) + nc
    return {"hex": raw.hex(), "fields": {"ver": 1, "proto_min": 2, "proto_max": 2, "fw_major": 3, "fw_minor": 4, "mac": MAC.hex(),
                                         "peer_bonded": 0, "bond_count": count, "flags": flags, "nc": nc.hex()}}


def pairing(code: bytes, nc: bytes, prev=None, id_p: bytes = ID_P) -> dict:
    ph = dp.Phone(fixed(), id_p=id_p)
    p = ph.pair_req(code, MAC, nc, prev=prev, a=A_PRIV, np=NP)
    B = dp.x25519_public(B_PRIV)
    z = dp.x25519(B_PRIV, p.req[34:66])
    k = dp.pair_keys(code, MAC, nc, p.req, B, ND, z)
    resp = bytes([dp.REC_PAIR_RESP, 2]) + B + ND + k["proof_d"]
    fin = ph.pair_fin(p, resp)
    assert fin is not None and ph.k_pair == k["K_pair"]
    return {"a": A_PRIV.hex(), "A": dp.x25519_public(A_PRIV).hex(), "b": B_PRIV.hex(), "B": B.hex(), "nc": nc.hex(), "np": NP.hex(),
            "nd": ND.hex(), "id_p": id_p.hex(), "pair_req": p.req.hex(), "Z": z.hex(), "T_pair": k["T_pair"].hex(), "K_pair": k["K_pair"].hex(),
            "k_conf": k["k_conf"].hex(), "proof_d": k["proof_d"].hex(), "proof_p": k["proof_p"].hex(), "pair_resp": resp.hex(), "pair_fin": fin.hex()}


def build() -> dict:
    s1 = once_code()
    S_label_text = dp.code_text(S)
    plain = S_label_text.replace("-", "")
    # a text whose check byte matches neither kind: S with a check byte that is neither
    c = next(x for x in range(256) if x not in (dp.check_byte(S, dp.LABEL), dp.check_byte(S, dp.ONCE)))
    n = int.from_bytes(S + bytes([c]), "big") << 4
    neither = "".join(dp.CROCKFORD[(n >> (5 * (27 - i))) & 31] for i in range(28))
    pad = plain[:-1] + dp.CROCKFORD[dp.CROCKFORD.index(plain[-1]) | 1]   # a padding bit set
    code = {
        "label": {"S": S.hex(), "kind": "label", "check": dp.check_byte(S, dp.LABEL), "text": S_label_text},
        "once": {"S": s1.hex(), "kind": "once", "check": dp.check_byte(s1, dp.ONCE), "text": dp.code_text(s1, dp.ONCE)},
        "aliases": [S_label_text.lower(), plain, S_label_text.replace("-", " "), plain.replace("0", "O").replace("1", "l")],
        "invalid": [{"text": neither, "reason": "check byte of neither kind"}, {"text": plain[:5] + "U" + plain[6:], "reason": "U"},
                    {"text": plain[:27], "reason": "27 characters"}, {"text": pad, "reason": "padding bits not zero"}],
    }
    for t in code["aliases"]:
        assert dp.code_parse(t) == (S, dp.LABEL), t
    for v in code["invalid"]:
        assert dp.code_parse(v["text"]) is None, v
    assert dp.code_parse(code["once"]["text"]) == (s1, dp.ONCE)
    link = {
        "domain": DOMAIN,
        "valid": [{"url": dp.link_text(DOMAIN, MAC, S), "d": MAC.hex(), "S": S.hex(), "kind": "label"},
                  {"url": dp.link_text(DOMAIN, MAC, s1, dp.ONCE), "d": MAC.hex(), "S": s1.hex(), "kind": "once"},
                  {"url": f"roadwise://dashpal?d={MAC.hex()}", "d": MAC.hex(), "S": None, "kind": None},
                  {"url": f"https://{DOMAIN}/dashpal", "d": None, "S": None, "kind": None}],
        "invalid": [f"https://{DOMAIN}/dashpal#d=f412fa0c9e0&k={plain}", f"https://{DOMAIN}/dashpal#d={MAC.hex()}&k={plain[:27]}",
                    f"https://other.example.com/dashpal#d={MAC.hex()}&k={plain}", f"https://{DOMAIN}/other#d={MAC.hex()}&k={plain}"],
    }
    base = pairing(S, NC)
    k_pair = bytes.fromhex(base["K_pair"])
    other = pairing(S, NC2)                                          # the same phone's request under another Nc ...
    replay_req = bytes.fromhex(other["pair_req"])
    assert dp.pair_tag(S, MAC, NC, replay_req) != replay_req[82:]    # ... does not check over this Nc
    prev_ok = pairing(S, NC, prev=(ID_P, k_pair), id_p=bytes.fromhex("1112131415161718"))
    wrong = dp.Phone(fixed(), id_p=bytes.fromhex("2122232425262728")).pair_req(S, MAC, NC, a=A_PRIV, np=NP).req
    wrong = wrong[:10] + ID_P + bytes(16) + wrong[34:82]             # prev_id = the owner's, a zero proof
    wrong = wrong + dp.pair_tag(S, MAC, NC, wrong + bytes(16))
    under_once = pairing(s1, NC)
    pair = {**base, "S": S.hex(), "mac": MAC.hex(),
            "other_nc": {"nc": NC2.hex(), "pair_req": replay_req.hex(), "against_nc": NC.hex(), "expect": "R_WRONG_CODE"},
            "prev_proven": {"prev_id": ID_P.hex(), "prev_k_pair": k_pair.hex(), "prev_proof": prev_ok["pair_req"][36:68],
                            "id_p": prev_ok["id_p"], "pair_req": prev_ok["pair_req"], "expect": "replaces"},
            "prev_unproven": {"prev_id": ID_P.hex(), "pair_req": wrong.hex(), "expect": "new_phone"},
            "under_once": {"S1": s1.hex(), "pair_req": under_once["pair_req"], "pair_resp": under_once["pair_resp"],
                           "K_pair": under_once["K_pair"]}}
    assert pair["prev_proven"]["prev_proof"] == dp.prev_proof(k_pair, MAC, NC, bytes.fromhex(prev_ok["id_p"])).hex()
    ph = dp.Phone(fixed(), id_p=ID_P)
    ph.k_pair = k_pair
    req, _ = ph.session_req(MAC, NC, np=NP)
    sk = dp.session_keys(k_pair, MAC, ID_P, NP, ND)
    resp = bytes([dp.REC_SESSION_RESP, 2]) + ND + sk["proof_d"]
    fin, _ = ph.session_fin(MAC, NP, resp)
    session = {"K_pair": k_pair.hex(), "id_p": ID_P.hex(), "mac": MAC.hex(), "nc": NC.hex(), "np": NP.hex(), "nd": ND.hex(),
               "bid": dp.bid(k_pair, MAC, NC).hex(), "session_req": req.hex(), "T_s": sk["T_s"].hex(), "k_dp": sk["k_dp"].hex(),
               "k_pd": sk["k_pd"].hex(), "k_conf": sk["k_conf"].hex(), "session_resp": resp.hex(), "session_fin": fin.hex(),
               "bid_other_nc": {"nc": NC2.hex(), "bid": dp.bid(k_pair, MAC, NC2).hex()}}
    k_dp, k_pd = sk["k_dp"], sk["k_pd"]
    dp_frames = [("HELLO", bytes.fromhex("0101b979379e2a0000000000000040e20100")),
                 ("EVENT", bytes.fromhex("0301070000003b2809002300038200230000"))]
    pd_frames = [("COMMAND hello", bytes.fromhex("86010700")), ("STATE", bytes.fromhex("81010d1eda0a9f05b979379e2a000000")),
                 ("ALERT_ACK", bytes.fromhex("8301010001")), ("ADD_PHONE", dp.add_phone(s1))]
    sealed = []
    for direction, key, name_key, frames in ((dp.DIR_DP, k_dp, "k_dp", dp_frames), (dp.DIR_PD, k_pd, "k_pd", pd_frames)):
        for i, ctr in enumerate((0, 1, 300, 0xFFFFFFFE)):
            name, fr = frames[i % len(frames)]
            sealed.append({"desc": f"{name} ctr {ctr}", "dir": direction, "key": name_key, "ctr": ctr, "plain": fr.hex(),
                           "wire": dp.seal(key, direction, ctr, fr).hex()})
    good = dp.seal(k_pd, dp.DIR_PD, 5, pd_frames[1][1])
    flipped = bytearray(good)
    flipped[-1] ^= 0x01
    sealed_invalid = [
        {"desc": "a flipped tag bit", "dir": 2, "key": "k_pd", "wire": bytes(flipped).hex(), "expect": "bad"},
        {"desc": "sealed with the other direction's key", "dir": 2, "key": "k_pd", "wire": dp.seal(k_dp, dp.DIR_PD, 6, pd_frames[1][1]).hex(),
         "expect": "bad"},
        {"desc": "the other direction byte", "dir": 2, "key": "k_pd", "wire": dp.seal(k_pd, dp.DIR_DP, 7, pd_frames[1][1]).hex(), "expect": "bad"},
        {"desc": "21 bytes", "dir": 2, "key": "k_pd", "wire": good[:21].hex(), "expect": "bad"},
        {"desc": "a replayed counter", "dir": 2, "key": "k_pd", "accepted": [5], "wire": good.hex(), "expect": "replay"},
        {"desc": "64 behind the highest", "dir": 2, "key": "k_pd", "accepted": [100],
         "wire": dp.seal(k_pd, dp.DIR_PD, 36, pd_frames[1][1]).hex(), "expect": "replay"},
        {"desc": "63 behind the highest, not seen: accepted", "dir": 2, "key": "k_pd", "accepted": [100],
         "wire": dp.seal(k_pd, dp.DIR_PD, 37, pd_frames[1][1]).hex(), "expect": "ok"},
    ]
    for v in sealed_invalid:
        win = dp.ReplayWindow()
        for c in v.get("accepted", []):
            assert win.accept(c)
        got = dp.open_sealed(k_pd, dp.DIR_PD, bytes.fromhex(v["wire"]))
        outcome = "bad" if got is None else ("ok" if win.accept(got[0]) else "replay")
        assert outcome == v["expect"], v
    return {
        "notes": [
            "Link v2 (docs/BLE_PROTOCOL.md sections 2.2 and 3.3), from fixed inputs through tests/dp_phone.py (tools/make_auth_vectors.py).",
            "Every hex is the exact bytes, lowercase. mac is INFO's 6 bytes, most significant first. A pairing's random values are given "
            "(a, b, nc, np, nd, id_p); the dashcam's Nc is the one INFO showed before the request.",
            "code: S || check byte as Crockford base32, 28 characters (the last 4 padding bits zero), shown in 7 groups of 4.",
            "sealed: [ctr u32 LE][AES-128-GCM][tag 16], nonce [dir][0 x 7][ctr u32 LE], aad [0x02][dir]; dir 1 dashcam -> phone (k_dp), "
            "2 phone -> dashcam (k_pd); the keys are the session section's.",
            "sealed_invalid: accepted = the counters the receiver had accepted before (its replay window); expect bad | replay | ok.",
        ],
        "link_version": 2,
        "code": code,
        "link": link,
        "info": {"len": 30, "valid": [{"desc": "keyed, pairing window open, no phone", **info(0x05, 0, NC)},
                                      {"desc": "keyed, another phone holds the setup claim, one phone", **info(0x06, 1, NC2)},
                                      {"desc": "unkeyed, window closed", **info(0x00, 0, bytes(16))}]},
        "x25519": {"alice_priv": "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a",
                   "alice_pub": "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a",
                   "bob_priv": "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb",
                   "bob_pub": "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f",
                   "shared": "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"},
        "pair": pair,
        "session": session,
        "result": [{"code": v, "name": k, "hex": dp.result_record(v).hex()} for k, v in dp.R.items()],
        "add_phone": {"S1": s1.hex(), "hex": dp.add_phone(s1).hex()},
        "sealed": sealed,
        "sealed_invalid": sealed_invalid,
    }


def render(v2: dict) -> str:
    return ' "v2": ' + json.dumps(v2, indent=1).replace("\n", "\n ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 unless the file holds exactly this section")
    args = ap.parse_args()
    text = VECTORS.read_bytes().decode("utf-8").replace("\r\n", "\n")
    data = json.loads(text)
    v2 = build()
    if "v2" in data:
        if data["v2"] != v2 or list(data)[-1] != "v2":
            print("tests/ble_vectors.json: its v2 section differs from the generator (the file is append-only)", file=sys.stderr)
            return 1
        print("tests/ble_vectors.json: v2 up to date")
        return 0
    if args.check:
        print("tests/ble_vectors.json: no v2 section", file=sys.stderr)
        return 1
    body = text.rstrip()
    assert body.endswith("}"), "the vector file must end with its closing brace"
    out = body[:-1].rstrip() + ",\n" + render(v2) + "\n}\n"
    assert json.loads(out)["v2"] == v2 and out.startswith(body[:-1].rstrip())
    VECTORS.write_bytes(out.encode("utf-8"))
    print("tests/ble_vectors.json: v2 appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
