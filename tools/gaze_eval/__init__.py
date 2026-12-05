"""DashPal gaze evaluation: the sealed protocol (docs/gaze_eval/PROTOCOL.md, tools/gaze_eval/protocol.json) and its helpers.

The protocol JSON is the machine-readable copy of PROTOCOL.md. This module only reads it and holds the documented, deterministic
rule that chose the validation subjects, so anyone can re-derive them (tests/test_gaze_eval_protocol.py does).
"""
from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL_JSON = HERE / "protocol.json"
SPLITS_JSON = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/data/splits.json")
SEED = 20261205
VAL_SHARE = 0.2   # design choice: LBW 4 of 18 and MPIIFaceGaze 2 of 10 (ADDENDUM_2 A0) are both about 20 %; other sets get the same share
VAL_MIN = 2       # design choice: at least two subjects so a validation mean is not one person

# Per set: which splits.json list is the training pool (the subjects that are neither sealed nor excluded), and from which list the
# validation subjects are drawn. Columbia "train" identities are the shipped model's own training data and are never scored, so its
# validation subjects come from "tune" only.
POOLS = {
    "lbw": ("tune",),
    "mpiifacegaze": ("open",),
    "sjtugaze": ("open",),
    "mobilepog": ("open",),
    "rgbdgaze": ("open",),
    "gaze4hri": ("open",),
    "ivgaze": ("open",),
    "columbia": ("train", "tune"),
}
VAL_FROM = {"columbia": "tune"}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def n_validation(n_pool: int) -> int:
    """round-half-up(VAL_SHARE * n), at least VAL_MIN."""
    return max(VAL_MIN, int(np.floor(VAL_SHARE * n_pool + 0.5)))


def select_validation(set_name: str, candidates) -> list[str]:
    """Validation subjects of one set: sorted ids, numpy default_rng([SEED, crc32(set name)]).choice without replacement, sorted.

    The list stored in protocol.json is authoritative (as in splits.json, a future numpy could draw differently); the test re-derives
    it with the installed numpy and fails loudly if they ever disagree.
    """
    ids = sorted(str(c) for c in candidates)
    rng = np.random.default_rng([SEED, zlib.crc32(set_name.encode())])
    return sorted(rng.choice(np.array(ids), n_validation(len(ids)), replace=False).tolist())


def derive(splits: dict) -> dict:
    """{set: {sealed, train_pool, validation, train_fit}} from splits.json, by the rules above."""
    out = {}
    for s, roles in POOLS.items():
        d = splits["sets"][s]
        pool = sorted(x for r in roles for x in d[r])
        cand = d[VAL_FROM.get(s, roles[0])]
        val = select_validation(s, cand)
        out[s] = dict(sealed=sorted(d["sealed"]), train_pool=pool, validation=val,
                      train_fit=sorted(set(pool) - set(val)))
    return out


def load_protocol(path=PROTOCOL_JSON) -> dict:
    return json.loads(Path(path).read_text())


def subjects(set_name: str, part: str, protocol: dict | None = None) -> list[str]:
    """part in {sealed, train_pool, validation, train_fit}."""
    p = protocol or load_protocol()
    return list(p["sets"][set_name]["subjects"][part])
