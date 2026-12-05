"""Check an L2 probe candidate header (dpv_l0_cand.h format) against its flash plan and the part files.

Usage: python tools/we2/check_l0_cand.py <dpv_l0_cand.h> <flash_plan.json>
Checks, per part: name, flash offset, byte count and SHA-256 equal to the plan; the file's own size and SHA-256 equal to the
plan; parts inside their slots, 64 KiB aligned, not overlapping, inside 0x600000..0xF00000 (models area above the gaze graphs);
part b fits SRAM2 (0x60000) and part h fits the probe's SRAM copy window as in the l2 run; every candidate's a / b / h indices
name parts <tag>_a / _b / _h. Prints one line per part and "ok" or the failures (exit 1).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRAM2_BYTES = 0x60000
H_MAX = 572688 + 16          # the l2 run placed h parts of 572,688 B in SRAM beside an 885,280 B arena


def parse(h):
    parts = [(m[1], int(m[2], 16), int(m[3]), bytes(int(x, 16) for x in m[4].split(",")))
             for m in re.finditer(r'\{"([^"]+)", 0x([0-9A-Fa-f]+)u, (\d+)u, \{([^}]*)\}\}', h)]
    cands = [(m[1], int(m[2]), int(m[3]), int(m[4]), int(m[5]))
             for m in re.finditer(r'\{"([^"]+)", (\d+)u, (\d+)u, (\d+)u, (\d+)u\}', h)]
    return parts, cands


def main(argv):
    h = Path(argv[0]).read_text()
    plan = {k: v for k, v in json.loads(Path(argv[1]).read_text()).items() if not k.startswith("_")}
    parts, cands = parse(h)
    bad = []
    n_parts = int(re.search(r"DPV_L0_N_PARTS (\d+)u", h)[1])
    n_cands = int(re.search(r"DPV_L0_N_CANDS (\d+)u", h)[1])
    if n_parts != len(parts) or n_cands != len(cands):
        bad.append(f"counts: header says {n_parts}/{n_cands}, table has {len(parts)}/{len(cands)}")
    if set(p[0] for p in parts) != set(plan):
        bad.append(f"part names differ from the plan: {sorted(set(plan) ^ set(p[0] for p in parts))}")
    spans = []
    for name, off, nb, sha in parts:
        p = plan.get(name, {})
        f = ROOT / p.get("file", "")
        data = f.read_bytes() if f.is_file() else b""
        fsha = hashlib.sha256(data).hexdigest()
        ok = (p.get("flash_off") == off and p.get("bytes") == nb and p.get("sha256") == sha.hex() and len(data) == nb
              and fsha == sha.hex() and nb <= p.get("flash_slot", 0) and off % 0x10000 == 0
              and 0x600000 <= off and off + p.get("flash_slot", 0) <= 0xF00000)
        if name.endswith("_b") and nb > SRAM2_BYTES:
            ok = False
            bad.append(f"{name}: {nb} B does not fit SRAM2")
        if name.endswith("_h") and nb > H_MAX:
            ok = False
            bad.append(f"{name}: {nb} B larger than the l2 run's SRAM head")
        spans.append((off, off + p.get("flash_slot", nb), name))
        print(f"{name:18s} 0x{off:06X} {nb:7d} B sha {sha.hex()[:16]} file {fsha[:16]} {'ok' if ok else 'MISMATCH'}")
        if not ok:
            bad.append(f"{name}: header/plan/file mismatch")
    spans.sort()
    for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
        if b0 < a1:
            bad.append(f"overlap {an} / {bn}")
    names = [p[0] for p in parts]
    for tag, a, b, hh, est in cands:
        if [names[a], names[b], names[hh]] != [f"{tag}_a", f"{tag}_b", f"{tag}_h"]:
            bad.append(f"candidate {tag}: indices {a},{b},{hh} name {names[a]},{names[b]},{names[hh]}")
        if est != max(plan[f"{tag}_{k}"]["arena_estimate_bytes"] for k in "abh"):
            bad.append(f"candidate {tag}: arena_est {est} is not the parts' largest estimate")
        print(f"candidate {tag}: a={names[a]} b={names[b]} h={names[hh]} arena_est={est}")
    print("ok" if not bad else "FAIL\n" + "\n".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
