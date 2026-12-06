"""Check that a firmware ELF carries a per-eye binned gaze head's weights exactly as its chead export holds them.

    python tools/we2/check_eye_elf.py <elf> <chead_<line>.npz> [--header firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h]

Reads every weight array of dpv_gaze_eye_w.h (dpv_gze_net_W*/b*, dpv_gze_net_me_W*/b* for a gate, dpv_gze_centers) from the ELF
by symbol (arm-none-eabi-nm -S, bytes from the section that holds the address) and compares it bit for bit with the npz (float32,
row-major W as tools/we2/ridge_weights.py --eye writes it). With --header also the header's DPV_GZE_SHA (npz sha256 prefix),
DPV_GZE_N_IN and, for a gate, DPV_GZE_GK / DPV_GZE_GB. Prints the ITCM / DTCM use of the ELF. Exit 1 on any mismatch.

    python tools/we2/check_eye_elf.py <elf> <W_ridge npz> --ridge <fold> [--header <dpv_gaze_ridge_w.h copy>]

the same for the C ridge head (dpv_gaze_ridge_w.h from tools/we2/ridge_weights.py --fold): dpv_gzr_mu, dpv_gzr_sd, dpv_gzr_W0 =
W[:401], dpv_gzr_b0 = W[401] of that fold; with --header also DPV_GZR_SHA.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

NM = "/usr/bin/arm-none-eabi-nm"
ITCM = (0x10000000, 0x40000)
DTCM = (0x30000000, 0x40000)


def sections(elf: bytes):
    """(name, addr, offset, size, type) of every section of a little-endian ELF32."""
    shoff, = struct.unpack_from("<I", elf, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x2E)
    hdr = [struct.unpack_from("<IIIIIIIIII", elf, shoff + i * shentsize) for i in range(shnum)]
    stro = hdr[shstrndx][4]
    out = []
    for h in hdr:
        name = elf[stro + h[0]:elf.index(b"\0", stro + h[0])].decode()
        out.append((name, h[3], h[4], h[5], h[1]))
    return out


def mem_use(secs):
    """Bytes from each TCM's origin to the end of its last allocated section, and the stack start in DTCM."""
    res = {}
    for tag, (o, n) in (("ITCM", ITCM), ("DTCM", DTCM)):
        ends = [(a + s, nm) for nm, a, _, s, _ in secs if o <= a < o + n and s and nm not in (".stack",)]
        res[tag] = max(ends)[0] - o if ends else 0
    stk = [a for nm, a, _, s, _ in secs if nm == ".stack"]
    res["stack_at"] = stk[0] - DTCM[0] if stk else None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("elf", type=Path)
    ap.add_argument("npz", type=Path)
    ap.add_argument("--header", type=Path)
    ap.add_argument("--ridge", metavar="FOLD")
    a = ap.parse_args(argv)
    elf = a.elf.read_bytes()
    secs = sections(elf)
    syms = {}
    for ln in subprocess.run([NM, "-S", str(a.elf)], check=True, capture_output=True, text=True).stdout.splitlines():
        p = ln.split()
        if len(p) == 4 and p[3].startswith("dpv_gzr_" if a.ridge else "dpv_gze_"):
            syms[p[3]] = (int(p[0], 16), int(p[1], 16))

    def read(name):
        addr, size = syms[name]
        for _, sa, off, ss, typ in secs:
            if typ != 8 and sa <= addr and addr + size <= sa + ss:      # not NOBITS
                return np.frombuffer(elf[off + addr - sa:off + addr - sa + size], "<f4")
        raise KeyError(f"{name} at {addr:#x} not in a loaded section")

    if a.ridge:
        return ridge(a, syms, read, secs)
    w = np.load(a.npz, allow_pickle=True)
    want = {}
    for pre, bpre, name in (("W", "b", "dpv_gze_net"), ("Wm", "bm", "dpv_gze_net_me")):
        n = sum(1 for k in w.files if k.startswith(pre) and k[len(pre):].isdigit())
        for i in range(n):
            want[f"{name}_W{i}"] = np.asarray(w[f"{pre}{i}"], np.float32).ravel()
            want[f"{name}_b{i}"] = np.asarray(w[f"{bpre}{i}"], np.float32).ravel()
    want["dpv_gze_centers"] = np.asarray(w["centers"], np.float32).ravel()
    bad = 0
    extra = sorted(k for k in syms if re.fullmatch(r"dpv_gze_net(_me)?_[Wb]\d+", k) and k not in want)
    if extra:
        print(f"ELF has weight arrays the npz does not: {extra}")
        bad += 1
    for k, v in want.items():
        if k not in syms:
            print(f"{k}: missing from the ELF")
            bad += 1
            continue
        got = read(k)
        if got.shape != v.shape or got.tobytes() != v.tobytes():
            print(f"{k}: differs (ELF {got.shape}, npz {v.shape})")
            bad += 1
        elif not (ITCM[0] <= syms[k][0] < ITCM[0] + ITCM[1]):
            print(f"{k}: at {syms[k][0]:#x}, outside ITCM")
    n_par = sum(v.size for k, v in want.items() if k != "dpv_gze_centers")
    if a.header:
        h = a.header.read_text()
        sha = hashlib.sha256(a.npz.read_bytes()).hexdigest()[:16]
        m = re.search(r'#define DPV_GZE_SHA "([0-9a-f]+)"', h)
        if not m or m.group(1) != sha:
            print(f"header DPV_GZE_SHA {m.group(1) if m else None} != npz sha256 {sha}")
            bad += 1
        gate = "Wm0" in w.files
        n_in = 2 * int(w["n_each"]) + 1 if gate else int(w["W0"].shape[0])
        if f"#define DPV_GZE_N_IN {n_in}\n" not in h:
            print(f"header DPV_GZE_N_IN != {n_in}")
            bad += 1
        if gate:
            for key, val in (("GK", w["gk"]), ("GB", w["gb"])):
                m = re.search(rf"#define DPV_GZE_{key} (\S+)f", h)
                if not m or np.float32(float(m.group(1))) != np.float32(val):
                    print(f"header DPV_GZE_{key} differs from the npz")
                    bad += 1
    u = mem_use(secs)
    print(f"{a.elf.name}: eye-head arrays {len(want)} ({n_par} params, {4 * (n_par + want['dpv_gze_centers'].size)} B) "
          f"{'match' if not bad else 'MISMATCH'} {a.npz.name}; ITCM used {u['ITCM']} / {ITCM[1]} B (free {ITCM[1] - u['ITCM']}), "
          f"DTCM used {u['DTCM']} B below the stack at {u['stack_at']} (gap {u['stack_at'] - u['DTCM']} B; stack to {DTCM[1]})")
    return 1 if bad else 0


def ridge(a, syms, read, secs):
    with np.load(a.npz, allow_pickle=False) as z:
        W, mu, sd = (np.asarray(z[k], np.float32) for k in (a.ridge, "mu", "sd"))
    want = {"dpv_gzr_mu": mu, "dpv_gzr_sd": sd, "dpv_gzr_W0": W[:401], "dpv_gzr_b0": W[401]}
    bad = 0
    for k, v in want.items():
        if k not in syms:
            print(f"{k}: missing from the ELF")
            bad += 1
        elif read(k).tobytes() != np.ascontiguousarray(v, np.float32).ravel().tobytes():
            print(f"{k}: differs from {a.npz.name} fold {a.ridge}")
            bad += 1
    if a.header:
        m = re.search(r'#define DPV_GZR_SHA "([0-9a-f]+)"', a.header.read_text())
        sha = hashlib.sha256(a.npz.read_bytes()).hexdigest()[:16]
        if not m or m.group(1) != sha:
            print(f"header DPV_GZR_SHA {m.group(1) if m else None} != npz sha256 {sha}")
            bad += 1
    where = sorted({"ITCM" if ITCM[0] <= syms[k][0] < ITCM[0] + ITCM[1] else "DTCM" if DTCM[0] <= syms[k][0] < DTCM[0] + DTCM[1]
                    else hex(syms[k][0]) for k in want if k in syms})
    u = mem_use(secs)
    n = sum(v.size for v in want.values())
    print(f"{a.elf.name}: ridge arrays 4 ({n} floats, {4 * n} B, in {'/'.join(where)}) {'match' if not bad else 'MISMATCH'} "
          f"{a.npz.name} fold {a.ridge}; ITCM used {u['ITCM']} / {ITCM[1]} B (free {ITCM[1] - u['ITCM']}), "
          f"DTCM used {u['DTCM']} B below the stack at {u['stack_at']} (gap {u['stack_at'] - u['DTCM']} B; stack to {DTCM[1]})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
