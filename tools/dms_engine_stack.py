"""Worst-case stack use of the C engine (firmware/components/dms_engine), from the compiler's own call graph.

Each source file is compiled with -fcallgraph-info=su (frame size of every function plus its call edges). The tool then
walks the call graph from the public entry points (dms_engine_init, _step, _tick, _recalibrate, ...) and reports the
deepest chain. C library calls (libm, memset, qsort) are not in the graph; their frames are small and are covered by the
margin in the limits below.

    .venv/bin/python tools/dms_engine_stack.py              host gcc
    .venv/bin/python tools/dms_engine_stack.py --xtensa     xtensa-esp32s3-elf-gcc, the ESP-IDF flags (FAST_GEOMETRY)

Exit code 1 when a single frame is over --frame-limit or a chain is over --chain-limit.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP = os.path.join(ROOT, "firmware", "components", "dms_engine")
XTENSA_GLOB = os.path.expanduser("~/.espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc")
ENTRY = ("dms_engine_init", "dms_engine_reset", "dms_engine_step", "dms_engine_tick", "dms_engine_recalibrate",
         "dms_engine_tag_last_alert", "dms_engine_no_data")
FRAME_LIMIT = 8192        # bytes, any one function (the build also passes -Wstack-usage=8192)
CHAIN_LIMIT = 12288       # bytes, deepest chain from an entry point (an engine task needs this plus the C library)

# bounded self-recursion: frames on the deepest path. g_py_hypot rescales a subnormal input once (the rescaled input is
# normal). g_np_sum (numpy pairwise sum) halves n until n <= 128; the longest array it gets is DMS_CAP_CAL_SAMPLES = 3004
# (3004 -> 1500 -> 750 -> 375 -> 187 -> 93), so at most 6 frames.
SELF_DEPTH = {"g_py_hypot": 2, "g_np_sum": 6}
_NODE = re.compile(r'node: \{ title: "([^"]+)" label: "([^"]*)"')
_EDGE = re.compile(r'edge: \{ sourcename: "([^"]+)" targetname: "([^"]+)"')
_SIZE = re.compile(r'\\n(\d+) bytes \(([a-z,]+)\)')


def xtensa_gcc() -> str | None:
    hits = sorted(glob.glob(XTENSA_GLOB))
    return hits[-1] if hits else None


def compile_graph(cc: str, defines: list[str], extra: list[str], out_dir: str) -> None:
    for src in sorted(glob.glob(os.path.join(COMP, "src", "*.c"))):
        obj = os.path.join(out_dir, os.path.basename(src)[:-2] + ".o")
        cmd = [cc, "-std=c99", "-O2", "-ffp-contract=off", *extra, *[f"-D{d}" for d in defines],
               "-I" + os.path.join(COMP, "include"), "-I" + os.path.join(COMP, "src"),
               "-fcallgraph-info=su", "-c", src, "-o", obj]
        subprocess.run(cmd, check=True, cwd=out_dir)


def parse(out_dir: str) -> tuple[dict, dict]:
    size: dict[str, tuple[int, str]] = {}
    edges: dict[str, set[str]] = {}
    for ci in glob.glob(os.path.join(out_dir, "*.ci")):
        txt = open(ci, encoding="utf-8").read()
        for title, label in _NODE.findall(txt):
            m = _SIZE.search(label)
            if m:
                size[_name(title)] = (int(m.group(1)), m.group(2))
        for a, b in _EDGE.findall(txt):
            edges.setdefault(_name(a), set()).add(_name(b))
    return size, edges


def _name(title: str) -> str:
    """'path/file.c:func.constprop.0' -> 'file.c:func.constprop.0' (compiler clones stay separate nodes)."""
    if ":" in title:
        path, fn = title.rsplit(":", 1)
        return os.path.basename(path) + ":" + fn
    return title


def worst_chain(size: dict, edges: dict, fn: str, memo: dict, stack: tuple = ()) -> tuple[int, list[str]]:
    if fn in memo:
        return memo[fn]
    if fn in stack:
        raise RuntimeError("recursion: " + " -> ".join(stack + (fn,)))
    own = size.get(fn, (0, ""))[0]
    best, path = 0, []
    if fn in edges.get(fn, ()):
        if fn not in SELF_DEPTH:
            raise RuntimeError("self-recursion with no stated bound: " + fn)
        own *= SELF_DEPTH[fn]
    for g in sorted(edges.get(fn, ())):
        if g not in size or g == fn:   # C library or compiler built-in; bounded self-call handled above
            continue
        d, p = worst_chain(size, edges, g, memo, stack + (fn,))
        if d > best:
            best, path = d, p
    memo[fn] = (own + best, [fn] + path)
    return memo[fn]


def measure(xtensa: bool) -> dict:
    if xtensa:
        cc = xtensa_gcc()
        if cc is None:
            raise FileNotFoundError("xtensa-esp32s3-elf-gcc not found under ~/.espressif")
        defines, extra = ["DMS_ENGINE_FAST_GEOMETRY=1"], ["-mlongcalls"]
    else:
        cc, defines, extra = "gcc", [], []
    with tempfile.TemporaryDirectory(dir=os.path.join(COMP, "build") if os.path.isdir(os.path.join(COMP, "build"))
                                     else None) as d:
        compile_graph(cc, defines, extra, d)
        size, edges = parse(d)
    memo: dict = {}
    chains = {}
    for e in ENTRY:
        if e in size:
            depth, path = worst_chain(size, edges, e, memo)
            chains[e] = {"bytes": depth, "path": [f"{p} ({size[p][0]})" for p in path]}
    frames = sorted(((v[0], k, v[1]) for k, v in size.items()), reverse=True)
    return {"compiler": cc, "defines": defines,
            "largest_frames": [{"function": k, "bytes": b, "kind": kind} for b, k, kind in frames[:8]],
            "chains": chains,
            "worst_chain_bytes": max(c["bytes"] for c in chains.values()),
            "largest_frame_bytes": frames[0][0]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xtensa", action="store_true")
    ap.add_argument("--frame-limit", type=int, default=FRAME_LIMIT)
    ap.add_argument("--chain-limit", type=int, default=CHAIN_LIMIT)
    a = ap.parse_args()
    r = measure(a.xtensa)
    print(json.dumps(r, indent=1))
    ok = r["largest_frame_bytes"] <= a.frame_limit and r["worst_chain_bytes"] <= a.chain_limit
    print("PASS" if ok else "FAIL", f"largest frame {r['largest_frame_bytes']} B (limit {a.frame_limit}),",
          f"worst chain {r['worst_chain_bytes']} B (limit {a.chain_limit})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
