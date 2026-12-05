"""Parse the WE2 L0 probe's console output (firmware/we2/app/dashpal_vision/dpv_l0_probe.h: lines starting "l0 ").

    python tools/hw/l0_parse.py console.log            -> JSON summary on stdout
    python tools/hw/l0_parse.py console.log --check    -> also exit 1 when a part is missing or failed

Every value is labelled "on device" only by the person who captured the log; this tool only reads it."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"(?:^|\s)l0 (?P<body>.*)$")
KV = re.compile(r"(\w+)=(\S+)")
MODELS = ("detector", "landmarks", "gaze_a", "gaze_b")
CAM_CFGS = ("table", "vts_03d8", "vts_01f8_aeccap")


def _num(v: str):
    try:
        return int(v, 16) if v.lower().startswith("0x") else int(v)
    except ValueError:
        return v


def parse_line(line: str) -> dict | None:
    """One "l0 ..." line -> {"kind": first word or "model"/"cam"/..., key: value, ...}; None for other lines."""
    m = LINE.search(line.rstrip("\r\n"))
    if not m:
        return None
    body = m.group("body").strip()
    first = body.split(" ", 1)[0]
    d = {k: _num(v) for k, v in KV.findall(body)}
    d["kind"] = first if "=" not in first else first.split("=", 1)[0]
    return d


def parse(text: str) -> dict:
    out: dict = {"begin": None, "end": False, "flash": {}, "sram": None, "reload": None, "cam": {}, "restore": None,
                 "wdma3": None, "lines": 0, "cands": {}, "cand": {}, "map": []}
    for line in text.splitlines():
        d = parse_line(line)
        if d is None:
            continue
        out["lines"] += 1
        k = d.pop("kind")
        if k == "begin":
            out["begin"] = d
        elif k == "end":
            out["end"] = True
        elif k == "model" and "src" not in d:     # candidate build (DPV_L0_CAND): model=<cand> [cfg=<placement>] ...
            c = out["cands"].setdefault(str(d.get("model")), {})
            if "cfg" in d:
                c.setdefault(str(d["cfg"]), {}).update({k2: v for k2, v in d.items() if k2 not in ("model", "cfg")})
            else:
                c["status"] = d.get("status")
                c["reason"] = d.get("reason")
        elif k == "map":                          # candidate build: address ranges (arena, copies, persistent buffers)
            out["map"].append(d)
        elif k == "crc":                          # candidate build: one copy's CRC before and after its run
            c = out["cands"].setdefault(str(d.get("model")), {})
            c.setdefault(str(d.get("cfg")), {}).setdefault("crc", []).append(d)
        elif k == "cand":
            words = line.split()
            for w in ("begin", "end"):
                if w in words:
                    out["cand"][w] = d if w == "begin" else True
            if "reload" in words:
                out["cand"].setdefault("reload", []).append(d)
        elif k == "model":
            name, src = d.get("model"), d.get("src")
            if "reload" in line.split():
                out["reload"] = d
            elif src == "flash":
                out["flash"][name] = d
            elif src == "sram":
                out["sram"] = d
        elif k == "cam":
            if "restore" in line.split():
                out["restore"] = d
            elif "cfg" in d:
                out["cam"][d["cfg"]] = d
            else:
                out["cam"].setdefault("errors", []).append(d)
        elif k == "wdma3":
            out["wdma3"] = d
    for cfg, d in out["cam"].items():
        if isinstance(d, dict) and isinstance(d.get("med_us"), int) and d["med_us"] > 0:
            d["fps_med"] = round(1e6 / d["med_us"], 2)
    for c in out["cands"].values():
        for cfg, d in c.items():
            if isinstance(d, dict) and isinstance(d.get("med_us"), int):
                d["ms_med"] = round(d["med_us"] / 1000, 2)
    if out["sram"] and "med_us" in out["sram"] and out["flash"].get("detector", {}).get("med_us"):
        out["sram_vs_flash_detector"] = round(out["sram"]["med_us"] / out["flash"]["detector"]["med_us"], 3)
    return out


def problems(s: dict) -> list[str]:
    p = []
    if not s["begin"]:
        p.append("no 'l0 begin' line")
    if not s["end"]:
        p.append("no 'l0 end' line")
    for m in MODELS:
        d = s["flash"].get(m)
        if not d or "med_us" not in d:
            p.append(f"model {m}: no flash timing")
        elif d.get("fail"):
            p.append(f"model {m}: {d['fail']} failed invokes")
    if not s["sram"] or "med_us" not in s["sram"]:
        p.append("SRAM model run: " + (str(s["sram"].get("status")) if s["sram"] else "missing"))
    for c in CAM_CFGS:
        d = s["cam"].get(c)
        if not d or not d.get("n"):
            p.append(f"cadence {c}: missing")
        elif d.get("timeouts"):
            p.append(f"cadence {c}: {d['timeouts']} timeouts")
    if not s["restore"] or s["restore"].get("ok") != 1:
        p.append("sensor registers not restored")
    if not s["wdma3"] or s["wdma3"].get("plausible") != 1:
        p.append("WDMA3 into SRAM2: " + ("not plausible" if s["wdma3"] else "missing"))
    if s.get("cand", {}).get("begin"):
        if not s["cand"].get("end"):
            p.append("candidate stage: no 'l0 cand end' line")
        for name, c in s["cands"].items():
            runs = {cfg: d for cfg, d in c.items() if isinstance(d, dict)}
            if not any("med_us" in d for d in runs.values()):
                p.append(f"candidate {name}: no timing ({c.get('reason') or 'no run'})")
            for cfg, d in runs.items():
                if d.get("fail"):
                    p.append(f"candidate {name} {cfg}: {d['fail']} failed invokes")
                if d.get("copies_ok") == 0:
                    p.append(f"candidate {name} {cfg}: an SRAM copy changed during the run")
                if d.get("status") == "hung_last_boot":
                    p.append(f"candidate {name} {cfg}: the previous boot reset during this run")
                for x in d.get("crc", []):
                    if x.get("same") == 0:
                        p.append(f"candidate {name} {cfg}: copy {x.get('part')} ({x.get('where')}) changed at "
                                 f"{x.get('changed_at')}: {x.get('diff_n')} bytes, offsets {x.get('diff_first')}.."
                                 f"{x.get('diff_last')}")
        for r in s["cand"].get("reload", []):
            if r.get("rc") != 0:
                p.append(f"candidate stage: shipped model reload slot {r.get('slot')} rc {r.get('rc')}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    s = parse(a.log.read_text(encoding="utf-8", errors="replace"))
    s["problems"] = problems(s)
    print(json.dumps(s, indent=1, sort_keys=True))
    return 1 if a.check and s["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
