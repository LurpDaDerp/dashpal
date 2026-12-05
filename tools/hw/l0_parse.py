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
                 "wdma3": None, "lines": 0}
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
