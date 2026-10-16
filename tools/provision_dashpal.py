#!/usr/bin/env python3
"""Give a new DashPal its pairing code and print its labels (docs/BLE_PROTOCOL.md section 2, "Pairing code").

Over the board's USB console (firmware 3.4, Bluetooth running, no phone paired):

  1. `ble`: Bluetooth must be running and no phone paired (a board with phones is never touched); then, before anything
     is burned, the link domain must be known (the firmware's `link_domain` or --domain, and the two must agree) and a
     test label must render and decode back to its link (segno, zxing-cpp and Pillow present and working);
  2. `ble keygen confirm` (skipped with --print-only): burns a fresh code from the board's hardware random number generator
     into eFuse BLOCK_USR_DATA once and write-protects it - IRREVERSIBLE; "block not blank" (a board with a code already)
     goes on to step 3;
  3. `ble label`: the code (28 characters), the name DashPal-XXXX and the link https://<domain>/dashpal#d=<id>&k=<code>;
  4. renders the label (the QR code of the link, the name large, the code in 7 groups and "Pairing code: scan with your
     phone to set up. Keep this.") as SVG and 300-dpi PNG, the QR at least 18 mm with ECC M;
  5. verifies before writing anything: the rendered PNG's QR is decoded (zxing-cpp) and must be the link, and a second
     `ble label` must give the same code and link.  A mismatch writes nothing.

It writes <out-dir>/DashPal-XXXX.svg and .png and nothing else: the code goes to no other file.  Print two labels per board:
one goes under the mount, the other on the box card.

    python tools/provision_dashpal.py --port COM5 --out-dir labels --domain pair.example.com
    python tools/provision_dashpal.py --port COM5 --out-dir labels --print-only     # a board that has its code already

The link domain comes from the firmware build (CONFIG_DMS_LINK_DOMAIN) or --domain; when both are set they must agree.
Needs pyserial, segno, zxing-cpp and Pillow (pip install pyserial segno zxing-cpp pillow).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
DPI = 300
MIN_QR_MM = 18.0


class ProvisionError(RuntimeError):
    pass


# ---- the console ------------------------------------------------------------------------------------
def reply(transport, line: str, accept, timeout: float = 20.0) -> dict:
    """Send line; the first JSON object that accept(obj) takes (the per-frame lines and logs are skipped)."""
    transport.write_line(line)
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise ProvisionError(f"no reply to {line!r} (is firmware 3.4 running? is another program using the port?)")
        text = transport.read_line(left)
        if not text or not text.strip().startswith("{"):
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and accept(obj):
            return obj


def is_label_reply(cmd: str):
    return lambda o: o.get("cmd") == cmd or ("name" in o and "code" in o) or (cmd == "ble keygen" and o.get("ok") == "ble keygen")


def check_label(obj: dict) -> dict:
    """the label JSON, checked: name DashPal-XXXX, a 7 x 4 Crockford code, a link or null"""
    if "error" in obj:
        raise ProvisionError(f"{obj.get('cmd', 'ble label')}: {obj['error']}")
    name, code, link = obj.get("name", ""), obj.get("code", ""), obj.get("link")
    if not re.fullmatch(r"DashPal-[0-9A-F]{4}", name):
        raise ProvisionError(f"unexpected name {name!r}")
    if not re.fullmatch(r"([%s]{4}-){6}[%s]{4}" % (CROCKFORD, CROCKFORD), code):
        raise ProvisionError("unexpected code text")
    return {"name": name, "code": code, "link": link}


def build_link(domain: str, mac: str, code: str) -> str:
    return f"https://{domain}/dashpal#d={mac}&k={code.replace('-', '')}"


# ---- rendering --------------------------------------------------------------------------------------
def qr_matrix(link: str) -> list[list[bool]]:
    import segno
    qr = segno.make_qr(link, error="m", boost_error=False)
    return [[bool(v) for v in row] for row in qr.matrix]


NOTE_LINES = ("Pairing code: scan with your phone", "to set up. Keep this.")
SIZES = {"name": 56, "code": 32, "note": 22}     # px at 300 dpi


def font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # an older Pillow: its one bitmap font
        return ImageFont.load_default()


def text_lines(name: str, code: str) -> list[tuple[str, str]]:
    groups = code.split("-")
    return [("name", name), ("code", " ".join(groups[:4])), ("code", " ".join(groups[4:])), ("note", NOTE_LINES[0]), ("note", NOTE_LINES[1])]


def layout(matrix: list[list[bool]], name: str = "DashPal-XXXX", code: str = "XXXX-XXXX-XXXX-XXXX-XXXX-XXXX-XXXX") -> dict:
    """module size (px at 300 dpi) so that the QR with its 4-module quiet zone is at least 18 mm; the label as wide as its
    widest line (measured with the PNG's font) and the QR, with a 40-px margin"""
    from PIL import Image, ImageDraw
    modules = len(matrix) + 8
    px = 1
    while modules * px / DPI * 25.4 < MIN_QR_MM:
        px += 1
    qr_px = modules * px
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    widest = max(d.textlength(t, font=font(SIZES[k])) for k, t in text_lines(name, code))
    w = int(max(qr_px, widest) + 80)
    return {"modules": modules, "px": px, "qr_px": qr_px, "w": w, "h": qr_px + 330, "qr_x": (w - qr_px) // 2}


# the lines' baselines (SVG) and tops (PNG) below the QR
ROWS = {"name": (70, 20), "code": (130, 95), "code2": (175, 140), "note": (235, 210), "note2": (265, 240)}


def rows(name: str, code: str):
    keys = ["name", "code", "code2", "note", "note2"]
    return [(k.rstrip("2"), t, ROWS[key]) for (k, t), key in zip(text_lines(name, code), keys)]


def render_svg(matrix, name: str, code: str, lay: dict) -> str:
    px, q, x0 = lay["px"], 4, lay["qr_x"]
    mm = 25.4 / DPI
    rects = []
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if dark:
                rects.append(f'<rect x="{x0 + (x + q) * px}" y="{40 + (y + q) * px}" width="{px}" height="{px}"/>')
    w, h = lay["w"], lay["h"]
    top = 40 + lay["qr_px"]
    family = {"name": "Helvetica, Arial, sans-serif", "code": "Menlo, Consolas, monospace", "note": "Helvetica, Arial, sans-serif"}
    bold = ' font-weight="700"'
    texts = "".join(f'<text x="{w / 2}" y="{top + base}" font-family="{family[k]}" font-size="{SIZES[k]}"{bold if k == "name" else ""} '
                    f'text-anchor="middle">{t}</text>' for k, t, (base, _) in rows(name, code))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * mm:.2f}mm" height="{h * mm:.2f}mm" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="#fff"/><g fill="#000">{"".join(rects)}</g>{texts}</svg>\n')


def render_png(matrix, name: str, code: str, lay: dict):
    from PIL import Image, ImageDraw
    img = Image.new("L", (lay["w"], lay["h"]), 255)
    d = ImageDraw.Draw(img)
    px, q, x0 = lay["px"], 4, lay["qr_x"]
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if dark:
                xa, ya = x0 + (x + q) * px, 40 + (y + q) * px
                d.rectangle([xa, ya, xa + px - 1, ya + px - 1], fill=0)
    top = 40 + lay["qr_px"]
    for k, t, (_, y) in rows(name, code):
        f = font(SIZES[k])
        d.text(((lay["w"] - d.textlength(t, font=f)) / 2, top + y), t, fill=0, font=f)
    return img


def decode_png(img) -> list[str]:
    import zxingcpp
    return [r.text for r in zxingcpp.read_barcodes(img)]


def check_rendering(link: str) -> None:
    """segno, zxing-cpp and Pillow are present and a label for link renders and decodes back to it: before anything burns"""
    missing = [pip for mod, pip in (("segno", "segno"), ("zxingcpp", "zxing-cpp"), ("PIL", "pillow"))
               if importlib.util.find_spec(mod) is None]
    if missing:
        raise ProvisionError(f"missing {', '.join(missing)} (pip install {' '.join(missing)}): nothing burned")
    matrix = qr_matrix(link)
    name, code = "DashPal-0000", "-".join(["0000"] * 7)
    if decode_png(render_png(matrix, name, code, layout(matrix, name, code))) != [link]:
        raise ProvisionError("a test label does not decode to its link (check segno, zxing-cpp and Pillow): nothing burned")


# ---- the run ----------------------------------------------------------------------------------------
def provision(transport, out_dir: Path, print_only: bool = False, domain: str | None = None, log=print) -> list[Path]:
    status = reply(transport, "ble", lambda o: "ble" in o)["ble"]
    if status.get("state") != "running":
        raise ProvisionError(f"Bluetooth is {status.get('state')!r}: it must be running (ble on, then reboot)")
    if status.get("phones", 0):
        raise ProvisionError(f"{status['phones']} phone(s) paired: this tool only provisions a board with no phone paired")
    mac = status.get("addr", "").replace(":", "")
    if not re.fullmatch(r"[0-9a-f]{12}", mac):
        raise ProvisionError("the board did not report its Bluetooth address")
    # everything that can fail without the code is checked before the burn: the link domain and the label rendering
    fw_domain = status.get("link_domain") or None
    if domain and fw_domain and domain != fw_domain:
        raise ProvisionError(f"--domain {domain!r} is not the firmware's {fw_domain!r} (CONFIG_DMS_LINK_DOMAIN): nothing burned")
    if not (domain or fw_domain):
        raise ProvisionError("no link domain: this firmware was built without CONFIG_DMS_LINK_DOMAIN; pass --domain (nothing burned)")
    check_rendering(build_link(domain or fw_domain, mac, "-".join(["0000"] * 7)))
    if not print_only:
        got = reply(transport, "ble keygen confirm", is_label_reply("ble keygen"), timeout=30)
        if got.get("error") == "block not blank":
            log("the board has a pairing code already: printing it")
        elif "error" in got:
            raise ProvisionError(f"ble keygen: {got['error']}")
        else:
            log("pairing code burned into eFuse")
    first = check_label(reply(transport, "ble label", is_label_reply("ble label")))
    link = first["link"]
    if domain:
        want = build_link(domain, mac, first["code"])
        if link and link != want:
            raise ProvisionError(f"the firmware's link {link!r} is not {want!r}: the --domain and CONFIG_DMS_LINK_DOMAIN differ")
        link = want
    if not link:
        raise ProvisionError("no link domain: this firmware was built without CONFIG_DMS_LINK_DOMAIN; pass --domain")
    if not link.endswith(first["code"].replace("-", "")) or f"#d={mac}&" not in link:
        raise ProvisionError("the link does not carry this board's id and code")
    matrix = qr_matrix(link)
    lay = layout(matrix, first["name"], first["code"])
    png = render_png(matrix, first["name"], first["code"], lay)
    svg = render_svg(matrix, first["name"], first["code"], lay)
    decoded = decode_png(png)
    if decoded != [link]:
        raise ProvisionError("the rendered QR code does not decode to the link: nothing written")
    again = check_label(reply(transport, "ble label", is_label_reply("ble label")))
    if (again["name"], again["code"]) != (first["name"], first["code"]) or (again["link"] or link) != link:
        raise ProvisionError("a second ble label differs from the first: nothing written")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{first['name']}.svg", out_dir / f"{first['name']}.png"]
    paths[0].write_text(svg, encoding="utf-8")
    png.save(paths[1], dpi=(DPI, DPI))
    log(f"{first['name']}: labels written to {paths[0]} and {paths[1]} (QR {lay['qr_px'] / DPI * 25.4:.1f} mm); print two: under the mount and the box card")
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Give a new DashPal its pairing code and print its labels.")
    ap.add_argument("--port", help="the board's serial port (default: the only ESP32-S3 port found)")
    ap.add_argument("--out-dir", type=Path, required=True, help="where DashPal-XXXX.svg and .png go")
    ap.add_argument("--print-only", action="store_true", help="never burn: print the code the board has")
    ap.add_argument("--domain", help="the pairing link domain (when the firmware was built without CONFIG_DMS_LINK_DOMAIN)")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dms_device import SerialTransport  # noqa: PLC0415
    t = SerialTransport(args.port)
    try:
        provision(t, args.out_dir, args.print_only, args.domain)
    except ProvisionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        t.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
