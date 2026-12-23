#!/usr/bin/env python3
"""Collect the flashable artefacts of the XIAO ESP32S3 Sense firmware into firmware/release:
the bootloader, partition table and application images, `flash_args.txt` with the exact esptool
arguments, and ONE merged image (offset 0) that flashes everything. Firmware 4.0 has no models partition (the
vision models live on the vision board); the merged image ends before the storage partition at 0x690000, so
flashing it keeps settings and trip logs. esptool pads the gaps between the parts with 0xFF, so the merged image also
erases NVS (0x9000): the paired phones, the re-aim flag and the stored mount orientation. To keep NVS, flash the three
parts separately with flash_args.txt.

One firmware for every buzzer: it drives the passive buzzer with tones by default and an active
one with on/off rhythms when device.buzzer_type is "active".

    python tools/release_firmware.py                    # build/ -> dms_xiao_esp32s3_sense.bin,
                                                        #   ..._merged.bin, flash_args.txt, release_manifest.json

after `idf.py build`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware/xiao_esp32s3_sense"
RELEASE = ROOT / "firmware/release"
APP_NAME = "dms_xiao_esp32s3_sense"
FLASH_MODE, FLASH_FREQ, FLASH_SIZE = "dio", "80m", "8MB"


def esptool_cmd() -> list[str]:
    for candidate in (["esptool.py"], ["esptool"], [sys.executable, "-m", "esptool"]):
        try:
            subprocess.run(candidate + ["version"], capture_output=True, check=True)
            return candidate
        except Exception:
            continue
    raise SystemExit("esptool not found: pip install esptool, or `. ~/esp/esp-idf/export.sh`")


def partition_offset(name: str) -> int:
    for line in (FW / "partitions.csv").read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and parts[0] == name:
            return int(parts[3], 0)
    raise SystemExit(f"partition {name!r} missing in partitions.csv")


def main() -> int:
    esptool = esptool_cmd()   # fail BEFORE touching the release directory (a stale merged image must never survive a failed run)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=FW / "build", help="default: firmware/xiao_esp32s3_sense/build")
    args = parser.parse_args()
    build = args.build_dir
    if not (build / "config/sdkconfig.h").is_file():
        raise SystemExit(f"missing {build / 'config/sdkconfig.h'}; run idf.py build first")
    app = f"{APP_NAME}.bin"
    images = {
        "bootloader.bin": (0x0, build / "bootloader/bootloader.bin"),
        "partition-table.bin": (0x8000, build / "partition_table/partition-table.bin"),
        app: (partition_offset("factory"), build / f"{APP_NAME}.bin"),
    }
    for name, (_, src) in images.items():
        if not src.is_file():
            raise SystemExit(f"missing {src}; run idf.py build first")
    RELEASE.mkdir(parents=True, exist_ok=True)
    for name, (_, src) in images.items():
        if src.resolve() != (RELEASE / name).resolve():
            shutil.copy2(src, RELEASE / name)
    merged = RELEASE / f"{APP_NAME}_merged.bin"
    if merged.exists():
        merged.unlink()
    parts = []
    for name, (offset, _) in images.items():
        parts += [f"0x{offset:X}", str(RELEASE / name)]
    cmd = esptool + ["--chip", "esp32s3", "merge_bin", "-o", str(merged), "--flash_mode", FLASH_MODE, "--flash_freq", FLASH_FREQ, "--flash_size", FLASH_SIZE] + parts
    subprocess.run(cmd, check=True)
    manifest = {"flash_mode": FLASH_MODE, "flash_freq": FLASH_FREQ, "flash_size": FLASH_SIZE, "images": {}}
    lines = [f"--chip esp32s3 --before default_reset --after hard_reset write_flash --flash_mode {FLASH_MODE} --flash_freq {FLASH_FREQ} --flash_size {FLASH_SIZE}"]
    for name, (offset, _) in images.items():
        data = (RELEASE / name).read_bytes()
        manifest["images"][name] = {"offset": f"0x{offset:X}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        lines.append(f"0x{offset:X} {name}")
    data = merged.read_bytes()
    manifest["merged"] = {"file": merged.name, "offset": "0x0", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    lines += ["", "# or, as one image:", f"--chip esp32s3 --before default_reset --after hard_reset write_flash --flash_mode {FLASH_MODE} --flash_freq {FLASH_FREQ} --flash_size {FLASH_SIZE} 0x0 {merged.name}"]
    (RELEASE / "flash_args.txt").write_text("\n".join(lines) + "\n")
    (RELEASE / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, info in manifest["images"].items():
        print(f"{info['offset']:>10} {name:34s} {info['bytes']:>10,} B")
    print(f"{'0x0':>10} {merged.name:34s} {len(data):>10,} B (merged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
