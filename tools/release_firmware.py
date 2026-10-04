#!/usr/bin/env python3
"""Collect the flashable artefacts of the XIAO ESP32S3 Sense firmware into firmware/release:
the bootloader, partition table, application and models images, `flash_args.txt` with the
exact esptool arguments, and ONE merged image (offset 0) that flashes everything.

Two firmware variants, one per buzzer type (main/Kconfig.projbuild, CONFIG_DMS_BUZZER_PASSIVE):

    python tools/release_firmware.py                    # active KY-012 (default): build/ ->
                                                        #   dms_xiao_esp32s3_sense.bin, ..._merged.bin, flash_args.txt
    python tools/release_firmware.py --buzzer passive   # passive buzzer: build_passive/ ->
                                                        #   dms_xiao_esp32s3_sense_passive.bin, ..._passive_merged.bin,
                                                        #   flash_args_passive.txt, release_manifest_passive.json

after `idf.py build` (the passive one: `idf.py -B build_passive -D SDKCONFIG=build_passive/sdkconfig
-D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.buzzer_passive" build`) and
tools/build_models_partition.py.  The build directory's configuration must match --buzzer (checked
in its config/sdkconfig.h), so a passive image can never be released under the active name or the
other way round.  Both variants share the bootloader, partition table and models partition.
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


BUILD_DIRS = {"active": FW / "build", "passive": FW / "build_passive"}
SUFFIX = {"active": "", "passive": "_passive"}
SHARED = ("bootloader.bin", "partition-table.bin")


def same_image(name: str, a: bytes, b: bytes) -> bool:
    """Shared images built in two build directories: the bootloader embeds its build date (bootloader
    descriptor, image bytes 0x48-0x68) and hence its checksum byte and SHA-256 digest (the last 33
    bytes); everything else must be identical."""
    if name == "bootloader.bin" and len(a) == len(b) and len(a) > 0x68 + 33:
        return a[:0x48] == b[:0x48] and a[0x68:-33] == b[0x68:-33]
    return a == b


def build_buzzer(build: Path) -> str:
    """The buzzer variant a build directory was configured for (its generated sdkconfig.h)."""
    header = build / "config/sdkconfig.h"
    if not header.is_file():
        raise SystemExit(f"missing {header}; run idf.py build first")
    text = header.read_text()
    if "#define CONFIG_DMS_BUZZER_PASSIVE 1" in text:
        return "passive"
    if "#define CONFIG_DMS_BUZZER_ACTIVE 1" in text:
        return "active"
    raise SystemExit(f"{header} has no CONFIG_DMS_BUZZER_* (built before the buzzer variants existed): rebuild")


def main() -> int:
    esptool = esptool_cmd()   # fail BEFORE touching the release directory (a stale merged image must never survive a failed run)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buzzer", choices=("active", "passive"), default="active",
                        help="firmware variant: active KY-012 buzzer (default) or passive buzzer (PWM tones)")
    parser.add_argument("--build-dir", type=Path, default=None, help="default: build/ (active), build_passive/ (passive)")
    args = parser.parse_args()
    build = args.build_dir or BUILD_DIRS[args.buzzer]
    built = build_buzzer(build)
    if built != args.buzzer:
        raise SystemExit(f"{build} holds the {built}-buzzer firmware, not the {args.buzzer} one: pick the matching --buzzer / --build-dir")
    sfx = SUFFIX[args.buzzer]
    app = f"{APP_NAME}{sfx}.bin"
    images = {
        "bootloader.bin": (0x0, build / "bootloader/bootloader.bin"),
        "partition-table.bin": (0x8000, build / "partition_table/partition-table.bin"),
        app: (partition_offset("factory"), build / f"{APP_NAME}.bin"),
        "models_partition.bin": (partition_offset("models"), RELEASE / "models_partition.bin"),
    }
    for name, (_, src) in images.items():
        if not src.is_file():
            raise SystemExit(f"missing {src}; run idf.py build / tools/build_models_partition.py first")
    keep = set()
    if args.buzzer != "active":   # the variants share these: keep the released ones when they are the same build
        for name in SHARED:
            if (RELEASE / name).is_file():
                if not same_image(name, (RELEASE / name).read_bytes(), images[name][1].read_bytes()):
                    raise SystemExit(f"{images[name][1]} differs from the released {name}: the variants must share it "
                                     "(build both from the same sdkconfig.defaults)")
                keep.add(name)
    RELEASE.mkdir(parents=True, exist_ok=True)
    for name, (_, src) in images.items():
        if name not in keep and src.resolve() != (RELEASE / name).resolve():
            shutil.copy2(src, RELEASE / name)
    merged = RELEASE / f"{APP_NAME}{sfx}_merged.bin"
    if merged.exists():
        merged.unlink()
    parts = []
    for name, (offset, _) in images.items():
        parts += [f"0x{offset:X}", str(RELEASE / name)]
    cmd = esptool + ["--chip", "esp32s3", "merge_bin", "-o", str(merged), "--flash_mode", FLASH_MODE, "--flash_freq", FLASH_FREQ, "--flash_size", FLASH_SIZE] + parts
    subprocess.run(cmd, check=True)
    manifest = {"buzzer": args.buzzer, "flash_mode": FLASH_MODE, "flash_freq": FLASH_FREQ, "flash_size": FLASH_SIZE, "images": {}}
    lines = [f"--chip esp32s3 --before default_reset --after hard_reset write_flash --flash_mode {FLASH_MODE} --flash_freq {FLASH_FREQ} --flash_size {FLASH_SIZE}"]
    for name, (offset, _) in images.items():
        data = (RELEASE / name).read_bytes()
        manifest["images"][name] = {"offset": f"0x{offset:X}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        lines.append(f"0x{offset:X} {name}")
    data = merged.read_bytes()
    manifest["merged"] = {"file": merged.name, "offset": "0x0", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    lines += ["", "# or, as one image:", f"--chip esp32s3 --before default_reset --after hard_reset write_flash --flash_mode {FLASH_MODE} --flash_freq {FLASH_FREQ} --flash_size {FLASH_SIZE} 0x0 {merged.name}"]
    (RELEASE / f"flash_args{sfx}.txt").write_text("\n".join(lines) + "\n")
    (RELEASE / f"release_manifest{sfx}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, info in manifest["images"].items():
        print(f"{info['offset']:>10} {name:34s} {info['bytes']:>10,} B")
    print(f"{'0x0':>10} {merged.name:34s} {len(data):>10,} B (merged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
