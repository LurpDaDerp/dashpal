#!/usr/bin/env bash
# Flash the released DashPal 4.0 XIAO firmware onto the Seeed XIAO ESP32-S3.
#   ./flash.sh /dev/ttyACM0          (Linux)      ./flash.sh /dev/cu.usbmodem1101 (macOS)
# One image serves every buzzer: device.buzzer_type picks passive tones (default) or active rhythms.
# Make the image first with tools/release_firmware.py (README.md). The vision board is flashed
# separately (firmware/we2/README.md).
# Needs esptool (pip install esptool).  Hold BOOT while plugging the USB cable if the board
# does not enter the bootloader by itself, and press RESET after flashing if it does not reboot.
set -euo pipefail
PORT="${1:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../release/dms_xiao_esp32s3_sense_merged.bin"
if [ -z "$PORT" ] || [ "$#" -gt 1 ]; then echo "usage: $0 <serial port>"; exit 1; fi
if [ ! -f "$BIN" ]; then echo "missing $BIN (build the firmware and run tools/release_firmware.py first: see README.md)"; exit 1; fi
ESPTOOL="${ESPTOOL:-esptool.py}"
command -v "$ESPTOOL" >/dev/null 2>&1 || ESPTOOL="python -m esptool"
# esptool 4.x syntax (underscores); esptool 5.x accepts it with a deprecation warning, or use
# write-flash / --flash-mode / --flash-freq / --flash-size.
$ESPTOOL --chip esp32s3 --port "$PORT" --baud 921600 --before default_reset --after hard_reset \
    write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x0 "$BIN"
echo "done: the merged image (bootloader + partition table + app) is flashed;"
echo "the storage partition (settings, trip logs) was left as it was; the image's padding erased NVS, so every phone pairs again"
echo "and the re-aim flag and the stored mount orientation start fresh."
echo "next: python tools/dms_device.py monitor   (boot log, then the live lines; docs/BRINGUP.md)"
