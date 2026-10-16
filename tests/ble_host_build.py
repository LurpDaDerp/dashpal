"""The host build of the Bluetooth link's C (firmware/host/build_ble.sh) for the tests: runs the script, which rebuilds only
what is out of date, and returns the path of one of its outputs.  Skips the calling test when there is no C compiler, no
bash or no mbedTLS tree (the ESP-IDF checkout, ${IDF_PATH:-$HOME/esp/esp-idf})."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
SCRIPT = HOST / "build_ble.sh"

_DONE: dict[str, Path] = {}


def build(target: str) -> Path:
    """firmware/host/build/<target> (libble_crypto.so, libble_auth.so, ble_sim), built by build_ble.sh when stale."""
    if target in _DONE:
        return _DONE[target]
    if not shutil.which("bash") or not (shutil.which("cc") or shutil.which("gcc")):
        raise unittest.SkipTest("no bash or C compiler for firmware/host/build_ble.sh")
    r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=600)
    if r.returncode == 3:
        raise unittest.SkipTest(f"build_ble.sh: {r.stdout.strip()} {r.stderr.strip()}")
    if r.returncode != 0:
        raise AssertionError(f"build_ble.sh failed ({r.returncode}): {r.stdout}{r.stderr}")
    path = BUILD / target
    assert path.exists(), f"build_ble.sh did not produce {path}"
    _DONE[target] = path
    return path
