"""The models partition holds every file the firmware loads, findable by the firmware's own name
rule: a name is stored in at most 31 bytes, and models_store.c matches a longer name on those 31
bytes.  (Firmware 2.4 compared the full name, so "face_landmarks_detector_int8.tflite", stored as
"face_landmarks_detector_int8.tf", was never found and the boot halted.)"""

from __future__ import annotations

import re
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
RELEASE_IMAGE = ROOT / "firmware/release/models_partition.bin"


def stored_names(image: bytes) -> list[bytes]:
    magic, version, count, header_size, entry_size, _ = struct.unpack_from("<4sIIIII", image, 0)
    assert magic == b"DMSM" and version == 1
    return [struct.unpack_from("<32s", image, header_size + i * entry_size)[0].split(b"\0")[0] for i in range(count)]


def firmware_matches(stored: bytes, want: str) -> bool:
    """models_store.c name_matches()."""
    w = want.encode()
    n = len(stored[:31])
    return w[:n] == stored[:n] and (len(w) == n or n == 31)


def requested_names() -> set[str]:
    names = set()
    for src in list(FW_MAIN.glob("*.c")) + list(FW_MAIN.glob("*.cc")) + list(FW_MAIN.glob("*.cpp")):
        text = src.read_text()
        names |= set(re.findall(r'models_store_get\("([^"]+)"', text))
        names |= set(re.findall(r'load\(s_\w+, "([^"]+)"', text))
    return names


# loaded only when the partition lacks the preferred file (tflm_models.cc: the BlazeFace int8 detector
# when there is no face_detector_compact.tflite)
FALLBACKS = {"face_detector_int8.tflite"}


class ModelsPartitionTest(unittest.TestCase):
    def test_every_requested_model_resolves_exactly_once(self):
        wanted = requested_names() - FALLBACKS
        self.assertGreaterEqual(len(wanted), 3, wanted)   # detector, mesh, gaze weights
        names = stored_names(RELEASE_IMAGE.read_bytes())
        for want in sorted(wanted):
            hits = [n for n in names if firmware_matches(n, want)]
            self.assertEqual(len(hits), 1, f"{want!r} matches {hits} in {names}")

    def test_short_names_need_an_exact_match(self):
        self.assertTrue(firmware_matches(b"gazenet_weights_f16.bin", "gazenet_weights_f16.bin"))
        self.assertFalse(firmware_matches(b"gazenet_weights_f16.bin", "gazenet_weights_f16.bin.old"))
        self.assertFalse(firmware_matches(b"gazenet_weights_f16.bin", "gazenet_weights_f16"))
        self.assertTrue(firmware_matches(b"face_landmarks_detector_int8.tf", "face_landmarks_detector_int8.tflite"))


if __name__ == "__main__":
    unittest.main()
