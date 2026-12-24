"""Stack use of the C engine (firmware/components/dms_engine/): no function frame over 8 KB and no call chain from a public
entry point over 12 KB, from the compiler's own call graph (tools/dms_engine_stack.py). Host tests cannot catch a stack
overflow (a host thread has 8 MB of stack); an ESP32-S3 task has a few KB to tens of KB. Review T7: rt_reset copied two
125 KB calibrators onto the stack."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import dms_engine_stack as ST  # noqa: E402


class StackUse(unittest.TestCase):
    def _check(self, r):
        self.assertLessEqual(r["largest_frame_bytes"], ST.FRAME_LIMIT, r["largest_frames"][:3])
        self.assertLessEqual(r["worst_chain_bytes"], ST.CHAIN_LIMIT, r["chains"])
        # init, reset and recalibration must stay small (they used to need about 250 KB)
        for fn in ("dms_engine_init", "dms_engine_reset", "dms_engine_recalibrate"):
            self.assertLess(r["chains"][fn]["bytes"], 1024, r["chains"][fn])

    def test_host_gcc(self):
        self._check(ST.measure(xtensa=False))

    @unittest.skipUnless(ST.xtensa_gcc(), "xtensa-esp32s3-elf-gcc not installed")
    def test_esp32s3_gcc(self):
        self._check(ST.measure(xtensa=True))


if __name__ == "__main__":
    unittest.main()
