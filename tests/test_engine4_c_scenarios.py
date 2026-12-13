"""The engine-level unit-test scenarios of tests/test_engine4_*.py run against the C engine (firmware/components/dms_engine/).

Two families, both generated from the existing test classes (every test method that builds an Engine):
- C_*:    Engine is replaced by the C engine (tests/dms_engine_c.py CEngine), so each test's assertions are checked on the
          C engine's own outputs.
- Dual_*: Engine is replaced by DualEngine, which runs dms and the C engine side by side on the same float32-rounded frames
          (and the same tick / no_data / recalibration / tag calls) and requires identical outputs on every call; the test's
          assertions then run on the dms outputs.
Component-level tests (DecisionLayer, DrowsyMonitor, Calibrator, ... used directly) have no C counterpart and are not
repeated here; their behaviour reaches the C engine through these scenarios, test_engine4_c_parity.py and the recorded
streams. A few tests read Python-only internals and are skipped in the C_ family (listed in C_SKIP).
"""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dms_engine_c as DC  # noqa: E402
import test_engine4_adapter as TA  # noqa: E402
import test_engine4_audit as TU  # noqa: E402
import test_engine4_curve as TC  # noqa: E402
import test_engine4_drowsy as TD  # noqa: E402
import test_engine4_headfallback as TH  # noqa: E402
import test_engine4_phase2 as TP  # noqa: E402
import test_engine4_robustness as TR  # noqa: E402

C_SKIP = {
    "test_normal_driver_is_unchanged": "reads the Python head calibrator's face time",
    "test_tick_keeps_critical_level_clock": "reads the Python adapter's critical clock (the Dual_ run compares the level itself)",
}


def _uses_engine(fn):
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    return "Engine(" in src


def _make(mod, cls, family):
    eng_cls = DC.CEngine if family == "C" else DC.DualEngine
    made = []

    def factory(*a, **kw):
        e = eng_cls(*a, **kw)
        made.append(e)
        return e

    def setUp(self):
        self._orig_engine = mod.Engine
        mod.Engine = factory
        made.clear()
        base_setup = getattr(cls, "setUp", None)
        if base_setup is not None and base_setup is not unittest.TestCase.setUp:
            base_setup(self)

    def tearDown(self):
        mod.Engine = self._orig_engine
        if family == "Dual":
            bad = [m for e in made for m in e.mismatches]
            self.assertEqual(bad[:3], [], f"C and dms outputs differ ({len(bad)} calls)")
            self.assertTrue(all(e.c.overflows == 0 for e in made))
        else:
            self.assertTrue(all(e.overflows == 0 for e in made))

    attrs = {"setUp": setUp, "tearDown": tearDown, "__module__": __name__}
    n = 0
    for name, fn in inspect.getmembers(cls, predicate=inspect.isfunction):
        if not name.startswith("test"):
            continue
        if not _uses_engine(fn):
            attrs[name] = unittest.skip("component-level test (no C counterpart)")(fn)
        elif family == "C" and name in C_SKIP:
            attrs[name] = unittest.skip(C_SKIP[name])(fn)
        else:
            n += 1
    if n == 0:
        return None
    return type(f"{family}_{mod.__name__.replace('test_engine4_', '')}_{cls.__name__}", (cls,), attrs)


for _mod in (TA, TD, TR, TH, TU, TC, TP):
    for _name, _cls in inspect.getmembers(_mod, inspect.isclass):
        if not issubclass(_cls, unittest.TestCase) or _cls.__module__ != _mod.__name__:
            continue
        for _fam in ("C", "Dual"):
            _new = _make(_mod, _cls, _fam)
            if _new is not None:
                globals()[_new.__name__] = _new
del _mod, _name, _cls, _fam, _new


if __name__ == "__main__":
    unittest.main()
