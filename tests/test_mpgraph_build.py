"""mpgraph build checks: warning-free with host gcc -Wall -Wextra -Werror and with arm-none-eabi-gcc for the Cortex-M55,
no heap use anywhere in the library, and the M55 code size (reported in docs/rewrite/tracks/T5.md)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402

MPG = ROOT / "firmware" / "we2" / "mpgraph"
OUT = ROOT / "build_mpgraph" / "build_test"


def _make(target):
    return subprocess.run(["make", "-C", str(MPG), f"OUT={OUT}", target], capture_output=True, text=True)


def test_host_build_warning_free():
    r = _make("hostcheck")
    assert r.returncode == 0, r.stderr
    assert "warning" not in (r.stdout + r.stderr).lower(), r.stderr


def test_m55_build_warning_free_and_size():
    if not Path("/usr/bin/arm-none-eabi-gcc").exists():
        pytest.skip("arm-none-eabi-gcc not installed")
    r = _make("size")
    assert r.returncode == 0, r.stderr
    assert "warning" not in (r.stdout + r.stderr).lower(), r.stderr
    tot = [ln for ln in r.stdout.splitlines() if "(TOTALS)" in ln]
    text, data, bss = (int(v) for v in tot[0].split()[:3])
    print(f"M55 -O2: text {text} B, data {data} B, bss {bss} B")
    assert data == 0 and bss == 0          # no static state: everything belongs to the caller
    assert text < 64 * 1024


def test_no_heap_symbols():
    if not Path("/usr/bin/arm-none-eabi-nm").exists():
        pytest.skip("arm-none-eabi-nm not installed")
    assert _make("m55").returncode == 0
    und = subprocess.run(["/usr/bin/arm-none-eabi-nm", "-u", *sorted(str(p) for p in (OUT / "m55").glob("*.o"))],
                         capture_output=True, text=True, check=True).stdout
    names = set(re.findall(r"U (\w+)", und))
    assert not names & {"malloc", "calloc", "realloc", "free", "_malloc_r", "_free_r"}, names
    print("external symbols:", sorted(n for n in names if not n.startswith("mpg_")))


def _objdump(objs):
    return subprocess.run(["/usr/bin/arm-none-eabi-objdump", "-d", "-m", "armv8.1-m.main", *objs], capture_output=True, text=True,
                          check=True).stdout


def test_default_build_has_no_double_arithmetic():
    """The default build must run on a single-precision-only FPU (HX6538 datasheet: half/single FPU; review finding): built
    for such a target no soft-float double helper may be referenced, and the default -mcpu=cortex-m55 objects contain no
    double-precision instruction (f64) and no double maths call."""
    if not Path("/usr/bin/arm-none-eabi-nm").exists():
        pytest.skip("arm-none-eabi-nm not installed")
    r = _make("m55sp")
    assert r.returncode == 0 and "warning" not in (r.stdout + r.stderr).lower(), r.stderr
    und = subprocess.run(["/usr/bin/arm-none-eabi-nm", "-u", *sorted(str(p) for p in (OUT / "m55sp").glob("*.o"))],
                         capture_output=True, text=True, check=True).stdout
    names = set(re.findall(r"U (\w+)", und))
    bad = sorted(n for n in names if n.startswith("__aeabi_d") or n in ("cos", "sin", "tan", "llround", "sqrt", "atan2"))
    assert not bad, bad
    assert _make("m55").returncode == 0
    objs = sorted(str(p) for p in (OUT / "m55").glob("*.o"))
    dis = _objdump(objs)
    f64 = [ln for ln in dis.splitlines() if ".f64" in ln]
    assert not f64, f64[:5]
    und = subprocess.run(["/usr/bin/arm-none-eabi-nm", "-u", *objs], capture_output=True, text=True, check=True).stdout
    assert not set(re.findall(r"U (\w+)", und)) & {"cos", "sin", "llround", "tan", "sqrt", "atan2"}
    # the opt-in double set-up still builds warning-free
    r = _make("m55dp")
    assert r.returncode == 0 and "warning" not in (r.stdout + r.stderr).lower(), r.stderr


def test_m55_build_has_the_helium_warp():
    """-mcpu=cortex-m55 compiles the MVE warp path (gathers and scatters with vector offsets); MPG_NO_MVE=1 removes it."""
    if not Path("/usr/bin/arm-none-eabi-objdump").exists():
        pytest.skip("arm-none-eabi-objdump not installed")
    assert _make("m55").returncode == 0 and _make("m55scalar").returncode == 0
    gath = re.compile(r"\bv(ldr|str)[bw]\.[a-z0-9]+\s+q[0-7], \[[a-z0-9]+, q[0-7]")
    n_mve = len(gath.findall(_objdump([str(OUT / "m55" / "mpg_warp.o")])))
    n_sc = len(gath.findall(_objdump([str(OUT / "m55scalar" / "mpg_warp.o")])))
    print(f"vector gathers / scatters in mpg_warp.o: Helium build {n_mve}, scalar build {n_sc}")
    assert n_mve >= 18 and n_sc == 0


def test_anchors_layout():
    a = M.anchors()
    assert a.shape == (896, 2)
    assert a[0].tolist() == [0.5 / 16, 0.5 / 16] and a[1].tolist() == [0.5 / 16, 0.5 / 16]
    assert a[511].tolist() == [15.5 / 16, 15.5 / 16]
    assert a[512].tolist() == [0.5 / 8, 0.5 / 8] and a[895].tolist() == [7.5 / 8, 7.5 / 8]
