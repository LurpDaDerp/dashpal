"""T6: the DP_PRELU kernel (firmware/we2/app/dashpal_vision/dp_prelu.c).

1. Bit-exactness of the plain-C paths against TFLM's own reference int8 PReLU: the host test program is compiled from the
   Himax SDK's TFLM tree (tflmtag2412_u55tag2411: reference/prelu.h, quantization_util.cc, common.cc, gemmlowp) with the
   SDK's defines (double rounding, no TFLITE_SINGLE_ROUNDING) and compares parameters, the multiplier arithmetic and whole
   tensors on random data (per-channel, element-wise, scalar and general broadcasts, zero points across int8).
2. The Helium (MVE) path compiles for the Cortex-M55 and contains the vector instructions. It cannot run on the host (no
   MVE here and no M55 simulator), so its arithmetic is argued in dp_prelu.h and must be checked on the board.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "host"
OUT = ROOT / "build_we2app"


def test_plain_c_bit_exact_with_tflm_reference():
    subprocess.run(["make", "-s", "-C", str(HOST), "prelu"], check=True)
    r = subprocess.run([str(OUT / "prelu_ref_test"), "600"], capture_output=True, text=True)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    print(res)
    assert r.returncode == 0
    assert res["cases"] == 3600 and res["elements"] > 3_000_000
    for k in ("multipliers_bad", "mbqm_bad", "bad_generic", "bad_c", "bad_table", "bad_dispatch"):
        assert res[k] == 0, k
    assert res["mve_in_this_build"] == 0          # the host build uses the plain-C path


def test_mve_path_compiles_for_cortex_m55():
    subprocess.run(["make", "-s", "-C", str(HOST), "m55check"], check=True)   # -Werror for every portable source
    dis = (OUT / "m55" / "dp_prelu.dis").read_text()
    for ins in ("vqrdmulh", "vrshl", "vqadd", "vldrb", "vstrb", "vctp"):   # objdump -m armv8.1-m.main decodes MVE
        assert re.search(rf"\b{ins}", dis), ins
    sym = subprocess.run(["/usr/bin/arm-none-eabi-nm", str(OUT / "m55" / "dp_prelu.o")], capture_output=True, text=True).stdout
    assert "dp_prelu_s8" in sym
