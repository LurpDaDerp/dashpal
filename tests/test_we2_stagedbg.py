"""Board-vs-twin localisation: per-stage CRCs of one frame (dpv_stagedbg.h, DPV_STAGE_DBG) in the host twin, the console's
fdbg command, and tools/hw/inject_face.py's stage comparison."""
from __future__ import annotations

import ctypes as C
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
sys.path.insert(0, str(ROOT / "tools/hw"))
import inject_face as IF  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("cv2")
    import tests.we2app_lib as WL
    from tools.gaze_eval import devpath as D
    for p in D.SHIPPED["models"].values():
        if not Path(p).exists():
            pytest.skip(f"{p} missing")
    WL.build()
    D._init(D.SHIPPED)
    D._W["s"].lib.dpvh_sd_on.argtypes = [C.c_int]
    return D._W


def test_twin_stage_crcs_cover_every_stage_and_repeat(sim):
    s, WL, L = sim["s"], sim["WL"], sim["L"]
    z = np.load(ROOT / "tests/data/track_lbw26_far_stills.npz")
    y = z["i420"][0][:IF.Y_BYTES].reshape(IF.H, IF.W)
    r1, fid = IF.twin_still(s, WL, L, y, z["lens"][0], 0, sd=True)
    r2, _ = IF.twin_still(s, WL, L, y, z["lens"][0], fid, sd=True)
    assert len(r1["sd"]) == r1["n"] >= 3
    f = r1["sd"][0]
    assert f["y"] == [zlib.crc32(y.tobytes()), IF.Y_BYTES, 1]                    # the plane as the pipeline reads it
    assert f["uv"] == [zlib.crc32(bytes([128]) * (IF.Y_BYTES // 2)), IF.Y_BYTES // 2, 2]
    assert f["det_in"][1] > 0 and f["det_out"][1] > 0
    faced = [x for x in r1["sd"] if x["lm"][2]]
    if faced:
        g = faced[-1]
        for k in ("lmk_in", "lmk_out", "lm", "meas"):
            assert g[k][1] > 0 and g[k][2] > 0, k
        assert g["lm"][1] == 478 * 3 * 4
    assert r1["sd"] == r2["sd"]                                                  # deterministic: same still, same CRCs
    assert IF.stages_report([r1["sd"]], [dict(index=0, sd=r2["sd"])])["first_stage_counts"] == {"none": 1}


def test_stage_report_names_the_first_difference():
    a = {k: [i, 10, 1] for i, k in enumerate(IF.SD_STAGES)}
    b = dict(a, lmk_out=[99, 10, 1], lm=[98, 10, 1])
    assert IF.first_diff(a, a) == "none" and IF.first_diff(b, a) == "lmk_out"
    rep = IF.stages_report([[a, a]], [dict(index=0, sd=[a, b])])
    assert rep["first_stage_counts"] == {"lmk_out": 1} and rep["stills_detail"][0]["per_feed"] == ["none", "lmk_out"]
    line = "inj sd " + " ".join(f"{k}={v[0]:08x}/{v[1]}/{v[2]}" for k, v in b.items())
    assert IF.parse_sd(line) == b


def test_board_prints_the_same_stages():
    hdr = (APP / "dpv_stagedbg.h").read_text()
    names = (APP / "dpv_stagedbg.c").read_text()
    assert all(f'"{k}"' in names for k in IF.SD_STAGES) and "DPV_SD_N" in hdr
    main = (APP / "dpv_main.c").read_text()
    assert "if (g_dpv_sd.on) con_sd_print();" in main and '"inj sd"' in main
    cfg = (APP / "dpv_config.h").read_text()
    assert "#define DPV_STAGE_DBG DPV_CONSOLE" in cfg                           # never in the default build


def test_console_fdbg(tmp_path):
    exe = tmp_path / "con"
    subprocess.run(["gcc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-DDPV_CONSOLE=1", "-I", str(APP),
                    str(APP / "host/console_host.c"), str(APP / "dpv_console.c"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], input="fdbg 1\nfdbg 0\nfdbg 2\n", capture_output=True, text=True, check=True).stdout
    assert out.split("\n")[:5] == ["stub sd_on 1", "fdbg on", "stub sd_on 0", "fdbg off", "fdbg err usage"]


def test_console_fdump_needs_its_callback(tmp_path):
    exe = tmp_path / "con"
    subprocess.run(["gcc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-DDPV_CONSOLE=1", "-I", str(APP),
                    str(APP / "host/console_host.c"), str(APP / "dpv_console.c"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], input="fdump\n", capture_output=True, text=True, check=True).stdout
    assert out.split("\n")[0] == "fdump unavailable"      # the host stub has no landmark tensors (dpv_main.c con_tdump)
