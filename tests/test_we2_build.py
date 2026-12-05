"""T6: the WE2 firmware build products and static checks.

- dpv_models_info.h is up to date with the model manifests (tools/we2/gen_models_info.py --check).
- The ELF from firmware/we2/tools/build.sh fits the linker regions with room to spare, and the build log has no error and
  no warning in our code (app, mpgraph, dp_link). Set DPV_RUN_BUILD=1 to run the build first (about one minute); otherwise
  the test reads the products of the last build and skips if there are none.
- Both landmark variants (T10): the per-variant size files from build.sh (size_a16w8.txt, size_qat8.txt) show ITCM, DTCM
  and the linker-placed SRAM section .dpv_sram inside their regions.
- The pin mux values the app uses exist in the SDK header with the expected meaning (UART1 on PB6/PB7, PA0 input only).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WE2 = ROOT / "firmware" / "we2"
BUILD = WE2 / "build"
SDK = WE2 / "third_party" / "Seeed_Grove_Vision_AI_Module_V2" / "EPII_CM55M_APP_S"


def test_models_info_header_is_current():
    r = subprocess.run([sys.executable, "-B", str(ROOT / "tools" / "we2" / "gen_models_info.py"), "--check"])
    assert r.returncode == 0, "run tools/we2/gen_models_info.py"


ITCM_BYTES, DTCM_BYTES, SRAM_REGION = 256 * 1024, 256 * 1024, 0x1E1000


def sections(size_txt: Path) -> dict:
    sec = {}
    for line in size_txt.read_text().splitlines():
        p = line.split()
        if len(p) == 3 and p[1].isdigit():
            sec[p[0]] = int(p[1])
    return sec


def regions(sec: dict) -> dict:
    itcm = sec[".table"] + sec[".text"] + sec.get(".ARM.exidx", 0) + sec.get(".copy.table", 0) + sec.get(".zero.table", 0)
    dtcm = sec[".rodata"] + sec[".data"] + sec[".bss"] + sec[".heap"] + sec[".stack"]
    return {"itcm": itcm, "dtcm": dtcm, "sram": sec.get(".dpv_sram", 0)}


@pytest.mark.parametrize("variant", ["a16w8", "qat8"])
def test_both_landmark_variants_fit(variant):
    """build.sh with DPV_LMK_VARIANT=<variant> leaves size_<variant>.txt; each fits ITCM (8 KiB headroom), DTCM and the SRAM
    region, and the SRAM plan is in the linker-placed section (so the link itself would have failed otherwise)."""
    f = BUILD / f"size_{variant}.txt"
    if not f.exists():
        pytest.skip(f"no {variant} build (DPV_LMK_VARIANT={variant} DPV_ALLOW_FAILED_LMK=1 firmware/we2/tools/build.sh --no-image)")
    r = regions(sections(f))
    print(variant, r)
    assert r["itcm"] <= ITCM_BYTES - 8 * 1024
    assert r["dtcm"] <= DTCM_BYTES
    assert 0 < r["sram"] <= SRAM_REGION
    mp = BUILD / f"dashpal_vision_{variant}.map"
    if mp.exists():
        txt = mp.read_text(errors="replace")
        assert ".dpv_sram.arena" in txt and (".dpv_sram.frame" in txt) == (variant == "qat8")


def test_firmware_build_products():
    if os.environ.get("DPV_RUN_BUILD") == "1":
        subprocess.run([str(WE2 / "tools" / "build.sh"), "--no-image"], check=True)
    elf = BUILD / "dashpal_vision.elf"
    if not elf.exists():
        pytest.skip("no build products (run firmware/we2/tools/build.sh)")
    assert int((BUILD / "error_count.txt").read_text().strip() or 0) == 0
    assert (BUILD / "warnings_ours.txt").read_text().strip() == ""
    sec = {}
    for line in (BUILD / "size.txt").read_text().splitlines():
        p = line.split()
        if len(p) == 3 and p[1].isdigit():
            sec[p[0]] = int(p[1])
    itcm = sec[".table"] + sec[".text"] + sec.get(".ARM.exidx", 0) + sec.get(".copy.table", 0) + sec.get(".zero.table", 0)
    dtcm = sec[".rodata"] + sec[".data"] + sec[".bss"] + sec[".heap"] + sec[".stack"]
    print({"itcm_bytes": itcm, "dtcm_bytes": dtcm})
    assert itcm <= 256 * 1024 - 8 * 1024          # ITCM code region, keep 8 KiB headroom
    assert dtcm <= 256 * 1024
    # the gaze stage and its CPU kernel are in the firmware; kernels no model needs are not (T10: ITCM budget)
    nm = subprocess.run(["/usr/bin/arm-none-eabi-nm", "-C", str(elf)], capture_output=True, text=True).stdout
    for sym in ("gaze_runner_run", "dpv_gz_features", "arm_batch_matmul_s16", "BatchMatMulTimed", "dpv_core_on_frame",
                "mpg_measure", "dp_frame_encode", "dpv_cam_jpeg", "setup_tpgdp_jpegenc_wdma2"):
        assert re.search(rf"\b{sym}\b", nm), sym
    for sym in ("dp_prelu_s8", "tflite::Register_CONV_2D", "tflite::Register_DEPTHWISE_CONV_2D"):
        assert not re.search(rf"{re.escape(sym)}\b", nm), sym


def enum_value(header: Path, name: str) -> int:
    m = re.search(rf"\b{name}\s*=\s*(\d+)", header.read_text(errors="replace"))
    assert m, name
    return int(m.group(1))


def test_pin_mux_constants():
    h = SDK / "drivers" / "inc" / "hx_drv_scu_export.h"
    txt = h.read_text(errors="replace")
    assert enum_value(h, "SCU_PB6_PINMUX_UART1_RX") == 10
    assert enum_value(h, "SCU_PB7_PINMUX_UART1_TX") == 10
    assert "SCU_PA0_PINMUX_AON_GPIO0_0 = 0, /**< AON_GPIO0 (input mode only)*/" in txt
    app = (WE2 / "app" / "dashpal_vision" / "dpv_main.c").read_text()
    assert "cfg.pin_pb6 = SCU_PB6_PINMUX_UART1_RX" in app and "cfg.pin_pb7 = SCU_PB7_PINMUX_UART1_TX" in app
    assert "SCU_PA0_PINMUX_AON_GPIO0_0" in app and "PB5" not in re.sub(r"/\*.*?\*/", "", app, flags=re.S)


def _gen():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_models_info", ROOT / "tools" / "we2" / "gen_models_info.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_flash_offsets_have_one_source():
    """common_config.h holds the offsets; the manifests carry the same values (T1 copies them), and the header the firmware
    reads carries them too."""
    import json
    g = _gen()
    info = g.collect()
    for m in json.loads((WE2 / "models" / "models_manifest.json").read_text())["models"]:
        if "flash_offset" in m:
            assert int(m["flash_offset"], 16) == info[m["key"]]["flash_off"], m["key"]
    assert [info[r]["flash_off"] for r in g.ROLES] == [0x200000, 0x280000, 0x400000, 0x500000]
    assert g.check(info) == []
    hdr = (WE2 / "app" / "dashpal_vision" / "dpv_models_info.h").read_text()
    for r in g.ROLES:
        assert f"{{0x{info[r]['flash_off']:06x}u, {info[r]['bytes']}u," in hdr


def test_layout_and_arena_checks_fail_the_build():
    import copy
    g = _gen()
    info = g.collect()
    bad = copy.deepcopy(info)
    bad["landmarks"]["manifest_flash_off"] = 0x230000             # a manifest that disagrees with common_config.h
    assert any("differs" in e for e in g.check(bad))
    bad = copy.deepcopy(info)
    bad["gaze_a"]["flash_off"] = 0x380000                         # on top of the landmark model's slot
    assert any("overlaps" in e for e in g.check(bad))
    bad = copy.deepcopy(info)
    bad["detector"]["flash_off"] = 0x200800                       # not 4 KiB aligned
    assert any("aligned" in e for e in g.check(bad))
    cfg = g.config_values()
    bad = copy.deepcopy(info)
    bad["landmarks"]["arena_estimate_bytes"] = cfg["arena"] + 1
    assert any("DPV_ARENA_BYTES" in e for e in g.check(bad))
    bad = copy.deepcopy(info)
    bad["gaze_b"]["arena_estimate_bytes"] = cfg["shared"] + 1
    assert any("DPV_ARENA_SHARED_LIMIT" in e for e in g.check(bad))
    assert cfg == {"arena": 1700 * 1024, "shared": 1700 * 1024 - 460800 - 196608}
