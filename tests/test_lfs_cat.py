"""tools/hw/lfs_cat: the read-only LittleFS reader for the XIAO storage dump reads back what the firmware's own littlefs
source wrote with the firmware's geometry: the current config.json, not an older copy left in the blocks."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools/hw/lfs_cat"
LFS = ROOT / "firmware/xiao_esp32s3_sense/managed_components/joltwallet__littlefs/src/littlefs"
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None or not (LFS / "lfs.c").is_file(), reason="gcc or littlefs source missing")


def _build(tmp: Path, name: str) -> Path:
    exe = tmp / name
    subprocess.run(["gcc", "-O1", "-std=gnu11", "-DLFS_NO_DEBUG", "-DLFS_NO_WARN", f"-I{LFS}", "-o", str(exe),
                    str(SRC / f"{name}.c"), str(LFS / "lfs.c"), str(LFS / "lfs_util.c")], check=True)
    return exe


def test_reads_the_current_config_not_an_older_copy(tmp_path):
    cat, mk = _build(tmp_path, "lfs_cat"), _build(tmp_path, "lfs_mkimg")
    old = {"device": {"buzzer_gpio": 1}, "alerts": {"shadow_mode": 0}, "pad": "x" * 900}   # larger than inline: a data block
    new = {"device": {"buzzer_gpio": -1}, "alerts": {"shadow_mode": 1}, "pad": "y" * 900}
    (tmp_path / "old.json").write_text(json.dumps(old))
    (tmp_path / "new.json").write_text(json.dumps(new))
    (tmp_path / "trip.log").write_text("line\n" * 2000)
    img = tmp_path / "storage.bin"
    subprocess.run([str(mk), str(img), str(0x170000 // 4096), "config.json", str(tmp_path / "old.json"),
                    "trip.log", str(tmp_path / "trip.log"), "config.json", str(tmp_path / "new.json")], check=True)
    assert b'"buzzer_gpio": 1' in img.read_bytes()            # the old copy is still in the blocks
    out = subprocess.run([str(cat), str(img), "cat", "config.json"], check=True, capture_output=True).stdout
    assert json.loads(out) == new
    ls = subprocess.run([str(cat), str(img), "ls"], check=True, capture_output=True, text=True).stdout
    assert "config.json" in ls and "trip.log" in ls


def test_refuses_a_blank_or_foreign_image(tmp_path):
    cat = _build(tmp_path, "lfs_cat")
    img = tmp_path / "blank.bin"
    img.write_bytes(b"\xff" * 0x170000)
    r = subprocess.run([str(cat), str(img), "ls"], capture_output=True, text=True)
    assert r.returncode == 1 and "mount failed" in r.stderr


def test_show_reads_the_buzzer_facts_from_the_dump(tmp_path, capsys):
    import sys
    sys.path.insert(0, str(ROOT / "tools/hw"))
    import xiao_read_config as x
    mk = _build(tmp_path, "lfs_mkimg")
    for cfg, rc in (({"device": {"buzzer_gpio": -1}, "alerts": {"shadow_mode": 1}}, 0),
                    ({"device": {"buzzer_gpio": -1}, "shadow_mode": 1}, 0),           # the spec's short name
                    ({"device": {"buzzer_gpio": 1}, "alerts": {"shadow_mode": 1}}, 2),
                    ({"alerts": {"shadow_mode": 1}}, 2)):                              # absent: the firmware default pin 1
        src, img = tmp_path / "c.json", tmp_path / "s.bin"
        src.write_text(json.dumps(cfg))
        subprocess.run([str(mk), str(img), str(0x170000 // 4096), "config.json", str(src)], check=True)
        assert x.main(["show", str(img)]) == rc, cfg
    img = tmp_path / "none.bin"
    subprocess.run([str(mk), str(img), str(0x170000 // 4096)], check=True)              # formatted, no config.json
    assert x.main(["show", str(img)]) == 2
    assert "BUZZER PIN CONFIGURED" in capsys.readouterr().out


def test_read_refuses_any_writing_esptool_command():
    import sys
    sys.path.insert(0, str(ROOT / "tools/hw"))
    import xiao_read_config as x
    assert "no-reset" in x.esptool_cmd("COM5", "read-flash", "0x690000", "0x170000", "o.bin")
    for bad in (("write-flash", "0x0", "a.bin"), ("erase-region", "0x9000", "0x6000"), ("burn-efuse", "X")):
        with pytest.raises(AssertionError):
            x.esptool_cmd("COM5", *bad)
    pt = bytearray(b"\xff" * 0xC00)
    import struct
    struct.pack_into("<HBBII16sI", pt, 0, 0x50AA, 1, 0x82, 0x690000, 0x170000, b"storage", 0)
    assert x.parse_partitions(bytes(pt)) == {"storage": (0x690000, 0x170000)}
