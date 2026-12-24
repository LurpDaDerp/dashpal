"""Build the engine's per-frame input streams from the reference runtime's tune data (launcher).

Starts tools/engine_streams_ref.py with the reference project's own interpreter in a separate process: its code on
PYTHONPATH (that process only), bytecode writing off, the working directory and every output in build_engine/, so nothing is
written into the reference project. Never reads sealed rows (the record loader's role filter keeps 'tune' only).

  .venv/bin/python tools/engine_streams.py --set lbw [--workers 8]
  .venv/bin/python tools/engine_streams.py --set d100 [--stems Day_Cam1,...]

The reference project path comes from DMS_REF_ROOT (default: the gaze-deploy checkout next to this machine's dev tree).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build_engine"
REF_ROOT = Path(os.environ.get("DMS_REF_ROOT", str(Path.home() / "DevelopmentWSL2" / "gaze-deploy")))
MEMCAP = Path.home() / "DevelopmentWSL2" / "gaze-2" / "outputs" / "memcap" / "memcap.sh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("lbw", "d100"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stems", default=None)
    ap.add_argument("--no-memcap", action="store_true")
    a = ap.parse_args()
    out = BUILD / "streams"
    out.mkdir(parents=True, exist_ok=True)
    (BUILD / "pycache").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME")}
    env.update(PYTHONPATH=str(REF_ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=str(BUILD / "pycache"), DMS_REF_ROOT=str(REF_ROOT),
               OMP_NUM_THREADS="1", MPLCONFIGDIR=str(BUILD / "mpl"), XDG_CACHE_HOME=str(BUILD / "cache"))
    for d in ("mpl", "cache"):
        (BUILD / d).mkdir(exist_ok=True)
    cmd = [str(REF_ROOT / ".venv" / "bin" / "python"), "-B", str(ROOT / "tools" / "engine_streams_ref.py"), "--set", a.set, "--out", str(out),
           "--workers", str(a.workers)]
    if a.stems:
        cmd += ["--stems", a.stems]
    if not a.no_memcap and MEMCAP.exists():
        cmd = [str(MEMCAP)] + cmd
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(BUILD), env=env)


if __name__ == "__main__":
    sys.exit(main())
