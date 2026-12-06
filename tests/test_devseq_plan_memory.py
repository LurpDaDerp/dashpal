"""devseq.plan() must plan the largest replay streams inside a 4 GB memory cap.

Regression test for the out-of-memory crashes of 2026-12-06 (WSL went down twice: one python process at 43 GB, then 53 GB):
plan() indexed the lazy np.load(npz) archive inside its loops (r["lm"][i]), which decompressed the whole landmark array on
every access and pinned each copy through the row views it kept. The fixed plan() reads every array once (LBW tune measured:
about 0.7 GB peak); the old one is killed at the 4 GB cap.

Each case runs in a child process inside its own systemd scope (MemoryMax=4G, no swap), so a regression kills only the child.
Skipped when the stream files or systemd-run are absent.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv-models/bin/python"
# lbw_tune: the largest rows file (78,030 face rows); Night_Cam1: the largest 100-Driver stream
STREAMS = ["lbw_tune", "d100_tune_Night_Cam1"]


@pytest.mark.parametrize("stream", STREAMS)
def test_plan_fits_in_4gb(stream):
    rows = ROOT / f"build_engine/g5/rows_{stream}.npz"
    if not rows.exists() or not (ROOT / f"build_engine/streams/{stream}.npz").exists():
        pytest.skip(f"no stream files for {stream}")
    if shutil.which("systemd-run") is None or not PY.exists():
        pytest.skip("systemd-run or .venv-models missing")
    code = (f"from tools.gaze_eval import devseq as D\n"
            f"s = D.plan({stream!r})\n"
            f"assert s and all(len(q['frames']) == len(q['src']) == len(q['t']) for q in s)\n"
            f"print('planned', len(s), sum(len(q['frames']) for q in s))\n")
    cmd = ["systemd-run", "--user", "--scope", "-q", "--slice", "dashpal-jobs.slice", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0",
           "/usr/bin/time", "-v", str(PY), "-B", "-c", code]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    peak = [ln for ln in p.stderr.splitlines() if "Maximum resident set size" in ln]
    print(stream, p.stdout.strip(), peak[0].strip() if peak else "")
    assert p.returncode == 0, f"plan({stream}) failed (exit {p.returncode}, 137 = killed at the 4 GB cap): {p.stderr[-800:]}"
    assert "planned" in p.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
