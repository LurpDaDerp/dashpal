"""devseq.run(): per-sequence shards, resume and the no-partial-merge rule (no device library needed).

plan() and the worker are replaced by fakes (two short sequences on a 10-frame stream); run() is called in-process (procs=1)
with OUT pointed at a temp dir. Checks: shards written atomically and merged into the compact stream file; a rerun keeps valid
shards and redoes only a missing, truncated or mismatched one; merge() refuses when a planned shard is missing.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tools.gaze_eval import devseq as DS


def _fake_plan(name, classes=()):
    return [dict(stream=name, sid=3, frames=[1, 2, 3, 4], src=["a"] * 4, t=[0.0, 0.1, 0.2, 0.3], resets=[0], K=[1, 1, 0, 0],
                 sim=(1.0, 0.0, 0.0), lens=[1, 1, 0.5, 0.5, 0, 0]),
            dict(stream=name, sid=5, frames=[6, 8, 9], src=["b"] * 3, t=[0.0, 0.2, 0.3], resets=[0], K=[1, 1, 0, 0],
                 sim=(1.0, 0.0, 0.0), lens=[1, 1, 0.5, 0.5, 0, 0])]


CALLS = []


def _fake_sequence(job):
    CALLS.append(job["sid"])
    n = len(job["frames"])
    out = {k: np.full((n,) + shp, fill, dt) for k, (shp, dt, fill) in DS.FIELDS.items()}
    out["ran"][:] = 1
    out["flags"][:] = 1
    out["gaze"][:] = np.asarray(job["frames"], np.float32)[:, None]
    out["seconds"] = 0.01
    return job["stream"], job["frames"], out


@pytest.fixture
def env(tmp_path, monkeypatch):
    streams = tmp_path / "streams"
    streams.mkdir()
    np.savez(streams / "s1.npz", t=np.arange(10, dtype=np.float64))
    monkeypatch.setattr(DS, "OUT", tmp_path / "out")
    monkeypatch.setattr(DS, "STREAMS", streams)
    monkeypatch.setattr(DS, "plan", _fake_plan)
    monkeypatch.setattr(DS, "_sequence", _fake_sequence)
    monkeypatch.setattr(DS.DP, "_init", lambda var: None)
    CALLS.clear()
    return tmp_path / "out" / "v"


def _run():
    DS.run(["s1"], dict(name="v"), procs=1, classes=("Look_Down",))


def test_shards_merge_and_resume(env):
    _run()
    sd = env / "s1_shards"
    assert sorted(p.name for p in sd.glob("*.npz")) == ["s3.npz", "s5.npz"]
    assert not list(sd.glob("*.tmp.npz"))
    assert sorted(CALLS) == [3, 5]
    with np.load(env / "s1.npz") as z:
        assert z["frame"].tolist() == [1, 2, 3, 4, 6, 8, 9]
        assert z["gaze"][:, 0].tolist() == [1, 2, 3, 4, 6, 8, 9]
        meta = json.loads(str(z["meta"]))
    assert meta["frames_planned"] == 7 and meta["frames_run"] == 7 and meta["n_all"] == 10
    # rerun: nothing to do
    CALLS.clear()
    _run()
    assert CALLS == []
    # truncated shard -> redone; the other kept
    (sd / "s5.npz").write_bytes(b"PK\x03\x04broken")
    CALLS.clear()
    _run()
    assert CALLS == [5]
    # a shard whose frames differ from the plan -> redone
    with np.load(sd / "s3.npz") as z:
        d = {k: z[k] for k in z.files}
    d["frames"] = d["frames"] + 1
    np.savez(sd / "s3.npz", **d)
    CALLS.clear()
    _run()
    assert CALLS == [3]


def test_merge_refuses_partial(env):
    _run()
    sd = env / "s1_shards"
    (sd / "s5.npz").unlink()
    seqs = _fake_plan("s1")
    for q in seqs:
        q["shard"] = str(sd / f"s{q['sid']}.npz")
    with pytest.raises(SystemExit, match="1 of 2 planned shards missing"):
        DS.merge("s1", env, seqs, 10, {})


def test_shard_ok_checks_sid(env):
    _run()
    sd = env / "s1_shards"
    q = _fake_plan("s1")[0]
    q["shard"] = str(sd / "s3.npz")
    assert DS.shard_ok(q)
    q2 = dict(q, sid=4)
    assert not DS.shard_ok(q2)          # file name s3 is not the planned id 4
