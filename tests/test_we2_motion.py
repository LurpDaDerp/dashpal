"""Scene-motion level (firmware/we2/app/dashpal_vision/dpv_motion.c; FRAME bits 13-15, HELLO capability bit 5).

- scene_luma: the motion pass returns mpg_luma_mean(whole frame, step 8) bit for bit (random and real frames, grey and RGB,
  every quarter-turn, odd sizes).
- The measure on synthetic scenes at every quarter-turn: sensor noise at several gains, gain steps, drifting mains banding and
  a driver moving inside the mask stay at level 0 for the XIAO's rule (at least half of the valid frames of a 3-s window at
  level >= 1); a background moving at several speeds and contrasts and moving lights at night read as motion.
- Validity: first frame, a gap, a quarter-turn change, invalidation, no driver located, too few unmasked cells.
- The pipeline: the HELLO capability, aiming frames never carry a level, and every FRAME field other than bits 13-15 (and
  every stage timing) is identical to a reference build without the measure (DPV_MOT_DISABLE=1) on real frames.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests import we2app_lib as W  # noqa: E402
from tools.we2 import motion_eval as E  # noqa: E402

ROOT = W.ROOT
STILLS = ROOT / "tests/data/track_lbw26_far_stills.npz"
FMT_RGB888 = 0
UW, UH = 640, 480
ROI = (320.0, 200.0, 160.0, 160.0, 0.0)   # upright pixels: head box x 200..440, y 104..280; body x 120..520 from y 280 down
DT = 74                                     # ms, the board's tracked frame period


@pytest.fixture(scope="module")
def mot():
    m = E.Mot()
    m.reset()
    yield m
    m.reset()


# ------------------------------------------------------------------------------------------------ scene luma
def _frames_real():
    out = []
    if STILLS.exists():
        z = np.load(STILLS)
        out += [b[:640 * 480].reshape(480, 640) for b in z["i420"]]
    return out


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_scene_luma_is_mpg_luma_mean_bit_for_bit(mot, k):
    rng = np.random.default_rng(10 + k)
    grey = [rng.integers(0, 256, (h, w), dtype=np.uint8) for w, h in ((640, 480), (480, 640), (637, 479), (64, 48), (9, 7))]
    grey += [np.full((480, 640), 255, np.uint8), np.zeros((480, 640), np.uint8)] + _frames_real()
    for g in grey:
        for t in (0, 1):   # first frame and a compared frame take different loops
            got = mot.frame(g, k, ROI, 1000 + t * DT)["luma"]
            assert np.float32(got) == np.float32(mot.luma_ref(g, k)), (g.shape, k)
    import cv2
    rgb = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)]
    rgb += [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_GRAY2RGB) for f in _frames_real()]
    for a in rgb:
        for t in (0, 1):
            got = mot.frame(a, k, None, 1000 + t * DT, fmt=FMT_RGB888)["luma"]
            assert np.float32(got) == np.float32(mot.luma_ref(a, k, fmt=FMT_RGB888))
    mot.invalidate()


# ------------------------------------------------------------------------------------------------ synthetic scenes
def texture(rng, contrast: float, w: int = 1400, h: int = UH) -> np.ndarray:
    """A cabin-like texture: 100 DN +- contrast, structure from 6 to 60 px."""
    import cv2
    out = np.zeros((h, w), np.float64)
    for cell, wt in ((60, 0.5), (20, 0.3), (6, 0.2)):
        small = rng.uniform(-1, 1, (h // cell + 2, w // cell + 2))
        out += wt * cv2.resize(small, (w + 2 * cell, h + 2 * cell), interpolation=cv2.INTER_CUBIC)[cell:cell + h, cell:cell + w]
    return 100.0 + contrast * out / np.abs(out).max()


def driver(img: np.ndarray, i: int, move: bool) -> None:
    """Head and torso drawn inside the mask (head box and body box of ROI), moving when asked."""
    dx = int(round(12 * np.sin(i * 0.9))) if move else 0
    dy = int(round(8 * np.cos(i * 0.7))) if move else 0
    yy, xx = np.mgrid[0:UH, 0:UW]
    head = ((xx - 320 - dx) / 60.0) ** 2 + ((yy - 195 - dy) / 75.0) ** 2 < 1.0
    img[head] = 170
    img[(yy > 290) & (np.abs(xx - 320 - dx) < 150)] = 60 + 40 * ((xx[(yy > 290) & (np.abs(xx - 320 - dx) < 150)] // 23) % 2)
    if move:   # a hand waving low in the body box
        hx, hy = 320 + int(150 * np.sin(i * 1.3)), 400
        img[hy - 25:hy + 25, max(130, hx - 25):min(510, hx + 25)] = 210


# the windows of the upright picture (side windows left and right, rear window at the top): about 36 % of the picture
WINDOWS = np.zeros((UH, UW), bool)
WINDOWS[:330, :110] = WINDOWS[:330, 530:] = WINDOWS[:90, 110:530] = True


def scene(kind: str, n: int = 60, sigma: float = 4.3, speed: float = 0.0, contrast: float = 40.0, seed: int = 0):
    """n upright frames of one synthetic cabin (uint8): a still interior, the driver inside the mask, and through the windows
    a scene moving sideways by speed px a frame ("move"), or at night three 40-px lights crossing the dark windows at 40 px
    a frame ("night")."""
    rng = np.random.default_rng(seed)
    tex = texture(rng, contrast)
    cabin = texture(np.random.default_rng(seed + 100), 30.0)[:, :UW]
    rows = np.arange(UH, dtype=np.float64)[:, None]
    gain = 1.0
    out = []
    for i in range(n):
        if kind == "night":
            f = np.full((UH, UW), 12.0)
            for j, (y, v) in enumerate(((50, 40.0), (200, -40.0), (30, 33.0))):
                x = int((80 + 170 * j + v * i) % (UW + 100)) - 50
                f[max(0, y - 20):y + 20, max(0, x - 20):max(0, x + 20)] = 230.0
            f[~WINDOWS] = 15.0
        else:
            x0 = int(round(speed * i)) % (tex.shape[1] - UW)
            f = cabin.copy()
            f[WINDOWS] = tex[:, x0:x0 + UW][WINDOWS]
        driver(f, i, move=(kind == "driver"))
        if kind == "gain" and i and i % 15 == 0:
            gain *= 1.25 if (i // 15) % 2 else 1 / 1.25
        if kind == "banding":
            f = f * (1.0 + 0.08 * np.sin(2 * np.pi * rows / 160.0 + np.deg2rad(37) * i))
        f = f * gain + rng.normal(0.0, sigma, f.shape)
        out.append(np.clip(np.rint(f), 0, 255).astype(np.uint8))
    return out


def run(mot, frames, k: int, roi=ROI):
    mot.invalidate()
    return [mot.frame(E.to_physical(f, k), k, roi, 1000 + i * DT) for i, f in enumerate(frames)]


def rule(res):
    return E.xiao_rule([r["level"] for r in res], [r["ok"] for r in res], 1000.0 / DT)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_still_scenes_read_as_still(mot, k):
    cases = [("static", dict(sigma=s)) for s in (1.0, 2.5, 4.3, 6.0)]
    cases += [("gain", {}), ("banding", {}), ("driver", {}), ("driver", dict(sigma=6.0))]
    for kind, kw in cases:
        res = run(mot, scene(kind, seed=k, **kw), k)
        oks = [r for r in res if r["ok"]]
        assert len(oks) == len(res) - 1, (kind, kw)                 # every frame but the first has a valid level
        ge1 = np.mean([r["level"] >= 1 for r in oks])
        assert ge1 <= 0.1, (kind, kw, ge1)
        assert not any(rule(res)), (kind, kw)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_moving_background_and_lights_read_as_motion(mot, k):
    """Detected: at high gain (noise 4.3 DN) a window scene of contrast +-40 DN moving 16 px a frame or more, +-60 DN from 8 px;
    at low gain (2 DN) +-40 DN from 8 px. (tools/we2/motion_eval.py maps the rest; slower or flatter scenes are missed.)"""
    for sigma, cases in ((4.3, ((16.0, 40.0), (32.0, 40.0), (8.0, 60.0), (16.0, 60.0))),
                         (2.0, ((8.0, 40.0), (16.0, 40.0), (4.0, 60.0)))):
        for speed, contrast in cases:
            res = run(mot, scene("move", sigma=sigma, speed=speed, contrast=contrast, seed=k), k)
            oks = [r for r in res if r["ok"]]
            ge1 = np.mean([r["level"] >= 1 for r in oks])
            assert ge1 >= 0.8 and np.mean(rule(res)) >= 0.9, (sigma, speed, contrast, ge1)
    res = run(mot, scene("night", sigma=2.0, seed=k), k)
    assert np.mean(rule(res)) >= 0.9 and np.mean([r["level"] >= 1 for r in res if r["ok"]]) >= 0.8


def test_sub_pixel_drift_is_not_motion(mot):
    """A window scene creeping by 1 px a frame (the car settling, a slow pan) does not read as motion."""
    res = run(mot, scene("move", speed=1.0, contrast=40.0), 0)
    assert not any(rule(res))


# ------------------------------------------------------------------------------------------------ validity
def test_validity_rules(mot):
    f = scene("static", n=2)
    mot.invalidate()
    r = mot.frame(f[0], 0, ROI, 1000)
    assert not r["ok"] and r["flags"] == 0                          # first frame
    r = mot.frame(f[1], 0, ROI, 1000 + DT)
    assert r["ok"] and r["flags"] == L.FF_MOTION_OK | (r["level"] << L.FF_MOTION_SHIFT)
    r = mot.frame(f[0], 0, ROI, 1000 + DT + 251)                    # more than 250 ms since the stored frame
    assert not r["ok"] and r["flags"] == 0
    assert mot.frame(f[1], 0, ROI, 1000 + 2 * DT + 251)["ok"]
    up = E.to_physical(f[0], 1)                                     # quarter-turn changed
    assert not mot.frame(up, 1, ROI, 1000 + 3 * DT + 251)["ok"]
    assert mot.frame(E.to_physical(f[1], 1), 1, ROI, 1000 + 4 * DT + 251)["ok"]
    mot.invalidate()                                                # start, pause, tracker reset, aim mode
    assert not mot.frame(f[0], 0, ROI, 5000)["ok"]
    assert mot.frame(f[1], 0, ROI, 5000 + DT)["ok"]


def test_no_level_without_the_driver_located(mot):
    f = scene("static", n=60)
    mot.invalidate()
    res = [mot.frame(g, 0, None, 1000 + i * DT) for i, g in enumerate(f[:10])]
    assert not any(r["ok"] for r in res)                            # no ROI yet: the driver's movement cannot be left out
    t = 2000
    mot.frame(f[10], 0, ROI, t)
    held = [mot.frame(g, 0, None, t + (i + 1) * DT) for i, g in enumerate(f[11:60])]
    t_last = [(i + 1) * DT for i, r in enumerate(held) if r["ok"]]
    assert t_last and max(t_last) <= 3000 and len(t_last) == 3000 // DT   # the mask is held 3 s after the last ROI


def test_too_few_unmasked_cells_give_no_level(mot):
    f = scene("static", n=3)
    big = (320.0, 240.0, 600.0, 600.0, 0.0)                         # a driver filling the picture
    res = run(mot, f, 0, roi=big)
    assert not any(r["ok"] for r in res) and res[-1]["unmasked"] < 8


def test_level_cut_offs(mot):
    """Level = 0 / 1 / 2 / 3 at 0-1 / 2-3 / 4-7 / 8+ active cells."""
    res = run(mot, scene("move", speed=16.0, contrast=60.0) + scene("static"), 0)
    for r in res:
        if r["ok"]:
            a = r["active"]
            assert r["level"] == (3 if a >= 8 else 2 if a >= 4 else 1 if a >= 2 else 0)
            assert bin(r["act"]).count("1") == a and not r["act"] & r["masked"]


def test_config_values():
    cfg = (ROOT / "firmware/we2/app/dashpal_vision/dpv_config.h").read_text()
    for line in ("#define DPV_MOT_THR_MUL_Q4 104", "#define DPV_MOT_ACT_PCT 15", "#define DPV_MOT_L1 2", "#define DPV_MOT_L2 4",
                 "#define DPV_MOT_L3 8", "#define DPV_MOT_MIN_CELLS 8", "#define DPV_MOT_NEED_BOX 1"):
        assert line in cfg, line
    assert (L.CAP_MOTION, L.FF_MOTION_SHIFT, L.FF_MOTION_MASK, L.FF_MOTION_OK) == (0x20, 13, 0x6000, 0x8000)


# ------------------------------------------------------------------------------------------------ pipeline
def test_hello_capability_and_no_level_on_aim_frames():
    s = W.Sim()
    s.start()
    hello = [m for t, _, m in s.take() if t == L.T_HELLO]
    assert hello and hello[-1].caps & L.CAP_MOTION
    s.send(L.Control(op=L.OP_VIEW_START, view_rate=4))
    s.poll()
    s.take()
    fr = []
    for i in range(20):
        s.frame(W.grey_i420(), 640, 480, i)
        s.advance(DT)
        s.poll()
        fr += [m for t, _, m in s.take() if t == L.T_FRAME]
    assert fr and all(f.flags & L.FF_AIM for f in fr)
    assert all(f.flags & (L.FF_MOTION_OK | L.FF_MOTION_MASK) == 0 for f in fr)


def _sequence():
    """Real frames as the pipeline sees them: the three LBW stills (8 feeds each), then the first still with a scene passing
    the windows (right edge and top, outside the driver), then the same at quarter-turn 1."""
    z = np.load(STILLS)
    seq = []
    for buf in z["i420"]:
        seq += [("reset", None)] + [("frame", (buf, 640, 480))] * 8
    base = z["i420"][0]
    yy, xx = np.mgrid[0:480, 0:640]
    window = (xx >= 520) | (yy < 60)                                 # right side window and the rear window, outside the driver

    def moved(i):
        b = base.copy()
        y = b[:640 * 480].reshape(480, 640)
        y[window] = np.where((((xx[window] + 16 * i) // 32) + (yy[window] // 32)) % 2, 200, 60)   # a scene passing by
        return b
    for i in range(12):
        seq.append(("frame", (moved(i), 640, 480)))
    seq += [("orient", 1)]
    rot = lambda a: np.ascontiguousarray(np.rot90(a, -1))   # noqa: E731  physical = upright turned a quarter clockwise
    for i in range(10):
        b = moved(i)
        y, u, v = b[:307200].reshape(480, 640), b[307200:384000].reshape(240, 320), b[384000:].reshape(240, 320)
        seq.append(("frame", (np.concatenate([rot(y).ravel(), rot(u).ravel(), rot(v).ravel()]), 480, 640)))
    return seq


def _dump(out: str) -> None:
    """Run in a subprocess with DPV_HOST_BUILD set: the FRAMEs, HELLO and stage timings of _sequence() through the float
    reference networks."""
    W.build = lambda: None
    from tests.test_we2_pipeline import FloatNets
    s = W.Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    pk = s.take()
    frames, fid = [], 0
    for op, arg in _sequence():
        if op == "reset":
            s.send(L.Control(op=L.OP_RESET_TRACKER))
            s.send(L.Control(op=L.OP_SET_ORIENT, orient_k=0))
        elif op == "orient":
            s.send(L.Control(op=L.OP_SET_ORIENT, orient_k=arg))
        else:
            buf, w, h = arg
            s.frame(buf, w, h, fid)
            fid += 1
            s.advance(DT)
        s.poll()
        got = s.take()
        pk += got
        frames += [vars(m).copy() for t, _, m in got if t == L.T_FRAME]
    hello = [vars(m).copy() for t, _, m in pk if t == L.T_HELLO]
    with open(out, "wb") as f:
        pickle.dump(dict(frames=frames, hello=hello, stats=s.stage_stats(), stats1=s.stage_stats(1)), f)


@pytest.fixture(scope="module")
def ref_and_new(tmp_path_factory):
    pytest.importorskip("ai_edge_litert")
    if not STILLS.exists():
        pytest.skip(f"{STILLS} missing")
    tmp = tmp_path_factory.mktemp("mot")
    ref_dir = W.BUILD.parent / (W.BUILD.name + "_nomot")
    subprocess.run(["make", "-s", "-C", str(W.APP / "host"), "lib", f"OUT={ref_dir}", "EXTRA=-DDPV_MOT_DISABLE=1"], check=True)
    W.build()
    out = {}
    for name, d in (("ref", ref_dir), ("new", W.BUILD)):
        env = dict(os.environ, DPV_HOST_BUILD=str(d))
        code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); from tests.test_we2_motion import _dump; _dump({str(tmp / name)!r})"
        subprocess.run([sys.executable, "-B", "-c", code], check=True, env=env, cwd=str(ROOT))
        with open(tmp / name, "rb") as f:
            out[name] = pickle.load(f)
    return out


def _same(a, b) -> bool:
    return repr(a) == repr(b)   # floats by repr: NaN == NaN, and every bit of a float32 shows


def test_frames_identical_apart_from_bits_13_to_15(ref_and_new):
    ref, new = ref_and_new["ref"], ref_and_new["new"]
    assert len(ref["frames"]) == len(new["frames"]) == 3 * 8 + 12 + 10
    keep = 0xFFFF & ~(L.FF_MOTION_OK | L.FF_MOTION_MASK)
    for a, b in zip(ref["frames"], new["frames"]):
        assert a["flags"] & (L.FF_MOTION_OK | L.FF_MOTION_MASK) == 0
        assert a["flags"] == b["flags"] & keep
        for key in a:
            if key != "flags":
                assert _same(a[key], b[key]), (key, a[key], b[key])
    assert _same(ref["stats"], new["stats"]) and _same(ref["stats1"], new["stats1"])   # every stage timing
    ha, hb = ref["hello"][-1], new["hello"][-1]
    assert hb["caps"] == ha["caps"] | L.CAP_MOTION and not ha["caps"] & L.CAP_MOTION
    assert all(_same(ha[k], hb[k]) for k in ha if k != "caps")


def test_pipeline_levels_on_real_frames(ref_and_new):
    fr = ref_and_new["new"]["frames"]
    ok = [bool(f["flags"] & L.FF_MOTION_OK) for f in fr]
    lv = [(f["flags"] & L.FF_MOTION_MASK) >> L.FF_MOTION_SHIFT for f in fr]
    for s0 in (0, 8, 16):                                           # each still after a tracker reset: no level on its first frame
        assert not ok[s0]
    still = [lv[i] for i in range(24) if ok[i]]
    assert still and max(still) == 0                                # the same picture again: no motion
    moving = [lv[i] for i in range(25, 36) if ok[i]]
    assert len(moving) >= 9 and np.mean([v >= 1 for v in moving]) >= 0.8, moving
    assert not ok[36]                                               # quarter-turn changed
    turned = [lv[i] for i in range(37, 46) if ok[i]]
    assert turned and np.mean([v >= 1 for v in turned]) >= 0.8, turned
