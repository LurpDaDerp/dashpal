"""T11: the statistics of the quantised-against-float scorecard (tools/we2/quant_scorecard.py) on synthetic data, and the
mount geometry and rendering helpers (tools/we2/mount_data.py). No dataset needed."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "we2"))
import mount_data as D  # noqa: E402
import quant_scorecard as Q  # noqa: E402


def test_symmetric_slopes_recover_the_gain_with_noise_on_both_sides():
    rng = np.random.default_rng(0)
    t = rng.uniform(1, 30, 20000)
    x = t + rng.normal(0, 2, t.size)
    y = 0.8 * t + rng.normal(0, 2 * 0.8, t.size)
    s = Q.slopes(x, y)
    assert abs(s["geo_mean"] - 0.8) < 0.01 and abs(s["tls"] - 0.8) < 0.02
    assert s["ols"] < 0.79                    # one-sided least squares is biased low (T10 section 6)


def test_gains_per_direction():
    rng = np.random.default_rng(1)
    x = rng.uniform(-30, 30, (4000, 2))
    y = x * np.where(x > 0, 1.0, 0.8)         # right and up unchanged, left and down shrunk by 20 %
    g = Q.gains(x, y)
    assert abs(g["right"]["geo_mean"] - 1.0) < 1e-6 and abs(g["up"]["geo_mean"] - 1.0) < 1e-6
    assert abs(g["left"]["geo_mean"] - 0.8) < 1e-6 and abs(g["down"]["geo_mean"] - 0.8) < 1e-6


def test_off_road_runs_follow_the_engine_rules():
    t = np.arange(0, 6000, 1000 / 7.5)
    dev = np.zeros((t.size, 2))
    assert Q.off_runs(dev, t) == 0.0
    dev[(t >= 1000) & (t < 4500), 0] = 25.0   # 3.5 s beyond the 20.76-degree right edge
    assert 3.3 < Q.off_runs(dev, t) < 3.5
    dev[(t >= 2000) & (t < 2200), 0] = 0.0    # one on-road frame (133 ms): the glance continues
    assert 3.3 < Q.off_runs(dev, t) < 3.5
    dev[(t >= 2000) & (t < 2500), 0] = 0.0    # 0.5 s on-road: two shorter glances
    assert Q.off_runs(dev, t) < 2.1
    dev2 = np.zeros((t.size, 2))
    dev2[:, 0] = 19.5                          # inside the zone, but inside the hysteresis band only after an exit
    assert Q.off_runs(dev2, t) == 0.0
    dev2[:3, 0] = 25.0
    assert Q.off_runs(dev2, t) > 5.0           # entered, then held by the 10 % hysteresis (exit below 18.7)


def test_glance_recall_falls_with_the_gain():
    full = Q.glance_recall(1.0, 35.0, 1, n=500)
    shrunk = Q.glance_recall(0.81, 35.0, 1, n=500)
    assert full > 0.95 and shrunk < 0.8
    assert Q.glance_recall(0.81, 45.0, 1, n=500) > 0.95


def test_mount_iod_and_rendering():
    # MediaPipe's canonical face: outer eye corners 8.89 cm apart; 600 px focal length at 0.7 m -> 76 px
    assert abs(D.iod_px(600.0, 0.7) - 76.2) < 0.1
    assert abs(D.iod_px(600.0, 0.7, 30.0) - 76.2 * math.cos(math.radians(30))) < 0.1
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    rgb[500:520, 900:920] = 255
    out, tf = D.render_mount(rgb, (910.0, 510.0), 180.0, 45.0, (0.25, 0.5))
    assert out.shape == (480, 640, 3)
    c = D.map_points(np.array([[910.0, 510.0]]), tf)[0]
    assert abs(c[0] - 160) < 1.5 and abs(c[1] - 240) < 1.5 and abs(tf[0] - 0.25) < 0.01
    ys, xs = np.nonzero(out[..., 0] > 100)
    assert abs(xs.mean() - c[0]) < 1.5 and abs(ys.mean() - c[1]) < 1.5
