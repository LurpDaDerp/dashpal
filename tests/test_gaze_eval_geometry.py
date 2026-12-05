"""Geometry of the gaze evaluation harness (tools/gaze_eval/geometry.py): signs, round trips, the similarity render."""
import numpy as np
import pytest

from tools.gaze_eval import geometry as G


def rng(k=0):
    return np.random.default_rng([20261205, k])


def rand_units(n, k=0):
    return G.unit(rng(k).normal(size=(n, 3)))


def test_sign_conventions():
    yaw, pitch = G.yaw_pitch_deg(np.array([[0.0, 0.0, -1.0]]))
    assert abs(yaw[0]) < 1e-12 and abs(pitch[0]) < 1e-12
    v = G.vec_from_yaw_pitch(30.0, 0.0)
    assert v[0] > 0 and abs(v[1]) < 1e-12 and v[2] < 0          # yaw + = image right
    v = G.vec_from_yaw_pitch(0.0, 20.0)
    assert v[1] < 0                                           # pitch + = up = -y
    y, p = G.yaw_pitch_deg(np.array([[1.0, 0.0, 0.0], [0.0, -1.0, -1e-9]]))
    assert np.allclose(y, [90.0, 0.0]) and np.allclose(p, [0.0, 90.0])


def test_yaw_pitch_round_trip():
    yaw = rng().uniform(-80, 80, 500)
    pitch = rng().uniform(-80, 80, 500)
    y2, p2 = G.yaw_pitch_deg(G.vec_from_yaw_pitch(yaw, pitch))
    assert np.allclose(y2, yaw, atol=1e-9) and np.allclose(p2, pitch, atol=1e-9)


def test_ang_err():
    a = rand_units(200, 1)
    b = rand_units(200, 2)
    ref = np.degrees(np.arccos(np.clip(np.sum(a * b, 1), -1, 1)))
    assert np.allclose(G.ang_err(a, b), ref, atol=1e-6)
    g = np.array([0.0, 0.0, -1.0])
    r5 = np.array([np.sin(np.radians(5)), 0, -np.cos(np.radians(5))])
    assert abs(G.ang_err(g[None], r5[None])[0] - 5.0) < 1e-10
    assert G.ang_err(g[None], g[None])[0] == 0.0
    assert abs(G.ang_err(g[None], -g[None])[0] - 180.0) < 1e-10


def test_ray_rotation_properties():
    rays = rand_units(100)
    rays[:, 2] = np.abs(rays[:, 2]) + 0.1
    rays = G.unit(rays)
    Rn = G.ray_rotation(rays)
    assert np.allclose(np.einsum("nij,nj->ni", Rn, rays), [0, 0, 1], atol=1e-12)
    assert np.allclose(Rn @ np.transpose(Rn, (0, 2, 1)), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(Rn), 1.0)
    assert np.allclose(G.ray_rotation(np.array([0.0, 0.0, 1.0])), np.eye(3))
    # roll-free: the rotation axis lies in the image plane (z component 0)
    for R in Rn[:10]:
        w, V = np.linalg.eig(R)
        axis = np.real(V[:, np.argmin(np.abs(w - 1))])
        assert abs(axis[2]) < 1e-9


def test_cam_ray_round_trip_and_constant():
    rays = G.unit(np.c_[rng().uniform(-0.4, 0.4, (50, 2)), np.ones(50)])
    g = rand_units(50, 3)
    assert np.allclose(G.cam_from_ray(G.ray_from_cam(g, rays), rays), g, atol=1e-12)
    # looking at the camera in the ray frame (0, 0, -1) is -ray in the camera frame
    assert np.allclose(G.cam_from_ray(np.tile([0.0, 0.0, -1.0], (50, 1)), rays), -rays, atol=1e-12)


def test_los_and_ros():
    assert np.allclose(G.los([0, 0, 0], [0, 0, 1.0]), [0, 0, -1])
    assert np.allclose(G.ros_to_cv([1.0, 0, 0]), [0, 0, 1])
    assert np.allclose(G.ros_to_cv([0, 1.0, 0]), [-1, 0, 0])
    assert np.allclose(G.ros_to_cv([0, 0, 1.0]), [0, -1, 0])


def test_device_lens_constant():
    assert abs(G.DEV_F - 665.71) < 0.01


def test_similarity_maps_principal_point_and_preserves_rays():
    K = np.array([930.7, 931.8, 399.0, 411.3])
    sim = G.Similarity.for_lens(K)
    Kd = sim.device_K(K)
    assert abs(0.5 * (Kd[0] + Kd[1]) - G.DEV_F) < 1e-9
    assert np.allclose(Kd[2:], G.DEV_C_CV)
    assert np.allclose(G.mpg_lens(Kd)[2:4], G.DEV_C_MPG)
    uv = rng().uniform(0, 800, (100, 2))
    r0 = G.pixel_ray(uv, K)
    r1 = G.pixel_ray(sim.apply(uv), Kd)
    assert np.max(G.ang_err(r0, r1)) < 1e-9                    # one similarity + K' keeps every ray
    r2 = G.mpg_pixel_ray(sim.apply(uv) + 0.5, G.mpg_lens(Kd))  # mpgraph convention gives the same ray
    assert np.max(G.ang_err(r0, r2)) < 1e-9
    assert np.allclose(sim.invert(sim.apply(uv)), uv)


def test_minimal_shift():
    assert G.minimal_shift(np.array([10, 10, 100, 100])) == (0.0, 0.0)
    assert G.minimal_shift(np.array([-20, 10, 100, 100])) == (20.0, 0.0)
    assert G.minimal_shift(np.array([600, 400, 660, 500])) == (-20.0, -20.0)
    dx, dy = G.minimal_shift(np.array([-100, 0, 800, 100]))
    assert dx == pytest.approx(320 - 350) and dy == 0.0


def _dot_image(w, h, u, v, sigma=2.0):
    ys, xs = np.mgrid[0:h, 0:w]
    img = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * sigma ** 2))
    return np.repeat((img * 255).astype(np.uint8)[..., None], 3, 2)


def _centroid(img):
    g = img[..., 0].astype(np.float64)
    g = np.where(g > 20, g, 0)
    ys, xs = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    return np.array([(g * xs).sum() / g.sum(), (g * ys).sum() / g.sum()])


@pytest.mark.parametrize("K,u,v,sigma", [((930.7, 931.8, 399.0, 411.3), 300.0, 450.0, 4.0),     # s < 1 (area path)
                                         ((500.0, 500.0, 160.0, 120.0), 200.0, 100.0, 2.0)])     # s > 1
def test_render_places_points_by_the_similarity(K, u, v, sigma):
    K = np.array(K)
    img = _dot_image(int(2 * K[2]) + 2, int(2 * K[3]) + 2, u, v, sigma)
    sim = G.Similarity.for_lens(K)
    out = G.render(img, K, None, sim)
    assert out.shape == (480, 640, 3)
    assert np.allclose(_centroid(out), sim.apply(np.array([u, v])), atol=0.15)


def test_render_undistorts():
    K = np.array([960.0, 960.0, 640.0, 360.0])
    dist = np.array([-0.2, 0.1, 0.001, -0.002, 0.0])
    # draw the dot where a point at undistorted pixel (900, 200) lands in the distorted image
    xd, yd = G.distort_norm((900 - 640) / 960, (200 - 360) / 960, dist)
    ud, vd = 960 * xd + 640, 960 * yd + 360
    img = _dot_image(1280, 720, ud, vd, 4.0)
    assert np.allclose(G.undistort_px([[ud, vd]], K, dist), [[900, 200]], atol=1e-3)
    sim = G.Similarity.for_lens(K)
    out = G.render(img, K, dist, sim)
    assert np.allclose(_centroid(out), sim.apply(np.array([900.0, 200.0])), atol=0.2)


def test_device_landmarks_ray_matches_dataset_ray():
    K = np.array([930.7, 931.8, 399.0, 411.3])
    lm = np.zeros((478, 3))
    lm[:, :2] = rng().uniform(0.3, 0.7, (478, 2))
    sim = G.Similarity.for_lens(K)
    dl = G.device_landmarks(lm, 800, 800, K, None, sim)
    lens = G.mpg_lens(sim.device_K(K))
    mid = 0.5 * (dl[33, :2] + dl[263, :2]).astype(np.float64) * [640, 480]
    r_dev = G.mpg_pixel_ray(mid, lens)[0]
    r_ds = G.landmark_ray(lm, 800, 800, K)
    assert G.ang_err(r_dev[None], r_ds[None])[0] < 1e-4         # float32 storage only
