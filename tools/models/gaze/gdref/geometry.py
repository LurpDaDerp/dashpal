"""Copied from gaze-deploy gaze2/geometry.py, unchanged. Gaze and rotation conventions shared by the whole pipeline. Everything is in the OpenCV camera frame (+x image right, +y down, +z into the scene), gaze vectors point from the eyes to the target (looking into the camera = (0, 0, -1)), and the model predicts gaze in the ray frame (see ray_rotation). Yaw/pitch are only for reporting: yaw = atan2(x, -z), + = image right; pitch = asin(-y), + = up."""
import numpy as np


def angles_to_vec(yaw_deg, pitch_deg):
    """(yaw, pitch) in degrees -> unit gaze vector(s) in the camera frame."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.stack([np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], axis=-1)


def vec_to_angles(v):
    """Vector(s) -> (yaw, pitch) in degrees, inverse of angles_to_vec."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    yaw = np.degrees(np.arctan2(v[..., 0], -v[..., 2]))
    pitch = np.degrees(np.arcsin(np.clip(-v[..., 1], -1.0, 1.0)))
    return yaw, pitch


def angular_error_deg(a, b):
    """Angle in degrees between vectors a and b (shape (..., 3)); vectors need not be unit."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


def ray_rotation(ray):
    """Minimal (roll-free) rotation Rn (..., 3, 3) that turns the camera->face ray onto the optical axis: Rn @ ray/|ray| = (0, 0, 1).

    A centred, scaled face looks like a view from a virtual camera pointed straight at the face, so a camera-agnostic model can only predict gaze in this ray frame, g_ray = Rn @ g_cam; with known intrinsics, g_cam = Rn.T @ g_ray. Roll-free because centring and scaling a crop adds no in-plane rotation.
    """
    a = np.asarray(ray, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    v = np.stack([a[..., 1], -a[..., 0], np.zeros_like(a[..., 0])], axis=-1)  # a x (0,0,1)
    c = a[..., 2]
    vx = np.zeros(a.shape[:-1] + (3, 3))
    vx[..., 0, 1], vx[..., 0, 2] = -v[..., 2], v[..., 1]
    vx[..., 1, 0], vx[..., 1, 2] = v[..., 2], -v[..., 0]
    vx[..., 2, 0], vx[..., 2, 1] = -v[..., 1], v[..., 0]
    # Rodrigues for unit vectors a -> b: R = I + [v]x + [v]x^2 / (1 + a.b)
    return np.eye(3) + vx + vx @ vx / (1.0 + c)[..., None, None]


def head_rotation(yaw_deg, pitch_deg, roll_deg):
    """Rotation that turns a frontal head (facing the camera) into the given pose: the forward direction R @ (0, 0, -1) has exactly the given yaw/pitch, and roll + is a clockwise tilt on screen. Points rotate as X' = R X about a pivot and gaze as g' = R g."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    # roll: about the camera z axis, applied first while the face still points along -z (+x toward +y is clockwise on screen).
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    # pitch: about the camera x axis; forward (0,0,-1) -> (0, -sin p, -cos p), i.e. up for p > 0.
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    # yaw: about the camera y axis; forward -> (sin y cos p, -sin p, -cos y cos p).
    ry = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    return ry @ rx @ rz
