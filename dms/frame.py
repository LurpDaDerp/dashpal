"""Engine inputs: the FRAME message of the WE2-XIAO link (architecture section 6), with its time already mapped to XIAO uptime
seconds, and the XIAO-side context (phone speed, phone link, mute, pause).

The engine never sees landmarks. Invalid floats are NaN; validity is in the flag bits, as on the link. The views below also
check value ranges, so a corrupt field reads as missing rather than as a measurement: a gaze or ray must be finite with a
length near 1, head_R must be a rotation (orthonormal, determinant +1, within ROT_TOL), lids and r_drowsy must be finite and
positive, and the head pitch finite.

Bit 10 (the gaze stage decided this frame): the WE2 may run the gaze model on every second frame only (architecture 3.5 /
4.5). Bit 10 is set on every frame where the gaze stage made a decision of its own: the model ran, or the gaze was judged
unreadable (rule a or b failed, or no camera-to-face ray). Only a frame the rate skipped has bit 10 clear. A face frame with
bit 10 clear and bit 1 clear is a 'gaze-skipped' frame: the engine reuses the last gaze from a frame where the model ran
(see engine.py, guard.gaze_hold_max_s). With bit 10 clear and bit 1 set the frame's own gaze is used (the WE2 already carried
it over). With bit 10 set and bit 1 clear the gaze is invalid (the head channel decides).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

# FRAME flag bits (architecture section 6)
F_FACE = 1 << 0
F_GAZE = 1 << 1
F_HEAD_R = 1 << 2
F_EYE_OK_R = 1 << 3
F_EYE_OK_L = 1 << 4
F_LID = 1 << 5
F_R_DROWSY = 1 << 6
F_HEAD_PITCH = 1 << 7
F_DET_RAN = 1 << 8
F_IR = 1 << 9
F_GAZE_RAN = 1 << 10
F_MIRRORED = 1 << 11

NAN3 = (math.nan,) * 3
UNIT_TOL = 0.05        # |length - 1| allowed for a unit vector field
ROT_TOL = 0.05         # max |R^T R - I| entry and |det R - 1| allowed for head_R


def _unit_or_none(v):
    a = np.asarray(v, np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        return None
    n = float(np.linalg.norm(a))
    return a if abs(n - 1.0) <= UNIT_TOL else None


def _pos(x):
    return x is not None and math.isfinite(x) and x > 0.0


@dataclass
class Frame:
    t: float                                   # XIAO uptime seconds (t_cap_us mapped by the link's clock filter)
    flags: int = 0
    gaze: tuple = NAN3                         # unit gaze, camera frame (x right, y down, z away)
    ray: tuple = NAN3                          # camera -> face unit ray
    head_R: tuple = (math.nan,) * 9            # row-major, X_cam = R X_head
    lid: tuple = (math.nan, math.nan)          # raw lid aperture (EAR) [subject right, left]
    resid: float = math.nan
    r_drowsy: float = math.nan                 # mean EAR
    head_pitch_deg: float = math.nan
    face_box: tuple = (math.nan,) * 4          # x0, y0, x1, y1 px
    eye_px: tuple = (math.nan, math.nan)
    iod_px: float = math.nan
    head_ypr_deg: tuple = NAN3                 # AIM head yaw / pitch / roll: euler of Rn(ray) head_R (line of sight; mpg_euler)
    lm_box: tuple = (math.nan,) * 4            # landmark box x0, y0, x1, y1 normalised
    mar: float = math.nan                      # mouth aspect ratio (inner-lip height / mouth-corner width)
    presence: float = math.nan
    det_score: float = math.nan
    face_luma: int = 0
    scene_luma: int = 0
    orient_k: int = 0
    img_w: int = 640
    img_h: int = 480
    proc_ms: int = 0
    frame_id: int = 0

    # ---- views
    @property
    def face(self) -> bool:
        return bool(self.flags & F_FACE)

    @property
    def gaze_skipped(self) -> bool:
        """A face frame on which the gaze model did not run (bit 10 clear) and the WE2 sent no carried-over gaze (bit 1 clear)."""
        return bool(self.flags & F_FACE) and not (self.flags & F_GAZE_RAN) and not (self.flags & F_GAZE)

    def gaze_vec(self):
        if not (self.flags & F_GAZE):
            return None
        return _unit_or_none(self.gaze)

    def ray_vec(self):
        return _unit_or_none(self.ray)

    def head_mat(self):
        if not (self.flags & F_HEAD_R):
            return None
        R = np.asarray(self.head_R, np.float64)
        if R.size != 9 or not np.isfinite(R).all():
            return None
        R = R.reshape(3, 3)
        if np.abs(R.T @ R - np.eye(3)).max() > ROT_TOL or abs(float(np.linalg.det(R)) - 1.0) > ROT_TOL:
            return None
        return R

    def head_yaw_cam(self):
        """Head yaw against the camera's optical axis (deg), from head_R: atan2(-f_x, -f_z) of the head-forward vector f. This
        is the yaw drowsy.non_frontal_yaw_deg was measured on (build_engine/jobs/yaw_eyeok.py). It is not head_ypr_deg, which
        the WE2 sends for the AIM against the camera-to-face line of sight (euler of Rn(ray) head_R, yaw + = face toward
        image right). NaN when head_R is unknown."""
        R = self.head_mat()
        if R is None:
            return math.nan
        f = R @ np.array([0.0, 0.0, -1.0])
        return math.degrees(math.atan2(-f[0], -f[2]))

    def head_pitch_cam(self):
        """Head pitch against the camera's optical axis (deg, + = up), from head_R: asin(-f_y) of the head-forward vector
        f = -R[:, 2], i.e. asin(R[1][2]) (the pitch of mpg_euler without the line-of-sight turn). The drowsiness head-drop cue
        compares it with its own recent values, so it needs no calibration. NaN when head_R is unknown."""
        R = self.head_mat()
        if R is None:
            return math.nan
        return math.degrees(math.asin(max(-1.0, min(1.0, float(R[1, 2])))))

    def eye_ok(self):
        return np.array([bool(self.flags & F_EYE_OK_R), bool(self.flags & F_EYE_OK_L)])

    def lid_pair(self):
        if not (self.flags & F_LID):
            return None
        lv = np.asarray(self.lid, np.float64)
        if lv.shape != (2,):
            return None
        lv = np.where(np.isfinite(lv) & (lv > 0), lv, np.nan)
        return lv if np.isfinite(lv).any() else None

    def r_drowsy_val(self):
        if not (self.flags & F_R_DROWSY):
            return None
        return float(self.r_drowsy) if _pos(self.r_drowsy) else None

    def head_pitch_val(self):
        if not (self.flags & F_HEAD_PITCH):
            return None
        return float(self.head_pitch_deg) if math.isfinite(self.head_pitch_deg) else None

    def unmirrored(self):
        """Bit 11 (mirrored picture): the WE2 measures in the picture as the sensor gives it, so on a mirrored picture every x
        and every subject side is flipped (landmark 33 is the subject's left eye). This returns the frame in the documented
        frame (x right, lid[0] / bit 3 = the subject's right eye) with bit 11 cleared: x of gaze and ray negated, head_R ->
        M head_R M (M = diag(-1, 1, 1)), lids and eye-readable bits swapped, boxes and eye point flipped (x -> img_w - 1 - x,
        or (img_w - 1) / img_w - x for the shares of lm_box), AIM yaw and roll negated. A frame without bit 11 is returned unchanged."""
        if not (self.flags & F_MIRRORED):
            return self
        g, r = self.gaze, self.ray
        R = list(self.head_R)
        for i, j in ((0, 1), (0, 2), (1, 0), (2, 0)):
            R[3 * i + j] = -R[3 * i + j]
        fl = self.flags & ~(F_MIRRORED | F_EYE_OK_R | F_EYE_OK_L)
        fl |= (F_EYE_OK_L if self.flags & F_EYE_OK_R else 0) | (F_EYE_OK_R if self.flags & F_EYE_OK_L else 0)
        f32 = np.float32
        W1 = f32(self.img_w) - f32(1.0)                 # pixel index i sits at coordinate i: x -> (img_w - 1) - x
        n1 = W1 / f32(self.img_w)                       # the same for a share of img_w
        fb = tuple(float(x) for x in (W1 - f32(self.face_box[2]), f32(self.face_box[1]), W1 - f32(self.face_box[0]), f32(self.face_box[3])))
        lb = tuple(float(x) for x in (n1 - f32(self.lm_box[2]), f32(self.lm_box[1]), n1 - f32(self.lm_box[0]), f32(self.lm_box[3])))
        ypr = self.head_ypr_deg
        return dataclasses.replace(self, flags=fl, gaze=(-g[0], g[1], g[2]), ray=(-r[0], r[1], r[2]), head_R=tuple(R),
                                   lid=(self.lid[1], self.lid[0]), face_box=fb,
                                   eye_px=(float(W1 - f32(self.eye_px[0])), self.eye_px[1]), lm_box=lb,
                                   head_ypr_deg=(-ypr[0], ypr[1], -ypr[2]))

    @staticmethod
    def no_face(t, **kw):
        return Frame(t=t, flags=0, **kw)

    @staticmethod
    def from_inputs(t, inp, **extra):
        """A Frame from one per-frame input dict of the reference runtime (gaze, ray, head_R, lid, eye_ok, resid, r_drowsy,
        head_pitch, face_box, eye_px); inp None = no face."""
        if inp is None:
            return Frame(t=t, flags=0, **extra)
        f = F_FACE | F_GAZE_RAN               # recorded streams: the gaze model ran on every face frame
        g = inp.get("gaze")
        if g is not None and np.isfinite(g).all():
            f |= F_GAZE
        R = inp.get("head_R")
        if R is not None and np.isfinite(R).all():
            f |= F_HEAD_R
        eok = inp.get("eye_ok")
        if eok is not None:
            f |= (F_EYE_OK_R if bool(eok[0]) else 0) | (F_EYE_OK_L if bool(eok[1]) else 0)
        lid = inp.get("lid")
        if lid is not None:
            f |= F_LID
        rd = inp.get("r_drowsy")
        if rd is not None and math.isfinite(rd):
            f |= F_R_DROWSY
        hp = inp.get("head_pitch")
        if hp is not None and math.isfinite(hp):
            f |= F_HEAD_PITCH
        return Frame(t=t, flags=f, gaze=tuple(np.asarray(g, float)) if g is not None else NAN3,
                     ray=tuple(np.asarray(inp["ray"], float)) if inp.get("ray") is not None else NAN3,
                     head_R=tuple(np.asarray(R, float).ravel()) if R is not None else (math.nan,) * 9,
                     lid=tuple(np.asarray(lid, float)) if lid is not None else (math.nan, math.nan),
                     resid=float(inp.get("resid", math.nan)) if inp.get("resid") is not None else math.nan,
                     r_drowsy=float(rd) if rd is not None else math.nan, head_pitch_deg=float(hp) if hp is not None else math.nan,
                     face_box=tuple(inp.get("face_box") or (math.nan,) * 4), eye_px=tuple(inp.get("eye_px") or (math.nan, math.nan)),
                     **extra)


@dataclass
class Context:
    """XIAO-side inputs per step (from the BLE link and the device)."""
    speed_kmh: float = math.nan     # the primary phone's fresh speed; NaN unknown
    phone_live: float = math.nan    # 1 a phone's STATE is live, 0 none / gone, NaN unknown (no link layer)
    local_min: float = math.nan
    muted: bool = False             # mute / shadow from the link: sounds off, `audible` unchanged
    paused: bool = False            # overheat or an aiming stream (STATUS 5)
    link_up: bool = True            # a HELLO from the WE2 has been seen (False: STATUS 0 booting)
    extra: dict = field(default_factory=dict)
