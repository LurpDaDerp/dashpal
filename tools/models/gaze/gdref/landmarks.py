"""Copied from gaze-deploy gaze2/landmarks.py (token order, landmarks_to_features, mirror_features). The MediaPipe detector part is left out. Unchanged maths."""
import numpy as np

# Landmarks fed to the model ("right" = the subject's right eye, on the image left). Lid contours and irises carry eye-in-head gaze, brows add vertical-gaze context, and 36 rigid points (nose, forehead, chin, cheeks, face contour) carry head pose; lips and the inner mesh are left out.
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
RIGID = [1, 4, 5, 6, 9, 10, 151, 152, 168, 197, 195, 2, 98, 327, 234, 454, 132, 361, 58, 288,
         93, 323, 127, 356, 162, 389, 21, 251, 54, 284, 103, 332, 67, 297, 109, 338]

MODEL_LANDMARKS = RIGHT_EYE + RIGHT_IRIS + RIGHT_BROW + LEFT_EYE + LEFT_IRIS + LEFT_BROW + RIGID
N_TOKENS = len(MODEL_LANDMARKS)  # 98
N_FEATURES = 4                   # (x, y) face-normalized + (x, y) eye-normalized

OUTER_CORNERS = (33, 263)                               # face centre/scale reference
EYE_CORNERS = {"right": (33, 133), "left": (263, 362)}  # per-eye centre/scale reference

# Left/right mirror pairs (checked against the canonical face model in tests/test_geometry.py); midline points map to themselves.
_MIRROR_PAIRS = (list(zip(RIGHT_EYE, LEFT_EYE)) + list(zip(RIGHT_BROW, LEFT_BROW))
                 + [(468, 473), (469, 476), (470, 475), (471, 474), (472, 477)]
                 + [(98, 327), (234, 454), (132, 361), (58, 288), (93, 323), (127, 356),
                    (162, 389), (21, 251), (54, 284), (103, 332), (67, 297), (109, 338)])


def _mirror_permutation():
    """MIRROR_PERM[i] = token index whose landmark is the mirror image of token i."""
    pair = {}
    for a, b in _MIRROR_PAIRS:
        pair[a], pair[b] = b, a
    pos = {lm: i for i, lm in enumerate(MODEL_LANDMARKS)}
    return np.array([pos[pair.get(lm, lm)] for lm in MODEL_LANDMARKS])


MIRROR_PERM = _mirror_permutation()

# Which eye each token belongs to: 0 = right, 1 = left, -1 = not an eye-region token.
TOKEN_SIDE = np.array([0] * 31 + [1] * 31 + [-1] * len(RIGID))


def landmarks_to_features(lm, width, height):
    """MediaPipe landmarks (..., 478, 3) in normalized (x/W, y/H, z/W) format and the image size -> model input float32 (..., N_TOKENS, 4).

    Features 0:2 are pixel positions centred on the outer-eye-corner midpoint and divided by the outer-corner distance, so they do not depend on where the face is or how large it is. Features 2:4 are the same for eye/iris/brow tokens but relative to that eye's corners and width, so small iris shifts are not drowned out; rigid tokens repeat the face coordinates. MediaPipe's z is not used (a weak, noisy depth guess).
    """
    lm = np.asarray(lm, dtype=np.float64)
    width = np.asarray(width, dtype=np.float64)[..., None]
    height = np.asarray(height, dtype=np.float64)[..., None]
    px = np.stack([lm[..., 0] * width, lm[..., 1] * height], axis=-1)  # (..., 478, 2) pixels

    centre = 0.5 * (px[..., OUTER_CORNERS[0], :] + px[..., OUTER_CORNERS[1], :])
    iod = np.linalg.norm(px[..., OUTER_CORNERS[0], :] - px[..., OUTER_CORNERS[1], :], axis=-1)
    sel = px[..., MODEL_LANDMARKS, :]
    face = (sel - centre[..., None, :]) / iod[..., None, None]

    local = face.copy()
    for side_id, side in enumerate(("right", "left")):
        a, b = EYE_CORNERS[side]
        c = 0.5 * (px[..., a, :] + px[..., b, :])
        w = np.linalg.norm(px[..., a, :] - px[..., b, :], axis=-1)
        idx = TOKEN_SIDE == side_id
        local[..., idx, :] = (sel[..., idx, :] - c[..., None, :]) / w[..., None, None]
    return np.concatenate([face, local], axis=-1).astype(np.float32)


def mirror_features(feat):
    """Features of the horizontally mirrored image (swap left/right tokens, negate x), for numpy arrays or torch tensors (..., N_TOKENS, 4)."""
    out = feat[..., MIRROR_PERM, :] * 1.0
    out[..., 0] = -out[..., 0]
    out[..., 2] = -out[..., 2]
    return out


