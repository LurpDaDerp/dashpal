"""Copied from gaze-deploy gaze2/model.py, unchanged. Two-stream landmark transformer: 98 landmark tokens -> unit 3D gaze vector relative to the camera->face ray, factorised into head rotation x eye-in-head direction."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .landmarks import EYE_CORNERS, MODEL_LANDMARKS, N_FEATURES, TOKEN_SIDE


def _encoder(d_model, depth, heads, mlp_ratio, dropout):
    layer = nn.TransformerEncoderLayer(d_model, heads, d_model * mlp_ratio, dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def rot6d(a):
    """(N, 6) -> rotation matrices (N, 3, 3) by Gram-Schmidt on two 3-vectors (Zhou et al. 2019; continuous, unlike Euler angles or quaternions)."""
    b1 = F.normalize(a[:, :3], dim=-1)
    b2 = F.normalize(a[:, 3:] - (b1 * a[:, 3:]).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.linalg.cross(b1, b2, dim=-1)], -1)


_POS = {lm: i for i, lm in enumerate(MODEL_LANDMARKS)}
EYE_TOKENS = [i for i, s in enumerate(TOKEN_SIDE) if s >= 0]                               # 62 eye / iris / brow tokens
HEAD_TOKENS = [i for i, s in enumerate(TOKEN_SIDE) if s < 0] + [_POS[c] for s in ("right", "left") for c in EYE_CORNERS[s]]   # 36 rigid + 4 eye corners


class TwoStreamGazeTransformer(nn.Module):
    """Gaze = head pose x eye-in-head, the factorisation the synthetic views are generated with. Head stream: rigid-face + eye-corner tokens, face-normalised (x, y) only -> head rotation R relative to the camera->face ray (6-D rotation output). Eye stream: the 62 eye-region tokens (all 4 features) plus a token carrying R (detached, so eye-pitch errors cannot be absorbed by bending the head estimate) -> unit eye-in-head direction e (head frame). Output g = R e in the ray frame. Eval mode returns g only (drop-in gaze model); training mode returns the packed (N, 15) [g, e, R row-major] for `two_stream_loss`."""

    def __init__(self, d_model=128, depth=2, heads=4, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.config = dict(d_model=d_model, depth=depth, heads=heads, mlp_ratio=mlp_ratio,
                           dropout=dropout)
        self.register_buffer("head_idx", torch.tensor(HEAD_TOKENS), persistent=False)
        self.register_buffer("eye_idx", torch.tensor(EYE_TOKENS), persistent=False)
        # head stream
        self.h_embed = nn.Linear(2, d_model)
        self.h_token_id = nn.Parameter(torch.randn(1, len(HEAD_TOKENS), d_model) * 0.02)
        self.h_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.h_encoder = _encoder(d_model, depth, heads, mlp_ratio, dropout)
        self.h_norm = nn.LayerNorm(d_model)
        self.h_head = nn.Linear(d_model, 6)
        nn.init.normal_(self.h_head.weight, std=0.01)
        with torch.no_grad():
            self.h_head.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))   # R = I at init
        # eye stream
        self.e_embed = nn.Linear(N_FEATURES, d_model)
        self.e_token_id = nn.Parameter(torch.randn(1, len(EYE_TOKENS), d_model) * 0.02)
        self.e_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.e_cond = nn.Linear(9, d_model)
        self.e_encoder = _encoder(d_model, depth, heads, mlp_ratio, dropout)
        self.e_norm = nn.LayerNorm(d_model)
        self.e_head = nn.Linear(d_model, 3)
        nn.init.normal_(self.e_head.weight, std=0.01)
        with torch.no_grad():
            self.e_head.bias.copy_(torch.tensor([0.0, 0.0, -1.0]))                 # eyes straight ahead at init

    def forward_parts(self, x):
        """Packed (N, 15) float32 [g (3), e (3), R row-major (9)], in any mode."""
        n = x.shape[0]
        th = self.h_embed(x[:, self.head_idx, 0:2]) + self.h_token_id
        th = torch.cat([self.h_cls.expand(n, -1, -1), th], 1)
        R = rot6d(self.h_head(self.h_norm(self.h_encoder(th)[:, 0])).float())
        xe = x[:, self.eye_idx]
        cond = self.e_cond(R.detach().reshape(n, 9).to(xe.dtype))[:, None]
        te = torch.cat([self.e_cls.expand(n, -1, -1), cond, self.e_embed(xe) + self.e_token_id], 1)
        e = F.normalize(self.e_head(self.e_norm(self.e_encoder(te)[:, 0])).float(), dim=-1)
        g = F.normalize((R @ e[..., None])[..., 0], dim=-1)
        return torch.cat([g, e, R.reshape(n, 9)], -1)

    def forward(self, x):
        out = self.forward_parts(x)
        return out if self.training else out[:, :3]


def angular_error(a, b):
    """Angle (radians) between unit vectors (..., 3); atan2 form is stable near 0 and 180 degrees."""
    cross = torch.linalg.cross(a, b, dim=-1).pow(2).sum(-1).add(1e-12).sqrt()
    return torch.atan2(cross, (a * b).sum(-1))


def rotation_error(Ra, Rb):
    """Geodesic angle (radians) between rotations (..., 3, 3), atan2 form (finite gradient at 0)."""
    Rd = Ra.transpose(-1, -2) @ Rb
    cos = (Rd.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    sin = torch.stack([Rd[..., 2, 1] - Rd[..., 1, 2], Rd[..., 0, 2] - Rd[..., 2, 0], Rd[..., 1, 0] - Rd[..., 0, 1]], -1).pow(2).sum(-1).add(1e-12).sqrt() / 2.0
    return torch.atan2(sin, cos)


def two_stream_loss(pred, target):
    """Gaze angle + eye-in-head angle + head-rotation geodesic (radians, equal weights). pred / target: packed (N, 15) [g, e, R]."""
    pred, target = pred.float(), target.float()
    return (angular_error(pred[:, :3], target[:, :3]).mean() + angular_error(pred[:, 3:6], target[:, 3:6]).mean()
            + rotation_error(pred[:, 6:].reshape(-1, 3, 3), target[:, 6:].reshape(-1, 3, 3)).mean())


ARCHS = {cls.__name__: cls for cls in (TwoStreamGazeTransformer,)}


def save_model(model, path, **extra):
    torch.save({"arch": type(model).__name__, "config": model.config, "state_dict": model.state_dict(), **extra}, path)


@torch.no_grad()
def predict(model, features, batch=8192):
    """Batched inference: features (N, N_TOKENS, N_FEATURES) numpy -> unit gaze vectors (N, 3) in the ray frame (see gaze2.geometry.ray_rotation)."""
    model.eval()
    device = next(model.parameters()).device
    out = [model(torch.from_numpy(features[i:i + batch]).to(device)).cpu()
           for i in range(0, len(features), batch)]
    return torch.cat(out).numpy() if out else torch.zeros(0, 3).numpy()


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ARCHS[ckpt["arch"]](**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt
