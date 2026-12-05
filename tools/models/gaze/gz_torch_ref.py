"""PyTorch reference for gaze-deploy's control_s0 gaze model (checkpoint read-only).

  export   weights of runs/train/control_s0/model.pt -> build_models/gaze/weights_control_s0.npz (float32, PyTorch names)
  ref      float reference parts on a features file: a6 (head-stream output before rot6d), e3 (eye-stream output before the
           normalisation), R, e, g -> <out>.npz

Usage: $PY_TORCH tools/models/gaze/gz_torch_ref.py export | ref --features F.npz[:key] --out OUT.npz [--weights W.npz]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from paths import BUILD, GD_CKPT, guard_imports, out_path
from gdref.model import TwoStreamGazeTransformer, rot6d

WEIGHTS = BUILD / "weights_control_s0.npz"


def load_net(weights=None, device="cpu"):
    """The control_s0 network; weights from the gaze-deploy checkpoint or from an npz with the same state-dict names (QAT output)."""
    ck = torch.load(GD_CKPT, map_location="cpu", weights_only=False)
    assert ck["arch"] == "TwoStreamGazeTransformer", ck["arch"]
    net = TwoStreamGazeTransformer(**ck["config"])
    sd = ck["state_dict"]
    if weights is not None:
        z = np.load(weights)
        sd = {k: torch.from_numpy(z[k]) for k in z.files}
    net.load_state_dict(sd)
    return net.eval().to(device)


@torch.no_grad()
def parts(net, x, batch=4096):
    """features (n, 98, 4) -> dict(a6, e3, R, e, g) float64 numpy, in float32 maths as the ONNX export."""
    out = {k: [] for k in ("a6", "e3", "R", "e", "g")}
    dev = next(net.parameters()).device
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
        n = xb.shape[0]
        th = net.h_embed(xb[:, net.head_idx, 0:2]) + net.h_token_id
        th = torch.cat([net.h_cls.expand(n, -1, -1), th], 1)
        a6 = net.h_head(net.h_norm(net.h_encoder(th)[:, 0])).float()
        R = rot6d(a6)
        xe = xb[:, net.eye_idx]
        cond = net.e_cond(R.reshape(n, 9))[:, None]
        te = torch.cat([net.e_cls.expand(n, -1, -1), cond, net.e_embed(xe) + net.e_token_id], 1)
        e3 = net.e_head(net.e_norm(net.e_encoder(te)[:, 0])).float()
        e = F.normalize(e3, dim=-1)
        g = F.normalize((R @ e[..., None])[..., 0], dim=-1)
        for k, v in (("a6", a6), ("e3", e3), ("R", R.reshape(n, 9)), ("e", e), ("g", g)):
            out[k].append(v.double().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def load_features(spec):
    path, _, key = spec.partition(":")
    z = np.load(path)
    return z[key or "features"]


def main():
    guard_imports()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "ref"))
    ap.add_argument("--features")
    ap.add_argument("--out")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.cmd == "export":
        net = load_net()
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        np.savez(out_path(WEIGHTS), **sd)
        print(json.dumps({k: list(v.shape) for k, v in sd.items()})[:2000])
        print("params", sum(v.size for k, v in sd.items()))
    else:
        net = load_net(a.weights)
        p = parts(net, load_features(a.features))
        np.savez(out_path(a.out), **p)
        print("wrote", a.out, {k: v.shape for k, v in p.items()})
    guard_imports()


if __name__ == "__main__":
    main()
