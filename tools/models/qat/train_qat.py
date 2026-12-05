#!/usr/bin/env python3
"""Quantisation-aware fine-tuning of the FaceLandmarker v2 mesh to int8 activations (track T9).

Same network, same PReLU rewrite (dwmax / minmax) and CLE graph T1 quantised; no architecture change. The student is the
fake-quantised twin (twin.py, TFLite int8 semantics) started from the int8 PTQ model (GPTQ weights + calibrated ranges,
spec.py ptq). The teacher is the float twin of the same graph, run on the same input, so every augmented crop has an
exact float target. Trained: the weights (in units of their per-channel int8 step), the biases and the activation
ranges. Loss: mean 2-D landmark distance (px at 256) with extra weight on the 32 eye-contour and 10 iris points, a small
z term, the presence logit, and optionally a normalised feature term on the residual-stream ADD outputs.

Data: T1's calibration crops only (build_models/qat/data/train.npz, calibration people). Early stopping and model
selection on T1's validation slice (val.npz, 96 calibration-people crops, exact crops), score = max(eye+iris mean / 0.8,
iris-in-eye p95 / 2.7). T1's held-out crops are never read here.

    train_qat.py --tag qat8_a --steps 12000 --bs 32 --probe     # mandatory first: 20 steps, writes runs/qat8_a_probe/probe.json
    train_qat.py --tag qat8_a --steps 12000 --bs 32             # refuses to start without a passing probe of the same settings
Writes build_models/qat/runs/<tag>/: log.jsonl, best.pt, best_export.pkl (input of export_qat.py), summary.json.

GPU memory (rule: at most 8 GB). The caching allocator is capped with torch.cuda.set_per_process_memory_fraction so that
reserved memory plus the CUDA context stays within --gpu-budget-gb; a step that needs more fails with an out-of-memory error
instead of going over. Memory is reported as the device footprint: max_memory_reserved() plus the CUDA context (measured as
the rise in device memory use when the context is created, from nvidia-smi before and torch.cuda.mem_get_info after, but at
least CONTEXT_FLOOR_GB because WSL2 does not show it reliably), and
as the sampled rise in device memory use (mem_get_info at each evaluation, minus the use before this process started). The
allocated-bytes figure (max_memory_allocated) is logged too but undercounts the footprint. Launch with launch.sh, which
records the command line, PID and start time in build_models/qat/jobs/<name>.cmd.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin as TW  # noqa: E402

ROOT = HERE.parents[2]
QB = ROOT / "build_models" / "qat"
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
IRIS = list(range(468, 478))
EYE_IRIS = EYE_R + EYE_L + IRIS


# ----------------------------------------------------------------------------- metrics (same as tools/models/common.py)
def rel_iris(L):
    res = []
    for iris, a, b in ((range(468, 473), 33, 133), (range(473, 478), 263, 362)):
        c = L[:, list(iris), :2].mean(1)
        mid = (L[:, a, :2] + L[:, b, :2]) / 2
        w = np.linalg.norm(L[:, a, :2] - L[:, b, :2], axis=1)[:, None]
        res.append((c - mid) / w)
    return np.stack(res, 1)


def fidelity(q, ref) -> dict:
    d = np.linalg.norm(q[..., :2] - ref[..., :2], axis=-1)
    ri = np.abs(rel_iris(q) - rel_iris(ref)) * 100
    return {"all478_mean_px": float(d.mean()), "eye_iris_mean_px": float(d[:, EYE_IRIS].mean()),
            "iris_rel_eye_p95_pct": float(np.percentile(ri, 95))}


def rel_iris_t(L):
    """Torch version of rel_iris: B x 2 eyes x 2 axes, in eye widths."""
    res = []
    for a0, a, b in ((468, 33, 133), (473, 263, 362)):
        c = L[:, a0:a0 + 5, :2].mean(1)
        mid = (L[:, a, :2] + L[:, b, :2]) / 2
        w = torch.linalg.norm(L[:, a, :2] - L[:, b, :2], dim=1, keepdim=True).clamp(min=1.0)
        res.append((c - mid) / w)
    return torch.stack(res, 1)


def score(f) -> float:
    return max(f["eye_iris_mean_px"] / 0.8, f["iris_rel_eye_p95_pct"] / 2.7)


# ----------------------------------------------------------------------------- augmentation (GPU)
def augment(x_u8: torch.Tensor, gen: torch.Generator, p_geo: float, p_photo: float) -> torch.Tensor:
    """x: B x H x W x 3 uint8 on the GPU -> B x H x W x 3 float in [0, 255], integer valued (what the camera path feeds)."""
    B = x_u8.shape[0]
    dev = x_u8.device
    x = x_u8.permute(0, 3, 1, 2).float()
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    geo = r(B) < p_geo
    if geo.any():
        ang = (r(B) * 2 - 1) * math.radians(15)
        sc = 0.85 + r(B) * 0.35                     # crop side x0.85 .. x1.2 (zoom in / out)
        tx, ty = (r(B) * 2 - 1) * 0.16, (r(B) * 2 - 1) * 0.16     # +-8 % of the side (grid units are 2 per side)
        cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
        eye = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev).expand(B, 2, 3)
        theta = torch.where(geo.view(B, 1, 1), theta, eye)
        grid = Fn.affine_grid(theta, list(x.shape), align_corners=False)
        x = Fn.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    ph = r(B) < p_photo
    if ph.any():
        gain = torch.where(ph, 0.5 + r(B) * 1.5, torch.ones(B, device=dev)).view(B, 1, 1, 1)
        gam = torch.where(ph, torch.exp((r(B) * 2 - 1) * math.log(1.7)), torch.ones(B, device=dev)).view(B, 1, 1, 1)
        x = 255.0 * torch.clamp(x * gain / 255.0, 0, 1) ** gam
        grey = (r(B) < 0.2) & ph
        y = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand(-1, 3, -1, -1)
        x = torch.where(grey.view(B, 1, 1, 1), y, x)
        sig = torch.where(ph, r(B) * 4.0, torch.zeros(B, device=dev)).view(B, 1, 1, 1)
        x = x + sig * torch.randn(x.shape, generator=gen, device=dev)
    x = torch.clamp(torch.round(x), 0, 255)
    return x.permute(0, 2, 3, 1)


# ----------------------------------------------------------------------------- training
def run_eval(student, X: torch.Tensor, ref_lm: np.ndarray, bs: int = 32) -> tuple[dict, np.ndarray, np.ndarray]:
    student.eval()
    lm, pr = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            l, p = TW.output_split(student(X[i:i + bs].float() / 255.0))
            lm.append(l.double().cpu().numpy())
            pr.append(p.double().cpu().numpy())
    student.train()
    lm, pr = np.concatenate(lm), np.concatenate(pr)
    return fidelity(lm, ref_lm), lm, pr


PROBE_IGNORE = ("tag", "probe", "steps", "patience", "eval_every", "gpu_budget_gb")


def probe_key(args: dict) -> str:
    """The settings that decide GPU memory use (everything except run length, tag and the budget)."""
    return json.dumps({k: str(v) for k, v in sorted(args.items()) if k not in PROBE_IGNORE}, sort_keys=True)


def check_probe(probe_file: Path, args: dict, budget_gb: float) -> str | None:
    """None if a passing probe of the same settings exists, else the reason training must not start."""
    if not probe_file.is_file():
        return f"no probe: run the same command with --probe first ({probe_file} missing)"
    pr = json.loads(probe_file.read_text())
    if pr.get("key") != probe_key(args):
        return f"the probe in {probe_file} was run with other settings; probe these settings first"
    if not pr.get("footprint_gb") or pr["footprint_gb"] > budget_gb or (pr.get("device_delta_gb_sampled") or 0) > budget_gb:
        return f"the probe's GPU footprint {pr.get('footprint_gb')} GB (sampled {pr.get('device_delta_gb_sampled')} GB) is over the {budget_gb} GB budget"
    return None


def device_used_gib_nvsmi() -> float | None:
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return float(r.stdout.split()[0]) / 1024.0
    except Exception:
        return None


CONTEXT_FLOOR_GB = 0.5


class GpuMeter:
    """Device-footprint accounting and the hard cap (see the module docstring)."""

    def __init__(self, budget_gb: float):
        self.budget = budget_gb
        self.base = device_used_gib_nvsmi()                      # device use before this process creates its context
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        self.total = total / 2**30
        used = self.total - free / 2**30
        self.context_measured = max(0.0, used - (self.base or used) - torch.cuda.memory_reserved() / 2**30)
        if self.base is None:
            self.base = used
        # Under WSL2 this in-process reading showed 0.0 GB for the context (2026-11-29), while nvidia-smi showed about 0.2 GB
        # outside the allocator for the context plus cuBLAS/cuDNN, so the cap and
        # the footprint use at least CONTEXT_FLOOR_GB for it.
        self.context = max(self.context_measured, CONTEXT_FLOOR_GB)
        frac = (budget_gb - self.context) / self.total
        if frac <= 0.05:
            raise SystemExit(f"GPU budget {budget_gb} GB leaves no room after the CUDA context ({self.context:.2f} GB)")
        torch.cuda.set_per_process_memory_fraction(frac)
        self.frac = frac
        self.sampled = 0.0

    def sample(self) -> None:
        free, _ = torch.cuda.mem_get_info()
        self.sampled = max(self.sampled, self.total - free / 2**30 - self.base)

    def record(self) -> dict:
        self.sample()
        return {"gpu_footprint_gb": round(torch.cuda.max_memory_reserved() / 2**30 + self.context, 3),
                "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "context_gb": round(self.context, 3), "context_gb_measured": round(self.context_measured, 3), "device_delta_gb_sampled": round(self.sampled, 3),
                "device_base_gb_other_users": round(self.base, 3), "allocator_cap_fraction": round(self.frac, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr-w", type=float, default=2e-3, help="Adam lr of the weights, in int8 grid steps")
    ap.add_argument("--lr-b", type=float, default=2e-3, help="Adam lr of the bias offsets, in output-scale steps")
    ap.add_argument("--lr-r", type=float, default=1e-3, help="Adam lr of the log activation ranges")
    ap.add_argument("--lr-ws", type=float, default=0.0, help="Adam lr of the log weight scales (0 = fixed)")
    ap.add_argument("--w-eye", type=float, default=10.0, help="extra weight of the 42 eye-contour and iris points")
    ap.add_argument("--w-z", type=float, default=0.1)
    ap.add_argument("--w-pres", type=float, default=0.5)
    ap.add_argument("--w-irisrel", type=float, default=0.0, help="iris centre relative to its eye (percent of eye width), L1")
    ap.add_argument("--w-feat", type=float, default=0.0, help="normalised MSE on the residual ADD outputs")
    ap.add_argument("--p-geo", type=float, default=0.6)
    ap.add_argument("--p-photo", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=12, help="evaluations without improvement before stopping")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--init", default="ptq", choices=["ptq", "resume"])
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="20 steps, measure time and GPU footprint, write runs/<tag>_probe/probe.json, exit")
    ap.add_argument("--gpu-budget-gb", type=float, default=8.0, help="hard cap on reserved memory + CUDA context (GiB)")
    a = ap.parse_args()
    if not a.probe:
        why = check_probe(QB / "runs" / f"{a.tag}_probe" / "probe.json", vars(a), a.gpu_budget_gb)
        if why:
            raise SystemExit("refusing to train: " + why)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    dev = "cuda"
    meter = GpuMeter(a.gpu_budget_gb)
    out = QB / "runs" / (a.tag + "_probe" if a.probe else a.tag)
    out.mkdir(parents=True, exist_ok=True)
    spec = str(QB / "spec")
    teacher = TW.Twin(spec, fake_quant=False).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = TW.Twin(spec, fake_quant=True, init="ptq", learn_wscale=a.lr_ws > 0).to(dev)
    if a.init == "resume":
        missing, unexpected = student.load_state_dict(torch.load(a.resume, map_location=dev), strict=False)
        assert not unexpected and all(k.startswith("wscale_log.") for k in missing), (missing, unexpected)
    tr = np.load(QB / "data" / "train.npz")
    va = np.load(QB / "data" / "val.npz")
    Xtr = torch.tensor(tr["mesh_u8"], device=dev)
    Xva = torch.tensor(va["mesh_u8"], device=dev)
    with torch.no_grad():
        ref_va = np.concatenate([TW.output_split(teacher(Xva[i:i + 32].float() / 255.0))[0].double().cpu().numpy() for i in range(0, len(Xva), 32)])
    va_sub = np.array([s + "_" + t for s, t in zip(va["src"], va["tod"])])
    add_t = [o["outputs"][0] for o in student.ops if o["type"] == "ADD"]
    groups = [{"params": list(student.u.values()), "lr": a.lr_w, "name": "w"},
              {"params": list(student.bd.values()), "lr": a.lr_b, "name": "b"},
              {"params": [student.g_a, student.g_b], "lr": a.lr_r, "name": "r"}]
    if a.lr_ws > 0:
        groups.append({"params": list(student.wscale_log.values()), "lr": a.lr_ws, "name": "ws"})
    opt = torch.optim.Adam(groups, betas=(0.9, 0.999))
    base_lr = [g["lr"] for g in opt.param_groups]
    wpt = torch.ones(478, device=dev)
    wpt[EYE_IRIS] += a.w_eye
    wpt = wpt / wpt.sum()
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 1)
    f0, _, _ = run_eval(student, Xva, ref_va)
    best = {"score": score(f0), "step": 0, "val": f0}
    torch.save(student.state_dict(), out / "best.pt")
    log = open(out / "log.jsonl", "a")
    log.write(json.dumps({"step": 0, "val": f0, "score": best["score"], "args": vars(a) | {"resume": str(a.resume)}}) + "\n")
    print("start", f0, flush=True)
    t0 = time.time()
    bad = 0
    run = {"loss": 0.0, "n": 0}
    n_steps = 20 if a.probe else a.steps
    for step in range(1, n_steps + 1):
        lr_f = min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(step, a.steps) / a.steps))
        for g, b0 in zip(opt.param_groups, base_lr):
            g["lr"] = b0 * lr_f
        idx = torch.randint(0, len(Xtr), (a.bs,), generator=gen, device=dev)
        x = augment(Xtr[idx], gen, a.p_geo, a.p_photo) / 255.0
        with torch.no_grad():
            if a.w_feat > 0:
                Tt = teacher(x, return_all=True, keep=set(add_t))
                ot = {teacher.tensors[t]["name"]: (Tt[t].permute(0, 2, 3, 1) if Tt[t].dim() == 4 else Tt[t]).reshape(a.bs, -1) for t in teacher.out_idx}
            else:
                ot = teacher(x)
            lt, pt = TW.output_split(ot)
        if a.w_feat > 0:
            Ts = student(x, return_all=True, keep=set(add_t))
            os_ = {student.tensors[t]["name"]: (Ts[t].permute(0, 2, 3, 1) if Ts[t].dim() == 4 else Ts[t]).reshape(a.bs, -1) for t in student.out_idx}
        else:
            os_ = student(x)
        ls, ps = TW.output_split(os_)
        d2 = torch.sqrt(((ls[..., :2] - lt[..., :2]) ** 2).sum(-1) + 1e-6)           # B x 478 px
        loss_lm = (d2 * wpt).sum(1).mean()
        loss_z = (ls[..., 2] - lt[..., 2]).abs().mean()
        loss_p = (ps - pt.clamp(-10, 10)).abs().mean()
        loss = loss_lm + a.w_z * loss_z + a.w_pres * loss_p
        if a.w_irisrel > 0:
            loss = loss + a.w_irisrel * (rel_iris_t(ls) - rel_iris_t(lt)).abs().mean() * 100
        if a.w_feat > 0:
            lf = 0.0
            for t in add_t:
                tt = Tt[t]
                lf = lf + ((Ts[t] - tt) ** 2).mean() / (tt.var() + 1e-8)
            loss = loss + a.w_feat * lf / len(add_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if a.probe or step % 50 == 0:
            meter.sample()
        run["loss"] += float(loss.detach())
        run["n"] += 1
        if a.probe and step in (2, 20):
            torch.cuda.synchronize()
            print("probe step", step, "s/step %.3f" % ((time.time() - t0) / step), json.dumps(meter.record()), flush=True)
        if step % a.eval_every == 0 or step == n_steps:
            f, _, _ = run_eval(student, Xva, ref_va)
            sc = score(f)
            rec = {"step": step, "loss": run["loss"] / max(run["n"], 1), "val": f, "score": sc, "lr_f": lr_f,
                   "s_per_step": (time.time() - t0) / step, **meter.record()}
            run = {"loss": 0.0, "n": 0}
            if sc < best["score"]:
                best = {"score": sc, "step": step, "val": f}
                torch.save(student.state_dict(), out / "best.pt")
                bad = 0
            else:
                bad += 1
            rec["best_step"] = best["step"]
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if bad >= a.patience:
                print("early stop at", step, flush=True)
                break
    if a.probe:
        m = meter.record()
        pr = {"key": probe_key(vars(a)), "args": {k: str(v) for k, v in vars(a).items()}, "s_per_step": (time.time() - t0) / n_steps,
              "footprint_gb": m["gpu_footprint_gb"], **m, "budget_gb": a.gpu_budget_gb,
              "ok": m["gpu_footprint_gb"] <= a.gpu_budget_gb and m["device_delta_gb_sampled"] <= a.gpu_budget_gb,
              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (out / "probe.json").write_text(json.dumps(pr, indent=1) + "\n")
        print("probe", json.dumps(pr), flush=True)
        return 0 if pr["ok"] else 3
    student.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    f, lm, pr = run_eval(student, Xva, ref_va)
    per = {k: fidelity(lm[va_sub == k], ref_va[va_sub == k]) for k in sorted(set(va_sub))}
    (out / "best_export.pkl").write_bytes(pickle.dumps(student.export_state()))
    np.savez(out / "fq_val_outputs.npz", lm=lm, presence=pr)
    summ = {"tag": a.tag, "best_step": best["step"], "val": f, "val_per_subset": per, "score": score(f), "start_val": f0,
            "args": vars(a) | {"resume": str(a.resume)}, "minutes": (time.time() - t0) / 60, "gpu": meter.record()}
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("best", json.dumps(summ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
