"""R1 (i): bins_gate with its face-size input (feature 146 of each eye, log outer-corner px) held at each fold model's training
mean, and E1 rebuilt from it; plus V9 alone. Device path, cached a4 cells, ideal and noise arms. Evaluation only."""
import json, numpy as np
from tools.gaze_eval import a4_curve as AC, load_protocol, g5_combo as GC, g5_devpath as GD
from tools.gaze_eval.arms import data as AD
p = load_protocol(); ft = AD.fold_table(p); nets, Wz = AC._load_nets()
out = {}
for s in AC.CTRL:
    subs = p["sets"][s]["subjects"]["validation"]
    for arm in ("ideal", "noise"):
        for mo in ("proto", 120, 90, 60, 45, 32):
            c = AC.load_cell("dev", arm, mo, s, subs)
            if c is None: continue
            sub = c["subject"].astype(str); fk = np.array([f"cv{ft[s][u]}" for u in sub]); lab = c["label"].astype(np.float64)
            di = AC.device_inputs(c, 4)
            h = AC.heads(di, fk, nets, Wz)
            Xn = di["X"].copy()
            gB = np.full((len(sub), 3), np.nan)
            for k in np.unique(fk):
                m, mu, sd = nets[f"bins_gate|{k}"]
                i = np.flatnonzero(di["okb"] & (fk == k))
                if not len(i): continue
                Xk = Xn[i].copy(); Xk[:, :, -1] = mu[-1]
                gB[i] = GD.bins_predict(nets, "bins_gate", k, Xk, di["V"][i], di["Hr"][i], di["rayb"][i])
            e1n = GC.combine(h["V9"], gB)[0]
            r = {nm: AC.metrics(g, lab, sub) for nm, g in (("E1", h["E1"]), ("V9", h["V9"]), ("bins", h["bins"]), ("bins_nosize", gB), ("E1_nosize", e1n))}
            out[f"{s}|{arm}|{mo}"] = r
            print(s, arm, mo, " ".join(f"{nm} {r[nm].get('err', float('nan')):.2f}" for nm in r), flush=True)
json.dump(AC._clean(out), open("/home/lurpd/dev/dashpal/.claude/worktrees/firmware-4.0-gaze/tools/models/gaze/results/a4/r1i_nosize.json", "w"), indent=1)
