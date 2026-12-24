"""Gate 2 (ARCHITECTURE section 5): gaze-deploy's deviation scorecard (bench/scorecard.py deviation cells: half-axis gain g_D,
residual spread sigma, minimum detectable deviation MDD_D = min(90, 2.93 sigma / g_D) per set / camera group / direction) for a
candidate and for the float model on the same rows; no cell's MDD may get worse by 1 degree or more.

Rows: every open/tune row of each gaze set in gaze-deploy runs/arms/records_all.txt (gz_extract.py score). Predictions are made on
the valid rows (finite landmarks, detected), turned into the camera frame with the record's K (nominal lens where K is missing),
exactly as gaze-deploy tools/m3_compute.py predict. Scoring is gaze-deploy's code copied in gdref/devscore.py.

Calibration rows: the quantisation calibration draws 600 rows each from the MPIIFaceGaze, Gaze4HRI and RGBDGaze open rows, which
are scorecard rows too. card leaves those 1,800 rows out of every card (float and quantised alike) so gate 2 is measured on rows
the calibration never saw; card --all-rows keeps them (used only for the check against gaze-deploy's own card).

Stages:
  predict --tag T (--onnx | --a A.tflite --b B.tflite)  -> results/preds/score_<T>/<record stem>.npz (g_cam float32 on the valid rows)
  card    --tag T [--all-rows]                          -> results/card_<T>.json (every deviation cell; card_<T>_allrows.json)
  compare --tag T [--base float]                        -> results/compare_<T>.json (per-cell MDD / gain / sigma differences, gate)

Usage: $MEMCAP $PY_TF tools/models/gaze/gz_scorecard.py predict --tag mix_gelu --a A --b B --workers 14
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

import cside
from gdref import devscore as DEV
from gdref import records as R
from paths import BUILD, GD, GD_ONNX, RESULTS, out_path

ROWS = BUILD / "rows"
GATE_DEG = 1.0


def score_files():
    return sorted(glob.glob(str(ROWS / "score_*.npz")))


def predict(tag, a=None, b=None, onnx=False, workers=14):
    import pipeline
    for f in score_files():
        stem = Path(f).stem[len("score_"):]
        out = RESULTS / "preds" / f"score_{tag}" / f"{stem}.npz"
        if out.exists():
            print("have", out.name)
            continue
        z = np.load(f)
        x, ray = z["features"], z["ray"]
        if onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = workers
            sess = ort.InferenceSession(str(GD_ONNX), so, providers=["CPUExecutionProvider"])
            i, o = sess.get_inputs()[0].name, sess.get_outputs()[0].name
            g = np.concatenate([sess.run([o], {i: x[j:j + 4096]})[0] for j in range(0, len(x), 4096)]).astype(np.float64)
        else:
            g = pipeline.run_many(a, b, x, workers=workers, chunk=2000)["g"].astype(np.float64)
        g = g / np.linalg.norm(g, axis=1, keepdims=True)
        gc = np.full((len(g), 3), np.nan)
        good = np.isfinite(ray).all(1)
        gc[good] = cside.ray_to_cam(g[good], ray[good])
        np.savez_compressed(out_path(out), g_cam=gc.astype(np.float32), g_ray=g.astype(np.float32))
        print(stem, len(g), flush=True)


def card(tag, all_rows=False):
    cells = []
    if not all_rows:
        import gz_extract
        calib = gz_extract.calib_row_index()
    n_excl = {}
    for f in score_files():
        stem = Path(f).stem[len("score_"):]
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        # gaze-deploy's preddir scorecard reads 'detected' without landmarks: detected_rows = the record's detected flag
        rec, _ = R.load_record(meta["record"], ("detected",))
        assert np.array_equal(rec["row_index"], z["row_index"])
        det = rec["detected"].astype(bool) if "detected" in rec else np.ones(len(z["row_index"]), bool)
        p = np.load(RESULTS / "preds" / f"score_{tag}" / f"{stem}.npz")
        pred = np.full((len(det), 3), np.nan)
        pred[z["pred_rows"]] = p["g_cam"].astype(np.float64)
        nrm = np.linalg.norm(pred, axis=1, keepdims=True)
        pred = np.where(np.isfinite(nrm) & (nrm > 0), pred / np.where(nrm > 0, nrm, 1), np.nan)
        name = meta["set"]
        keep = np.ones(len(det), bool)
        if not all_rows:
            used = calib.get(Path(meta["record"]).name, set())
            keep = ~np.isin(z["row_index"], np.array(sorted(used), dtype=z["row_index"].dtype))
            n_excl[stem] = int((~keep).sum())
            assert n_excl[stem] == len(used), (stem, n_excl[stem], len(used))
        res = DEV.score_deviation(name, z["label"][keep], pred[keep], det[keep], z["unit"][keep], z["subject"][keep], z["group"][keep],
                                  reported_only=DEV.reported_only_rule(name, meta.get("config")))
        for c in res["cells"]:
            cells.append({k: c.get(k) for k in ("id", "set", "group", "direction", "status", "supported", "reported_only", "n_pos", "coverage",
                                                "g", "sigma", "mdd", "n_half", "pooled")})
        print(stem, name, len(res["cells"]), flush=True)
    rule = "gaze-deploy bench/deviation.py score_deviation, open/tune rows" + ("" if all_rows else ", calibration rows left out")
    name = f"card_{tag}_allrows.json" if all_rows else f"card_{tag}.json"
    out_path(RESULTS / name).write_text(json.dumps(dict(tag=tag, rule=rule, all_rows=all_rows, excluded_calibration_rows=n_excl, cells=cells),
                                                   indent=1, default=float) + "\n")


def compare_cells(cq, cf):
    """Per-cell differences. A cell that has an MDD in the float card but is missing from the quantised card or has lost its MDD
    there is kept with lost=True (and fails the gate): a deviation that became unmeasurable is worse, not unscored."""
    fc = {c["id"]: c for c in cf["cells"]}
    qc = {c["id"]: c for c in cq["cells"]}
    rows = []
    for cid, f in fc.items():
        c = qc.get(cid)
        if f.get("mdd") is None:
            continue
        if c is None or c.get("mdd") is None:
            rows.append(dict(id=cid, status=f["status"], reported_only=f["reported_only"], lost=True,
                             mdd=dict(float=f["mdd"], quant=None, diff=None)))
            continue
        r = dict(id=c["id"], status=c["status"], reported_only=c["reported_only"], lost=False)
        for k in ("mdd", "g", "sigma"):
            r[k] = dict(float=f[k], quant=c[k], diff=(None if c[k] is None or f[k] is None else float(c[k]) - float(f[k])))
        r["capped_both"] = bool(f["mdd"] >= DEV.MDD_CAP and c["mdd"] >= DEV.MDD_CAP)
        rows.append(r)
    return rows


def gate(rows):
    lost = [r["id"] for r in rows if r["lost"]]
    lost_prim = [r["id"] for r in rows if r["lost"] and not r["reported_only"]]
    rows = [r for r in rows if not r["lost"]]
    d = np.array([r["mdd"]["diff"] for r in rows])
    worst = int(np.argmax(d))
    prim = [r for r in rows if not r["reported_only"]]
    dp = np.array([r["mdd"]["diff"] for r in prim]) if prim else np.zeros(0)
    return dict(threshold_deg=GATE_DEG, rule="every deviation cell with an MDD in the float card (set / camera group / direction): the "
                "quantised card has an MDD for it and MDD_quant - MDD_float < 1 deg", n_cells=len(rows), lost_cells=lost,
                max_mdd_increase=float(d.max()), worst_cell=rows[worst]["id"],
                mean_mdd_change=float(d.mean()), passed_all_cells=bool(d.max() < GATE_DEG and not lost),
                n_cells_not_reported_only=len(prim), max_mdd_increase_not_reported_only=float(dp.max()) if len(dp) else None,
                passed_not_reported_only=bool(dp.max() < GATE_DEG and not lost_prim) if len(dp) else None,
                failing_cells=[r["id"] for r in rows if r["mdd"]["diff"] >= GATE_DEG] + lost)


def compare(tag, base):
    load = lambda t: json.loads((RESULTS / f"card_{t}.json").read_text())  # noqa: E731
    rows = compare_cells(load(tag), load(base))
    res = dict(tag=tag, base=base, gate=gate(rows), cells=rows)
    out_path(RESULTS / f"compare_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["gate"], indent=1))


def check_float_card():
    """Pipeline check: our float card against gaze-deploy's own fp32 card (runs/scorecards_a2/control_s0.json)."""
    mine = json.loads((RESULTS / "card_float_allrows.json").read_text())
    gd = json.loads((GD / "runs" / "scorecards_a2" / "control_s0.json").read_text())
    gc = {c["id"]: c for c in gd["cells"] if c.get("kind") == "deviation"}
    d = [(c["id"], c["mdd"], gc[c["id"]].get("mdd")) for c in mine["cells"] if c["id"] in gc and c.get("mdd") is not None and gc[c["id"]].get("mdd") is not None]
    diff = np.array([abs(a - b) for _, a, b in d])
    res = dict(n=len(d), max_abs_mdd_diff=float(diff.max()), mean_abs=float(diff.mean()), worst=d[int(np.argmax(diff))])
    out_path(RESULTS / "float_card_vs_gazedeploy.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("predict", "card", "compare", "check-float"))
    ap.add_argument("--tag")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--base", default="float")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--all-rows", action="store_true", help="card: keep the calibration rows (check against gaze-deploy only)")
    a = ap.parse_args()
    if a.stage == "predict":
        predict(a.tag, a.a, a.b, a.onnx, a.workers)
    elif a.stage == "card":
        card(a.tag, a.all_rows)
    elif a.stage == "compare":
        compare(a.tag, a.base)
    else:
        check_float_card()


if __name__ == "__main__":
    main()
