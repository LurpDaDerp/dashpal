#!/usr/bin/env python3
"""F4a: train the slim eye network (E64m / E64s of size_eye.py) on build_data.py crops, then quantise and screen.

Model: size_eye.CANDS architecture with BatchNorm after each conv while training (folded into the convs by the TFLite
converter, so the exported graph has exactly the sized operators). Input grey 64 x 64 in 0..1; output 21 points x 2 in crop
units. Loss: mean L1 point error divided by the true eye width in crop units (|t[0] - t[8]|), i.e. in eye widths.
Augmentation per batch: brightness / contrast +-25 %, gamma 0.7-1.4, Gaussian noise 0-4 grey levels.

Screens on the validation crops (build_data.py val: protocol-scale device renders of the validation subjects, labels from the
float FaceLandmarker on the dataset image), errors in true eye widths, median / p95 per point group:
  student placed by the shipped 256 model's device-path landmarks (x_dev), by the R192-like jitter (x_jit), by the labels
  (x_lab); the shipped 256 model's own device-path points (s_dev, the number to beat); float, int8 and i8h16 (host LiteRT);
  open / closed agreement with the labels (EAR = (|p385-p380| + |p387-p373|) / (2 |p263-p362|) < 0.2, the engine's prior band).

    XLA_FLAGS=--xla_gpu_cuda_data_dir=<dir with nvvm/libdevice/libdevice.10.bc> flock <gpu.lock> .venv-models/bin/python -B tools/models/eye/train_eye.py --name E64m --epochs 60 --out build_models/eye/train
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT / "tools" / "models"))
import common as C  # noqa: E402
import quant as Q  # noqa: E402
import size_eye as S  # noqa: E402

GROUPS = {"iris_centre": [16], "iris_edge": [17, 18, 19, 20], "upper_lid": list(range(9, 16)), "lower_lid": list(range(1, 8)),
          "corners": [0, 8]}
EAR_CLOSED = 0.2


def model(name: str, bn: bool = True, batch: int | None = None):
    import tensorflow as tf
    K = tf.keras.layers
    px, ch, nb = S.CANDS[name]

    def conv(x, c, k, s, act):
        x = K.Conv2D(c, k, s, "same", use_bias=not bn)(x)
        if bn:
            x = K.BatchNormalization()(x)
        return K.ReLU()(x) if act else x

    def dw(x, s):
        x = K.DepthwiseConv2D(3, s, "same", use_bias=not bn)(x)
        return K.BatchNormalization()(x) if bn else x

    x_in = K.Input((px, px, 1), batch_size=batch, name="eye")   # batch 1 for export: no dynamic-shape ops
    x = conv(x_in, ch[0], 3, 2, True)
    for st, (c, n) in enumerate(zip(ch, nb)):
        if st > 0:
            x = conv(dw(x, 2), c, 1, 1, True)
        for _ in range(n):
            y = conv(dw(x, 1), c, 1, 1, False)
            x = K.ReLU()(K.Add()([x, y]))
    x = K.Conv2D(S.N_OUT, px // 16, 1, "valid")(x)
    x = K.Reshape((S.N_OUT,), name="points")(x)
    return tf.keras.Model(x_in, x)


def ew(t):
    return np.linalg.norm(t[:, 0] - t[:, 8], axis=-1)


def errors(pred, t):
    """Per point error in true eye widths: N x 21."""
    p = pred.reshape(-1, 21, 2)
    return np.linalg.norm(p - t, axis=-1) / ew(t)[:, None]


def ear(p):
    p = p.reshape(-1, 21, 2)
    return (np.linalg.norm(p[:, 13] - p[:, 5], axis=-1) + np.linalg.norm(p[:, 11] - p[:, 3], axis=-1)) / (2 * ew(p))


def summarise(e, sets):
    out = {}
    for g, ix in GROUPS.items():
        v = e[:, ix]
        out[g] = {"median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4),
                  "per_set_median": {s: round(float(np.median(v[sets == s])), 4) for s in np.unique(sets)}}
    return out


def closure(pred, t):
    a, b = ear(pred) < EAR_CLOSED, ear(t) < EAR_CLOSED
    return {"agree": round(float(np.mean(a == b)), 4), "label_closed": int(b.sum()), "pred_closed": int(a.sum()),
            "both_closed": int((a & b).sum()), "n": int(len(a))}


def run_tflite(path: Path, x: np.ndarray) -> np.ndarray:
    it = C.interpreter(path)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for xi in x:
        it.set_tensor(di["index"], C.quantize_input(xi[None, :, :, None].astype(np.float32) / 255.0, di))
        it.invoke()
        out.append(C.dequant(it.get_tensor(do["index"]), do).reshape(-1))
    return np.array(out)


def fold_filter(z: dict, folds_json: str, k: int) -> dict:
    """Drop every training row of a subject in fold k ("set:subject" keys of the folds file)."""
    fold = json.loads(Path(folds_json).read_text())["subject_fold"]
    out = {kk: v for kk, v in fold.items() if v == k}
    keep = ~np.isin(z["sub"], list(out))
    assert keep.sum() < len(keep), f"fold {k} removes no training row"
    return {kk: v[keep] for kk, v in z.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="E64m", choices=list(S.CANDS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--train", default=str(WT / "build_models/eye/data/train.npz"))
    ap.add_argument("--val", default=str(WT / "build_models/eye/data/val.npz"))
    ap.add_argument("--out", default=str(WT / "build_models/eye/train"))
    ap.add_argument("--folds", help="cross-fit: folds json (rt3_eyenet_cf.py folds); train without the subjects of --fold")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--export-only", action="store_true", help="reload <out>/<name>/model.weights.h5 (or model.keras), skip training")
    a = ap.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(20261205)
    out = Path(a.out).resolve() / a.name
    out.mkdir(parents=True, exist_ok=True)

    z = dict(np.load(a.train))
    if a.folds:
        z = fold_filter(z, a.folds, a.fold)
    x, t = z["x"], z["t"].reshape(len(z["t"]), -1).astype(np.float32)
    wr = np.linalg.norm(z["t"][:, 0] - z["t"][:, 8], axis=-1).astype(np.float32)
    print("train", x.shape, "subjects", len(np.unique(z["sub"])), "fold", a.fold, flush=True)
    v = np.load(a.val)
    sets = np.array([s.split(":")[0] for s in v["sub"]])

    def aug(xb, tb, wb):
        xb = tf.cast(xb, tf.float32)[..., None] / 255.0
        bs = tf.shape(xb)[0]
        g = tf.exp(tf.random.uniform([bs, 1, 1, 1], np.log(0.7), np.log(1.4)))
        xb = tf.pow(tf.clip_by_value(xb, 1e-4, 1.0), g)
        m = tf.reduce_mean(xb, [1, 2, 3], keepdims=True)
        xb = (xb - m) * tf.random.uniform([bs, 1, 1, 1], 0.75, 1.25) + m * tf.random.uniform([bs, 1, 1, 1], 0.75, 1.25)
        xb = xb + tf.random.normal(tf.shape(xb)) * tf.random.uniform([bs, 1, 1, 1], 0, 4.0 / 255.0)
        return tf.clip_by_value(xb, 0.0, 1.0), tb, wb

    ds = (tf.data.Dataset.from_tensor_slices((x, t, wr)).shuffle(len(x), seed=1, reshuffle_each_iteration=True)
          .batch(a.batch, drop_remainder=True).map(aug, num_parallel_calls=tf.data.AUTOTUNE).prefetch(4))
    m = model(a.name)
    steps = a.epochs * (len(x) // a.batch)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(a.lr, steps, alpha=0.02))

    @tf.function
    def step(xb, tb, wb):
        with tf.GradientTape() as tape:
            p = m(xb, training=True)
            d = tf.reshape(p - tb, [-1, 21, 2])
            loss = tf.reduce_mean(tf.norm(d + 1e-9, axis=-1) / wb[:, None])
        opt.apply_gradients(zip(tape.gradient(loss, m.trainable_variables), m.trainable_variables))
        return loss

    @tf.function(jit_compile=False)   # Keras predict() jit-compiles on the GPU, and this PC's ptxas (CUDA 12.0) fails there
    def fwd(xb):
        return m(xb, training=False)

    def predict(xs):
        xs = xs[..., None].astype(np.float32) / 255.0
        return np.concatenate([fwd(xs[i:i + 512]).numpy() for i in range(0, len(xs), 512)])

    log = []
    t0 = time.time()
    if a.export_only:
        wf = out / "model.weights.h5"
        m.load_weights(wf if wf.exists() else out / "model.keras")
        a.epochs = 0
        lf = out / "train_log.json"
        log = json.loads(lf.read_text()) if lf.exists() else []
    for ep in range(a.epochs):
        ls = [float(step(xb, tb, wb)) for xb, tb, wb in ds]
        if ep % 5 == 4 or ep == a.epochs - 1:
            e = errors(predict(v["x_dev"]), v["t_dev"])
            r = {"epoch": ep + 1, "train_loss": round(float(np.mean(ls)), 4), "val_dev_iris_c_median": round(float(np.median(e[:, 16])), 4),
                 "val_dev_all_median": round(float(np.median(e)), 4), "t_s": round(time.time() - t0)}
            log.append(r)
            print(r, flush=True)
    if not a.export_only:
        m.save(out / "model.keras")
        m.save_weights(out / "model.weights.h5")
        C.write_json(out / "train_log.json", log)

    # export: float TFLite (BN folded), int8 and i8h16 with tools/models/quant.py, calibrated on 256 training crops
    fp = out / f"{a.name}_f32.tflite"
    m1 = model(a.name, batch=1)
    m1.set_weights(m.get_weights())
    fp.write_bytes(tf.lite.TFLiteConverter.from_keras_model(m1).convert())
    rng = np.random.default_rng(5)
    cal = x[rng.choice(len(x), 256, replace=False)][..., None].astype(np.float32) / 255.0
    st = Q.calibrate(fp, cal, sample=1024)
    heads = Q.head_ops_of(fp)
    q8, q16 = out / f"{a.name}_int8.tflite", out / f"{a.name}_i8h16.tflite"
    Q.quantize(fp, q8, st, mode="minmax", int16_ops=set(), head_ops=set())
    Q.quantize(fp, q16, st, mode="minmax", int16_ops=set(), head_ops=heads)

    rep = {"name": a.name, "train_rows": int(len(x)), "train_subjects": int(len(np.unique(z["sub"]))), "fold": a.fold, "train_subject_list": sorted(map(str, np.unique(z["sub"]))), "epochs": (log[-1]["epoch"] if log else a.epochs), "log": log,
           "macs": S.macs(fp), "params": S.params(fp), "val_n_eyes": int(len(v["t_lab"])),
           "val_iod_median_per_set": {s: round(float(np.median(v["iod"][sets == s])), 1) for s in np.unique(sets)}}
    rep["shipped256_device"] = summarise(errors(v["s_dev"].reshape(len(v["s_dev"]), -1), v["t_lab"]), sets)
    rep["shipped256_closure"] = closure(v["s_dev"], v["t_lab"])
    for tag, f in (("float", None), ("int8", q8), ("i8h16", q16)):
        for place in ("dev", "jit", "lab"):
            xs, ts = v[f"x_{place}"], v[f"t_{place}"]
            p = predict(xs) if f is None else run_tflite(f, xs)
            rep[f"student_{tag}_{place}"] = summarise(errors(p, ts), sets)
            if place == "dev":
                rep[f"student_{tag}_closure"] = closure(p.reshape(-1, 21, 2), ts)
    vela = {}
    for q in (q8, q16):
        vela[q.stem] = S.run_vela(q)
    rep["vela"] = {k: {mm: {kk: vv.get(kk) for kk in ("time_ms", "arena_bytes", "vela_bytes")} for mm, vv in d.items()} for k, d in vela.items()}
    C.write_json(out / "screens.json", rep)
    for k in ("shipped256_device", "student_float_dev", "student_int8_dev", "student_i8h16_dev", "student_i8h16_jit", "student_i8h16_lab"):
        print(k, {g: (r["median"], r["p95"]) for g, r in rep[k].items()})
    print("closure shipped", rep["shipped256_closure"], "student i8h16", rep["student_i8h16_closure"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
