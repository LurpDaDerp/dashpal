"""Vela estimates for the FC arm graphs (Vela 5.2, ethos-u55-64, tools/models/gaze/vela/we2.ini = Himax himax_vela.ini plus an
SRAM-only memory mode used as a lower bound).

The graph is the FC trunk only: [392 features, 9 head numbers] -> h -> ReLU -> h -> ReLU -> 3, full-integer int8 (weights and
activations, int8 in / out). The 392 features are computed in C today (dpv_gz_features); the 9 head numbers (Rn(ray) head_R) and
the output normalisation (and for arm c, g = R e) are a few multiply-adds in C, as dpv_gz_post does now: no graph operator.
Weights are random (Vela time depends on shapes only), representative data from N(0, 1) inputs (the features are standardised).

Run with .venv-models: PYTHONPATH=$WT $WT/.venv-models/bin/python -B -m tools.gaze_eval.arms.vela
Writes build_models/gaze/arms/vela/<tag>/ and tools/models/gaze/results/a3/vela.json. Label: "Vela estimate".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "tools/models"))
OUT = WT / "build_models/gaze/arms/vela"
RES = WT / "tools/models/gaze/results/a3/vela.json"
INI = WT / "tools/models/gaze/vela/we2.ini"
SIZES = (128, 256, 512)
N_IN = 392 + 9


def export(hidden, path, layers=2, n_in=N_IN, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    x = inp = tf.keras.Input((n_in,), batch_size=1)
    for _ in range(layers):
        x = tf.keras.layers.Dense(hidden, activation="relu")(x)
    out = tf.keras.layers.Dense(3)(x)
    m = tf.keras.Model(inp, out)
    rng = np.random.default_rng(seed)

    def rep():
        for _ in range(200):
            yield [rng.normal(size=(1, n_in)).astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(conv.convert())
    return int(m.count_params())


def export_hybrid(path, seed=0):
    """Arm (d) graph (arm_d.Hybrid): landmark body 401 -> 96 -> 96 -> head 3; one eye CNN (conv 3x3 stride 2: 12, 24, 48, 48,
    ReLU, 3 x 4 average pool, linear 3) applied to the right patch and to the mirrored left patch (shared weights); gate
    [96 + 2 x 48] -> 32 -> 1. Output (1, 10) = [g_lm, g_n right, g_n left, gate logit]; mirroring, R_n rotations and the blend
    are C (no graph operator)."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    x = tf.keras.Input((N_IN,), batch_size=1, name="a_lm")          # names sort in input order (the converter sorts them)
    pr = tf.keras.Input((36, 60, 1), batch_size=1, name="b_eye_r")
    pl = tf.keras.Input((36, 60, 1), batch_size=1, name="c_eye_l")
    h = L.Dense(96, activation="relu")(L.Dense(96, activation="relu")(x))
    convs = [L.Conv2D(c, 3, 2, padding="same", activation="relu") for c in (12, 24, 48, 48)]
    pool, ehead = L.AveragePooling2D((3, 4)), L.Dense(3)

    def eye(p):
        for c in convs:
            p = c(p)
        z = L.Flatten()(pool(p))
        return z, ehead(L.Concatenate()([z, h]))
    zr, gr = eye(pr)
    zl, gl = eye(pl)
    gate = L.Dense(1)(L.Dense(32, activation="relu")(L.Concatenate()([h, zr, zl])))
    out = L.Concatenate()([L.Dense(3)(h), gr, gl, gate])
    m = tf.keras.Model([x, pr, pl], out)
    rng = np.random.default_rng(seed)

    def rep():
        for _ in range(100):
            yield {"a_lm": rng.normal(size=(1, N_IN)).astype(np.float32),
                   "b_eye_r": rng.uniform(-0.5, 0.5, (1, 36, 60, 1)).astype(np.float32),
                   "c_eye_l": rng.uniform(-0.5, 0.5, (1, 36, 60, 1)).astype(np.float32)}
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(conv.convert())
    return int(m.count_params())


def main(only=None):
    import vela_run as V
    V.C.VELA_INI = INI
    res = json.loads(RES.read_text()) if (only and RES.exists()) else dict(
        what="Vela 5.2 estimates of the arm graphs (random weights; time depends on shapes only)", label="Vela estimate",
        ini=str(INI.relative_to(WT)), accelerator=V.ACCEL, graphs={})
    for h in only or ((0,) + SIZES + ("hybrid",)):
        tag = "hybrid" if h == "hybrid" else (f"fc{h}" if h else "linear")   # linear = the ridge arms (one 402 -> 3 layer)
        tfl = OUT / tag / f"{tag}.tflite"
        params = export_hybrid(tfl) if h == "hybrid" else export(h, tfl, layers=2 if h else 0)
        r = {"params": params, "int8_weight_bytes_approx": params}
        for mode, extra in (("flash", ""), ("sram_only", "--memory-mode WE2_Sram_Only")):
            s = V.vela(tfl, f"{tag}_{mode}", extra=extra.replace("--memory-mode WE2_Sram_Only", ""), outroot=OUT) if mode == "flash" else None
            if mode == "sram_only":
                import shlex
                import subprocess
                o = OUT / f"{tag}_{mode}"
                o.mkdir(parents=True, exist_ok=True)
                cmd = [str(V.C.VELA), str(tfl), "--accelerator-config", V.ACCEL, "--config", str(INI), "--system-config", V.SYSCFG,
                       "--memory-mode", "WE2_Sram_Only", "--optimise", "Performance", "--verbose-performance",
                       "--show-cpu-operations", "--output-dir", str(o)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                (o / "vela_stdout.txt").write_text(p.stdout + p.stderr)
                s = V.summarise(o, tfl.stem, p.stdout)
                s["rc"] = p.returncode
                s["command"] = " ".join(shlex.quote(c) for c in cmd)
            r[mode] = {k: s.get(k) for k in ("time_ms", "sram_kib", "flash_kib", "npu_ops", "cpu_ops", "cycles_by_op", "rc")}
        res["graphs"][tag] = r
        print(tag, params, {m: (r[m]["time_ms"], r[m]["cpu_ops"], r[m]["flash_kib"], r[m]["sram_kib"]) for m in ("flash", "sram_only")},
              flush=True)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
