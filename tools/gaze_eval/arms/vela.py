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


def main():
    import vela_run as V
    V.C.VELA_INI = INI
    res = dict(what="Vela 5.2 estimates of the FC arm graphs (random weights; time depends on shapes only)", label="Vela estimate",
               ini=str(INI.relative_to(WT)), accelerator=V.ACCEL, graphs={})
    for h in (0,) + SIZES:
        tag = f"fc{h}" if h else "linear"          # linear = the ridge arms (one 402 -> 3 layer)
        tfl = OUT / tag / f"{tag}.tflite"
        params = export(h, tfl, layers=2 if h else 0)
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
