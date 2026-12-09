"""T10: the WE2 gaze stage on the host (firmware/we2/app/dashpal_vision/dpv_gaze.c, gaze_runner.c) and the stage timing.

- Golden vectors (firmware/we2/models/gaze_golden.json, tools/models/gaze/gz_golden.py): the C side is bit-exact with
  tools/models/gaze/cside.py at every stage (features, gathers, int16 inputs, dequantised outputs, rot6d, R input, post);
  ray_to_cam (float32 C against float64 numpy) within 1e-6.
- The whole stage with the graphs run by LiteRT (the pre-Vela int16 graphs, reference kernels): with .venv-models'
  ai-edge-litert 2.3.0 (the release that wrote the golden file, run in a subprocess by tests/litert_graph_server.py) every
  stage equals the golden file bit for bit, graph outputs included; with this venv's 2.4.0 (int16 kernels a few output steps
  apart, T2 open issue 8) the graph inputs and the C post-processing of whatever the graphs returned stay bit-exact
  (information only).
- Validity rules a-d, FRAME bits 1 and 10, the adaptive rate (15 fps budget, the engine's gaze-hold bound, the no-gain guard
  and its hold), the per-stage timing and its LOG line (JPEG stage included), the frame release order of both memory plans
  and the landmark outputs read before the a16w8 release, HELLO / HEALTH gaze flags, and the TFLM memory plan measured on
  the host (build_we2app/tflm_plan) against the persistent reserves and arena limits of dpv_config.h.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes as C  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests.we2app_lib import (GZ_RATE_AUTO, GZ_RATE_EVERY, GZ_WHY, NET_DET, NET_GAZE_A, NET_GAZE_B, NET_LMK, T_F32,  # noqa: E402
                              T_I16, Sim, load)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "firmware" / "we2" / "models"
GAZE_DIR = ROOT / "tools" / "models" / "gaze"
sys.path.insert(0, str(GAZE_DIR))
import cside  # noqa: E402

F32 = np.float32
W, H = 640, 480


def fp(a):
    return a.ctypes.data_as(C.POINTER(C.c_float))


@pytest.fixture(scope="module")
def golden():
    return json.loads((MODELS / "gaze_golden.json").read_text())


@pytest.fixture(scope="module")
def manifest():
    return json.loads((MODELS / "gaze_manifest.json").read_text())


def c_features(lib, lm, w, h):
    feat = np.zeros((98, 4), F32)
    rc = lib.dpvh_gz_features(fp(np.ascontiguousarray(lm, F32)), w, h, fp(feat))
    return rc, feat


def test_token_tables_match_the_manifest(manifest):
    lib = load()
    v = (C.c_int32 * 138)()
    lib.dpvh_gz_tables(v)
    assert list(v)[:98] == manifest["cside"]["token_landmarks"]
    assert list(v)[98:] == manifest["cside"]["gather"]["head_tokens"]
    assert manifest["cside"]["gather"]["eye_tokens"] == list(range(62))
    assert cside.FEATURE_LIMIT == 8.0 and cside.S_MIN_PX == 10.0 and cside.W_MIN_PX == 1.0 and cside.VEC_MIN == 1e-6


def test_golden_c_side_bit_exact(golden, manifest):
    """Every C stage against the golden file (itself written by cside.py): equality of float32 / int16 values."""
    lib = load()
    ga, gb = manifest["graphs"]["A"], manifest["graphs"]["B"]
    sa_in, sa_out = ga["inputs"][0]["scale"], ga["outputs"][0]["scale"]
    sb_tok = [d for d in gb["inputs"] if d["shape"] == [62, 4]][0]["scale"]
    sb_R = [d for d in gb["inputs"] if d["shape"] == [1, 9]][0]["scale"]
    sb_out = gb["outputs"][0]["scale"]
    kinds = {"valid": 0, "rule_a": 0, "rule_b": 0}
    worst_cam = 0.0
    for f in golden["frames"]:
        lm = np.array(f["landmarks"], F32)
        rc, feat = c_features(lib, lm, f["width"], f["height"])
        if not f["valid"]["landmarks_ok"]:
            assert rc == 0
            kinds["rule_a"] += 1
            continue
        assert np.array_equal(feat, np.array(f["features"], F32))                     # bit-exact features
        if not f["valid"]["inputs_in_range"]:
            assert rc == 1
            kinds["rule_b"] += 1
            continue
        assert rc == 2
        kinds["valid"] += 1
        head, eye = np.zeros((40, 2), F32), np.zeros((62, 4), F32)
        lib.dpvh_gz_gather(fp(feat), fp(head), fp(eye))
        assert np.array_equal(head, np.array(f["head_tokens"], F32)) and np.array_equal(eye, np.array(f["eye_tokens"], F32))

        def q16(x, scale):
            out = np.zeros(x.size, np.int16)
            lib.dpvh_gz_quantize16(fp(np.ascontiguousarray(x, F32).reshape(-1)), x.size, scale, 0,
                                   out.ctypes.data_as(C.POINTER(C.c_int16)))
            return out
        assert np.array_equal(q16(head, sa_in), np.array(f["graph_a_input_q"]).reshape(-1))
        assert np.array_equal(q16(eye, sb_tok), np.array(f["graph_b_input_tokens_q"]).reshape(-1))
        a6 = np.array([lib.dpvh_gz_dequant16(int(q), sa_out, 0) for q in np.array(f["graph_a_output_q"]).reshape(-1)], F32)
        assert np.array_equal(a6, np.array(f["a6"], F32))
        R = np.zeros(9, F32)
        assert lib.dpvh_gz_rot6d(fp(a6), fp(R)) == int(f["valid"]["rot6d_ok"])
        assert np.array_equal(R.reshape(3, 3), np.array(f["R"], F32))
        assert np.array_equal(q16(R, sb_R), np.array(f["graph_b_input_R_q"]).reshape(-1))
        e3 = np.array([lib.dpvh_gz_dequant16(int(q), sb_out, 0) for q in np.array(f["graph_b_output_q"]).reshape(-1)], F32)
        assert np.array_equal(e3, np.array(f["e3"], F32))
        e, g = np.zeros(3, F32), np.zeros(3, F32)
        assert lib.dpvh_gz_post(fp(R), fp(e3), fp(e), fp(g)) == int(f["valid"]["post_ok"])
        assert np.array_equal(e, np.array(f["e"], F32)) and np.array_equal(g, np.array(f["g_ray"], F32))
        cam = np.zeros(3, F32)
        lib.dpvh_ray_to_cam(fp(g), fp(np.array(f["ray"], F32)), fp(cam))
        worst_cam = max(worst_cam, float(np.abs(cam - np.array(f["g_cam"])).max()))
    print({"golden_kinds": kinds, "ray_to_cam_max_abs_diff": worst_cam})
    assert kinds == {"valid": 9, "rule_a": 1, "rule_b": 1}
    assert worst_cam < 1e-6


def test_quantisation_is_roundf_and_matches_cside():
    """roundf (half away from zero) equals cside.quantize's sign(v) floor(|v| + 0.5) on every float32 except
    |v| = 0.5 - 2^-25, where float32 |v| + 0.5 rounds up to 1.0 (documented in dpv_gaze.h)."""
    lib = load()
    rng = np.random.default_rng(3)
    s = F32(8.0 / 32767.0)
    x = np.concatenate([rng.uniform(-9, 9, 200000), (np.arange(-40, 40) + 0.5) * s, [np.nan, np.inf, -np.inf, 0.0]]).astype(F32)
    q = np.zeros(x.size, np.int16)
    lib.dpvh_gz_quantize16(fp(x), x.size, float(s), 0, q.ctypes.data_as(C.POINTER(C.c_int16)))
    ref = cside.quantize(np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=-1e9), s, 0, np.int16)
    assert np.array_equal(q, ref)
    edge = np.array([F32(0.5) - F32(2.0 ** -25)], F32)              # x / 1.0 = 0.49999997
    out = np.zeros(1, np.int16)
    lib.dpvh_gz_quantize16(fp(edge), 1, 1.0, 0, out.ctypes.data_as(C.POINTER(C.c_int16)))
    assert out[0] == 0 and cside.quantize(edge, 1.0, 0, np.int16)[0] == 1


def test_mpgraph_token_builder_is_not_bit_identical(golden):
    """The task allowed reusing mpgraph's token builder if equivalent. It is mathematically the same but computes in a
    different order, so it is not bit-identical with cside.py; dpv_gaze.c has its own builder. Measured here."""
    lib = load()
    diffs, rel, ulp_frames, qdiff, qmax, n = [], [], 0, 0, 0, 0
    rng = np.random.default_rng(7)
    frames = [np.array(f["landmarks"], F32) for f in golden["frames"] if f["valid"]["landmarks_ok"]]
    for base in frames:
        for k in range(20):
            lm = base.copy()
            if k:
                lm[:, :2] += rng.normal(0, 0.002, (478, 2)).astype(F32)
            rc, feat = c_features(lib, lm, W, H)
            if rc == 0:
                continue
            tok = np.zeros((98, 4), F32)
            assert lib.dpvh_mpg_tokens(fp(lm), W, H, fp(tok)) == 0
            assert np.array_equal(feat, cside.features_from_landmarks(lm, W, H))   # ours: bit-exact with cside
            d = np.abs(tok - feat)
            diffs.append(float(d.max()))
            rel.append(float((d / np.maximum(1.0, np.abs(feat))).max()))
            ulp_frames += int((d > 0).any())
            s = F32(8.0 / 32767.0)
            dq = np.abs(cside.quantize(tok, s, 0, np.int16).astype(int) - cside.quantize(feat, s, 0, np.int16).astype(int))
            qdiff += int((dq > 0).sum())
            qmax = max(qmax, int(dq.max()))
            n += 1
    print({"frames": n, "frames_with_any_difference": ulp_frames, "max_abs_diff": max(diffs), "max_rel_diff": max(rel),
           "int16_input_values_differing": qdiff, "of": n * 392, "max_int16_steps": qmax})
    assert max(rel) < 1e-4                                           # the same features up to float32 rounding
    assert ulp_frames > 0 and qdiff > 0                              # but not bit-identical: hence the own builder


class LiteGaze:
    """The pre-Vela int16 gaze graphs run by LiteRT (reference kernels), wired as nets 2 and 3 of the harness."""

    def __init__(self, sim: Sim, cpu_us=(0, 0), server: "LiteRTServer | None" = None):
        """server: run the graphs in that LiteRT subprocess (another release) instead of this venv's interpreter."""
        self.seen_a, self.seen_b, self.out_a, self.out_b = [], [], [], []
        self.delay_ms = (0.0, 0.0)
        self.sim = sim

        def desc(d):
            return dict(array=np.zeros(d["shape"], np.int16), type=T_I16, scale=d["scale"], zp=d["zp"], name=d["name"])
        if server is None:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType
            its = []
            for name in ("gaze_A_head.tflite", "gaze_B_eye.tflite"):
                it = Interpreter(model_path=str(MODELS / name),
                                 experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
                it.allocate_tensors()
                its.append(it)
            self.ia, self.ib = its

            def info(d):
                sc, zp = d["quantization"]
                return dict(shape=d["shape"], scale=sc, zp=zp, name=d["name"])
            io = [([info(d) for d in it.get_input_details()], [info(d) for d in it.get_output_details()]) for it in its]

            def invoke(k, arrays):
                it = its[k]
                for x, d in zip(arrays, it.get_input_details()):
                    it.set_tensor(d["index"], x)
                it.invoke()
                return [it.get_tensor(d["index"]) for d in it.get_output_details()]
        else:
            io = [(g["inputs"], g["outputs"]) for g in server.graphs]

            def invoke(k, arrays):
                return server.run(k, arrays)
        self.a_in = [desc(d) for d in io[0][0]]
        self.a_out = [desc(d) for d in io[0][1]]
        self.b_in = [desc(d) for d in io[1][0]]
        self.b_out = [desc(d) for d in io[1][1]]

        def run(ins, outs, seen, got, k):
            def f():
                seen.append([i["array"].copy() for i in ins])
                for o, y in zip(outs, invoke(k, [i["array"] for i in ins])):
                    o["array"][...] = np.asarray(y).reshape(o["array"].shape)
                got.append(outs[0]["array"].copy())
                if self.delay_ms[k]:
                    self.sim.advance(self.delay_ms[k])
                return 0
            return f
        sim.set_net(NET_GAZE_A, self.a_in, self.a_out, run(self.a_in, self.a_out, self.seen_a, self.out_a, 0))
        sim.set_net(NET_GAZE_B, self.b_in, self.b_out, run(self.b_in, self.b_out, self.seen_b, self.out_b, 1))
        sim.lib.dpvh_net_cpu_us(NET_GAZE_A, cpu_us[0])
        sim.lib.dpvh_net_cpu_us(NET_GAZE_B, cpu_us[1])


MODELS_PY = ROOT / ".venv-models" / "bin" / "python"   # ai-edge-litert 2.3.0, the release that wrote gaze_golden.json


class LiteRTServer:
    """The gaze graphs run by .venv-models' LiteRT in a subprocess (tests/litert_graph_server.py)."""

    def __init__(self):
        self.p = subprocess.Popen([str(MODELS_PY), "-I", str(ROOT / "tests" / "litert_graph_server.py"),
                                   str(MODELS / "gaze_A_head.tflite"), str(MODELS / "gaze_B_eye.tflite")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        hello = json.loads(self.p.stdout.readline())
        self.version, self.graphs = hello["version"], hello["graphs"]

    def run(self, k, arrays):
        self.p.stdin.write(json.dumps(dict(g=k, **{"in": [np.asarray(a).reshape(-1).astype(int).tolist() for a in arrays]})) + "\n")
        self.p.stdin.flush()
        return [np.array(y) for y in json.loads(self.p.stdout.readline())["out"]]

    def close(self):
        self.p.stdin.write("\n")
        self.p.stdin.flush()
        self.p.wait(timeout=30)


def gaze_run(sim, lm, w, h, ray):
    out = (C.c_uint32 * 3)()
    g = np.zeros(3, F32)
    rc = sim.lib.dpvh_gaze_run(fp(np.ascontiguousarray(lm, F32)), w, h, fp(np.asarray(ray, F32)), out, fp(g))
    return rc, dict(ran=out[0], valid=out[1], why=GZ_WHY[out[2]]), g


def last_intermediates(sim):
    feat, a6, R, e3, e, g = (np.zeros(n, F32) for n in (392, 6, 9, 3, 3, 3))
    sim.lib.dpvh_gaze_last(fp(feat), fp(a6), fp(R), fp(e3), fp(e), fp(g))
    return dict(feat=feat.reshape(98, 4), a6=a6, R=R.reshape(3, 3), e3=e3, e=e, g_ray=g)


def whole_stage_golden(golden, lg, s, exact):
    """gaze_runner_run on every golden frame with the graphs of lg. exact: the graph outputs must equal the golden ones and
    every stage after them must equal the golden's own values (graph B then sees exactly the golden inputs too)."""
    steps_a, steps_b, worst_deg, worst_cam, n_valid = 0, 0, 0.0, 0.0, 0
    for f in golden["frames"]:
        lm = np.array(f["landmarks"], F32)
        ray = f.get("ray", [0.0, 0.0, 1.0])
        na = len(lg.seen_a)
        rc, r, g = gaze_run(s, lm, f["width"], f["height"], ray)
        assert rc == 0
        if not f["valid"]["landmarks_ok"]:
            assert r == dict(ran=0, valid=0, why="rule_a") and len(lg.seen_a) == na and np.isnan(g).all()
            continue
        if not f["valid"]["inputs_in_range"]:
            assert r == dict(ran=0, valid=0, why="rule_b") and len(lg.seen_a) == na and np.isnan(g).all()
            continue
        assert r["ran"] == 1 and r["valid"] == 1 and r["why"] == "ok"
        n_valid += 1
        # graph inputs written by the C stage: bit-exact
        assert np.array_equal(lg.seen_a[-1][0].reshape(-1), np.array(f["graph_a_input_q"]).reshape(-1))
        tok_i = [i for i, d in enumerate(lg.b_in) if list(d["array"].shape) == [62, 4]][0]
        R_i = 1 - tok_i
        assert np.array_equal(lg.seen_b[-1][tok_i].reshape(-1), np.array(f["graph_b_input_tokens_q"]).reshape(-1))
        oa, ob = lg.out_a[-1].reshape(-1).astype(int), lg.out_b[-1].reshape(-1).astype(int)
        steps_a = max(steps_a, int(np.abs(oa - np.array(f["graph_a_output_q"]).reshape(-1)).max()))
        steps_b = max(steps_b, int(np.abs(ob - np.array(f["graph_b_output_q"]).reshape(-1)).max()))
        # C post-processing of what the graphs returned: bit-exact with cside.py on the same outputs
        it = last_intermediates(s)
        a6 = cside.dequantize(oa, lg.a_out[0]["scale"], 0).reshape(6)
        Rr = cside.rot6d(a6)
        assert np.array_equal(it["a6"], a6) and np.array_equal(it["R"], Rr)
        assert np.array_equal(lg.seen_b[-1][R_i].reshape(-1), cside.quantize(Rr.reshape(9), lg.b_in[R_i]["scale"], 0, np.int16))
        e3 = cside.dequantize(ob, lg.b_out[0]["scale"], 0).reshape(3)
        e, gr = cside.post(Rr, e3)
        assert np.array_equal(it["e3"], e3) and np.array_equal(it["e"], e) and np.array_equal(it["g_ray"], gr)
        ref_cam = cside.ray_to_cam(gr, np.array(ray))
        assert np.abs(g - ref_cam).max() < 1e-6
        if exact:   # every stage equal to the golden file's own values
            assert np.array_equal(oa, np.array(f["graph_a_output_q"]).reshape(-1))
            assert np.array_equal(lg.seen_b[-1][R_i].reshape(-1), np.array(f["graph_b_input_R_q"]).reshape(-1))
            assert np.array_equal(ob, np.array(f["graph_b_output_q"]).reshape(-1))
            for k in ("a6", "R", "e3", "e", "g_ray"):
                assert np.array_equal(it[k], np.array(f[k], F32)), k
            worst_cam = max(worst_cam, float(np.abs(g - np.array(f["g_cam"])).max()))
        worst_deg = max(worst_deg, math.degrees(math.acos(min(1.0, float(np.dot(g, f["g_cam"]) / np.linalg.norm(g))))))
    return dict(valid_frames=n_valid, graph_a_max_steps_vs_golden=steps_a, graph_b_max_steps_vs_golden=steps_b,
                gaze_max_deg_vs_golden=worst_deg, gaze_cam_max_abs_vs_golden=worst_cam)


@pytest.mark.skipif(not MODELS_PY.exists(), reason=".venv-models (ai-edge-litert 2.3.0) not available")
def test_golden_whole_stage_bit_exact_with_litert_2_3(golden):
    """gaze_runner_run on the golden landmarks and camera ray, graphs run by .venv-models' ai-edge-litert 2.3.0 (the release
    that wrote the golden file) in a subprocess: graph inputs, graph outputs, a6, R and its int16 input, e3, e and g_ray all
    equal the golden values bit for bit; the camera gaze (float32 ray_to_cam against the golden's float64) within 1e-6."""
    srv = LiteRTServer()
    try:
        assert srv.version == "2.3.0"
        s = Sim()
        lg = LiteGaze(s, server=srv)
        assert s.gaze_init() == 1
        s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
        r = whole_stage_golden(golden, lg, s, exact=True)
    finally:
        srv.close()
    print(r)
    assert r["valid_frames"] == 9
    assert r["graph_a_max_steps_vs_golden"] == 0 and r["graph_b_max_steps_vs_golden"] == 0
    assert r["gaze_cam_max_abs_vs_golden"] < 1e-6


def test_golden_whole_stage_with_litert_2_4_information(golden):
    """Information only: the same run with this venv's ai-edge-litert 2.4.0, whose int16 kernels differ from 2.3.0 by a few
    output steps (T2 open issue 8). The C stage around the graphs stays bit-exact on whatever the graphs return."""
    s = Sim()
    lg = LiteGaze(s)
    assert s.gaze_init() == 1
    s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
    r = whole_stage_golden(golden, lg, s, exact=False)
    print(r)
    assert r["valid_frames"] == 9
    assert r["gaze_max_deg_vs_golden"] < 0.1   # loose sanity bound; the bit-exact check is the 2.3.0 test above


def test_validity_rules_c_and_d():
    lib = load()
    R = np.zeros(9, F32)
    assert lib.dpvh_gz_rot6d(fp(np.zeros(6, F32)), fp(R)) == 0                       # |a[0:3]| = 0
    assert lib.dpvh_gz_rot6d(fp(np.array([1, 0, 0, 2, 0, 0], F32)), fp(R)) == 0      # u = 0 (parallel)
    assert lib.dpvh_gz_rot6d(fp(np.array([np.nan, 0, 0, 0, 1, 0], F32)), fp(R)) == 0
    assert lib.dpvh_gz_rot6d(fp(np.array([1, 0, 0, 0, 1, 0], F32)), fp(R)) == 1
    e, g = np.zeros(3, F32), np.zeros(3, F32)
    assert lib.dpvh_gz_post(fp(R), fp(np.zeros(3, F32)), fp(e), fp(g)) == 0           # |e3| = 0
    assert lib.dpvh_gz_post(fp(R), fp(np.array([0, 0, 1], F32)), fp(e), fp(g)) == 1
    assert lib.dpvh_gz_post(fp(np.zeros(9, F32)), fp(np.array([0, 0, 1], F32)), fp(e), fp(g)) == 0   # |R e| = 0


def test_hello_and_health_flags_follow_the_gaze_stage():
    """Without gaze graphs the stage is off: HELLO has no gaze capability and HEALTH bit 13 is set; once the graphs are wired
    and the stage initialises, the capability appears and bit 13 clears."""
    s = Sim()
    s.start()
    hello = [m for t, _, m in s.take() if t == L.T_HELLO][0]
    assert not hello.caps & L.CAP_GAZE
    s.advance(1000)
    s.poll()
    assert [m for t, _, m in s.take() if t == L.T_HEALTH][-1].err_flags & (1 << 13)
    LiteGaze(s)
    assert s.gaze_init() == 1
    s.advance(1000)
    s.poll()
    out = s.take()
    assert not [m for t, _, m in out if t == L.T_HEALTH][-1].err_flags & (1 << 13)
    hello = [m for t, _, m in out if t == L.T_HELLO][-1]
    assert hello.caps & L.CAP_GAZE


# ------------------------------------------------------------------------------------------------ pipeline with gaze
from tests.test_we2_pipeline import FloatNets, frames_of, reference  # noqa: E402


@pytest.fixture(scope="module")
def bench():
    from tests import mpgraph_ref as R
    from tests.test_we2_pipeline import decoded_rgb
    from tests.we2app_lib import i420_from_rgb
    rgb = R.load_rgb()
    i420 = i420_from_rgb(rgb)
    ref, lm, meas = reference(decoded_rgb(i420))
    return dict(i420=i420, lm=lm, meas=meas)


def test_frame_carries_the_gaze_and_bit_10(bench):
    """The bench face through the app core: FRAME bit 10 (model ran) and bit 1 (valid) are set and the gaze equals cside.py
    + LiteRT on the C pipeline's own landmarks and camera ray (bit-exact up to the float64 ray_to_cam)."""
    s = Sim()
    FloatNets(s)
    lg = LiteGaze(s)
    assert s.check_nets() == 0 and s.gaze_init() == 1
    s.start()
    hello = [m for t, _, m in s.take() if t == L.T_HELLO][0]
    assert hello.caps & L.CAP_GAZE
    s.frame(bench["i420"], W, H, 11)
    f = frames_of(s)[0]
    assert f.flags & L.FF_GAZE_RAN and f.flags & L.FF_GAZE
    g = np.array(f.gaze)
    assert abs(np.linalg.norm(g) - 1.0) < 1e-5 and g[2] < 0          # toward the camera
    lm = s.landmarks()
    feat = cside.features_from_landmarks(lm, W, H)
    ht, et = cside.gather(feat)
    assert np.array_equal(lg.seen_a[-1][0].reshape(-1), cside.quantize(ht, lg.a_in[0]["scale"], 0, np.int16).reshape(-1))
    a6 = cside.dequantize(lg.out_a[-1], lg.a_out[0]["scale"], 0).reshape(6)
    e3 = cside.dequantize(lg.out_b[-1], lg.b_out[0]["scale"], 0).reshape(3)
    _, gr = cside.post(cside.rot6d(a6), e3)
    ref = cside.ray_to_cam(gr, np.array(f.ray, np.float64))
    assert np.abs(g - ref).max() < 2e-6
    # the gaze-deploy float model on the same landmarks would be the third reference: see tools/we2/e2e_host.py


def rate_sim(bench):
    s = Sim()
    FloatNets(s)
    lg = LiteGaze(s)
    assert s.check_nets() == 0 and s.gaze_init() == 1
    s.start()
    s.take()
    lg.delay_ms = (4.0, 5.0)                                          # gaze stage about 9 ms per frame
    return s


def rate_frames(s, bench, n, period_ms=None, after_ms=None):
    """period_ms: fixed frame period (capture-bound); after_ms: fixed time after the processing (compute-bound)."""
    ran = []
    for i in range(n):
        t0 = s.t_us
        s.frame(bench["i420"], W, H, i)
        f = frames_of(s)[0]
        ran.append(bool(f.flags & L.FF_GAZE_RAN))
        assert bool(f.flags & L.FF_GAZE) == ran[-1]
        s.advance(max(0.0, period_ms - (s.t_us - t0) / 1000.0) if period_ms is not None else after_ms)
        s.poll()
        s.take()
    return ran


def test_gaze_rate_adapts_to_the_measured_frame_time(bench):
    """Compute-bound frames: every frame while the measured frame time allows 15 fps; every second frame when it does not
    (skipping shortens those frames, so it stays); back to every frame with hysteresis when the frames get fast."""
    s = rate_sim(bench)
    assert s.const(9) == 66667
    fast = rate_frames(s, bench, 12, after_ms=40.0)                   # about 49 ms per frame with the gaze (20 fps)
    assert all(fast) and s.gaze_state()["every_frame"] == 1
    slow = rate_frames(s, bench, 40, after_ms=140.0)                  # about 149 ms with the gaze, 140 ms without
    st = s.gaze_state()
    assert st["every_frame"] == 0 and st["rate_switches"] == 1 and st["no_gain_switches"] == 0
    assert slow[-8:] in ([True, False] * 4, [False, True] * 4), slow  # alternating
    back = rate_frames(s, bench, 24, after_ms=30.0)                   # the running means need about 13 frames
    st = s.gaze_state()
    assert all(back[-6:]) and st["every_frame"] == 1 and st["rate_switches"] == 2


def test_gaze_rate_no_gain_guard_when_the_capture_sets_the_period(bench):
    """Capture-bound frames (the a16w8 estimate: the serialised capture, not the processing, sets the period): the rule first
    drops to every second frame, then measures that skipping does not shorten the frame, returns to every frame and holds."""
    s = rate_sim(bench)
    ran = rate_frames(s, bench, 40, period_ms=160.0)
    st = s.gaze_state()
    assert st["no_gain_switches"] == 1 and st["every_frame"] == 1 and st["hold_frames"] > 0
    assert not all(ran[:24]) and all(ran[-10:])
    print({"frames_at_half_rate_before_the_guard": ran.count(False)})


def test_gaze_rate_never_skips_beyond_the_engine_gaze_hold(bench):
    """docs/ENGINE.md: the engine reuses the last gaze only while it is at most 0.25 s old. A skipped frame's held gaze is one
    period old, so above DPV_GAZE_SKIP_MAX_US (225 ms) the gaze runs on every frame: it never drops there, and it returns to
    every frame from half rate when the frames get that slow."""
    s = rate_sim(bench)
    st = s.gaze_state()
    assert st["skip_max_us"] == 225000
    slow = rate_frames(s, bench, 30, after_ms=240.0)                  # about 249 ms per frame with the gaze
    st = s.gaze_state()
    assert all(slow) and st["every_frame"] == 1 and st["rate_switches"] == 0
    s = rate_sim(bench)
    half = rate_frames(s, bench, 30, after_ms=140.0)                  # about 149 ms: every second frame
    assert s.gaze_state()["every_frame"] == 0 and not all(half[-6:])
    slower = rate_frames(s, bench, 30, after_ms=240.0)
    st = s.gaze_state()
    assert st["every_frame"] == 1 and st["rate_switches"] == 2 and all(slower[-10:])


def test_gaze_rate_guard_hold_ends_when_the_frame_becomes_compute_bound(bench):
    """The no-gain guard holds every-frame gaze for 300 frames, but when the frame grows during the hold by more than half
    the gaze time (it became compute-bound, for example VIEW streaming), the hold ends and the rate drops to every second
    frame at once; skipping then shortens the frame, so the guard leaves it there."""
    s = rate_sim(bench)
    rate_frames(s, bench, 40, period_ms=160.0)                        # capture-bound: the guard returns to every frame
    st = s.gaze_state()
    assert st["no_gain_switches"] == 1 and st["every_frame"] == 1 and st["hold_frames"] > 200
    calm = rate_frames(s, bench, 30, period_ms=160.0)                 # same period: the hold stays
    st = s.gaze_state()
    assert all(calm) and st["hold_reprobes"] == 0 and st["hold_frames"] > 0
    busy = rate_frames(s, bench, 60, after_ms=200.0)                  # about 209 ms with the gaze, 200 ms without
    st = s.gaze_state()
    assert st["hold_reprobes"] == 1 and st["every_frame"] == 0 and st["hold_frames"] == 0 and st["no_gain_switches"] == 1
    assert busy[-8:] in ([True, False] * 4, [False, True] * 4), busy
    print({"compute_bound_frames_before_half_rate": busy.index(False)})


def test_stage_timing_and_the_10_s_log(bench):
    """Each stage's time lands in its bin (the model callbacks advance the clock by known amounts); the timing LOG line
    leaves every 10 s, fits the LOG limit and reports the means."""
    s = Sim()
    nets = FloatNets(s)
    lg = LiteGaze(s, cpu_us=(1500, 2500))
    assert s.check_nets() == 0 and s.gaze_init() == 1
    det0, lmk0 = s.nets[NET_DET], s.nets[NET_LMK]

    def det():
        rc = det0()
        s.advance(16.0)
        return rc

    def lmk():
        rc = lmk0()
        s.advance(93.0)
        return rc
    s.nets[NET_DET], s.nets[NET_LMK] = det, lmk
    lg.delay_ms = (6.0, 8.0)
    s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
    s.start()
    s.take()
    logs = []
    for i in range(80):                                               # about 13 s at 160 ms per frame
        t0 = s.t_us
        s.frame(bench["i420"], W, H, i)
        s.advance(160.0 - (s.t_us - t0) / 1000.0)
        s.poll()
        logs += [m.text.decode() if isinstance(m.text, bytes) else m.text for t, _, m in s.take() if t == L.T_LOG]
    tl = [x for x in logs if x.startswith("tim ")]
    assert len(tl) == 1, logs
    line = tl[0]
    print(line)
    assert len(line) <= s.const(16)
    st = s.stage_stats(1)
    mean = {k: st["sum"][k] / max(1, st["n"][k]) / 1000.0 for k in st["sum"]}
    assert abs(mean["det"] - 16.0) < 0.01 and abs(mean["lmk"] - 93.0) < 0.01
    assert abs(mean["gaze_a"] - 4.5) < 0.01 and abs(mean["gaze_b"] - 5.5) < 0.01 and abs(mean["matmul"] - 4.0) < 0.01
    assert abs(mean["period"] - 160.0) < 0.01 and st["gaze_ran"] == st["frames"]
    assert mean["wait"] > 30.0 and mean["crop"] == 0.0 and mean["tx"] == 0.0   # the host clock only moves in callbacks
    for key in ("det=16.0", "lmk=93.0", "gA=4.5", "mm=4.0", "gB=5.5", "per=160.0"):
        assert key in line, (key, line)
    h = [m for t, _, m in s.take() if t == L.T_HEALTH]
    s.advance(1000)
    s.poll()
    h = [m for t, _, m in s.take() if t == L.T_HEALTH][-1]
    assert h.t_det_x10 in (0, 160) and h.t_lm_x10 in (0, 930)


@pytest.mark.parametrize("before", [0, 1])
def test_aiming_picture_jpeg_has_its_own_timing_stage(bench, before):
    """The aiming-picture JPEG encode at the frame release (both memory plans) is timed as its own stage (jpg in the LOG
    line), on the frames that carried a picture. While VIEW runs the pipeline is in aim mode (detector only, tests/
    test_we2_aim.py): no landmark or measurement time, and the line counts the aim frames."""
    s = Sim(size4x=2500)
    nets = FloatNets(s)
    LiteGaze(s)
    s.lib.dpvh_release_before_lmk(before)
    assert s.check_nets() == 0 and s.gaze_init() == 1
    lmk0 = s.nets[NET_LMK]

    def lmk():
        rc = lmk0()
        s.advance(93.0)
        return rc
    s.nets[NET_LMK] = lmk
    s.jpeg_delay_ms = 12.0
    s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
    s.start()
    s.take()
    s.send(L.Control(op=L.OP_VIEW_START, view_rate=4))
    s.poll()
    s.take()
    logs = []
    for i in range(80):                                               # about 13 s at 160 ms per frame
        t0 = s.t_us
        s.frame(bench["i420"], W, H, i)
        s.advance(160.0 - (s.t_us - t0) / 1000.0)
        s.poll()
        logs += [m.text.decode() if isinstance(m.text, bytes) else m.text for t, _, m in s.take() if t == L.T_LOG]
    line = [x for x in logs if x.startswith("tim ")][0]
    print(line)
    assert len(line) <= s.const(16)
    st = s.stage_stats(1)
    assert st["n"]["jpeg"] > 10 and abs(st["sum"]["jpeg"] / st["n"]["jpeg"] / 1000.0 - 12.0) < 0.01
    assert st["n"]["lmk"] == 0 and st["sum"]["meas"] == 0
    assert "jpg=12.0" in line and " aim=" in line
    del nets


@pytest.mark.parametrize("before", [0, 1])
def test_frame_release_order_of_both_memory_plans(bench, before):
    """a16w8 (frame inside the arena): the next capture starts after the landmark Invoke. qat8 (own frame buffer): right
    after the crop, so the capture overlaps the landmark model."""
    s = Sim()
    FloatNets(s)
    s.lib.dpvh_release_before_lmk(before)
    assert s.check_nets() == 0
    order = []
    lmk0 = s.nets[NET_LMK]

    def lmk():
        order.append(("lmk", s.lib.dpvh_releases()))
        return lmk0()
    s.nets[NET_LMK] = lmk
    s.start()
    s.frame(bench["i420"], W, H, 1)
    assert order == [("lmk", before)] and s.lib.dpvh_releases() == 1
    f = frames_of(s)[0]
    assert f.flags & L.FF_FACE


@pytest.mark.parametrize("before", [0, 1])
def test_landmark_outputs_are_read_before_the_frame_release(bench, before):
    """a16w8: the release starts the next capture, whose DMA writes the frame region at the top of the arena, where a
    re-planned landmark model could put its outputs. The pipeline moves the outputs out of the arena before the release, so
    a release that overwrites them changes nothing in the FRAME (the qat8 plan releases before the Invoke)."""
    res = []
    for scribble in (0, 1):
        s = Sim()
        FloatNets(s)
        LiteGaze(s)
        s.lib.dpvh_release_before_lmk(before)
        s.lib.dpvh_release_scribble(scribble)
        assert s.check_nets() == 0 and s.gaze_init() == 1
        s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
        s.start()
        s.take()
        s.frame(bench["i420"], W, H, 1)
        f = frames_of(s)[0]
        assert f.flags & L.FF_FACE and f.flags & L.FF_GAZE
        res.append((f.flags, list(f.gaze), list(f.head_R), list(f.lid), f.presence, s.landmarks().copy()))
    a, b = res
    assert a[:5] == b[:5] and np.array_equal(a[5], b[5])


def test_default_memory_plan_constants():
    s = Sim()
    assert s.const(10) == 1                                           # a16w8 build: frame inside the arena
    assert s.const(15) == 10000


def tflm_plan():
    subprocess.run(["make", "-s", "-C", str(ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "host"), "tflm_plan"], check=True)
    files = [MODELS / n for n in ("face_detector_dp_a16w8_vela.tflite", "face_landmarks_v2_dp_a16w8_vela.tflite",
                                  "gaze_A_head_vela.tflite", "gaze_B_eye_vela.tflite")]
    r = subprocess.run([str(ROOT / "build_we2app" / "tflm_plan"), *map(str, files)], capture_output=True, text=True, check=True)
    rows = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
    return dict(zip(("det", "lmk", "gaze_a", "gaze_b"), rows))


def test_tflm_memory_plan_fits_the_reserves():
    """TFLM's own allocation of each Vela model, measured on the host with the SDK's TFLM sources (64-bit, so the persistent
    figure is an upper bound): the persistent reserves of dpv_config.h hold it, the landmark model fits the a16w8 arena, the
    detector and gaze graphs fit below the camera frame (a16w8) and the 848 KiB qat8 arena."""
    p = tflm_plan()
    print({k: (v["persistent_min"], v["nonpersistent_min"]) for k, v in p.items()})
    s = Sim()
    assert all(v["both_fit"] for v in p.values())
    assert p["det"]["persistent_min"] <= s.const(11) and p["lmk"]["persistent_min"] <= s.const(12)
    assert p["gaze_a"]["persistent_min"] <= s.const(13) and p["gaze_b"]["persistent_min"] <= s.const(14)
    assert p["gaze_a"]["persistent_min"] >= 20992 and p["gaze_b"]["persistent_min"] >= 32768   # the transposed-v copies
    arena, shared = s.const(5), s.const(6)
    assert p["lmk"]["nonpersistent_min"] <= arena
    for k in ("det", "gaze_a", "gaze_b"):
        assert p[k]["nonpersistent_min"] <= shared
        assert p[k]["nonpersistent_min"] <= 848 * 1024                # qat8 arena
