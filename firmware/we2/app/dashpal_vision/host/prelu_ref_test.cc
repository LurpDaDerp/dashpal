// Host test: DP_PRELU (dp_prelu.c, plain-C paths) against TFLM's own reference int8 PReLU, compiled from the Himax SDK's
// TFLM tree (tflmtag2412_u55tag2411) with the same defines as the SDK build (no TFLITE_SINGLE_ROUNDING).
//
// Checks, on random tensors and parameters:
//   1. dp_quantize_multiplier == tflite::QuantizeMultiplier (multiplier and shift);
//   2. dp_multiply_by_quantized_multiplier == tflite::MultiplyByQuantizedMultiplier(int32_t, ...) on random arguments;
//   3. every DP_PRELU path (generic broadcast, direct plain C, table, the dispatching dp_prelu_s8) equals
//      reference_ops::BroadcastPrelu4DSlow<int8_t> with params from tflite::CalculatePreluParams' formula, byte for byte.
// Prints one JSON line with the counts; exit code 0 only if every comparison matched.
// The Helium path is not run here (no MVE on the host); tests/test_we2_prelu.py checks that it compiles for cortex-m55.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/prelu.h"
#include "tensorflow/lite/kernels/internal/types.h"

extern "C" {
#include "dp_prelu.h"
void dp_prelu_s8_table_for_test(const dp_prelu_params_t *p, const int8_t *in, const int8_t *alpha, int8_t *out, int32_t n_outer,
                                int32_t c, int layout);
}

namespace {

std::mt19937_64 rng(20261129);

float rand_scale(float lo, float hi) {
  std::uniform_real_distribution<float> u(std::log(lo), std::log(hi));
  return std::exp(u(rng));
}
int rand_int(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

struct Counts {
  long params = 0, params_bad = 0, mbqm = 0, mbqm_bad = 0, elems = 0, bad_generic = 0, bad_c = 0, bad_table = 0, bad_dispatch = 0;
  long cases = 0;
};

void tflm_params(float si, int zi, float sa, int za, float so, int zo, tflite::PreluParams* p) {
  // tflite::CalculatePreluParams (prelu_common.cc) for int8 outputs, line for line
  double real_multiplier_1 = static_cast<double>(si) / static_cast<double>(so);
  double real_multiplier_2 = static_cast<double>(si) * static_cast<double>(sa) / static_cast<double>(so);
  tflite::QuantizeMultiplier(real_multiplier_1, &p->output_multiplier_1, &p->output_shift_1);
  tflite::QuantizeMultiplier(real_multiplier_2, &p->output_multiplier_2, &p->output_shift_2);
  p->input_offset = -zi;
  p->alpha_offset = -za;
  p->output_offset = zo;
}

void one_case(Counts& n, const int32_t* in_dims, int in_nd, const int32_t* a_dims, int a_nd) {
  // quantisation parameters spanning what a PTQ'd MediaPipe mesh uses, and zero points anywhere in int8
  const float si = rand_scale(1e-3f, 0.5f), sa = rand_scale(1e-4f, 0.05f), so = rand_scale(1e-3f, 0.5f);
  const int zi = rand_int(-128, 127), za = rand_int(-128, 127), zo = rand_int(-128, 127);
  tflite::PreluParams tp;
  tflm_params(si, zi, sa, za, so, zo, &tp);
  dp_prelu_params_t dp;
  dp_prelu_calc_params(si, zi, sa, za, so, zo, &dp);
  n.params += 2;
  if (dp.output_multiplier_1 != tp.output_multiplier_1 || dp.output_shift_1 != tp.output_shift_1) n.params_bad++;
  if (dp.output_multiplier_2 != tp.output_multiplier_2 || dp.output_shift_2 != tp.output_shift_2) n.params_bad++;
  if (dp.input_offset != tp.input_offset || dp.alpha_offset != tp.alpha_offset || dp.output_offset != tp.output_offset) n.params_bad++;

  dp_shape4_t is, as, os;
  dp_shape4_extend(in_dims, in_nd, &is);
  dp_shape4_extend(a_dims, a_nd, &as);
  for (int d = 0; d < 4; ++d) os.dims[d] = is.dims[d] > as.dims[d] ? is.dims[d] : as.dims[d];
  long ni = 1, na = 1, no = 1;
  for (int d = 0; d < 4; ++d) {
    ni *= is.dims[d];
    na *= as.dims[d];
    no *= os.dims[d];
  }
  std::vector<int8_t> x(ni), a(na), ref(no), out(no);
  for (auto& v : x) v = static_cast<int8_t>(rand_int(-128, 127));
  for (auto& v : a) v = static_cast<int8_t>(rand_int(-128, 127));

  tflite::RuntimeShape rin(in_nd, in_dims), ra(a_nd, a_dims), rout(4, os.dims);
  tflite::reference_ops::BroadcastPrelu4DSlow(tp, rin, x.data(), ra, a.data(), rout, ref.data());
  n.elems += no;
  n.cases++;

  auto cmp = [&](long* bad) {
    for (long i = 0; i < no; ++i)
      if (out[i] != ref[i]) (*bad)++;
  };
  std::fill(out.begin(), out.end(), 0x55);
  if (dp_prelu_s8_generic(&dp, &is, x.data(), &as, a.data(), &os, out.data()) != 0)
    n.bad_generic += no;
  else
    cmp(&n.bad_generic);

  int32_t n_outer = 0, c = 0;
  const int layout = dp_prelu_pick_layout(&is, &as, &os, &n_outer, &c);
  if (layout >= 0) {
    std::fill(out.begin(), out.end(), 0x55);
    dp_prelu_s8_c(&dp, x.data(), a.data(), out.data(), n_outer, c, layout);
    cmp(&n.bad_c);
    std::fill(out.begin(), out.end(), 0x55);
    dp_prelu_s8_table_for_test(&dp, x.data(), a.data(), out.data(), n_outer, c, layout);
    cmp(&n.bad_table);
    std::fill(out.begin(), out.end(), 0x55);
    dp_prelu_s8(&dp, x.data(), a.data(), out.data(), n_outer, c, layout);
    cmp(&n.bad_dispatch);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 400;
  Counts n;
  // 1+2: multiplier arithmetic on random arguments
  for (int i = 0; i < 2000000; ++i) {
    const double m = std::exp(std::uniform_real_distribution<double>(std::log(1e-7), std::log(60.0))(rng));
    int32_t q1 = 0, s1 = 0, q2 = 0;
    int s2 = 0;
    dp_quantize_multiplier(m, &q1, &s1);
    tflite::QuantizeMultiplier(m, &q2, &s2);
    n.params++;
    if (q1 != q2 || s1 != s2) n.params_bad++;
    if (s2 > 7 || s2 < -31) continue;
    const int32_t xmax = s2 > 0 ? (1 << (30 - s2)) : (1 << 30);
    const int32_t xv = std::uniform_int_distribution<int32_t>(-xmax, xmax)(rng);
    n.mbqm++;
    if (tflite::MultiplyByQuantizedMultiplier(xv, q2, s2) != dp_multiply_by_quantized_multiplier(xv, q1, s1)) n.mbqm_bad++;
  }
  // 3: whole kernels on the shapes PReLU takes in the FaceLandmarker v2 mesh and in general broadcasts
  static const int kC[] = {1, 3, 4, 5, 8, 15, 16, 17, 32, 33, 64, 128, 130};
  for (int it = 0; it < iters; ++it) {
    const int C = kC[rand_int(0, 12)];
    const int H = rand_int(1, 12), W = rand_int(1, 12);
    {
      const int32_t id[4] = {1, H, W, C};
      const int32_t ad[3] = {1, 1, C};  // the mesh's per-channel slopes [1, 1, C]
      one_case(n, id, 4, ad, 3);
    }
    {
      const int32_t id[4] = {1, H, W, C};
      const int32_t ad[1] = {C};
      one_case(n, id, 4, ad, 1);
    }
    {
      const int32_t id[4] = {1, H, W, C};
      const int32_t ad[4] = {1, H, W, C};  // element-wise alpha
      one_case(n, id, 4, ad, 4);
    }
    {
      const int32_t id[4] = {1, H, W, C};
      const int32_t ad[1] = {1};  // scalar alpha
      one_case(n, id, 4, ad, 1);
    }
    {
      const int32_t id[4] = {1, H, W, C};
      const int32_t ad[4] = {1, H, 1, C};  // general broadcast (generic path only)
      one_case(n, id, 4, ad, 4);
    }
    {
      const int32_t id[2] = {H * W, C};
      const int32_t ad[2] = {1, C};
      one_case(n, id, 2, ad, 2);
    }
  }
  const long bad = n.params_bad + n.mbqm_bad + n.bad_generic + n.bad_c + n.bad_table + n.bad_dispatch;
  std::printf(
      "{\"cases\": %ld, \"elements\": %ld, \"multipliers\": %ld, \"multipliers_bad\": %ld, \"mbqm\": %ld, \"mbqm_bad\": %ld, "
      "\"bad_generic\": %ld, \"bad_c\": %ld, \"bad_table\": %ld, \"bad_dispatch\": %ld, \"mve_in_this_build\": %d}\n",
      n.cases, n.elems, n.params, n.params_bad, n.mbqm, n.mbqm_bad, n.bad_generic, n.bad_c, n.bad_table, n.bad_dispatch,
      dp_prelu_has_mve());
  return bad == 0 ? 0 : 1;
}
