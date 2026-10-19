/* Kernel check (development tool, see ../CMakeLists.txt): the driver monitor's int8 kernels
 * (esp_nn_dms.h, esp_nn_dms_mode 1) against the esp-nn kernels they replace (esp_nn_dms_mode 0) and
 * esp-nn's ANSI C reference, bit for bit:
 *   1. random layers of every shape the dashcam's models use and of nearby shapes, random data,
 *      weights and quantization (the edges of the kernels' domain included), with the operands in
 *      internal RAM and in PSRAM, guard bytes after every output and scratch buffer;
 *   2. every .tflite of the "models" partition through TFLM, on random and structured inputs: every
 *      output tensor of both modes, and their invoke times;
 *   3. the per-pixel passes over a camera frame (pixel_check.inc): image quality and the compact crop.
 * One JSON line per result; {"kc":"done","fail":N} at the end.  Runs at boot and again on "go". */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <new>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_nn.h"
#include "esp_nn_dms.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_cache.h"

extern "C" {
#include "image_quality.h"
#include "mp_glue.h"
int ref_iq_luma_stats_rgb565(const uint16_t *px, int w, int h, int x0, int y0, int x1, int y1, int step, float *mean, float *laplacian_var);
int ref_mp_crop_compact(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out);
}

extern "C" void esp_nn_conv_s8_ansi(const data_dims_t *input_dims, const int8_t *input_data, const data_dims_t *filter_dims,
                                    const int8_t *filter_data, const int32_t *bias, const data_dims_t *output_dims, int8_t *out_data,
                                    const conv_params_t *conv_params, const quant_data_t *quant_data);
extern "C" void esp_nn_depthwise_conv_s8_ansi(const data_dims_t *input_dims, const int8_t *input_data, const data_dims_t *filter_dims,
                                              const int8_t *filter_data, const int32_t *bias, const data_dims_t *output_dims,
                                              int8_t *out_data, const dw_conv_params_t *conv_params, const quant_data_t *quant_data);

namespace {

int g_fail = 0;
uint32_t g_rng = 0x2545F491u;

uint32_t rnd()
{
  uint32_t x = g_rng;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return g_rng = x;
}
int32_t rnd_range(int32_t lo, int32_t hi) { return lo + (int32_t)(rnd() % (uint32_t)(hi - lo + 1)); }

void *alloc(size_t n, bool psram)
{
  void *p = heap_caps_aligned_alloc(16, n, (psram ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT);
  if (!p) {
    printf("{\"kc\":\"error\",\"what\":\"alloc %u %s\"}\n", (unsigned)n, psram ? "psram" : "internal");
    abort();
  }
  return p;
}

/* data distributions: 0 uniform, 1 post-ReLU (mostly the zero point -128), 2 extremes only, 3 smooth */
void fill_s8(int8_t *p, int n, int dist)
{
  for (int i = 0; i < n; ++i) {
    switch (dist) {
    case 0: p[i] = (int8_t)rnd(); break;
    case 1: p[i] = (rnd() % 10) < 7 ? -128 : (int8_t)rnd(); break;
    case 2: p[i] = (rnd() & 1) ? 127 : -128; break;
    default: p[i] = (int8_t)(((i * 7) % 255) - 128); break;
    }
  }
}

const uint8_t GUARD = 0xA5;
bool guard_ok(const uint8_t *p, int n)
{
  for (int i = 0; i < n; ++i)
    if (p[i] != GUARD) return false;
  return true;
}

struct Quant {
  int32_t *bias, *mult, *shift;
};

/* random per-channel quantization; edge != 0 also draws the domain's edges (|bias| 2^28, shift -16) and,
 * now and then, values outside it (a positive shift, a larger bias: the DMS kernel must decline) */
void fill_quant(Quant &q, int n, int edge)
{
  for (int c = 0; c < n; ++c) {
    q.bias[c] = rnd_range(-(1 << 20), 1 << 20);
    q.mult[c] = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFFu));
    q.shift[c] = rnd_range(-13, -1);
    if (edge) {
      const uint32_t r = rnd() % 100;
      if (r < 10) q.bias[c] = rnd_range(-(1 << 28), 1 << 28);
      else if (r < 15) q.bias[c] = (rnd() & 1) ? (1 << 28) : -(1 << 28);
      if (rnd() % 100 < 10) q.shift[c] = rnd_range(-16, -14);
      if (edge > 1 && rnd() % 1000 < 5) q.shift[c] = 1;
      if (edge > 1 && rnd() % 1000 < 5) q.bias[c] = (1 << 28) + 1;
    }
  }
  /* one layer in five has a channel without a right shift (the depthwise kernel takes it, the pointwise one declines) */
  if (rnd() % 5 == 0) q.shift[rnd() % n] = 0;
}

struct Stat {
  uint64_t cyc0 = 0, cyc1 = 0;
  uint32_t runs = 0, hits = 0, fails = 0;
  uint64_t pc0[2] = {0, 0}, pc1[2] = {0, 0};   /* [psram] cycles of runs the DMS kernel took */
  uint32_t pn[2] = {0, 0};
};

/* one convolution layer through mode 0, mode 1 and the ANSI reference */
template <bool DW>
void check_layer(const char *tag, int W, int H, int C, int OC, int k, int stride, int pad_w, int pad_h, int OW, int OH, bool psram, int dist,
                 int edge, Stat &st)
{
  const int in_n = W * H * C, out_n = OW * OH * OC, w_n = DW ? k * k * C : OC * C * k * k;
  if (!psram && (in_n + 3 * out_n) > 96 * 1024) psram = true;   /* internal RAM holds the smaller layers only */
  int8_t *in = (int8_t *)alloc(in_n + 16, psram), *w = (int8_t *)alloc(w_n + 16, psram);
  int8_t *o0 = (int8_t *)alloc(out_n + 32, psram), *o1 = (int8_t *)alloc(out_n + 32, psram), *o2 = (int8_t *)alloc(out_n + 32, psram);
  Quant q = {(int32_t *)alloc(OC * 4, psram), (int32_t *)alloc(OC * 4, psram), (int32_t *)alloc(OC * 4, psram)};
  fill_s8(in, in_n, dist);
  fill_s8(w, w_n, dist == 3 ? 0 : (dist == 2 ? 2 : 0));
  fill_quant(q, OC, edge);
  const int32_t in_off = (rnd() % 10) < 7 ? 128 : rnd_range(-127, 128);
  const int32_t out_off = rnd_range(-128, 127);
  int32_t amin = -128, amax = 127;
  if (rnd() % 6 == 0) {   /* a fused activation narrower than int8 (outside the DMS kernels: esp-nn runs it) */
    amin = rnd_range(-128, 127);
    amax = rnd_range(amin, 127);
  }
  memset(o0, GUARD, out_n + 32);
  memset(o1, GUARD, out_n + 32);
  memset(o2, GUARD, out_n + 32);
  data_dims_t id = {W, H, C, 1}, od = {OW, OH, OC, 1}, fd = {k, k, DW ? 1 : C, 0};
  quant_data_t qd = {q.shift, q.mult};
  int scratch_n;
  conv_params_t cp = {in_off, out_off, {stride, stride}, {pad_w, pad_h}, {0, 0}, {amin, amax}};
  dw_conv_params_t dp = {in_off, out_off, 1, {stride, stride}, {pad_w, pad_h}, {0, 0}, {amin, amax}};
  if (DW) {
    data_dims_t fdw = {k, k, C, 0};
    fd = fdw;
    scratch_n = esp_nn_get_depthwise_conv_scratch_size(&id, &fd, &od, &dp);
  } else {
    scratch_n = esp_nn_get_conv_scratch_size(&id, &fd, &od, &cp);
  }
  uint8_t *scratch = (uint8_t *)alloc(scratch_n + 64, false);
  memset(scratch + scratch_n, GUARD, 64);
  if (DW) esp_nn_set_depthwise_conv_scratch_buf(scratch);
  else esp_nn_set_conv_scratch_buf(scratch);

  auto run = [&](int8_t *out) {
    if (DW) esp_nn_depthwise_conv_s8(&id, in, &fd, w, q.bias, &od, out, &dp, &qd);
    else esp_nn_conv_s8(&id, in, &fd, w, q.bias, &od, out, &cp, &qd);
  };
  esp_nn_dms_mode = 0;
  uint32_t t0 = esp_cpu_get_cycle_count();
  run(o0);
  uint32_t t1 = esp_cpu_get_cycle_count();
  esp_nn_dms_mode = 1;
  const uint32_t h0 = esp_nn_dms_hits[DW ? 1 : 0];
  uint32_t t2 = esp_cpu_get_cycle_count();
  run(o1);
  uint32_t t3 = esp_cpu_get_cycle_count();
  const bool hit = esp_nn_dms_hits[DW ? 1 : 0] != h0;
  if (DW) esp_nn_depthwise_conv_s8_ansi(&id, in, &fd, w, q.bias, &od, o2, &dp, &qd);
  else esp_nn_conv_s8_ansi(&id, in, &fd, w, q.bias, &od, o2, &cp, &qd);

  const bool same = memcmp(o0, o1, out_n) == 0, ref = memcmp(o0, o2, out_n) == 0;
  const bool guards = guard_ok((uint8_t *)o0 + out_n, 32) && guard_ok((uint8_t *)o1 + out_n, 32) && guard_ok(scratch + scratch_n, 64);
  st.runs++;
  st.hits += hit;
  st.cyc0 += t1 - t0;
  st.cyc1 += t3 - t2;
  if (hit) {
    st.pc0[psram] += t1 - t0;
    st.pc1[psram] += t3 - t2;
    st.pn[psram]++;
  }
  if (!same || !guards) {
    st.fails++;
    g_fail++;
    int first = -1;
    for (int i = 0; i < out_n; ++i)
      if (o0[i] != o1[i]) { first = i; break; }
    printf("{\"kc\":\"FAIL\",\"tag\":\"%s\",\"dw\":%d,\"shape\":[%d,%d,%d,%d,%d,%d],\"psram\":%d,\"dist\":%d,\"edge\":%d,\"hit\":%d,"
           "\"same\":%d,\"guards\":%d,\"first\":%d,\"v0\":%d,\"v1\":%d,\"in_off\":%d,\"out_off\":%d,\"act\":[%d,%d]}\n",
           tag, DW, W, H, C, OC, k, stride, psram, dist, edge, hit, same, guards, first, first >= 0 ? o0[first] : 0, first >= 0 ? o1[first] : 0,
           (int)in_off, (int)out_off, (int)amin, (int)amax);
  }
  if (!ref) {
    /* esp-nn's optimized kernel against its own reference: not ours to fix, but it must be known */
    printf("{\"kc\":\"ansi_differs\",\"tag\":\"%s\",\"dw\":%d,\"shape\":[%d,%d,%d,%d,%d,%d]}\n", tag, DW, W, H, C, OC, k, stride);
  }
  heap_caps_free(scratch);
  heap_caps_free(in);
  heap_caps_free(w);
  heap_caps_free(o0);
  heap_caps_free(o1);
  heap_caps_free(o2);
  heap_caps_free(q.bias);
  heap_caps_free(q.mult);
  heap_caps_free(q.shift);
}

struct PwShape {
  const char *tag;
  int W, H, C, OC;
};
/* every pointwise layer of the dashcam's five models */
const PwShape kPw[] = {
    {"face0", 24, 24, 48, 32},  {"face2", 24, 24, 32, 48},  {"face4", 12, 12, 48, 64},  {"face6", 12, 12, 64, 96},   {"face8", 6, 6, 96, 128},
    {"face10", 6, 6, 128, 128}, {"face12", 3, 3, 128, 128}, {"face13", 3, 3, 128, 64},  {"eye0", 16, 8, 48, 48},     {"eye4", 16, 8, 48, 64},
    {"eye6", 8, 4, 64, 96},     {"eye8", 8, 4, 96, 96},     {"eye10", 4, 2, 96, 96},    {"eye11", 4, 2, 96, 48},     {"gz0", 16, 8, 48, 32},
    {"gz2", 16, 8, 32, 48},     {"gz4", 8, 4, 48, 64},      {"gz6", 8, 4, 64, 64},      {"gz8", 4, 2, 64, 96},       {"gz11", 4, 2, 96, 32},
    {"bhv0", 24, 24, 16, 32},   {"bhv4", 12, 12, 48, 96},   {"bhv6", 12, 12, 96, 96},   {"bhv8", 6, 6, 96, 160},     {"bhv10", 6, 6, 160, 160},
    {"bhv11", 6, 6, 160, 64},   {"det0", 32, 32, 48, 32},   {"det2", 32, 32, 32, 32},   {"det4", 16, 16, 32, 64},    {"det6", 16, 16, 64, 64},
    {"det10", 8, 8, 64, 96},    {"det12", 8, 8, 96, 96},    {"det15", 16, 16, 64, 2},   {"det16", 16, 16, 64, 32},   {"det17", 8, 8, 96, 6},
};

struct DwShape {
  const char *tag;
  int W, H, C, stride;
};
/* every 3 x 3 depthwise layer of the dashcam's five models */
const DwShape kDw[] = {
    {"face1", 24, 24, 32, 1}, {"face3", 24, 24, 48, 2}, {"face5", 12, 12, 64, 1}, {"face7", 12, 12, 96, 2}, {"face9", 6, 6, 128, 1},
    {"face11", 6, 6, 128, 2}, {"eye1", 16, 8, 48, 1},   {"eye5", 16, 8, 64, 2},   {"eye7", 8, 4, 96, 1},    {"eye9", 8, 4, 96, 2},
    {"gz1", 16, 8, 32, 1},    {"gz3", 16, 8, 48, 2},    {"gz5", 8, 4, 64, 1},     {"gz7", 8, 4, 64, 2},     {"gz9", 4, 2, 96, 1},
    {"bhv1", 24, 24, 32, 1},  {"bhv3", 24, 24, 48, 2},  {"bhv5", 12, 12, 96, 1},  {"bhv7", 12, 12, 96, 2},  {"bhv9", 6, 6, 160, 1},
    {"det1", 32, 32, 32, 1},
};

/* TFLite SAME padding for a 3 x 3 filter (ComputePaddingHeightWidth: the leading pad; esp-nn derives the trailing one) */
void same_pad(int W, int H, int stride, int *OW, int *OH, int *pw, int *ph)
{
  *OW = (W + stride - 1) / stride;
  *OH = (H + stride - 1) / stride;
  const int tw = (*OW - 1) * stride + 3 - W, th = (*OH - 1) * stride + 3 - H;
  *pw = tw > 0 ? tw / 2 : 0;
  *ph = th > 0 ? th / 2 : 0;
}

/* a layer's results: runs, DMS kernel taken, failures, cycles per output value (old / new) where it was taken */
void report(const char *kind, const char *tag, const Stat &st, int outs)
{
  auto cpo = [&](int psram, int which) {
    if (!st.pn[psram]) return 0.0;
    return (double)(which ? st.pc1[psram] : st.pc0[psram]) / st.pn[psram] / outs;
  };
  printf("{\"kc\":\"%s\",\"tag\":\"%s\",\"runs\":%" PRIu32 ",\"hits\":%" PRIu32 ",\"fails\":%" PRIu32 ",\"internal_cyc_per_out\":[%.1f,%.1f],"
         "\"psram_cyc_per_out\":[%.1f,%.1f]}\n",
         kind, tag, st.runs, st.hits, st.fails, cpo(0, 0), cpo(0, 1), cpo(1, 0), cpo(1, 1));
  fflush(stdout);
}

void kernel_checks()
{
  Stat total;
  for (const PwShape &s : kPw) {
    Stat st;
    for (int t = 0; t < 20; ++t) check_layer<false>(s.tag, s.W, s.H, s.C, s.OC, 1, 1, 0, 0, s.W, s.H, t & 1, t % 4, (t / 4) % 3, st);
    report("pw", s.tag, st, s.W * s.H * s.OC);
  }
  /* random nearby shapes: every channel count, odd sizes, 1 position, odd output channel counts */
  Stat st;
  for (int t = 0; t < 600; ++t) {
    const int C = 16 * rnd_range(1, 10), OC = (rnd() & 3) ? 8 * rnd_range(1, 20) : rnd_range(1, 33);
    const int W = rnd_range(1, 20), H = rnd_range(1, 20);
    check_layer<false>("pw_rand", W, H, C, OC, 1, 1, 0, 0, W, H, rnd() & 1, rnd() % 4, rnd() % 3, st);
  }
  printf("{\"kc\":\"pw_rand\",\"runs\":%" PRIu32 ",\"hits\":%" PRIu32 ",\"fails\":%" PRIu32 "}\n", st.runs, st.hits, st.fails);
  (void)total;

  /* every 3 x 3 depthwise layer of the models (SAME padding as TFLM computes it), then random shapes */
  for (const DwShape &s : kDw) {
    Stat sd;
    int OW, OH, pw, ph;
    same_pad(s.W, s.H, s.stride, &OW, &OH, &pw, &ph);
    for (int t = 0; t < 20; ++t) check_layer<true>(s.tag, s.W, s.H, s.C, s.C, 3, s.stride, pw, ph, OW, OH, t & 1, t % 4, (t / 4) % 3, sd);
    report("dw", s.tag, sd, OW * OH * s.C);
  }
  Stat sr;
  for (int t = 0; t < 600; ++t) {
    const int C = 16 * rnd_range(1, 10), W = rnd_range(1, 20), H = rnd_range(1, 20), stride = rnd_range(1, 2);
    int OW, OH, pw, ph;
    if ((rnd() & 3) || W < 3 || H < 3) {
      same_pad(W, H, stride, &OW, &OH, &pw, &ph);
    } else {   /* VALID */
      OW = (W - 3) / stride + 1;
      OH = (H - 3) / stride + 1;
      pw = ph = 0;
    }
    check_layer<true>("dw_rand", W, H, C, C, 3, stride, pw, ph, OW, OH, rnd() & 1, rnd() % 4, rnd() % 3, sr);
  }
  printf("{\"kc\":\"dw_rand\",\"runs\":%" PRIu32 ",\"hits\":%" PRIu32 ",\"fails\":%" PRIu32 "}\n", sr.runs, sr.hits, sr.fails);
}

/* ---- whole models (TFLM, the application's op set) ---- */
struct __attribute__((packed)) StoreHeader {
  char magic[4];
  uint32_t version, count, header_size, entry_size, total_size;
  uint8_t reserved[40];
};
struct __attribute__((packed)) StoreEntry {
  char name[32];
  uint32_t offset, size;
  uint8_t sha256[24];
};

using Resolver = tflite::MicroMutableOpResolver<11>;
Resolver *g_res;

void model_check(const char *name, const uint8_t *flash, size_t len)
{
  uint8_t *copy = (uint8_t *)alloc(len, true);
  memcpy(copy, flash, len);
  const tflite::Model *model = tflite::GetModel(copy);
  {
    /* the arena the application gets (the DMS kernels' scratch only) */
    const size_t probe = 2 * 1024 * 1024;
    uint8_t *arena = (uint8_t *)alloc(probe, true);
    esp_nn_dms_reserve_old = 0;
    {
      tflite::MicroInterpreter it(model, *g_res, arena, probe);
      if (it.AllocateTensors() == kTfLiteOk)
        printf("{\"kc\":\"arena\",\"model\":\"%s\",\"application_arena_used\":%u}\n", name, (unsigned)it.arena_used_bytes());
    }
    esp_nn_dms_reserve_old = 1;
    heap_caps_free(arena);
  }
  for (int place = 0; place < 2; ++place) {
    const size_t probe = 2 * 1024 * 1024;
    uint8_t *arena = (uint8_t *)alloc(probe, true);
    size_t used = 0;
    {
      tflite::MicroInterpreter it(model, *g_res, arena, probe);
      if (it.AllocateTensors() != kTfLiteOk) {
        printf("{\"kc\":\"error\",\"model\":\"%s\",\"what\":\"AllocateTensors\"}\n", name);
        g_fail++;
        heap_caps_free(arena);
        break;
      }
      used = it.arena_used_bytes();
    }
    heap_caps_free(arena);
    const size_t bytes = ((used + 4096) + 15) & ~(size_t)15;
    if (place == 1 && heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) < bytes + 1024) {
      printf("{\"kc\":\"model\",\"model\":\"%s\",\"arena\":\"internal\",\"skip\":%u}\n", name, (unsigned)bytes);
      continue;
    }
    arena = (uint8_t *)alloc(bytes, place == 0);
    {
      tflite::MicroInterpreter it(model, *g_res, arena, bytes);
      if (it.AllocateTensors() != kTfLiteOk) {
        printf("{\"kc\":\"error\",\"model\":\"%s\",\"what\":\"AllocateTensors 2\"}\n", name);
        g_fail++;
        heap_caps_free(arena);
        continue;
      }
      TfLiteTensor *in = it.input(0);
      size_t out_total = 0;
      for (size_t o = 0; o < it.outputs_size(); ++o) out_total += it.output(o)->bytes;
      uint8_t *ref = (uint8_t *)alloc(out_total, true);
      int8_t *saved = (int8_t *)alloc(in->bytes, true);
      uint64_t c0 = 0, c1 = 0;
      int fails = 0, runs = 0, nondet = 0;
      uint32_t hits = 0;
      for (int r = 0; r < 24; ++r) {
        fill_s8(saved, in->bytes, r % 4);
        /* the reference twice: the comparison is only meaningful if mode 0 repeats itself */
        for (int rep = 0; rep < 2; ++rep) {
          memcpy(in->data.int8, saved, in->bytes);
          esp_nn_dms_mode = 0;
          it.Invoke();
          size_t off = 0;
          bool same = true;
          for (size_t o = 0; o < it.outputs_size(); ++o) {
            if (rep == 0) memcpy(ref + off, it.output(o)->data.raw, it.output(o)->bytes);
            else same = same && memcmp(ref + off, it.output(o)->data.raw, it.output(o)->bytes) == 0;
            off += it.output(o)->bytes;
          }
          if (!same) nondet++;
        }
        memcpy(in->data.int8, saved, in->bytes);
        esp_nn_dms_mode = 0;
        uint32_t t0 = esp_cpu_get_cycle_count();
        it.Invoke();
        c0 += esp_cpu_get_cycle_count() - t0;
        size_t off = 0;
        for (size_t o = 0; o < it.outputs_size(); ++o) {
          memcpy(ref + off, it.output(o)->data.raw, it.output(o)->bytes);
          off += it.output(o)->bytes;
        }
        if (nondet) g_fail++;
        esp_nn_dms_mode = 1;
        memcpy(in->data.int8, saved, in->bytes);
        const uint32_t h = esp_nn_dms_hits[0] + esp_nn_dms_hits[1];
        t0 = esp_cpu_get_cycle_count();
        it.Invoke();
        c1 += esp_cpu_get_cycle_count() - t0;
        hits += esp_nn_dms_hits[0] + esp_nn_dms_hits[1] - h;
        off = 0;
        bool same = true;
        for (size_t o = 0; o < it.outputs_size(); ++o) {
          same = same && memcmp(ref + off, it.output(o)->data.raw, it.output(o)->bytes) == 0;
          off += it.output(o)->bytes;
        }
        runs++;
        if (!same) {
          fails++;
          g_fail++;
        }
      }
      printf("{\"kc\":\"model\",\"model\":\"%s\",\"arena\":\"%s\",\"arena_bytes\":%u,\"runs\":%d,\"fails\":%d,\"dms_layers_per_invoke\":%.1f,"
             "\"ms_old\":%.3f,\"ms_new\":%.3f}\n",
             name, place == 0 ? "psram" : "internal", (unsigned)bytes, runs, fails, (double)hits / runs, c0 / 240000.0 / runs,
             c1 / 240000.0 / runs);
      fflush(stdout);
      heap_caps_free(ref);
    }
    heap_caps_free(arena);
  }
  heap_caps_free(copy);
}

void model_checks()
{
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "models");
  const void *ptr = nullptr;
  esp_partition_mmap_handle_t h;
  if (!part || esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &ptr, &h) != ESP_OK) {
    printf("{\"kc\":\"error\",\"what\":\"no models partition\"}\n");
    g_fail++;
    return;
  }
  const uint8_t *base = (const uint8_t *)ptr;
  const StoreHeader *hdr = (const StoreHeader *)base;
  if (memcmp(hdr->magic, "DMSM", 4) != 0) {
    printf("{\"kc\":\"error\",\"what\":\"bad models partition\"}\n");
    g_fail++;
    return;
  }
  const StoreEntry *e = (const StoreEntry *)(base + hdr->header_size);
  for (uint32_t k = 0; k < hdr->count; ++k) {
    char name[33];
    memcpy(name, e[k].name, 32);
    name[32] = 0;
    if (!strstr(name, ".tflite")) continue;
    model_check(name, base + e[k].offset, e[k].size);
  }
  esp_partition_munmap(h);
}


/* ---- instruction timings (cycles per loop iteration of 8 instructions under test) ---- */
alignas(16) int8_t g_mb[4096];
#define MB(name, body)                                                                                  \
  {                                                                                                     \
    int8_t *p = g_mb;                                                                                   \
    int n = 256;                                                                                        \
    uint32_t t0 = esp_cpu_get_cycle_count();                                                            \
    asm volatile("loopgtz %[n], 1f\n" body "1:\n" : [p] "+r"(p), [n] "+r"(n) : : "a8", "a9", "a10", "a11", "memory"); \
    uint32_t t1 = esp_cpu_get_cycle_count();                                                            \
    printf("{\"kc\":\"mb\",\"what\":\"%s\",\"cyc_per_iter\":%.2f}\n", name, (t1 - t0) / 256.0);        \
  }
void microbench()
{
  memset(g_mb, 1, sizeof g_mb);
  asm volatile("ee.zero.accx\n ee.zero.q q0\n ee.zero.q q1\n ee.zero.q q2\n ee.zero.q q3\n ee.zero.q q4\n ee.zero.q q5\n ee.zero.q q6\n ee.zero.q q7\n");
  MB("8 nop", "nop\n nop\n nop\n nop\n nop\n nop\n nop\n nop\n");
  MB("8 vmulas.accx independent regs", "ee.vmulas.s8.accx q0,q1\n ee.vmulas.s8.accx q2,q3\n ee.vmulas.s8.accx q4,q5\n ee.vmulas.s8.accx q6,q7\n"
     "ee.vmulas.s8.accx q0,q1\n ee.vmulas.s8.accx q2,q3\n ee.vmulas.s8.accx q4,q5\n ee.vmulas.s8.accx q6,q7\n");
  MB("8 vmulas.accx.ld chain (load used next instr)", "mov a8, %[p]\n"
     "ee.vmulas.s8.accx.ld.ip q7, a8, 16, q6, q0\n ee.vmulas.s8.accx.ld.ip q6, a8, 16, q7, q1\n ee.vmulas.s8.accx.ld.ip q7, a8, 16, q6, q2\n"
     "ee.vmulas.s8.accx.ld.ip q6, a8, 16, q7, q3\n ee.vmulas.s8.accx.ld.ip q7, a8, 16, q6, q4\n ee.vmulas.s8.accx.ld.ip q6, a8, 16, q7, q5\n"
     "ee.vmulas.s8.accx.ld.ip q7, a8, 16, q6, q0\n");
  MB("8 vmulas.accx.ld 3-reg rotation (load used 2 later)", "mov a8, %[p]\n"
     "ee.vmulas.s8.accx.ld.ip q5, a8, 16, q6, q0\n ee.vmulas.s8.accx.ld.ip q6, a8, 16, q7, q1\n ee.vmulas.s8.accx.ld.ip q7, a8, 16, q5, q2\n"
     "ee.vmulas.s8.accx.ld.ip q5, a8, 16, q6, q3\n ee.vmulas.s8.accx.ld.ip q6, a8, 16, q7, q4\n ee.vmulas.s8.accx.ld.ip q7, a8, 16, q5, q0\n"
     "ee.vmulas.s8.accx.ld.ip q5, a8, 16, q6, q1\n");
  MB("vld then vmulas using it x4", "mov a8, %[p]\n ee.vld.128.ip q6, a8, 16\n ee.vmulas.s8.accx q6, q0\n ee.vld.128.ip q6, a8, 16\n ee.vmulas.s8.accx q6, q0\n"
     "ee.vld.128.ip q6, a8, 16\n ee.vmulas.s8.accx q6, q0\n ee.vld.128.ip q6, a8, 16\n ee.vmulas.s8.accx q6, q0\n");
  MB("vmulas then rur (dependent) x4", "ee.vmulas.s8.accx q0,q1\n rur.accx_0 a9\n ee.vmulas.s8.accx q0,q1\n rur.accx_0 a9\n"
     "ee.vmulas.s8.accx q0,q1\n rur.accx_0 a9\n ee.vmulas.s8.accx q0,q1\n rur.accx_0 a9\n");
  MB("zero.accx + vmulas x4", "ee.zero.accx\n ee.vmulas.s8.accx q0,q1\n ee.zero.accx\n ee.vmulas.s8.accx q0,q1\n ee.zero.accx\n ee.vmulas.s8.accx q0,q1\n"
     "ee.zero.accx\n ee.vmulas.s8.accx q0,q1\n");
  MB("mull then use x4", "mull a9, a9, a9\n addi a9, a9, 1\n mull a9, a9, a9\n addi a9, a9, 1\n mull a9, a9, a9\n addi a9, a9, 1\n mull a9, a9, a9\n addi a9, a9, 1\n");
  MB("mull mulsh pairs independent x4", "mull a9, a10, a11\n mulsh a8, a10, a11\n mull a9, a10, a11\n mulsh a8, a10, a11\n"
     "mull a9, a10, a11\n mulsh a8, a10, a11\n mull a9, a10, a11\n mulsh a8, a10, a11\n");
  MB("mulsh then use x4", "mulsh a9, a9, a10\n addi a9, a9, 1\n mulsh a9, a9, a10\n addi a9, a9, 1\n mulsh a9, a9, a10\n addi a9, a9, 1\n mulsh a9, a9, a10\n addi a9, a9, 1\n");
  MB("l32i then use x4", "l32i a9, %[p], 0\n addi a10, a9, 1\n l32i a9, %[p], 4\n addi a10, a9, 1\n l32i a9, %[p], 8\n addi a10, a9, 1\n l32i a9, %[p], 12\n addi a10, a9, 1\n");
  MB("s8i x8 sequential", "s8i a9, %[p], 0\n s8i a9, %[p], 1\n s8i a9, %[p], 2\n s8i a9, %[p], 3\n s8i a9, %[p], 4\n s8i a9, %[p], 5\n s8i a9, %[p], 6\n s8i a9, %[p], 7\n");
  MB("ee.vst.128 x4 + 4 nop", "ee.vst.128.ip q0, %[p], 16\n nop\n ee.vst.128.ip q0, %[p], 16\n nop\n ee.vst.128.ip q0, %[p], -16\n nop\n ee.vst.128.ip q0, %[p], -16\n nop\n");
  MB("srai/sra/extui/addx2 x2", "srai a9, a10, 31\n sra a9, a10\n extui a9, a10, 30, 2\n addx2 a9, a10, a11\n srai a9, a10, 31\n sra a9, a10\n extui a9, a10, 30, 2\n addx2 a9, a10, a11\n");
  MB("vmulas.s8.qacc x8", "ee.vmulas.s8.qacc q0,q1\n ee.vmulas.s8.qacc q2,q3\n ee.vmulas.s8.qacc q4,q5\n ee.vmulas.s8.qacc q6,q7\n"
     "ee.vmulas.s8.qacc q0,q1\n ee.vmulas.s8.qacc q2,q3\n ee.vmulas.s8.qacc q4,q5\n ee.vmulas.s8.qacc q6,q7\n");
  MB("vmulas.s16.qacc x8", "ee.vmulas.s16.qacc q0,q1\n ee.vmulas.s16.qacc q2,q3\n ee.vmulas.s16.qacc q4,q5\n ee.vmulas.s16.qacc q6,q7\n"
     "ee.vmulas.s16.qacc q0,q1\n ee.vmulas.s16.qacc q2,q3\n ee.vmulas.s16.qacc q4,q5\n ee.vmulas.s16.qacc q6,q7\n");
  MB("movi.32.a x8", "ee.movi.32.a q0, a9, 0\n ee.movi.32.a q0, a9, 1\n ee.movi.32.a q0, a9, 2\n ee.movi.32.a q0, a9, 3\n ee.movi.32.a q1, a9, 0\n ee.movi.32.a q1, a9, 1\n ee.movi.32.a q1, a9, 2\n ee.movi.32.a q1, a9, 3\n");
  MB("st.qacc l/h x2 + 4 l32i", "ee.st.qacc_l.l.128.ip %[p], 16\n ee.st.qacc_l.h.32.ip %[p], -16\n ee.st.qacc_h.l.128.ip %[p], 16\n ee.st.qacc_h.h.32.ip %[p], -16\n"
     "l32i a9, %[p], 0\n l32i a10, %[p], 4\n l32i a11, %[p], 8\n l32i a8, %[p], 12\n");
  {
    /* ee.ld.accx.ip: ACCX from a 64-bit word, then a 16-lane dot product on top */
    alignas(16) static int8_t a[16], b[16];
    alignas(16) static int64_t init[2];
    const int64_t vals[] = {-123456789, 123456789, -1, 0, 1 << 30, -(1LL << 31) + 5, (1LL << 33) + 7};
    for (int i = 0; i < 16; ++i) {
      a[i] = (int8_t)(i - 8);
      b[i] = (int8_t)(3 * i - 20);
    }
    int32_t dot = 0;
    for (int i = 0; i < 16; ++i) dot += a[i] * b[i];
    for (int64_t v : vals) {
      init[0] = v;
      int32_t r;
      int64_t *pi = init;
      asm volatile("ee.vld.128.ip q0, %[a], 0\n ee.vld.128.ip q1, %[b], 0\n ee.ld.accx.ip %[pi], 0\n ee.vmulas.s8.accx q0, q1\n nop\n nop\n"
                   "rur.accx_0 %[r]\n"
                   : [r] "=r"(r), [pi] "+r"(pi)
                   : [a] "r"(a), [b] "r"(b)
                   : "memory");
      printf("{\"kc\":\"mb\",\"what\":\"ld.accx\",\"init\":%lld,\"got\":%ld,\"want_low32\":%ld}\n", (long long)v, (long)r, (long)(int32_t)(uint32_t)(v + dot));
    }
  }
  {
    /* unaligned 32-bit loads from internal RAM: value and cycles */
    alignas(16) static uint8_t b[64];
    for (int i = 0; i < 64; ++i) b[i] = (uint8_t)(i * 17 + 3);
    for (int off = 0; off < 4; ++off) {
      uint32_t v = 0;
      uint8_t *p = b + off;
      uint32_t t0 = esp_cpu_get_cycle_count();
      asm volatile("l32i %0, %1, 0\n" : "=r"(v) : "r"(p));
      uint32_t t1 = esp_cpu_get_cycle_count();
      uint32_t want = b[off] | b[off + 1] << 8 | b[off + 2] << 16 | (uint32_t)b[off + 3] << 24;
      printf("{\"kc\":\"mb\",\"what\":\"unaligned l32i +%d\",\"value\":\"%08" PRIx32 "\",\"want\":\"%08" PRIx32 "\",\"cyc\":%" PRIu32 "}\n", off, v,
             want, t1 - t0);
    }
    int8_t *p = (int8_t *)b + 1;
    int n = 256;
    uint32_t t0 = esp_cpu_get_cycle_count();
    asm volatile("loopgtz %[n], 1f\n l32i a9, %[p], 0\n l32i a9, %[p], 4\n l32i a9, %[p], 8\n l32i a9, %[p], 12\n"
                 "l32i a9, %[p], 16\n l32i a9, %[p], 20\n l32i a9, %[p], 24\n l32i a9, %[p], 28\n 1:\n"
                 : [p] "+r"(p), [n] "+r"(n)
                 :
                 : "a9", "memory");
    uint32_t t1 = esp_cpu_get_cycle_count();
    printf("{\"kc\":\"mb\",\"what\":\"8 unaligned l32i\",\"cyc_per_iter\":%.2f}\n", (t1 - t0) / 256.0);
  }
  fflush(stdout);
}

#include "pixel_check.inc"

void run_all()
{
  g_fail = 0;
  g_rng = 0x2545F491u;
  esp_nn_dms_reserve_old = 1;   /* one scratch for both modes */
  const int64_t t0 = esp_timer_get_time();
  microbench();
  pixel_checks();
  kernel_checks();
  model_checks();
  printf("{\"kc\":\"done\",\"fail\":%d,\"s\":%.1f,\"internal_free\":%u}\n", g_fail, (esp_timer_get_time() - t0) * 1e-6,
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  fflush(stdout);
}

void main_task(void *)
{
  g_res = new Resolver();
  g_res->AddConv2D();
  g_res->AddDepthwiseConv2D();
  g_res->AddAdd();
  g_res->AddPad();
  g_res->AddMaxPool2D();
  g_res->AddDequantize();
  g_res->AddReshape();
  g_res->AddConcatenation();
  g_res->AddFullyConnected();
  g_res->AddQuantize();
  g_res->AddLogistic();
  vTaskDelay(pdMS_TO_TICKS(3000));
  run_all();
  char line[64];
  for (;;) {
    printf("{\"kc\":\"ready\"}\n");
    fflush(stdout);
    if (!fgets(line, sizeof line, stdin)) {
      vTaskDelay(pdMS_TO_TICKS(500));
      continue;
    }
    if (strncmp(line, "go", 2) == 0) run_all();
  }
}

}  // namespace

extern "C" void app_main(void)
{
  usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  usb_serial_jtag_driver_install(&cfg);
  usb_serial_jtag_vfs_use_driver();
  setvbuf(stdin, NULL, _IONBF, 0);
  /* on core 1 like the pipeline task that runs the face model; a large stack for TFLM */
  xTaskCreatePinnedToCore(main_task, "kc", 16384, nullptr, 5, nullptr, 1);
}
