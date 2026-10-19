/* kernel_check part 3 (included by kernel_check.cc): the per-pixel passes over a camera frame in PSRAM -
 * the image-quality statistics and the compact crop - against frozen copies of the firmware 3.5 code
 * (ref_*.c), bit for bit, and their times with the frame's cache lines dropped first (a fresh camera
 * frame: the driver invalidates them). */
constexpr int FW = 640, FH = 480;
constexpr size_t FBYTES = (size_t)FW * FH * 2;

/* write the frame back and drop its lines from the data cache */
void cold(const void *p, size_t n)
{
  esp_cache_msync((void *)p, n, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_TYPE_DATA);
  esp_cache_msync((void *)p, n, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_DATA);
}

void fill_frame(uint8_t *f, int kind)
{
  for (size_t i = 0; i < FBYTES; i += 2) {
    const int x = (int)((i / 2) % FW), y = (int)((i / 2) / FW);
    uint16_t v;
    if (kind == 0) {
      v = (uint16_t)rnd();
    } else {   /* smooth gradients with a little noise: a face-like image's statistics */
      const int r = (x / 3 + y / 5 + (int)(rnd() & 3)) & 31, g = (y / 4 + (int)(rnd() & 3)) & 63, b = (x / 6 + (int)(rnd() & 1)) & 31;
      v = (uint16_t)(r << 11 | g << 5 | b);
    }
    f[i] = (uint8_t)(v >> 8);   /* big-endian, as the camera delivers it */
    f[i + 1] = (uint8_t)v;
  }
}

template <typename F> void time_ms(const char *what, const uint8_t *frame, int reps, F fn)
{
  uint32_t best = UINT32_MAX;
  for (int r = 0; r < reps; ++r) {
    cold(frame, FBYTES);
    uint32_t t0 = esp_cpu_get_cycle_count();
    fn();
    best = std::min(best, esp_cpu_get_cycle_count() - t0);
  }
  printf("{\"kc\":\"px_time\",\"what\":\"%s\",\"ms\":%.3f}\n", what, best / 240e3);
}

void pixel_checks()
{
  uint8_t *frame = (uint8_t *)heap_caps_aligned_alloc(64, FBYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  int8_t *c0 = (int8_t *)heap_caps_aligned_alloc(16, 3 * 128 * 128, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  int8_t *c1 = (int8_t *)heap_caps_aligned_alloc(16, 3 * 128 * 128, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!frame || !c0 || !c1) {
    printf("{\"kc\":\"error\",\"what\":\"pixel_checks alloc\"}\n");
    g_fail++;
    return;
  }
  const uint16_t *px = (const uint16_t *)frame;

  /* image quality: random boxes and steps on random and smooth frames; the mean-only pass equals the
   * statistics' mean */
  int iq_fail = 0, iq_n = 0;
  for (int kind = 0; kind < 2; ++kind) {
    fill_frame(frame, kind);
    for (int t = 0; t < 300; ++t) {
      int x0 = rnd_range(-20, FW - 1), y0 = rnd_range(-20, FH - 1);
      int x1 = rnd_range(x0 + 1, FW + 20), y1 = rnd_range(y0 + 1, FH + 20);
      if (t < 20) { x0 = 0; y0 = 0; x1 = FW; y1 = FH; }
      const int step = t % 5 == 0 ? 2 : rnd_range(1, 9);
      float m0, v0, m1, v1, mm;
      const int n0 = ref_iq_luma_stats_rgb565(px, FW, FH, x0, y0, x1, y1, step, &m0, &v0);
      const int n1 = iq_luma_stats_rgb565(px, FW, FH, x0, y0, x1, y1, step, &m1, &v1);
      const int n2 = iq_luma_mean_rgb565(px, FW, FH, x0, y0, x1, y1, step, &mm);
      iq_n++;
      if (n0 != n1 || n0 != n2 || memcmp(&m0, &m1, 4) || memcmp(&v0, &v1, 4) || memcmp(&m0, &mm, 4)) {
        if (iq_fail++ < 5)
          printf("{\"kc\":\"iq_mismatch\",\"box\":[%d,%d,%d,%d],\"step\":%d,\"ref\":[%d,%.9g,%.9g],\"new\":[%d,%.9g,%.9g,%d,%.9g]}\n", x0, y0, x1, y1,
                 step, n0, (double)m0, (double)v0, n1, (double)m1, (double)v1, n2, (double)mm);
      }
    }
  }
  g_fail += iq_fail;
  printf("{\"kc\":\"iq\",\"cases\":%d,\"fails\":%d}\n", iq_n, iq_fail);

  /* the crop: random rectangles (inside, across the edges, outside), flips, row splits */
  const mp_image_t img = {frame, FW, FH, MP_PIX_RGB565_BE};
  int cr_fail = 0, cr_n = 0;
  static mp_crop_ws_t ws;
  for (int kind = 0; kind < 2; ++kind) {
    fill_frame(frame, kind);
    for (int t = 0; t < 400; ++t) {
      const int sizes[3][3] = {{96, 96, 4}, {64, 32, 4}, {128, 128, 4}};
      const int *sz = sizes[t % 3];
      mp_rect_t r;
      r.cx = (float)rnd_range(-100, FW + 100) + (float)(rnd() % 1000) * 1e-3f;
      r.cy = (float)rnd_range(-100, FH + 100) + (float)(rnd() % 1000) * 1e-3f;
      r.w = (float)rnd_range(8, 700) + (float)(rnd() % 1000) * 1e-3f;
      r.h = t % 2 ? r.w : r.w * 0.5f;
      r.rotation = (float)((int)(rnd() % 6284) - 3142) * 1e-3f;
      if (t % 4 == 0) r.rotation = 0.0f;
      r.flip = (int)(rnd() & 1);
      memset(c0, 0x55, 3 * 128 * 128);
      memset(c1, 0x33, 3 * 128 * 128);
      const int n = sz[0] * sz[1] * 3;
      ref_mp_crop_compact(&img, &r, sz[0], sz[1], sz[2], c0);
      const int split = (rnd_range(0, sz[1] / sz[2])) * sz[2];
      mp_crop_compact_rows(&img, &r, sz[0], sz[1], sz[2], c1, nullptr, 0, split);
      mp_crop_compact_rows(&img, &r, sz[0], sz[1], sz[2], c1, &ws, split, sz[1]);
      cr_n++;
      if (memcmp(c0, c1, n)) {
        if (cr_fail++ < 5)
          printf("{\"kc\":\"crop_mismatch\",\"rect\":[%.3f,%.3f,%.3f,%.3f,%.4f,%d],\"size\":[%d,%d]}\n", (double)r.cx, (double)r.cy, (double)r.w,
                 (double)r.h, (double)r.rotation, r.flip, sz[0], sz[1]);
      }
    }
  }
  /* the detector's letterbox (mp_letterbox_roi of 640 x 480: a 640 x 640 square, 16 padding rows top and bottom) */
  fill_frame(frame, 1);
  const mp_rect_t lb = {320.f, 240.f, 640.f, 640.f, 0.0f, 0};
  ref_mp_crop_compact(&img, &lb, 128, 128, 4, c0);
  mp_crop_compact(&img, &lb, 128, 128, 4, c1);
  cr_n++;
  if (memcmp(c0, c1, 3 * 128 * 128)) {
    printf("{\"kc\":\"crop_mismatch\",\"what\":\"letterbox\"}\n");
    cr_fail++;
  }
  g_fail += cr_fail;
  printf("{\"kc\":\"crop\",\"cases\":%d,\"fails\":%d}\n", cr_n, cr_fail);

  /* times on one core, nothing else running */
  float m, v;
  const mp_rect_t face = {320.f, 240.f, 200.f, 200.f, 0.1f, 0};
  const mp_rect_t eye = {300.f, 220.f, 60.f, 30.f, 0.05f, 1};
  time_ms("iq_face_box_step2", frame, 5, [&] { iq_luma_stats_rgb565(px, FW, FH, 220, 110, 420, 360, 2, &m, &v); });
  time_ms("iq_scene_stats_step8_ref", frame, 5, [&] { ref_iq_luma_stats_rgb565(px, FW, FH, 0, 0, FW - 1, FH - 1, 8, &m, &v); });
  time_ms("iq_scene_mean_step8", frame, 5, [&] { iq_luma_mean_rgb565(px, FW, FH, 0, 0, FW - 1, FH - 1, 8, &m); });
  time_ms("crop_face_96", frame, 5, [&] { mp_crop_compact(&img, &face, 96, 96, 4, c1); });
  time_ms("crop_eye_64x32", frame, 5, [&] { mp_crop_compact(&img, &eye, 64, 32, 4, c1); });
  time_ms("crop_letterbox_128_ref", frame, 3, [&] { ref_mp_crop_compact(&img, &lb, 128, 128, 4, c0); });
  time_ms("crop_letterbox_128", frame, 3, [&] { mp_crop_compact(&img, &lb, 128, 128, 4, c1); });
  fflush(stdout);
  heap_caps_free(frame);
  heap_caps_free(c0);
  heap_caps_free(c1);
}
