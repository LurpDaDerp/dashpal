/* see dpv_stagedbg.h */
#include "dpv_config.h"

#if defined(DPV_STAGE_DBG) && DPV_STAGE_DBG

#include "dpv_stagedbg.h"

#include <string.h>

dpv_sd_t g_dpv_sd;

static const char *const k_names[DPV_SD_N] = {"y", "uv", "det_in", "det_out", "lmk_in", "lmk_out", "lm", "meas", "gz_in", "gz_out",
                                              "gaze"};

/* CRC-32 (IEEE, zlib.crc32 chaining: crc32(b, crc32(a)) == crc32(a + b)), four bits at a time */
static uint32_t crc32_step(uint32_t crc, const uint8_t *p, uint32_t n)
{
    static const uint32_t t[16] = {0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u,
                                   0x4DB26158u, 0x5005713Cu, 0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
                                   0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
    uint32_t c = ~crc, i;
    for (i = 0; i < n; ++i) {
        c ^= p[i];
        c = (c >> 4) ^ t[c & 15u];
        c = (c >> 4) ^ t[c & 15u];
    }
    return ~c;
}

void dpv_sd_begin(void)
{
    const uint8_t on = g_dpv_sd.on;
    memset(&g_dpv_sd, 0, sizeof(g_dpv_sd));
    g_dpv_sd.on = on;
}

void dpv_sd_add(int stage, const void *p, uint32_t n)
{
    if (!g_dpv_sd.on || stage < 0 || stage >= DPV_SD_N || !p) return;
    g_dpv_sd.crc[stage] = crc32_step(g_dpv_sd.crc[stage], (const uint8_t *)p, n);
    g_dpv_sd.bytes[stage] += n;
    g_dpv_sd.calls[stage]++;
}

void dpv_sd_add_rows(int stage, const uint8_t *p, int width, int stride, int rows)
{
    int r;
    if (!g_dpv_sd.on || !p) return;
    for (r = 0; r < rows; ++r) {
        if (stage < 0 || stage >= DPV_SD_N) return;
        g_dpv_sd.crc[stage] = crc32_step(g_dpv_sd.crc[stage], p + (long)r * stride, (uint32_t)width);
        g_dpv_sd.bytes[stage] += (uint32_t)width;
    }
    g_dpv_sd.calls[stage]++;
}

const char *dpv_sd_name(int stage)
{
    return stage >= 0 && stage < DPV_SD_N ? k_names[stage] : "?";
}

#endif
