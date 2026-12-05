/* L0 probe: see dpv_l0_probe.h. Pure parts first (host-tested), device parts only in DPV_L0_PROBE=1 builds. */
#include "dpv_l0_probe.h"
#include "dpv_mark.h"

#include <string.h>

void dpv_l0_stats(const uint32_t *v, uint32_t n, dpv_l0_stats_t *out)
{
    uint32_t s[64] = {0};
    uint32_t i, j;
    memset(out, 0, sizeof(*out));
    if (n == 0u) return;
    if (n > 64u) n = 64u;
    for (i = 0; i < n; ++i) {   /* insertion sort of a copy */
        const uint32_t x = v[i];
        for (j = i; j > 0u && s[j - 1u] > x; --j) s[j] = s[j - 1u];
        s[j] = x;
    }
    out->n = n;
    out->min = s[0];
    out->max = s[n - 1u];
    out->med = (n & 1u) ? s[n / 2u] : (uint32_t)(((uint64_t)s[n / 2u - 1u] + s[n / 2u]) / 2u);
}

void dpv_l0_ycheck(const uint8_t *buf, uint32_t y_bytes, uint32_t total, uint8_t fill, dpv_l0_ycheck_t *out)
{
    uint32_t hist[16];
    uint64_t sum = 0;
    uint32_t i, mn = 255u, mx = 0u;
    memset(out, 0, sizeof(*out));
    memset(hist, 0, sizeof(hist));
    if (y_bytes == 0u || total < y_bytes) return;
    for (i = 0; i < y_bytes; ++i) {
        const uint32_t y = buf[i];
        if (y != fill) out->written++;
        sum += y;
        if (y < mn) mn = y;
        if (y > mx) mx = y;
        hist[y >> 4]++;
    }
    for (i = y_bytes; i < total; ++i)
        if (buf[i] != fill) out->tail_changed++;
    for (i = 0; i < 16u; ++i)
        if (hist[i]) out->bins++;
    out->ymin = mn;
    out->ymax = mx;
    out->ymean = (uint32_t)(sum / y_bytes);
    out->plausible = out->written >= (uint32_t)((uint64_t)y_bytes * 9u / 10u) && out->tail_changed == 0u && mx > mn + 8u &&
                     out->bins >= 3u;
}

#if DPV_L0_PROBE && !defined(DPV_L0_HOST)
#include "WE2_core.h"
#include "WE2_device.h"
#include "common_config.h"
#include "dpv_cam.h"
#include "dpv_config.h"
#include "dpv_tflm.h"
#include "hx_drv_swreg_aon.h"
#include "hx_drv_watchdog.h"
#include "xprintf.h"

#define L0_MARK_SRAM 0x44504C30u   /* "DPL0": the SRAM-model run is in progress (AON software register APP Used1) */
#define L0_FRAME_TIMEOUT_US 500000u

static int s_hung_last_boot;
static uint32_t s_boot_mark;   /* APP Used1 as the previous boot left it */

static void feed(void)
{
    hx_drv_watchdog_update(WATCHDOG_ID_0, DPV_WDT_PERIOD_MS);
}

void dpv_l0_boot_check(void)
{
    int src = DPV_MARK_SRC_NONE;
    const uint32_t mark = dpv_mark_get(&src);
    s_hung_last_boot = (mark == L0_MARK_SRAM);
    s_boot_mark = mark;
    xprintf("l0 begin fw=%d.%d.%d n=%lu frames=%lu mark=0x%08lx mark_src=%s\r\n", DPV_FW_MAJOR, DPV_FW_MINOR, DPV_FW_PATCH,
            (unsigned long)DPV_L0_N_INVOKE, (unsigned long)DPV_L0_N_FRAMES, (unsigned long)mark, dpv_mark_src_name(src));
}

static void print_stats(const char *what, const dpv_l0_stats_t *st, uint32_t fail)
{
    xprintf("%s n=%lu med_us=%lu min_us=%lu max_us=%lu fail=%lu\r\n", what, (unsigned long)st->n, (unsigned long)st->med,
            (unsigned long)st->min, (unsigned long)st->max, (unsigned long)fail);
}

static void time_invokes(dpv_net_t *net, uint64_t (*now_us)(void), dpv_l0_stats_t *st, uint32_t *fail)
{
    uint32_t t[DPV_L0_N_INVOKE];
    uint32_t i;
    *fail = 0;
    for (i = 0; i < DPV_L0_N_INVOKE; ++i) {
        const uint64_t t0 = now_us();
        if (net->invoke(net) != 0) (*fail)++;
        t[i] = (uint32_t)(now_us() - t0);
        feed();
    }
    dpv_l0_stats(t, DPV_L0_N_INVOKE, st);
}

static const char *const k_names[DPV_MODEL_COUNT] = {"detector", "landmarks", "gaze_a", "gaze_b"};

void dpv_l0_models(dpv_net_t *nets, uint64_t (*now_us)(void))
{
    int m;
    for (m = 0; m < DPV_MODEL_COUNT; ++m) {
        dpv_l0_stats_t st;
        uint32_t fail;
        char what[48];
        if (!nets[m].ready || !nets[m].invoke) {
            xprintf("l0 model=%s src=flash status=skipped reason=not_loaded\r\n", k_names[m]);
            continue;
        }
        time_invokes(&nets[m], now_us, &st, &fail);
        xsprintf(what, "l0 model=%s src=flash", k_names[m]);
        print_stats(what, &st, fail);
    }
}

void dpv_l0_sram_model(dpv_net_t *net, uint32_t flash_addr, uint32_t bytes, uint8_t *pers, uint32_t pers_bytes,
                       uint64_t (*now_us)(void))
{
    uint8_t *const dst = (uint8_t *)DPV_L0_SRAM2_ADDR;
    dpv_l0_stats_t st;
    uint32_t fail;
    int rc;
    char what[80];
    if (s_hung_last_boot) {   /* the previous boot reset during this run: not again (no reset loop) */
        dpv_mark_set(0u);
        xprintf("l0 model=detector src=sram status=hung_last_boot reason=watchdog_during_sram_run\r\n");
        return;
    }
    if (bytes == 0u || bytes > DPV_L0_SRAM2_BYTES) {
        xprintf("l0 model=detector src=sram status=skipped reason=size_%lu\r\n", (unsigned long)bytes);
        return;
    }
    memcpy(dst, (const void *)flash_addr, bytes);   /* XIP read, SRAM2 write */
    hx_CleanDCache_by_Addr((volatile void *)dst, (int32_t)bytes);   /* the NPU reads SRAM, not the CPU cache */
    if (memcmp(dst, (const void *)flash_addr, bytes) != 0) {
        xprintf("l0 model=detector src=sram status=skipped reason=copy_differs\r\n");
        return;
    }
    feed();
    dpv_mark_set(L0_MARK_SRAM);
    rc = dpv_tflm_load(DPV_MODEL_DET, DPV_L0_SRAM2_ADDR, pers, pers_bytes, net);
    if (rc != DPV_TFLM_OK) {
        xprintf("l0 model=detector src=sram status=load_failed reason=rc_%d\r\n", rc);
    } else {
        time_invokes(net, now_us, &st, &fail);
        xsprintf(what, "l0 model=detector src=sram addr=0x%08lx bytes=%lu", (unsigned long)DPV_L0_SRAM2_ADDR, (unsigned long)bytes);
        print_stats(what, &st, fail);
    }
    dpv_mark_set(0x44505652u);   /* DPV_MARK_RUN (dpv_main.c) */
    rc = dpv_tflm_load(DPV_MODEL_DET, flash_addr, pers, pers_bytes, net);   /* the pipeline runs the detector from flash */
    xprintf("l0 model=detector src=flash reload rc=%d\r\n", rc);
}

/* ------------------------------------------------------------------------------- landmark candidates */
#if DPV_L0_CAND
#if defined(DPV_L0_CAND_EXT) && DPV_L0_CAND_EXT
#include "dpv_l0_cand_ext.h"   /* build.sh DPV_L0_CAND_HDR: a build-time copy of another candidate table */
#else
#include "dpv_l0_cand.h"
#endif
#include "dpv_models_info.h"
#include "dpv_sha256.h"

/* Hang marker (AON software register APP Used1), kept across resets: tag in bits 31..24, the run in progress (index + 1,
 * index = candidate * 3 + configuration) in bits 23..18, and in bits 17..0 the runs a previous boot hung in or saw a copy
 * change in. A run in the mask is not done again, nor are the later configurations of that candidate, so a reset during a
 * run (copy, load, invokes, checks) can happen once per run at most: no reboot loop. The stage clears the register when it
 * ends. */
#define L0_CAND_TAG 0xA5000000u
#define L0_CAND_TAG_MASK 0xFF000000u
#define L0_CAND_RUN_SHIFT 18u
#define L0_CAND_SET_MASK 0x3FFFFu
#define L0_ARENA_MARGIN (32u * 1024u)

enum { CFG_FLASH = 0, CFG_SRAM = 1, CFG_ALLSRAM = 2, CFG_N = 3 };
static const char *const k_cfg[CFG_N] = {"flash", "sram", "allsram"};
typedef char l0_cand_mask_fits[(DPV_L0_N_CANDS * CFG_N <= 18u) ? 1 : -1];

static uint32_t s_cand_mask;   /* runs not to do again (see above) */

static void cand_mark(uint32_t run_plus_one)
{
    dpv_mark_set(L0_CAND_TAG | (run_plus_one << L0_CAND_RUN_SHIFT) | s_cand_mask);
}

static int part_ok(const dpv_l0_part_t *p, const char **why)
{
    const uint8_t *src = (const uint8_t *)(DPV_XIP_BASE + p->flash_off);
    uint8_t h[32];
    if (memcmp(src + 4, "TFL3", 4) != 0) {
        *why = "absent";
        return 0;
    }
    dpv_sha256(src, p->bytes, h);
    feed();
    if (memcmp(h, p->sha256, 32) != 0) {
        *why = "sha_mismatch";
        return 0;
    }
    return 1;
}

/* CRC-32 (IEEE, as zlib.crc32), four bits at a time */
static uint32_t crc32_buf(const uint8_t *p, uint32_t n)
{
    static const uint32_t t[16] = {0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u,
                                   0x4DB26158u, 0x5005713Cu, 0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
                                   0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
    uint32_t c = 0xFFFFFFFFu, i;
    for (i = 0; i < n; ++i) {
        c ^= p[i];
        c = (c >> 4) ^ t[c & 15u];
        c = (c >> 4) ^ t[c & 15u];
        if ((i & 0xFFFFu) == 0xFFFFu) feed();
    }
    return c ^ 0xFFFFFFFFu;
}

/* The copy as the NPU sees it: write back anything the CPU wrote there, drop the cached lines, then read the SRAM. */
static void ram_view(const uint8_t *p, uint32_t n)
{
    SCB_CleanInvalidateDCache_by_Addr((volatile void *)p, (int32_t)n);
}

/* Copy a part from XIP flash to dst (SRAM2 or the top of the arena) and check the copy against flash in SRAM. */
static int place(const dpv_l0_part_t *p, uint8_t *dst)
{
    const void *src = (const void *)(DPV_XIP_BASE + p->flash_off);
    memcpy(dst, src, p->bytes);
    hx_CleanDCache_by_Addr((volatile void *)dst, (int32_t)p->bytes);   /* the NPU reads SRAM, not the CPU cache */
    feed();
    ram_view(dst, p->bytes);
    return memcmp(dst, src, p->bytes) == 0;
}

static uint32_t up32(uint32_t v)
{
    return (v + 31u) & ~31u;
}

typedef struct {
    uint32_t placed_crc, n, first, last;
    const char *changed_at;   /* first check that saw a difference from flash */
} copy_check_t;

/* Has any copy left its flash bytes? Records the first stage per copy. Returns 1 if one has. */
static int copies_changed(const dpv_l0_part_t *const p[3], const int where[3], const uint32_t addr[3], copy_check_t ck[3],
                          const char *stage)
{
    int k, any = 0;
    for (k = 0; k < 3; ++k) {
        if (where[k] == 0) continue;
        ram_view((const uint8_t *)addr[k], p[k]->bytes);
        if (memcmp((const void *)addr[k], (const void *)(DPV_XIP_BASE + p[k]->flash_off), p[k]->bytes) != 0) {
            if (!ck[k].changed_at) ck[k].changed_at = stage;
            any = 1;
        }
        feed();
    }
    return any;
}

/* One candidate in one placement: parts a, b, h loaded in slots LMK, GAZE_A, GAZE_B; each run = invoke a, move its
 * output into b's input, invoke b, move into h's input, invoke h. Returns 1 if a copy changed or the run is in the hang
 * mask (the caller skips the candidate's later configurations), else 0. */
static int cand_run(uint32_t ci, int cfg, dpv_net_t *nets, uint8_t *arena, uint32_t arena_bytes, uint32_t copy_top,
                    uint8_t *const pers[3], const uint32_t pers_bytes[3], uint64_t (*now_us)(void))
{
    static const int slot[3] = {DPV_MODEL_LMK, DPV_MODEL_GAZE_A, DPV_MODEL_GAZE_B};
    static const char *const where_name[3] = {"flash", "sram2", "sram"};
    static const char *const part_key[3] = {"a", "b", "h"};
    const dpv_l0_cand_t *c = &DPV_L0_CANDS[ci];
    const dpv_l0_part_t *const p[3] = {&DPV_L0_PARTS[c->a], &DPV_L0_PARTS[c->b], &DPV_L0_PARTS[c->h]};
    const uint32_t run = ci * CFG_N + (uint32_t)cfg;
    int where[3] = {0, 0, 0};   /* 0 flash, 1 SRAM2, 2 top of the arena */
    uint32_t addr[3], low = copy_top, used = 0, tt[DPV_L0_N_INVOKE], ta[DPV_L0_N_INVOKE], tb[DPV_L0_N_INVOKE],
                      th[DPV_L0_N_INVOKE], fail = 0, i;
    copy_check_t ck[3];
    int k, rc, changed = 0, ran = 0;
    dpv_l0_stats_t st, sa, sb, sh;
    char what[96];
    memset(ck, 0, sizeof(ck));
    if (s_cand_mask & (1u << run)) {   /* a previous boot reset during this run, or saw a copy change in it */
        xprintf("l0 model=%s cfg=%s status=hung_last_boot\r\n", c->name, k_cfg[cfg]);
        return 1;
    }
    if (cfg >= CFG_SRAM) {
        where[1] = 1;
        where[2] = 2;
    }
    if (cfg == CFG_ALLSRAM) where[0] = 2;
    if (where[1] == 1 && p[1]->bytes > DPV_L0_SRAM2_BYTES) {
        xprintf("l0 model=%s cfg=%s status=skipped reason=sram2_%lu\r\n", c->name, k_cfg[cfg], (unsigned long)p[1]->bytes);
        return 0;
    }
    for (k = 2; k >= 0; --k) {   /* top of the arena: h highest, then a below it */
        if (where[k] != 2) continue;
        if (up32(p[k]->bytes) > low) {
            low = 0;
            break;
        }
        low -= up32(p[k]->bytes);
    }
    if (low < c->arena_est + L0_ARENA_MARGIN) {
        xprintf("l0 model=%s cfg=%s status=skipped reason=arena est=%lu free=%lu\r\n", c->name, k_cfg[cfg],
                (unsigned long)c->arena_est, (unsigned long)low);
        return 0;
    }
    cand_mark(run + 1u);   /* from the first copy on: a reset anywhere in this run is seen by the next boot */
    /* TFLM gets only the arena below the copies: with the whole arena, something it writes while the parts load landed on
     * the top-of-arena copy (small little-endian integers, at a fixed place whatever the plan; board, 5786aec) */
    dpv_tflm_set_arena(arena, low);
    {
        uint32_t top = copy_top;
        for (k = 2; k >= 0; --k) {
            if (where[k] == 0) addr[k] = DPV_XIP_BASE + p[k]->flash_off;
            if (where[k] == 1) addr[k] = DPV_L0_SRAM2_ADDR;
            if (where[k] == 2) {
                top -= up32(p[k]->bytes);
                addr[k] = (uint32_t)(arena + top);
            }
            if (where[k] != 0) {
                if (!place(p[k], (uint8_t *)addr[k])) {
                    xprintf("l0 model=%s cfg=%s status=skipped reason=copy_differs part=%s\r\n", c->name, k_cfg[cfg],
                            p[k]->name);
                    goto out;
                }
                ck[k].placed_crc = crc32_buf((const uint8_t *)addr[k], p[k]->bytes);
            }
        }
    }
    for (k = 0; k < 3; ++k) {
        rc = dpv_tflm_load(slot[k], addr[k], pers[k], pers_bytes[k], &nets[slot[k]]);
        if (rc != DPV_TFLM_OK) {
            xprintf("l0 model=%s cfg=%s status=load_failed part=%s rc=%d\r\n", c->name, k_cfg[cfg], p[k]->name, rc);
            goto out;
        }
        if (dpv_tflm_arena_used(slot[k]) > used) used = dpv_tflm_arena_used(slot[k]);
        {   /* which part's load (AllocateTensors) changed a copy first: changed_at=load_a / load_b / load_h */
            static const char *const k_load[3] = {"load_a", "load_b", "load_h"};
            (void)copies_changed(p, where, addr, ck, k_load[k]);
        }
    }
    /* every range in this run, so an overlap is visible rather than assumed: the tensor arena the three parts share (from
     * its start: TFLM plans each part from there; used counts the part's persistent bytes too, which live in pers), the
     * persistent buffers and the copies */
    xprintf("l0 map model=%s cfg=%s arena=0x%08lx-0x%08lx used=0x%08lx-0x%08lx free_top=0x%08lx pers=0x%08lx-0x%08lx,"
            "0x%08lx-0x%08lx,0x%08lx-0x%08lx used_abc=%lu,%lu,%lu\r\n",
            c->name, k_cfg[cfg], (unsigned long)(uintptr_t)arena, (unsigned long)((uintptr_t)arena + low),
            (unsigned long)(uintptr_t)arena, (unsigned long)((uintptr_t)arena + used),
            (unsigned long)((uintptr_t)arena + low), (unsigned long)(uintptr_t)pers[0],
            (unsigned long)((uintptr_t)pers[0] + pers_bytes[0]), (unsigned long)(uintptr_t)pers[1],
            (unsigned long)((uintptr_t)pers[1] + pers_bytes[1]), (unsigned long)(uintptr_t)pers[2],
            (unsigned long)((uintptr_t)pers[2] + pers_bytes[2]), (unsigned long)dpv_tflm_arena_used(slot[0]),
            (unsigned long)dpv_tflm_arena_used(slot[1]), (unsigned long)dpv_tflm_arena_used(slot[2]));
    for (k = 0; k < 3; ++k)
        xprintf("l0 map model=%s cfg=%s part=%s where=%s range=0x%08lx-0x%08lx\r\n", c->name, k_cfg[cfg], part_key[k],
                where_name[where[k]], (unsigned long)addr[k], (unsigned long)(addr[k] + p[k]->bytes));
    if (used > low) {   /* a part's tensors would overwrite a copy at the top of the arena */
        xprintf("l0 model=%s cfg=%s status=skipped reason=arena_used used=%lu free=%lu\r\n", c->name, k_cfg[cfg],
                (unsigned long)used, (unsigned long)low);
        goto out;
    }
    if (nets[slot[0]].out[0].bytes != nets[slot[1]].in[0].bytes || nets[slot[1]].out[0].bytes != nets[slot[2]].in[0].bytes) {
        xprintf("l0 model=%s cfg=%s status=skipped reason=io_mismatch\r\n", c->name, k_cfg[cfg]);
        goto out;
    }
    if (copies_changed(p, where, addr, ck, "load")) {
        changed = 1;
        goto report;
    }
    for (i = 0; i < DPV_L0_N_INVOKE; ++i) {
        const uint64_t t0 = now_us();
        if (nets[slot[0]].invoke(&nets[slot[0]]) != 0) fail++;
        const uint64_t t1 = now_us();
        if (i == 0 && copies_changed(p, where, addr, ck, "invoke_a")) break;
        const uint64_t t1b = now_us();
        memmove(nets[slot[1]].in[0].data, nets[slot[0]].out[0].data, nets[slot[1]].in[0].bytes);
        if (nets[slot[1]].invoke(&nets[slot[1]]) != 0) fail++;
        const uint64_t t2 = now_us();
        if (i == 0 && copies_changed(p, where, addr, ck, "invoke_b")) break;
        const uint64_t t2b = now_us();
        memmove(nets[slot[2]].in[0].data, nets[slot[1]].out[0].data, nets[slot[2]].in[0].bytes);
        if (nets[slot[2]].invoke(&nets[slot[2]]) != 0) fail++;
        const uint64_t t3 = now_us();
        if (i == 0 && copies_changed(p, where, addr, ck, "invoke_h")) break;
        ta[i] = (uint32_t)(t1 - t0);
        tb[i] = (uint32_t)(t2 - t1b);
        th[i] = (uint32_t)(t3 - t2b);
        tt[i] = ta[i] + tb[i] + th[i];   /* the checks after the first run are not timed */
        ran++;
        feed();
    }
    changed = copies_changed(p, where, addr, ck, "run");
report:
    for (k = 0; k < 3; ++k) {   /* before and after, per copy: CRC-32 of the SRAM bytes, and where they differ from flash */
        uint32_t j, after;
        const uint8_t *a = (const uint8_t *)addr[k], *f = (const uint8_t *)(DPV_XIP_BASE + p[k]->flash_off);
        if (where[k] == 0) continue;
        ram_view(a, p[k]->bytes);
        after = crc32_buf(a, p[k]->bytes);
        for (j = 0; j < p[k]->bytes; ++j) {
            if (a[j] == f[j]) continue;
            if (!ck[k].n) ck[k].first = j;
            ck[k].last = j;
            ck[k].n++;
        }
        feed();
        xprintf("l0 crc model=%s cfg=%s part=%s where=%s addr=0x%08lx bytes=%lu before=%08lx after=%08lx same=%d "
                "changed_at=%s diff_n=%lu diff_first=%lu diff_last=%lu\r\n",
                c->name, k_cfg[cfg], part_key[k], where_name[where[k]], (unsigned long)addr[k], (unsigned long)p[k]->bytes,
                (unsigned long)ck[k].placed_crc, (unsigned long)after, after == ck[k].placed_crc && ck[k].n == 0,
                ck[k].changed_at ? ck[k].changed_at : "none", (unsigned long)ck[k].n, (unsigned long)ck[k].first,
                (unsigned long)ck[k].last);
        if (ck[k].n) {   /* what was written there (and what the flash holds): the bytes name the writer */
            char hx[2 * 48 + 1];
            uint32_t q, m = p[k]->bytes - ck[k].first < 48u ? p[k]->bytes - ck[k].first : 48u;
            static const char d16[] = "0123456789abcdef";
            for (q = 0; q < m; ++q) {
                hx[2 * q] = d16[a[ck[k].first + q] >> 4];
                hx[2 * q + 1] = d16[a[ck[k].first + q] & 15u];
            }
            hx[2 * m] = '\0';
            xprintf("l0 crcdump model=%s cfg=%s part=%s addr=0x%08lx sram=%s\r\n", c->name, k_cfg[cfg], part_key[k],
                    (unsigned long)(addr[k] + ck[k].first), hx);
            for (q = 0; q < m; ++q) {
                hx[2 * q] = d16[f[ck[k].first + q] >> 4];
                hx[2 * q + 1] = d16[f[ck[k].first + q] & 15u];
            }
            xprintf("l0 crcdump model=%s cfg=%s part=%s addr=0x%08lx flash=%s\r\n", c->name, k_cfg[cfg], part_key[k],
                    (unsigned long)(addr[k] + ck[k].first), hx);
        }
    }
    if (changed) {   /* the timings ran on weights that were not the model's: none is printed as valid */
        xprintf("l0 model=%s cfg=%s status=copy_changed runs=%lu\r\n", c->name, k_cfg[cfg], (unsigned long)ran);
        s_cand_mask |= 1u << run;
        goto out;
    }
    dpv_l0_stats(tt, DPV_L0_N_INVOKE, &st);
    dpv_l0_stats(ta, DPV_L0_N_INVOKE, &sa);
    dpv_l0_stats(tb, DPV_L0_N_INVOKE, &sb);
    dpv_l0_stats(th, DPV_L0_N_INVOKE, &sh);
    xsprintf(what, "l0 model=%s cfg=%s", c->name, k_cfg[cfg]);
    print_stats(what, &st, fail);
    xprintf("l0 model=%s cfg=%s a=%s b=%s h=%s a_med_us=%lu b_med_us=%lu h_med_us=%lu arena=%lu copies_ok=1\r\n", c->name,
            k_cfg[cfg], where_name[where[0]], where_name[where[1]], where_name[where[2]], (unsigned long)sa.med,
            (unsigned long)sb.med, (unsigned long)sh.med, (unsigned long)used);
out:
    dpv_tflm_set_arena(arena, arena_bytes);   /* the whole arena again (the shipped models are reloaded with it) */
    cand_mark(0u);
    return changed;
}

void dpv_l0_cands(dpv_net_t *nets, uint8_t *arena, uint32_t arena_bytes, uint8_t *const pers[3], const uint32_t pers_bytes[3],
                  uint64_t (*now_us)(void))
{
    static const int slot[3] = {DPV_MODEL_LMK, DPV_MODEL_GAZE_A, DPV_MODEL_GAZE_B};
    uint32_t ci;
    int cfg, k, was_ready[3];
    /* copies end below 0x341C1A80: on the board an unknown writer changed the 40 bytes at 0x341C1A88-0x341C1AAF (inside
     * s_arena, the a16w8 camera frame's place, Y row 447; no static object there) while the parts were loaded, in every
     * candidate. Everything above stays out of the copies (the a16w8 parts still fit with h in SRAM below it). */
    const uintptr_t suspect = 0x341C1A80u;
    const uint32_t copy_top = (suspect > (uintptr_t)arena && suspect < (uintptr_t)arena + arena_bytes)
                                  ? (uint32_t)(suspect - (uintptr_t)arena) : arena_bytes;
    for (k = 0; k < 3; ++k) was_ready[k] = nets[slot[k]].ready;
    s_cand_mask = 0;
    if ((s_boot_mark & L0_CAND_TAG_MASK) == L0_CAND_TAG) {   /* the previous boot reset inside this stage */
        const uint32_t r = (s_boot_mark >> L0_CAND_RUN_SHIFT) & 0x3Fu;
        s_cand_mask = s_boot_mark & L0_CAND_SET_MASK;
        if (r != 0u && r <= DPV_L0_N_CANDS * CFG_N) s_cand_mask |= 1u << (r - 1u);
    }
    xprintf("l0 cand begin n=%lu parts=%lu arena=%lu skip_mask=0x%05lx\r\n", (unsigned long)DPV_L0_N_CANDS,
            (unsigned long)DPV_L0_N_PARTS, (unsigned long)arena_bytes, (unsigned long)s_cand_mask);
    xprintf("l0 map arena=0x%08lx-0x%08lx copy_top=0x%08lx sram2=0x%08lx-0x%08lx\r\n", (unsigned long)(uintptr_t)arena,
            (unsigned long)((uintptr_t)arena + arena_bytes), (unsigned long)((uintptr_t)arena + copy_top),
            (unsigned long)DPV_L0_SRAM2_ADDR, (unsigned long)(DPV_L0_SRAM2_ADDR + DPV_L0_SRAM2_BYTES));
    for (ci = 0; ci < DPV_L0_N_CANDS; ++ci) {
        const dpv_l0_cand_t *c = &DPV_L0_CANDS[ci];
        const uint8_t idx[3] = {c->a, c->b, c->h};
        const char *why = "";
        int ok = 1;
        for (k = 0; k < 3 && ok; ++k) {
            if (!part_ok(&DPV_L0_PARTS[idx[k]], &why)) {
                xprintf("l0 model=%s status=skipped reason=%s part=%s off=0x%06lx\r\n", c->name, why, DPV_L0_PARTS[idx[k]].name,
                        (unsigned long)DPV_L0_PARTS[idx[k]].flash_off);
                ok = 0;
            }
        }
        if (!ok) continue;
        for (cfg = 0; cfg < CFG_N; ++cfg) {
            if (cand_run(ci, cfg, nets, arena, arena_bytes, copy_top, pers, pers_bytes, now_us)) {
                while (++cfg < CFG_N)   /* a copy changed (or hung): no more runs of this candidate on suspect weights */
                    xprintf("l0 model=%s cfg=%s status=skipped reason=copy_changed_earlier\r\n", c->name, k_cfg[cfg]);
            }
        }
    }
    for (k = 0; k < 3; ++k) {   /* the shipped models back in the slots they were loaded in */
        int rc;
        if (!was_ready[k]) {
            memset(&nets[slot[k]], 0, sizeof(nets[slot[k]]));
            continue;
        }
        rc = dpv_tflm_load(slot[k], DPV_XIP_BASE + DPV_MODEL_INFO[slot[k]].flash_off, pers[k], pers_bytes[k], &nets[slot[k]]);
        xprintf("l0 cand reload slot=%d rc=%d\r\n", slot[k], rc);
    }
    dpv_mark_set(0x44505652u);   /* DPV_MARK_RUN (dpv_main.c): the stage ended */
    xprintf("l0 cand end\r\n");
}
#endif

/* ---------------------------------------------------------------------------------------------- camera */
static int wait_frame(volatile uint32_t *t_lo, uint64_t (*now_us)(void), uint32_t *t)
{
    const uint64_t t0 = now_us();
    while (!g_dpv_cam_ev.frame_ready)
        if (now_us() - t0 > L0_FRAME_TIMEOUT_US) return -1;
    g_dpv_cam_ev.frame_ready = 0;
    *t = *t_lo;
    return 0;
}

static int rd16(uint16_t hi, uint32_t *v)
{
    uint8_t a = 0, b = 0;
    if (dpv_cam_reg_read(hi, &a) != 0 || dpv_cam_reg_read((uint16_t)(hi + 1u), &b) != 0) return -1;
    *v = ((uint32_t)a << 8) | b;
    return 0;
}

static int wr16(uint16_t hi, uint32_t v)
{
    return (dpv_cam_reg_write(hi, (uint8_t)(v >> 8)) | dpv_cam_reg_write((uint16_t)(hi + 1u), (uint8_t)v)) ? -1 : 0;
}

/* Frame-ready to frame-ready with the capture re-triggered straight away (the probe does no work between frames). */
static void cadence(const char *cfg, volatile uint32_t *t_lo, uint64_t (*now_us)(void))
{
    uint32_t dt[DPV_L0_N_FRAMES], prev = 0, t = 0, vts = 0, expo = 0, i, n = 0, timeouts = 0;
    dpv_l0_stats_t st;
    for (i = 0; i < DPV_L0_WARMUP_FRAMES + DPV_L0_N_FRAMES + 1u && n < DPV_L0_N_FRAMES; ++i) {
        if (wait_frame(t_lo, now_us, &t) != 0) {
            timeouts++;
            dpv_cam_capture();
            continue;
        }
        dpv_cam_capture();
        feed();
        if (i > DPV_L0_WARMUP_FRAMES) dt[n++] = t - prev;
        prev = t;
    }
    dpv_l0_stats(dt, n, &st);
    (void)rd16(0x380E, &vts);
    (void)rd16(0x3A02, &expo);
    xprintf("l0 cam cfg=%s vts=0x%04lx expo_max=0x%04lx n=%lu med_us=%lu min_us=%lu max_us=%lu timeouts=%lu\r\n", cfg,
            (unsigned long)vts, (unsigned long)expo, (unsigned long)st.n, (unsigned long)st.med, (unsigned long)st.min,
            (unsigned long)st.max, (unsigned long)timeouts);
}

void dpv_l0_camera(uint8_t *frame, volatile uint32_t *t_lo, uint64_t (*now_us)(void))
{
    /* registers changed here, read first and written back afterwards: VTS (0x380E/F), AEC maximum exposure 60 Hz
     * (0x3A02/03) and 50 Hz (0x3A14/15) in lines, AEC control 0x3A00 (bit 2 night mode: frame extension) */
    static const uint16_t regs[] = {0x380E, 0x380F, 0x3A02, 0x3A03, 0x3A14, 0x3A15, 0x3A00};
    uint8_t saved[sizeof(regs) / sizeof(regs[0])], v = 0;
    uint8_t *const sram2 = (uint8_t *)DPV_L0_SRAM2_ADDR;
    dpv_l0_ycheck_t yc;
    uint32_t t = 0, i;
    int ok = 1;
    for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i)
        if (dpv_cam_reg_read(regs[i], &saved[i]) != 0) ok = 0;
    if (!ok) xprintf("l0 cam status=reg_read_failed\r\n");

    cadence("table", t_lo, now_us);
    if (ok) {
        (void)wr16(0x380E, 0x03D8);
        cadence("vts_03d8", t_lo, now_us);
        (void)dpv_cam_reg_write(0x3A00, (uint8_t)(saved[6] & ~0x04u));   /* no night-mode frame extension */
        (void)wr16(0x3A02, 0x01F8 - 4u);                                  /* exposure at most VTS - 4 lines */
        (void)wr16(0x3A14, 0x01F8 - 4u);
        (void)wr16(0x380E, 0x01F8);
        cadence("vts_01f8_aeccap", t_lo, now_us);
        for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i) (void)dpv_cam_reg_write(regs[i], saved[i]);
        for (i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i)
            if (dpv_cam_reg_read(regs[i], &v) != 0 || v != saved[i]) ok = 0;
        xprintf("l0 cam restore ok=%d vts=0x%02x%02x\r\n", ok, saved[0], saved[1]);
    }

    /* (d) one frame with WDMA3 writing the Y plane only (HW5x5 YUV400) into SRAM2, between two captures */
    if (wait_frame(t_lo, now_us, &t) != 0) {
        xprintf("l0 wdma3 status=no_frame\r\n");
    } else {
        memset(sram2, DPV_L0_FILL, DPV_L0_SRAM2_BYTES);
        hx_CleanDCache_by_Addr((volatile void *)sram2, (int32_t)DPV_L0_SRAM2_BYTES);
        dpv_cam_dp_setup_at(DPV_L0_SRAM2_ADDR, 1);
        dpv_cam_capture();
        if (wait_frame(t_lo, now_us, &t) != 0) {
            xprintf("l0 wdma3 status=timeout\r\n");
        } else {
            hx_InvalidateDCache_by_Addr((volatile void *)sram2, (int32_t)DPV_L0_SRAM2_BYTES);
            dpv_l0_ycheck(sram2, DPV_CAM_W * DPV_CAM_H, DPV_L0_SRAM2_BYTES, DPV_L0_FILL, &yc);
            xprintf("l0 wdma3 addr=0x%08lx y_bytes=%lu written=%lu tail_changed=%lu ymin=%lu ymax=%lu ymean=%lu bins=%lu "
                    "plausible=%d\r\n",
                    (unsigned long)DPV_L0_SRAM2_ADDR, (unsigned long)(DPV_CAM_W * DPV_CAM_H), (unsigned long)yc.written,
                    (unsigned long)yc.tail_changed, (unsigned long)yc.ymin, (unsigned long)yc.ymax, (unsigned long)yc.ymean,
                    (unsigned long)yc.bins, yc.plausible);
        }
        feed();
    }
    (void)frame;
    dpv_cam_dp_setup(0);   /* the normal datapath (YUV420 into the frame buffer) and one capture for the pipeline */
    dpv_cam_capture();
}

void dpv_l0_end(void)
{
    xprintf("l0 end\r\n");
}
#endif
