/* Mount orientation search and lock: see dpv_orient.h. */
#if ((defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)) && defined(__arm__)
#pragma GCC optimize("Os")   /* console and camera twins only: ITCM room (dpv_main.c, top); a few compares per frame */
#endif
#include "dpv_orient.h"

#include "dpv_config.h"

#include <math.h>

void dpv_orient_init(dpv_orient_t *o, uint32_t t_ms)
{
    o->k = 0;
    o->locked = 0;
    o->auto_mode = 1;
    o->try_step = 1;
    o->have_face_time = 0;
    o->t_last_face_ms = t_ms;   /* the search starts search_ms after boot if no face shows up */
    o->t_face_run_ms = t_ms;
    o->t_boot_ms = t_ms;
    o->switches = 0;
    o->search_ms = DPV_ORIENT_SEARCH_MS;
    o->lock_ms = DPV_ORIENT_LOCK_MS;
    o->gap_ms = DPV_ORIENT_GAP_MS;
    o->roll_q = 0;
    o->t_roll_ms = t_ms;
    o->roll_correct = DPV_ORIENT_ROLL_CORRECT ? 1u : 0u;
    o->roll_ms = DPV_ORIENT_ROLL_MS;
    o->roll_locked_ms = DPV_ORIENT_ROLL_LOCKED_MS;
    o->search_when_locked = DPV_ORIENT_SEARCH_LOCKED ? 1u : 0u;
}

int dpv_orient_set(dpv_orient_t *o, uint8_t k, uint32_t t_ms)
{
    if (k == 255u) {
        o->auto_mode = 1;
        o->locked = 0;
        o->have_face_time = 0;
        return 0;
    }
    if (k > 3u) return -1;
    o->auto_mode = 0;
    o->k = k;
    o->locked = 1;
    o->have_face_time = 0;
    o->try_step = 1;
    o->t_last_face_ms = t_ms;   /* give the stored orientation a full search period before trying others */
    return 0;
}

int dpv_orient_searching(const dpv_orient_t *o, uint32_t t_ms)
{
    if (o->locked && !o->search_when_locked) return 0;   /* ARCHITECTURE section 3: a locked k stays */
    return (uint32_t)(t_ms - o->t_last_face_ms) >= o->search_ms;
}

uint8_t dpv_orient_next_alternative(dpv_orient_t *o)
{
    const uint8_t alt = (uint8_t)((o->k + o->try_step) & 3u);
    o->try_step = (uint8_t)(o->try_step >= 3u ? 1u : o->try_step + 1u);
    return alt;
}

void dpv_orient_report(dpv_orient_t *o, int face, uint32_t t_ms)
{
    if (!face) return;
    if (!o->have_face_time || (uint32_t)(t_ms - o->t_last_face_ms) > o->gap_ms) o->t_face_run_ms = t_ms;   /* new run */
    o->have_face_time = 1;
    o->t_last_face_ms = t_ms;
    if (!o->locked && (uint32_t)(t_ms - o->t_face_run_ms) >= o->lock_ms) o->locked = 1;
}

int dpv_orient_roll(dpv_orient_t *o, float rotation_rad, uint32_t t_ms)
{
    const float deg = rotation_rad * (180.0f / 3.14159265f);
    int8_t q = 0;
    if (!o->roll_correct) return -1;   /* not in the contract: off unless DPV_ORIENT_ROLL_CORRECT (dpv_orient.h) */
    if (!(fabsf(deg) >= DPV_ORIENT_ROLL_DEG)) {   /* also NaN */
        o->roll_q = 0;
        return -1;
    }
    q = (int8_t)floorf(deg / 90.0f + 0.5f);   /* nearest quarter-turn: +1 = face turned clockwise on screen */
    if (q == 0) q = deg > 0.0f ? 1 : -1;
    if (q != o->roll_q) {
        o->roll_q = q;
        o->t_roll_ms = t_ms;
        return -1;
    }
    /* a locked k (2 s of face, or SET_ORIENT from the XIAO's NVS) moves only after a much longer hold: a k change makes the
     * XIAO's engine learn its attentive centre again, so a sideways slump of a few seconds must not cause one */
    if ((uint32_t)(t_ms - o->t_roll_ms) < (o->locked ? o->roll_locked_ms : o->roll_ms)) return -1;
    o->roll_q = 0;
    return (int)((o->k + (uint8_t)(q & 3)) & 3u);
}

void dpv_orient_switch(dpv_orient_t *o, uint8_t k, uint32_t t_ms)
{
    o->k = (uint8_t)(k & 3u);
    o->locked = 0;
    o->have_face_time = 0;
    o->try_step = 1;
    o->switches++;
    dpv_orient_report(o, 1, t_ms);
}
