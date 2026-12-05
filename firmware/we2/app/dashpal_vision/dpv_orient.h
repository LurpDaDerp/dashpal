/*
 * Mount orientation search and lock (docs/rewrite/ARCHITECTURE.md section 3).
 *
 * - The pipeline runs in the virtual upright camera of quarter-turn k (mpgraph orient_k).
 * - While a face is seen (detector hit or a tracked landmark run with presence >= 0.5) at the current k, nothing changes.
 * - After DPV_ORIENT_SEARCH_MS without a face, every detector frame also tries one other quarter-turn, in turn
 *   (k+1, k+2, k+3, ...). A hit at another quarter-turn makes it the current k (the tracker is reset by the caller).
 * - When a face has been seen at the current k for DPV_ORIENT_LOCK_MS (gaps under DPV_ORIENT_GAP_MS tolerated), k is
 *   locked. HEALTH reports k and the lock; the XIAO stores the locked k and sends it back at boot with SET_ORIENT.
 * - SET_ORIENT k (0-3) starts at k and marks it locked; SET_ORIENT 255 (auto) clears the lock and keeps the current k.
 * - A locked k stays: no search runs while locked (contract). The XIAO unlocks with SET_ORIENT 255.
 *
 * Two behaviours that are NOT in the contract sit behind build flags, both off by default (T6 review: the architecture
 * owner picks the defaults and, if wanted, adds them to ARCHITECTURE.md section 3). The host tests run both settings.
 *   DPV_ORIENT_SEARCH_LOCKED=1  the search also runs while locked, after DPV_ORIENT_SEARCH_MS without a face, so a stale
 *                               stored k cannot blind the device. Risk: another face at another angle (a passenger in a
 *                               parked car, a false detection in an empty car) can switch k, and the XIAO stores it.
 *   DPV_ORIENT_ROLL_CORRECT=1   roll correction. BlazeFace and the landmark ROI rotation also find a face turned by a
 *                               quarter-turn (T5 measured score 0.78 for a 90-degree turn), so on a sideways mount "no face"
 *                               never happens, the search never starts, k = 0 locks and the gaze model sees a turned face.
 *                               With the flag, a tracked face roll (landmark ROI rotation, 33 -> 263) beyond
 *                               DPV_ORIENT_ROLL_DEG for DPV_ORIENT_ROLL_MS moves k by the nearest quarter-turn; while k is
 *                               locked the roll must hold for DPV_ORIENT_ROLL_LOCKED_MS (30 s) instead, so a sideways slump
 *                               does not turn the frame under the XIAO's engine (which learns its centre again on any
 *                               orient_k change). No real driver holds a 60-degree head roll for a second.
 *   Without either flag a sideways mount locks k = 0 with a turned face: this is the contract gap reported in T6.md.
 */
#ifndef DPV_ORIENT_H
#define DPV_ORIENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t k;                /* current quarter-turn */
    uint8_t locked;
    uint8_t auto_mode;        /* 1 after SET_ORIENT 255 or at boot */
    uint8_t try_step;         /* next alternative offset (1..3) */
    uint8_t have_face_time;
    uint32_t t_last_face_ms;  /* last face at the current k */
    uint32_t t_face_run_ms;   /* start of the current run of faces at k */
    uint32_t t_boot_ms;
    uint32_t switches;        /* orientation changes made by the search or the roll correction */
    int8_t roll_q;            /* quarter-turn suggested by the current run of large rolls (0 = none) */
    uint32_t t_roll_ms;       /* start of that run */
    uint32_t search_ms, lock_ms, gap_ms;
    uint8_t roll_correct;         /* DPV_ORIENT_ROLL_CORRECT (run-time copy so the host tests can switch it) */
    uint8_t search_when_locked;   /* DPV_ORIENT_SEARCH_LOCKED */
    uint32_t roll_ms;             /* DPV_ORIENT_ROLL_MS: the roll hold while k is not locked */
    uint32_t roll_locked_ms;      /* DPV_ORIENT_ROLL_LOCKED_MS: the roll hold while k is locked */
} dpv_orient_t;

void dpv_orient_init(dpv_orient_t *o, uint32_t t_ms);
/* SET_ORIENT: k 0..3 or 255. Returns 0, or -1 for a bad value. */
int dpv_orient_set(dpv_orient_t *o, uint8_t k, uint32_t t_ms);
/* 1 if the search is active (no face at k for search_ms). */
int dpv_orient_searching(const dpv_orient_t *o, uint32_t t_ms);
/* The alternative quarter-turn to try on this detector frame (only meaningful while searching). Advances the rotation. */
uint8_t dpv_orient_next_alternative(dpv_orient_t *o);
/* Report the frame's outcome at the current k: face 1/0. */
void dpv_orient_report(dpv_orient_t *o, int face, uint32_t t_ms);
/* Roll of the tracked face (radians, MediaPipe ROI rotation in the virtual image). Returns the quarter-turn to switch to,
 * or -1. The caller switches with dpv_orient_switch and resets the tracker. */
int dpv_orient_roll(dpv_orient_t *o, float rotation_rad, uint32_t t_ms);
/* A face was found at alternative quarter-turn k: switch to it (the caller resets the tracker). */
void dpv_orient_switch(dpv_orient_t *o, uint8_t k, uint32_t t_ms);

#ifdef __cplusplus
}
#endif

#endif /* DPV_ORIENT_H */
