/* The tracking gate (track_gate.h).  Pure C99. */
#include "track_gate.h"

#include <string.h>

void track_cfg_defaults(track_cfg_t *c)
{
    c->motion_min_level = 1;
    c->motion_on_frac = 0.5;
    c->motion_window_ms = 3000u;
    c->motion_hold_ms = 30000u;
    c->new_trip_idle_ms = 300000u;
}

void track_gate_init(track_gate_t *g, const track_cfg_t *cfg)
{
    memset(g, 0, sizeof *g);
    if (cfg) g->cfg = *cfg;
    else track_cfg_defaults(&g->cfg);
}

int track_gate_level_of(uint16_t flags)
{
    if (!(flags & TRACK_FF_MOTION_OK)) return -1;
    return (int)((flags & TRACK_FF_MOTION_MASK) >> TRACK_FF_MOTION_SHIFT);
}

/* the samples of the window that ends at now_ms: their count and how many moved */
static void window_counts(const track_gate_t *g, uint32_t now_ms, int *n, int *moved)
{
    *n = *moved = 0;
    for (int i = 0; i < g->n; ++i) {
        const int k = (g->head + TRACK_RING - 1 - i) % TRACK_RING;   /* newest first */
        if ((uint32_t)(now_ms - g->t_ms[k]) >= g->cfg.motion_window_ms) break;
        ++*n;
        *moved += g->moved[k];
    }
}

void track_gate_sample(track_gate_t *g, uint32_t now_ms, int level)
{
    if (level < 0) return;
    g->level = (uint8_t)(level > 3 ? 3 : level);
    g->t_ms[g->head] = now_ms;
    g->moved[g->head] = (uint8_t)(level >= g->cfg.motion_min_level);
    g->head = (uint8_t)((g->head + 1) % TRACK_RING);
    if (g->n < TRACK_RING) g->n++;
    int n, moved;
    window_counts(g, now_ms, &n, &moved);
    if (n >= TRACK_MIN_SAMPLES && (double)moved >= g->cfg.motion_on_frac * (double)n) {
        g->met = 1;
        g->met_ms = now_ms;
    }
}

int track_gate_moving(const track_gate_t *g, uint32_t now_ms)
{
    return g->met && (uint32_t)(now_ms - g->met_ms) < g->cfg.motion_hold_ms;
}

int track_gate_frac_x100(const track_gate_t *g, uint32_t now_ms, int *n_samples)
{
    int n, moved;
    window_counts(g, now_ms, &n, &moved);
    if (n_samples) *n_samples = n;
    return n ? (moved * 100 + n / 2) / n : 0;
}

void track_gate_note_recal(track_gate_t *g)
{
    if (g->started && !g->on) g->off_recal = 1;
}

void track_gate_set_test(track_gate_t *g, int on) { g->test = (uint8_t)(on != 0); }

void track_gate_update(track_gate_t *g, uint32_t now_ms, int pairing, int drive, int cap, track_step_t *out)
{
    int on, why;
    if (g->test) { on = 1; why = TRACK_WHY_TEST; }
    else if (pairing) { on = 0; why = TRACK_WHY_PAIRING; }
    else if (drive == TRACK_DRIVE_ACTIVE) { on = 1; why = TRACK_WHY_DRIVE; }
    else if (drive == TRACK_DRIVE_IDLE) { on = 0; why = TRACK_WHY_NO_DRIVE; }
    else if (!cap) { on = 1; why = TRACK_WHY_ALWAYS; }
    else if (track_gate_moving(g, now_ms)) { on = 1; why = TRACK_WHY_MOVING; }
    else { on = 0; why = TRACK_WHY_STILL; }

    memset(out, 0, sizeof *out);
    out->on = on;
    out->why = why;
    out->changed = !g->started || on != g->on || why != g->why;
    if (g->started && on && !g->on) {   /* tracking starts again */
        out->off_for_ms = now_ms - g->off_ms;
        out->new_trip = (why == TRACK_WHY_DRIVE && g->off_idle) || out->off_for_ms >= g->cfg.new_trip_idle_ms;
        out->recalibrate = !out->new_trip && g->off_pairing && !g->off_recal;
    }
    if (!on && (!g->started || g->on)) {   /* a standby starts */
        g->off_ms = now_ms;
        g->off_pairing = g->off_idle = g->off_recal = 0;
    }
    if (!on) {
        if (why == TRACK_WHY_PAIRING) g->off_pairing = 1;
        if (why == TRACK_WHY_NO_DRIVE) g->off_idle = 1;
    }
    g->started = 1;
    g->on = (uint8_t)on;
    g->why = (uint8_t)why;
}

const char *track_gate_why_name(int why)
{
    static const char *const N[] = {"always", "moving", "drive", "pairing", "no_drive", "still", "test"};
    return why >= 0 && why <= TRACK_WHY_TEST ? N[why] : "?";
}
