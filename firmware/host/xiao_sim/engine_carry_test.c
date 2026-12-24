/* Host test of the event carry in main/app_engine.c (tests/test_fw_engine_glue.py builds and runs it).
 *
 * The engine can give AED_MAX_EVENTS (24) events in one output; dms_output_t holds DMS_MAX_EVENTS (16). This links
 * app_engine.c against a stand-in bridge (the aed_* functions below) that returns a scripted number of events per call,
 * and checks that every event reaches the platform once, in order, with the rest carried into the next outputs (a frame,
 * a tick, or the trip's end). Prints one line per check and "OK" at the end; exit 1 on the first failure. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "app_engine.h"
#include "app_engine_dms.h"

/* ---------------------------------------------------------------- the stand-in bridge */
static int s_next_n;      /* events in the next output */
static int s_serial;      /* every event's value is its serial number, so order and loss show */
static double s_t;

int aed_init(void) { return 0; }
size_t aed_state_bytes(void) { return 0; }

static void fill(double t_s, aed_out_t *o)
{
    memset(o, 0, sizeof *o);
    o->t = t_s;
    o->eyes_closed = -1;
    o->offroad = -1;
    o->status = 3;
    o->camera_ok = 1;
    o->n_events = s_next_n;
    for (int i = 0; i < s_next_n; ++i) {
        aed_event_t *e = &o->events[i];
        e->id = 12;   /* GLANCE */
        e->t = e->t_start = t_s;
        e->value = (double)s_serial++;
        e->detail = "";
    }
}

int aed_step(const dp_frame_t *f, double t_s, const aed_ctx_t *ctx, aed_out_t *o)
{
    (void)f;
    (void)ctx;
    fill(t_s, o);
    return 0;
}
void aed_tick(double t_s, const aed_ctx_t *ctx, aed_out_t *o)
{
    (void)ctx;
    fill(t_s, o);
}
void aed_recalibrate(double t_s) { (void)t_s; }
int aed_tag_last_alert(double t_s)
{
    (void)t_s;
    return 0;
}
void aed_reset(void) {}
uint32_t aed_overflows(void) { return 0; }
uint32_t aed_events_lost(void) { return 0; }
uint32_t aed_dropped(void) { return 0; }

/* ---------------------------------------------------------------- the checks */
static int s_expect;   /* the serial number the platform must see next */

static int take(const app_engine_out_t *o, int want_n, const char *what)
{
    if (o->out.n_events != want_n) {
        printf("FAIL %s: %d events, want %d\n", what, o->out.n_events, want_n);
        return 1;
    }
    for (int i = 0; i < o->out.n_events; ++i) {
        const double v = o->out.events[i].value;
        if (v != (double)s_expect) {
            printf("FAIL %s: event %d has serial %.0f, want %d\n", what, i, v, s_expect);
            return 1;
        }
        s_expect++;
    }
    printf("ok %s: %d events\n", what, want_n);
    return 0;
}

int main(void)
{
    static app_engine_out_t o;
    app_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.speed_kmh = NAN;
    dp_frame_t f;
    memset(&f, 0, sizeof f);
    if (app_engine_init(NULL) != 0) return 1;

    s_t = 1.0;
    s_next_n = 24;   /* a full engine output: 16 now, 8 carried */
    app_engine_frame(&f, s_t, &ctx, &o);
    if (take(&o, 16, "frame with 24 events")) return 1;
    s_next_n = 3;    /* the 8 carried go first, then the 3 new ones */
    app_engine_tick(s_t += 0.25, &ctx, &o);
    if (take(&o, 11, "tick after it (8 carried + 3)")) return 1;

    s_next_n = 24;   /* two full outputs in a row: 16, then 8 carried + 8 of the next 24 (16 carried) */
    app_engine_frame(&f, s_t += 0.1, &ctx, &o);
    if (take(&o, 16, "frame with 24 events (again)")) return 1;
    app_engine_frame(&f, s_t += 0.1, &ctx, &o);
    if (take(&o, 16, "frame with 24 more (8 carried + 8, 16 carried)")) return 1;
    s_next_n = 0;
    app_engine_tick(s_t += 0.25, &ctx, &o);
    if (take(&o, 16, "tick: the 16 carried")) return 1;
    app_engine_tick(s_t += 0.25, &ctx, &o);
    if (take(&o, 0, "tick: nothing left")) return 1;

    s_next_n = 20;   /* the trip ends with 4 still carried: they go out with the trip's end */
    app_engine_frame(&f, s_t += 0.1, &ctx, &o);
    if (take(&o, 16, "frame with 20 events")) return 1;
    app_engine_end_trip(s_t + 1.0, &o);
    if (take(&o, 4, "trip end: the 4 carried")) return 1;
    app_engine_end_trip(s_t + 2.0, &o);
    if (take(&o, 0, "trip end again: nothing")) return 1;

    app_engine_stats_t st;
    app_engine_get_stats(&st);
    if (st.events_truncated != 0) {
        printf("FAIL events_truncated %u, want 0\n", (unsigned)st.events_truncated);
        return 1;
    }
    dms_summary_t sum;
    app_engine_summary(s_t + 2.0, &sum);
    if (sum.counts[12] != s_expect) {
        printf("FAIL summary counts %d GLANCE, want %d (every delivered event once)\n", sum.counts[12], s_expect);
        return 1;
    }
    printf("ok summary: %d GLANCE counted once each\n", s_expect);

    s_next_n = 24;   /* a new trip clears what is still carried, and counts it as lost */
    app_engine_frame(&f, s_t += 0.1, &ctx, &o);
    if (take(&o, 16, "frame with 24 events before a new trip")) return 1;
    app_engine_new_trip();
    app_engine_get_stats(&st);
    if (st.events_truncated != 8) {
        printf("FAIL events_truncated %u after a new trip, want 8\n", (unsigned)st.events_truncated);
        return 1;
    }
    printf("ok new trip: 8 carried events counted as lost\n");
    printf("OK\n");
    return 0;
}
