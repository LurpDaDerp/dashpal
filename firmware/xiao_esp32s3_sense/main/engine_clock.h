/* One monotonic clock for the engine task (pure C99, host-tested; docs/rewrite/tracks/AUDIT.md).
 *
 * A FRAME reaches the engine with its capture time mapped to XIAO uptime (link_clock.h), about 0.1-0.25 s before it arrives
 * (estimate). A tick (no FRAME for a while) must not be stamped with XIAO "now": the next FRAME's output would then be
 * computed at an earlier time, and a critical level that steps every 2 s would step back for an output (the phone would get
 * ALERT levels 3, 2, 3). So a tick is due only when no FRAME has ARRIVED for tick_s, and it is stamped now minus the last
 * FRAME's capture-to-arrival lag, on the FRAMEs' time base. A tick never goes back past the last output, and a FRAME that
 * is later than the previous FRAME but not later than a tick's output is moved to just after that output. A FRAME not later
 * than the previous FRAME is passed unchanged: the engine's time rule drops it (app_engine.h). */
#ifndef ENGINE_CLOCK_H
#define ENGINE_CLOCK_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double last_out_t;     /* engine time of the last output (frame or tick) */
    double last_arrival;   /* XIAO now when the last FRAME arrived (or the last tick ran) */
    double lag;            /* last FRAME: arrival - mapped capture time (>= 0) */
    double last_frame_t;   /* the last FRAME's time as given to the engine */
    int has_out, has_frame;
} engine_clock_t;

#define ENGINE_CLOCK_EPS_S 1e-6

void engine_clock_init(engine_clock_t *c, double now_s);
/* A FRAME with mapped capture time t_frame arrived at now_s: the time to give the engine (t_frame, or just after the last
 * output if that is not earlier). */
double engine_clock_frame(engine_clock_t *c, double t_frame, double now_s);
/* The engine dropped that FRAME (its time rule): the last output time is the engine's held time out_t. */
void engine_clock_dropped(engine_clock_t *c, double out_t);
/* No FRAME: 1 and *t_tick set when a tick is due at now_s (no arrival or tick for tick_s), else 0. */
int engine_clock_tick(engine_clock_t *c, double now_s, double tick_s, double *t_tick);

#ifdef __cplusplus
}
#endif
#endif
