/* See engine_clock.h. */
#include "engine_clock.h"

void engine_clock_init(engine_clock_t *c, double now_s)
{
    c->last_out_t = 0.0;
    c->last_arrival = now_s;
    c->lag = 0.0;
    c->last_frame_t = 0.0;
    c->has_out = c->has_frame = 0;
}

static double after_last(const engine_clock_t *c, double t)
{
    return (c->has_out && !(t > c->last_out_t)) ? c->last_out_t + ENGINE_CLOCK_EPS_S : t;
}

double engine_clock_frame(engine_clock_t *c, double t_frame, double now_s)
{
    const double lag = now_s - t_frame;
    c->lag = lag > 0.0 ? lag : 0.0;
    c->last_arrival = now_s;
    if (c->has_frame && !(t_frame > c->last_frame_t)) return t_frame;   /* backwards: the engine drops it */
    const double t = after_last(c, t_frame);
    c->last_out_t = t;
    c->last_frame_t = t;
    c->has_out = c->has_frame = 1;
    return t;
}

void engine_clock_dropped(engine_clock_t *c, double out_t)
{
    c->last_out_t = out_t;
    c->has_out = 1;
}

int engine_clock_tick(engine_clock_t *c, double now_s, double tick_s, double *t_tick)
{
    if (now_s - c->last_arrival < tick_s) return 0;
    c->last_arrival = now_s;
    const double t = after_last(c, now_s - c->lag);
    c->last_out_t = t;
    c->has_out = 1;
    *t_tick = t;
    return 1;
}
