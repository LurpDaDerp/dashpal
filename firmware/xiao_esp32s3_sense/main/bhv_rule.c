#include "bhv_rule.h"

static void clear_window(bhv_rule_t *r)
{
    for (int i = 0; i < BHV_RULE_MAX_N; i++)
        r->hist[i] = 0;
    r->head = 0;
    r->count = 0;
    r->hits = 0;
}

void bhv_rule_reset(bhv_rule_t *r)
{
    clear_window(r);
    r->last_t = 0.0f;
    r->last_event_t = 0.0f;
    r->started = 0;
}

int bhv_rule_hit(const int8_t *q, int n_out, int cls, int margin_q)
{
    int best = -1000;
    for (int c = 0; c < n_out; c++)
        if (c != cls && q[c] > best)
            best = q[c];
    return ((int)q[cls] - best) >= margin_q;
}

int bhv_rule_update(bhv_rule_t *r, const bhv_rule_cfg_t *cfg, float t_s, int valid, int hit)
{
    int n = cfg->n < 1 ? 1 : (cfg->n > BHV_RULE_MAX_N ? BHV_RULE_MAX_N : cfg->n);
    if ((r->started & 1) && (t_s - r->last_t) > cfg->max_gap_s)
        clear_window(r);
    r->started |= 1;
    r->last_t = t_s;
    if (!valid) {
        clear_window(r);
        return 0;
    }
    if (r->count == n) {             /* drop the oldest */
        int oldest = (r->head - n + BHV_RULE_MAX_N) % BHV_RULE_MAX_N;
        r->hits -= r->hist[oldest];
        r->count--;
    }
    r->hist[r->head] = (uint8_t)(hit ? 1 : 0);
    r->hits += r->hist[r->head];
    r->head = (r->head + 1) % BHV_RULE_MAX_N;
    r->count++;
    if (r->hits >= cfg->k && (!(r->started & 2) || (t_s - r->last_event_t) >= cfg->cooldown_s)) {
        r->started |= 2;
        r->last_event_t = t_s;
        clear_window(r);
        return 1;
    }
    return 0;
}
