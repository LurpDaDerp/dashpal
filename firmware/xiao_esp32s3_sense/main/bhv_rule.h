/* Temporal decision rule over the behaviour model's outputs (C99, no dependencies).
 *
 * Each model run gives a hit / no-hit for the watched class: hit when
 *     q[cls] - max_{c != cls} q[c] >= margin_q
 * on the raw int8 output tensor (one quantization scale for all logits, so this is the logit
 * margin in output steps; equivalent to a softmax-probability threshold against the strongest
 * competitor).  The rule fires when at least k of the last n VALID runs were hits, then clears
 * its history (fresh evidence is needed to fire again) and stays silent for cooldown_s.
 * A run without a tracked face (valid = 0) or a gap of more than max_gap_s since the previous run
 * clears the history: the window only ever spans continuous tracking.
 * Python twin: behavior/temporal.py (tests/test_parity.py).
 */
#ifndef BHV_RULE_H
#define BHV_RULE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BHV_RULE_MAX_N 32

typedef struct {
    int n;              /* window length (runs), 1 .. BHV_RULE_MAX_N */
    int k;              /* hits needed in the window */
    int margin_q;       /* logit margin threshold, int8 output steps */
    float max_gap_s;    /* a longer gap between runs clears the window */
    float cooldown_s;   /* silence after an event */
} bhv_rule_cfg_t;

typedef struct {
    uint8_t hist[BHV_RULE_MAX_N];
    int head, count, hits;
    float last_t, last_event_t;
    int started;
} bhv_rule_t;

void bhv_rule_reset(bhv_rule_t *r);

/* Hit test on the raw int8 logits (n_out of them) for class cls. */
int bhv_rule_hit(const int8_t *q, int n_out, int cls, int margin_q);

/* Feed one model run at time t_s (seconds, monotonic).  valid = 0 when there was no tracked face
 * (no model run).  Returns 1 when the event fires on this run, else 0. */
int bhv_rule_update(bhv_rule_t *r, const bhv_rule_cfg_t *cfg, float t_s, int valid, int hit);

#ifdef __cplusplus
}
#endif

#endif
