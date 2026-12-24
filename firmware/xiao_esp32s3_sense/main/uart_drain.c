/* See uart_drain.h. */
#include "uart_drain.h"


size_t ud_drain(const ud_port_t *p, uint8_t *scratch, size_t scratch_len, int max_rounds)
{
    size_t total = 0;
    for (int r = 0; r < max_rounds; ++r) {
        size_t n = 0;
        if (p->buffered(p->user, &n) != 0 || n == 0) break;
        if (n > scratch_len) n = scratch_len;
        const int got = p->read(p->user, scratch, n);
        if (got <= 0) break;
        p->sink(p->user, scratch, (size_t)got);
        total += (size_t)got;
    }
    volatile uint8_t *w = scratch;     /* it may hold VIEW chunk bytes: nothing of a picture stays behind (volatile: kept) */
    for (size_t i = 0; i < scratch_len; ++i) w[i] = 0;
    return total;
}

int ud_on_data_event(const ud_port_t *p, uint8_t *scratch, size_t scratch_len, int timeout_flag)
{
    ud_drain(p, scratch, scratch_len, UD_MAX_ROUNDS);
    if (!timeout_flag) return 0;
    size_t left = 0;
    if (p->buffered(p->user, &left) != 0) return 0;
    return left == 0;
}
