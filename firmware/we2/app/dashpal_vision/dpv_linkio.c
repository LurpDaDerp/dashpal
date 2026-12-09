/* Link I/O buffers: see dpv_linkio.h. */
#if ((defined(DPV_TWIN_CAM) && DPV_TWIN_CAM) || (defined(DPV_CONSOLE) && DPV_CONSOLE)) && defined(__arm__)
#pragma GCC optimize("Os")   /* console and camera twins only: ITCM room (dpv_main.c, top) */
#endif
#include "dpv_linkio.h"

#include <string.h>

#include "dp_link.h"

#if defined(__arm__) || defined(__ARM_ARCH)
#define DPV_BARRIER() __asm volatile("dmb" ::: "memory")
#else
#define DPV_BARRIER() __asm__ __volatile__("" ::: "memory")
#endif

void dpv_txq_init(dpv_txq_t *q, dpv_txslot_t *slots, uint32_t nslots)
{
    q->slots = slots;
    q->nslots = nslots;
    q->head = q->tail = 0;
    q->in_flight = 0;
    q->dropped = 0;
    q->sent = 0;
    q->seq = 0;
    dp_wipe(slots, sizeof(dpv_txslot_t) * nslots);
}

static uint32_t nxt(const dpv_txq_t *q, uint32_t i)
{
    return (i + 1u) == q->nslots ? 0u : i + 1u;
}

uint8_t *dpv_txq_begin(dpv_txq_t *q)
{
    if (nxt(q, q->head) == q->tail) {
        q->dropped++;
        return NULL;
    }
    q->slots[q->head].flags = 0;
    return q->slots[q->head].data;
}

void dpv_txq_commit(dpv_txq_t *q, uint16_t len, uint8_t type)
{
    dpv_txslot_t *s = &q->slots[q->head];
    s->len = len;
    s->type = type;
    DPV_BARRIER();
    q->head = nxt(q, q->head);
}

uint32_t dpv_txq_count(const dpv_txq_t *q)
{
    const uint32_t h = q->head, t = q->tail;
    return h >= t ? h - t : h + q->nslots - t;
}

const uint8_t *dpv_txq_front(dpv_txq_t *q, uint16_t *len)
{
    while (q->tail != q->head) {
        dpv_txslot_t *s = &q->slots[q->tail];
        if (s->flags & DPV_TXS_VOID) {   /* voided by VIEW_STOP: already wiped, just free it */
            s->flags = 0;
            DPV_BARRIER();
            q->tail = nxt(q, q->tail);
            continue;
        }
        q->in_flight = 1;
        *len = s->len;
        return s->data;
    }
    return NULL;
}

void dpv_txq_pop(dpv_txq_t *q)
{
    dpv_txslot_t *s;
    if (q->tail == q->head) return;
    s = &q->slots[q->tail];
    /* picture bytes never stay behind in a sent slot (ARCHITECTURE.md section 8) */
    if ((s->flags & DPV_TXS_WIPE_AFTER) || s->type == DP_T_VIEW) dp_wipe(s->data, sizeof(s->data));
    s->flags = 0;
    q->in_flight = 0;
    q->sent++;
    DPV_BARRIER();
    q->tail = nxt(q, q->tail);
}

uint32_t dpv_txq_void_type(dpv_txq_t *q, uint8_t type)
{
    uint32_t i = q->tail, n = 0;
    if (i != q->head && q->in_flight) {
        if (q->slots[i].type == type) q->slots[i].flags |= DPV_TXS_WIPE_AFTER;
        i = nxt(q, i);
    }
    for (; i != q->head; i = nxt(q, i)) {
        dpv_txslot_t *s = &q->slots[i];
        if (s->type == type && !(s->flags & DPV_TXS_VOID)) {
            dp_wipe(s->data, sizeof(s->data));
            s->flags |= DPV_TXS_VOID;
            ++n;
        }
    }
    return n;
}

void dpv_rxring_init(dpv_rxring_t *g, uint8_t *buf, uint32_t size)
{
    g->buf = buf;
    g->size = size;
    g->w = g->r = 0;
    g->overflow = 0;
    g->last_us = 0;
    g->total = 0;
    memset(buf, 0, size);
}

void dpv_rxring_push(dpv_rxring_t *g, uint8_t b, uint32_t now_us)
{
    const uint32_t w = g->w;
    g->last_us = now_us;
    g->total++;
    if (w - g->r >= g->size) {
        g->overflow++;
        return;
    }
    g->buf[w & (g->size - 1u)] = b;
    DPV_BARRIER();
    g->w = w + 1u;
}

int dpv_rxring_pop(dpv_rxring_t *g, uint8_t *b)
{
    const uint32_t r = g->r;
    if (r == g->w) return 0;
    *b = g->buf[r & (g->size - 1u)];
    g->buf[r & (g->size - 1u)] = 0;
    DPV_BARRIER();
    g->r = r + 1u;
    return 1;
}

uint32_t dpv_rxring_level(const dpv_rxring_t *g)
{
    return g->w - g->r;
}
