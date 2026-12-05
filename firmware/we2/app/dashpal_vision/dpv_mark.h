/* Reset marker: a 32-bit value one boot leaves for the next (reset cause, L0 probe hang markers).
 * Kept twice: the AON software register "APP Used1" and a copy in uninitialised DTCM (.noinit: no loader or startup code
 * writes it) with its complement. On the board APP Used1 reads 0 after the watchdog reset (no "reset cause" line in any boot
 * log so far), so the DTCM copy is what normally carries the value; a power cycle leaves random DTCM, which the complement
 * check turns into "no marker". */
#ifndef DPV_MARK_H
#define DPV_MARK_H

#include <stdint.h>

enum { DPV_MARK_SRC_NONE = 0, DPV_MARK_SRC_AON = 1, DPV_MARK_SRC_RAM = 2 };

void dpv_mark_set(uint32_t v);
uint32_t dpv_mark_get(int *src);   /* 0 and DPV_MARK_SRC_NONE: no marker */
const char *dpv_mark_src_name(int src);

#endif /* DPV_MARK_H */
