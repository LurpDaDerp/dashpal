/* Trip logs on the on-board flash (spec "Log every feature record (downsampled) plus every
 * event"; "Trip summary"): in the per-boot trip directory
 *   features.csv  - the dms_input_t of every frame (<= log.feature_rate_hz, 5 Hz), columns = dms/features.py FIELDS:
 *                   replay it on a PC with tools/replay_csv.py (the same engine in Python); a ring
 *                   of 4 x 64 KB segments (features.csv, .1, .2, ...), each with the header;
 *   events.jsonl  - every event, with its tier and whether it sounded;
 *   summary.json  - the trip summary, rewritten every minute and at sleep;
 *   trip.json     - boot facts (reset reason, firmware, config source). */
#ifndef TRIP_LOG_H
#define TRIP_LOG_H

#include "dms_core.h"

#ifdef __cplusplus
extern "C" {
#endif

void trip_log_open(int log_features, double feature_rate_hz, const char *boot_json);
void trip_log_frame(const dms_input_t *in);
void trip_log_event(const dms_event_t *e, double wall_unix);
void trip_log_summary(const dms_summary_t *s, const dms_config_t *cfg);

#ifdef __cplusplus
}
#endif
#endif
