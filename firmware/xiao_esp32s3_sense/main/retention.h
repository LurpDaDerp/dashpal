/* Retention policy of the 1.44 MB flash file system (storage.c): what goes first when free space
 * runs low.  Oldest optional data first - the feature logs of older trips, then their clips, then
 * whole older trips (events, summary), and last the current trip's oldest clips; config.json and
 * the driver profiles are never touched.  Pure C99 + POSIX: host-tested (tests/test_fw_console.py). */
#ifndef RETENTION_H
#define RETENTION_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define RETENTION_MAX_TRIPS 128

/* trip numbers under <root>/dms (trip_NNNN), ascending; returns the count (at most cap) */
int retention_list_trips(const char *root, int *out, int cap);
/* Delete the next item of the policy (a clip = its .mjpg and .json together); current_trip is
 * the trip being recorded (-1: none).  Returns 1 and a description in what, or 0 when nothing is
 * left to delete. */
int retention_delete_oldest(const char *root, int current_trip, char *what, size_t what_cap);
/* rm -r (depth-limited); 0 on success */
int retention_remove_tree(const char *path, int depth);

#ifdef __cplusplus
}
#endif
#endif
