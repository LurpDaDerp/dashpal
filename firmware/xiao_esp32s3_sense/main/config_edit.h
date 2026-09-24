/* Edits of config.json by setting name (the "set" / "unset" console commands).  A setting can be
 * spelled several ways in the file - nested ({"vehicle": {"driver_side": "RHD"}}), dotted
 * ({"vehicle.driver_side": "RHD"}) or by its install alias ({"driver_side": "RHD"}) - and the
 * loader applies whichever comes last, so an edit first removes EVERY spelling that resolves to
 * the same canonical name and then writes the nested form.  Pure C99 + cJSON (host-tested). */
#ifndef CONFIG_EDIT_H
#define CONFIG_EDIT_H
#include <stddef.h>

#include "cJSON.h"
#ifdef __cplusplus
extern "C" {
#endif

/* key (a flattened file path such as "driver_side" or "zones.0.yaw") -> its canonical name */
typedef const char *(*config_canon_fn)(const char *key);

/* Set canonical_key = value (ownership of value passes to root, also on failure).  Arrays are
 * indexed by numeric segments ("zones.1.yaw"); an index may be at most the array's length (append).
 * Returns 0, or -1 (a path through a non-container / an index past the end / out of memory). */
int config_edit_set(cJSON *root, const char *canonical_key, cJSON *value, config_canon_fn canon);
/* Remove every leaf that resolves to canonical_key; empty objects left behind are pruned.
 * Returns the number of leaves removed. */
int config_edit_unset(cJSON *root, const char *canonical_key, config_canon_fn canon);

/* The loader's view of a parsed config.json: every leaf flattened with dots ("alerts.volume",
 * "zones.0.yaw") - numbers and booleans (0 / 1) to num_cb, strings to str_cb (either may be NULL),
 * nulls skipped, keys longer than 95 characters skipped.  Returns the number of leaves reported. */
typedef void (*config_num_fn)(void *user, const char *key, double value);
typedef void (*config_str_fn)(void *user, const char *key, const char *value);
int config_walk(const cJSON *root, config_num_fn num_cb, config_str_fn str_cb, void *user);

#ifdef __cplusplus
}
#endif
#endif
