/* Driver profiles on the on-board flash (spec "Save each driver's centre, radius, zone map,
 * open-eye EAR and neutral MAR as a profile"; the dashcam's mount is fixed, so a profile carries
 * over between drives).  Up to DMS_MAX_PROFILES slots: /data/dms/profile_<slot>.bin, each a
 * small header + the dms_profile_t. */
#ifndef PROFILE_STORE_H
#define PROFILE_STORE_H

#include "dms_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Blocking (boot): reads every slot into ``out`` (PSRAM ok), returns the count. */
int profile_store_load(dms_profile_t *out, int cap);
/* Asynchronous: writes the profile into its slot (same id, else the least recently used). */
int profile_store_save(const dms_profile_t *p, dms_profile_t *loaded, int *n_loaded);

#ifdef __cplusplus
}
#endif
#endif
