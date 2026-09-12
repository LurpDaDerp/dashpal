/* MediaPipe Face Landmarker topology constants (native 478-point order), the token
 * subsets of the gaze network and the landmark groups of the driver-monitoring rules.
 * Mirrors gaze-direct/gaze_direct/constants.py and features.py (research repo, read-only). */
#ifndef MP_TOPOLOGY_H
#define MP_TOPOLOGY_H

#include <stdint.h>

#define MP_NUM_LANDMARKS 478
#define MP_RIGHT_OUTER 33
#define MP_RIGHT_INNER 133
#define MP_LEFT_OUTER 263
#define MP_LEFT_INNER 362
#define MP_RIGHT_IRIS_CENTER 468
#define MP_LEFT_IRIS_CENTER 473

#define MP_N_EYE_LID 16
#define MP_N_IRIS 5
#define MP_N_BROW 10
#define MP_N_RIGID 36
#define MP_N_EYE98 98

extern const uint16_t MP_RIGHT_EYE[MP_N_EYE_LID];
extern const uint16_t MP_LEFT_EYE[MP_N_EYE_LID];
extern const uint16_t MP_RIGHT_IRIS[MP_N_IRIS];
extern const uint16_t MP_LEFT_IRIS[MP_N_IRIS];
extern const uint16_t MP_RIGHT_BROW[MP_N_BROW];
extern const uint16_t MP_LEFT_BROW[MP_N_BROW];
extern const uint16_t MP_RIGID[MP_N_RIGID];
/* TOKEN_SUBSETS["eye98"]: RIGHT_EYE + LEFT_EYE + RIGHT_IRIS + LEFT_IRIS + RIGHT_BROW + LEFT_BROW + RIGID */
extern const uint16_t MP_EYE98[MP_N_EYE98];

/* Lookup tables over the 478 landmarks (built once at first use):
 *   mp_side_table: 0 none, 1 right eye region (lid + iris + brow), 2 left;
 *   mp_eye_z_table: 1 on the eye-region landmarks (both lids + both irises) whose weak z the network zeroes;
 *   mp_right_gated_table / mp_left_gated_table: 1 on the tokens the far-eye gate scales (lid + iris of that eye). */
const uint8_t *mp_side_table(void);
const uint8_t *mp_eye_z_table(void);
const uint8_t *mp_right_gated_table(void);
const uint8_t *mp_left_gated_table(void);

#endif /* MP_TOPOLOGY_H */
