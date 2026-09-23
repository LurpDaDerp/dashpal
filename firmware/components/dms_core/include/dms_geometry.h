/* Face geometry and angle helpers in double precision: the twins of dms/face_geometry.py
 * (head_rotation, signature, signature_distance), dms/features.py head_angles and dms/util.py
 * (angles_to_vector, vector_to_angles, reference_rotation).  Used by the front end (landmarks ->
 * dms_input_t) and by dms-core (the driver-relative gaze).  Independent of the engine state.
 *
 * Conventions (stored gaze convention): +x image right, +y down, +z away from the camera;
 * yaw = atan2(x, z) (+ image right), pitch = atan2(-y, hypot(x, z)) (+ up), degrees. */
#ifndef DMS_GEOMETRY_H
#define DMS_GEOMETRY_H

#include "dms_config_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Horn quaternion registration of the Procrustes basis of a 478 x 3 weak3d cloud to the head
 * template: row-major R with cloud[basis] ~ R @ template (face_geometry.head_rotation). */
void dms_head_rotation(const float *cloud, double R[9]);
/* (yaw, pitch, roll) degrees of a head rotation (features.head_angles). */
void dms_head_angles(const double R[9], double *yaw, double *pitch, double *roll);
/* The face-shape signature (face_geometry.signature); NaN entries when the eye corners coincide. */
void dms_signature(const float *cloud, double sig[DMS_SIGNATURE_LEN]);
/* RMS difference in within-driver sd; NaN if any entry is unknown (face_geometry.signature_distance). */
double dms_signature_distance(const double *a, const double *b);

void dms_angles_to_vector(double yaw, double pitch, double v[3]);
void dms_vector_to_angles(const double v[3], double *yaw, double *pitch);
/* Minimal rotation (row-major) with R @ e_z = unit(ref) (Rodrigues; util.reference_rotation). */
void dms_reference_rotation(const double ref[3], double R[9]);

#ifdef __cplusplus
}
#endif
#endif /* DMS_GEOMETRY_H */
