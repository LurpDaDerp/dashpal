/* Data tables of the mpgraph library, generated into mpg_tables.c by tools/mpgraph/gen_tables.py. Internal header. */
#ifndef MPG_TABLES_H
#define MPG_TABLES_H

#include <stdint.h>

#define MPG_NUM_MESH 468
#define MPG_NUM_PROCRUSTES 33
#define MPG_NUM_RIGID 200
#define MPG_NUM_TOKENS 98

extern const float mpg_canonical_mesh[MPG_NUM_MESH * 3];
extern const uint16_t mpg_procrustes_idx[MPG_NUM_PROCRUSTES];
extern const float mpg_procrustes_w[MPG_NUM_PROCRUSTES];
extern const uint16_t mpg_rigid_idx[MPG_NUM_RIGID];
extern const float mpg_rigid_mesh_mm[MPG_NUM_RIGID * 3];
extern const uint16_t mpg_token_idx[MPG_NUM_TOKENS];

#endif /* MPG_TABLES_H */
