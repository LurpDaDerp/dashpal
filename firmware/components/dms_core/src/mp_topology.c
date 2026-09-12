#include "mp_topology.h"

const uint16_t MP_RIGHT_EYE[MP_N_EYE_LID] = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246};
const uint16_t MP_LEFT_EYE[MP_N_EYE_LID] = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466};
const uint16_t MP_RIGHT_IRIS[MP_N_IRIS] = {468, 469, 470, 471, 472};
const uint16_t MP_LEFT_IRIS[MP_N_IRIS] = {473, 474, 475, 476, 477};
const uint16_t MP_RIGHT_BROW[MP_N_BROW] = {70, 63, 105, 66, 107, 55, 65, 52, 53, 46};
const uint16_t MP_LEFT_BROW[MP_N_BROW] = {300, 293, 334, 296, 336, 285, 295, 282, 283, 276};
const uint16_t MP_RIGID[MP_N_RIGID] = {
    1, 4, 5, 6, 9, 10, 151, 152, 168, 197, 195, 2, 98, 327,
    234, 454, 132, 361, 58, 288, 93, 323, 127, 356, 162, 389,
    21, 251, 54, 284, 103, 332, 67, 297, 109, 338,
};
const uint16_t MP_EYE98[MP_N_EYE98] = {
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    468, 469, 470, 471, 472,
    473, 474, 475, 476, 477,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    1, 4, 5, 6, 9, 10, 151, 152, 168, 197, 195, 2, 98, 327,
    234, 454, 132, 361, 58, 288, 93, 323, 127, 356, 162, 389,
    21, 251, 54, 284, 103, 332, 67, 297, 109, 338,
};

#define SET(arr, list, n, value) for (int _i = 0; _i < (n); ++_i) (arr)[(list)[_i]] = (value)

static uint8_t side_table[MP_NUM_LANDMARKS];
static uint8_t eye_z_table[MP_NUM_LANDMARKS];
static uint8_t right_gated_table[MP_NUM_LANDMARKS];
static uint8_t left_gated_table[MP_NUM_LANDMARKS];
static int tables_ready = 0;

static void build_tables(void)
{
    SET(side_table, MP_RIGHT_EYE, MP_N_EYE_LID, 1);
    SET(side_table, MP_RIGHT_IRIS, MP_N_IRIS, 1);
    SET(side_table, MP_RIGHT_BROW, MP_N_BROW, 1);
    SET(side_table, MP_LEFT_EYE, MP_N_EYE_LID, 2);
    SET(side_table, MP_LEFT_IRIS, MP_N_IRIS, 2);
    SET(side_table, MP_LEFT_BROW, MP_N_BROW, 2);
    SET(eye_z_table, MP_RIGHT_EYE, MP_N_EYE_LID, 1);
    SET(eye_z_table, MP_LEFT_EYE, MP_N_EYE_LID, 1);
    SET(eye_z_table, MP_RIGHT_IRIS, MP_N_IRIS, 1);
    SET(eye_z_table, MP_LEFT_IRIS, MP_N_IRIS, 1);
    SET(right_gated_table, MP_RIGHT_EYE, MP_N_EYE_LID, 1);
    SET(right_gated_table, MP_RIGHT_IRIS, MP_N_IRIS, 1);
    SET(left_gated_table, MP_LEFT_EYE, MP_N_EYE_LID, 1);
    SET(left_gated_table, MP_LEFT_IRIS, MP_N_IRIS, 1);
    tables_ready = 1;
}

/* The lookup tables are exposed as const arrays but built once at first use so the
 * source stays a readable list of landmark indices. */
const uint8_t *mp_side_table(void) { if (!tables_ready) build_tables(); return side_table; }
const uint8_t *mp_eye_z_table(void) { if (!tables_ready) build_tables(); return eye_z_table; }
const uint8_t *mp_right_gated_table(void) { if (!tables_ready) build_tables(); return right_gated_table; }
const uint8_t *mp_left_gated_table(void) { if (!tables_ready) build_tables(); return left_gated_table; }
