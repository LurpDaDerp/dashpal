/* See view_relay.h. */
#include "view_relay.h"

#include <math.h>
#include <string.h>

#include "dms_aim.h"

static volatile int s_ready;
static volatile int s_wipe;

int view_relay_init(void) { return 0; }

bool view_relay_ready(void) { return __atomic_load_n(&s_ready, __ATOMIC_SEQ_CST) != 0; }

void view_relay_set_ready(bool ready) { __atomic_store_n(&s_ready, ready ? 1 : 0, __ATOMIC_SEQ_CST); }

void view_relay_wipe(void) { __atomic_store_n(&s_wipe, 1, __ATOMIC_SEQ_CST); }

int view_relay_take_wipe(void) { return __atomic_exchange_n(&s_wipe, 0, __ATOMIC_SEQ_CST); }

static int8_t deg(double v) { return (int8_t)(isfinite(v) ? fmax(-127.0, fmin(127.0, round(v))) : 0.0); }

void view_relay_aim(const dp_frame_t *f, const dms_config_t *cfg, ble_view_aim_t *a)
{
    dms_aim_input_t ai;
    memset(&ai, 0, sizeof ai);
    const double w = f->img_w ? (double)f->img_w : NAN, h = f->img_h ? (double)f->img_h : NAN;
    const double aspect = h / w;
    ai.face = (f->flags & DP_FF_FACE) != 0 && isfinite(f->lm_box[0]) && isfinite(f->lm_box[1]) && isfinite(f->lm_box[2]) &&
              isfinite(f->lm_box[3]) && isfinite(aspect);
    ai.x0 = ai.face ? (double)f->lm_box[0] : NAN;
    ai.x1 = ai.face ? (double)f->lm_box[2] : NAN;
    ai.y0 = ai.face ? (double)f->lm_box[1] * aspect : NAN;
    ai.y1 = ai.face ? (double)f->lm_box[3] * aspect : NAN;
    ai.aspect = isfinite(aspect) ? aspect : 0.75;
    ai.iod = ai.face ? (double)f->iod_px / w : NAN;
    ai.yaw = ai.face ? (double)f->head_ypr_deg[0] : NAN;
    ai.pitch = ai.face ? (double)f->head_ypr_deg[1] : NAN;
    ai.roll = ai.face ? (double)f->head_ypr_deg[2] : NAN;
    ai.luma = ai.face ? (double)f->face_luma : NAN;
    /* OR, not XOR: both state the same one fact, "the picture is mirrored" (there is one image path and one possible
     * mirror, the OV5647 readout). FRAME bit 11 is the vision board's own report; vehicle.camera_mirrored is the user's
     * override for a board that reports it wrongly (T6: bit 11 assumes the SDK leaves the sensor unmirrored, unchecked). */
    ai.mirrored = cfg->vehicle.camera_mirrored != 0.0 || (f->flags & DP_FF_MIRRORED) != 0;
    dms_aim_result_t res;
    dms_aim_score(&ai, cfg, &res);
    const int face = res.hint != DMS_AIM_NO_FACE;
    memset(a, 0, sizeof *a);
    a->seq = (uint8_t)(f->frame_id & 0xffu);
    a->score = ble_view_score_byte(res.score, cfg->aim.good_score);   /* at or above the good byte exactly with the flag */
    a->hint = (uint8_t)res.hint;
    a->flags = (uint8_t)((face ? BLE_AIM_F_FACE : 0) | (res.fully_in_frame ? BLE_AIM_F_IN_FRAME : 0) |
                         (face && res.score >= cfg->aim.good_score ? BLE_AIM_F_GOOD : 0));
    a->iod = (uint8_t)(face && isfinite(ai.iod) ? fmax(0.0, fmin(255.0, round(500.0 * ai.iod))) : 0.0);
    a->yaw = face ? deg(ai.yaw) : 0;
    a->pitch = face ? deg(ai.pitch) : 0;
}
