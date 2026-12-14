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

/* An aiming frame's score (DP_FF_AIM: the vision board's detector-only frames while the picture goes to the phone, with
 * DP_CAP_AIM_FAST a centred square picture).  The phone sees the square, so the score is the square's:
 *   s = min(img_w, img_h), offx = (img_w - s) / 2, offy = (img_h - s) / 2   (pixels of the upright frame)
 *   x_sq = (lm_box.x * img_w - offx) / s,  y_sq = (lm_box.y * img_h - offy) / s,  aspect 1,  iod_sq = iod_px / s
 * The frame-room ramps are in iod units (x_sq / iod_sq), so they need nothing more.  The size ramp keeps its physical
 * meaning, the same face at the same distance gives the same size verdict as on a full frame (iod_px / img_w against
 * aim.iod_bad / aim.iod_good): its two ends are scaled by img_w / s, and the ramp is linear, so
 *   ramp(iod_px / s, bad * img_w / s, good * img_w / s) == ramp(iod_px / img_w, bad, good)   exactly.
 * The detector gives no yaw or pitch: they score as straight ahead (0, inside the good zone), give no angle hint, and the
 * AIM record's yaw and pitch bytes are 0.  The roll is the detector's (a NaN roll counts as good in dms_aim). */
static void aim_square(const dp_frame_t *f, const dms_config_t *cfg, dms_aim_input_t *ai, dms_config_t *sq_cfg)
{
    const double w = (double)f->img_w, h = (double)f->img_h;
    const double s = w < h ? w : h, offx = (w - s) / 2.0, offy = (h - s) / 2.0;
    ai->x0 = ((double)f->lm_box[0] * w - offx) / s;
    ai->x1 = ((double)f->lm_box[2] * w - offx) / s;
    ai->y0 = ((double)f->lm_box[1] * h - offy) / s;
    ai->y1 = ((double)f->lm_box[3] * h - offy) / s;
    ai->aspect = 1.0;
    ai->iod = (double)f->iod_px / s;
    ai->yaw = 0.0;
    ai->pitch = 0.0;
    sq_cfg->aim = cfg->aim;   /* dms_aim_score reads cfg->aim only */
    sq_cfg->aim.iod_bad = cfg->aim.iod_bad * w / s;
    sq_cfg->aim.iod_good = cfg->aim.iod_good * w / s;
}

void view_relay_aim(const dp_frame_t *f, const dms_config_t *cfg, ble_view_aim_t *a)
{
    static dms_config_t sq_cfg;   /* the aiming frames' size ends (aim_square); one caller, the link task */
    dms_aim_input_t ai;
    memset(&ai, 0, sizeof ai);
    const double w = f->img_w ? (double)f->img_w : NAN, h = f->img_h ? (double)f->img_h : NAN;
    const double aspect = h / w;
    const int square = (f->flags & DP_FF_AIM) != 0;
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
    const double iod_frame = ai.iod;   /* the AIM record's iod byte stays in frame widths */
    const dms_config_t *score_cfg = cfg;
    if (square && ai.face) {
        aim_square(f, cfg, &ai, &sq_cfg);
        score_cfg = &sq_cfg;
    }
    /* OR, not XOR: both state the same one fact, "the picture is mirrored" (there is one image path and one possible
     * mirror, the OV5647 readout). FRAME bit 11 is the vision board's own report; vehicle.camera_mirrored is the user's
     * override for a board that reports it wrongly (bit 11 is 0 for the OV5647 register table: dpv_config.h
     * DPV_IMAGE_MIRRORED, checked against the sensor's mirror bits on the board). */
    ai.mirrored = cfg->vehicle.camera_mirrored != 0.0 || (f->flags & DP_FF_MIRRORED) != 0;
    dms_aim_result_t res;
    dms_aim_score(&ai, score_cfg, &res);
    const int face = res.hint != DMS_AIM_NO_FACE;
    memset(a, 0, sizeof *a);
    a->seq = (uint8_t)(f->frame_id & 0xffu);
    a->score = ble_view_score_byte(res.score, cfg->aim.good_score);   /* at or above the good byte exactly with the flag */
    a->hint = (uint8_t)res.hint;
    a->flags = (uint8_t)((face ? BLE_AIM_F_FACE : 0) | (res.fully_in_frame ? BLE_AIM_F_IN_FRAME : 0) |
                         (face && res.score >= cfg->aim.good_score ? BLE_AIM_F_GOOD : 0));
    a->iod = (uint8_t)(face && isfinite(iod_frame) ? fmax(0.0, fmin(255.0, round(500.0 * iod_frame))) : 0.0);
    a->yaw = face && !square ? deg(ai.yaw) : 0;
    a->pitch = face && !square ? deg(ai.pitch) : 0;
}
