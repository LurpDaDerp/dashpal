/* Rule-engine STUB: used only while firmware/components/dms_core/src/dms_monitor.c does not
 * exist (the real engine is the C twin of dms/monitor.py).  Returns a zeroed output so the
 * camera / detector / mesh / gaze path can be built and timed without the rules. */
#include <math.h>
#include <string.h>
#include "dms_monitor.h"
#include "gaze_inputs.h"
#include "dms_math.h"

struct dms_monitor { gazenet_t *net; float gaze[3]; float rotation[9]; float mean[4]; };

size_t dms_monitor_sizeof(void) { return sizeof(struct dms_monitor); }
int dms_monitor_init(dms_monitor_t *m, gazenet_t *net) { memset(m, 0, sizeof(*m)); m->net = net; return 0; }
void dms_monitor_reset(dms_monitor_t *m) { (void)m; }
void dms_monitor_reset_calibration(dms_monitor_t *m) { (void)m; }
void dms_monitor_acknowledge(dms_monitor_t *m, float t) { (void)m; (void)t; }

int dms_monitor_process_prediction(dms_monitor_t *m, const dms_frame_t *frame, const float gaze[3], const float rotation[9], dms_output_t *out)
{
    (void)m; (void)rotation;
    memset(out, 0, sizeof(*out));
    out->t = frame->t;
    out->face_present = frame->face_present;
    out->zone = -1;
    out->voiced = -1;
    out->perclos = -1.0f;
    out->zone_kind = -1;
    out->zone_name = "UNKNOWN";
    out->glance_class = -1;
    out->road_share_60s = -1.0f;
    out->head_pitch_dev = NAN;
    out->perclos_long = -1.0f;
    out->eyes_readable = 1;
    if (gaze) { memcpy(out->gaze, gaze, sizeof(out->gaze)); dms_vector_to_angles_deg(gaze, &out->gaze_yaw, &out->gaze_pitch); }
    return 0;
}

int dms_monitor_process(dms_monitor_t *m, const dms_frame_t *frame, dms_output_t *out)
{
    if (!frame->face_present || !frame->landmarks || !m->net || frame->skip_gaze)
        return dms_monitor_process_prediction(m, frame, frame->face_present ? m->gaze : NULL, m->rotation, out);
    static gaze_inputs_t in;   /* 8 KB: static, not on the task stack */
    if (gaze_inputs_compute(frame->landmarks, frame->width, frame->height, frame->focal_scale, &in) != 0)
        return dms_monitor_process_prediction(m, frame, NULL, NULL, out);
    float ctx[7];
    gaze_inputs_full_context(&in, m->mean, ctx);
    gazenet_run(m->net, in.cloud, ctx, in.validity, m->gaze, m->rotation);
    return dms_monitor_process_prediction(m, frame, m->gaze, m->rotation, out);
}
