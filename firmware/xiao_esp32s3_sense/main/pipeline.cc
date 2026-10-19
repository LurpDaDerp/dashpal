#include "pipeline.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "status_log.h"
#include "tflm_models.h"

static const char *TAG = "pipeline";

EXT_RAM_BSS_ATTR static float s_prev[MP_NUM_LANDMARKS * 3];
static int s_have_prev = 0;
static int s_frames_since_detect = 0;
static int s_redetect_every = APP_REDETECT_EVERY_N_FRAMES;
/* driver-first re-acquisition: where the kept face was last tracked, and the rule's numbers
 * (quality.other_face_box, other_face_iod_ratio, other_face_accept_s; pipeline_set_face_rule) */
static mp_face_ref_t s_ref = {0, 0.0, 0.0, 0.0, 0.0};
static double s_rule_box = 0.15, s_rule_ratio = 0.4, s_rule_accept_s = 30.0;
static_assert(sizeof(detc_detection_t) == sizeof(mp_detection_t), "det_compact.h detections must be laid out like mp_detection_t");

static inline float ms_since(int64_t t0) { return (float)(esp_timer_get_time() - t0) * 1e-3f; }

/* ---- the helper on the other core (APP_EYE_ON_BOTH_CORES, APP_CROP_ON_BOTH_CORES) ----
 * A task on core 0 (above the back end) takes two jobs from the pipeline task (core 1):
 * - the left eye: after the face model core 1 hands it over and runs the right eye itself, so the two
 *   eye models overlap.  The results are the same as one after the other: the same model (its own
 *   interpreter and arena), the same crop (its own crop workspace).
 * - the lower rows of the face crop (and of the detector's letterbox crop): core 1 crops the upper
 *   rows meanwhile.  Every output row depends on the rectangle only (mp_crop_compact_rows), so the two
 *   halves are the whole crop bit for bit. */
typedef enum { JOB_EYE, JOB_CROP_ROWS } job_kind_t;
typedef struct {
    job_kind_t kind;
    const mp_image_t *img;
    mp_rect_t rect;
    /* JOB_EYE */
    int8_t *keep;   /* the crop is also copied here (the gaze model's input; NULL: not kept) */
    float pts[MP_EYE_POINTS * 2];
    float p_closed;
    /* JOB_CROP_ROWS: rows v0..v1-1 of an out_w x out_h crop (space-to-depth s2d) into out */
    int out_w, out_h, s2d, v0, v1;
    int8_t *out;
    float ms;       /* the job's time on core 0 */
    int rc;
} helper_job_t;
static TaskHandle_t s_eye_task = nullptr;   /* the helper task */
static SemaphoreHandle_t s_eye_done = nullptr;
static helper_job_t s_eye_job;
static bool s_eye2 = false;                 /* the helper runs the left eye (a second eye interpreter exists) */

static void eye_task(void *arg)
{
    (void)arg;
    static mp_crop_ws_t ws;   /* the pipeline task's crop uses the static one in mp_compact.c */
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        helper_job_t *j = &s_eye_job;
        const int64_t t0 = esp_timer_get_time();
        if (j->kind == JOB_CROP_ROWS) {
            j->rc = mp_crop_compact_rows(j->img, &j->rect, j->out_w, j->out_h, j->s2d, j->out, &ws, j->v0, j->v1);
        } else {
            j->rc = mp_crop_compact_ws(j->img, &j->rect, MP_EYE_W, MP_EYE_H, tflm_eye_s2d(), tflm_eye2_input(), &ws);
            if (j->rc == 0 && j->keep) memcpy(j->keep, tflm_eye2_input(), PIPELINE_EYE_INPUT_BYTES);   /* before the invoke reuses the arena */
            if (j->rc == 0) j->rc = tflm_eye2_run(j->pts, &j->p_closed);
        }
        j->ms = ms_since(t0);
        xSemaphoreGive(s_eye_done);
    }
}

/* The crop (mp_crop_compact), its rows shared with the helper on the other core: core 1 the upper
 * core1_pct %, the helper the rest (split on the space-to-depth grid).  helper_ms: the helper's time on it. */
static int crop_shared(const mp_image_t *img, const mp_rect_t *r, int out_w, int out_h, int s2d, int8_t *out, int core1_pct, float *helper_ms)
{
    const int split = s_eye_task && APP_CROP_ON_BOTH_CORES ? (out_h / s2d * core1_pct / 100) * s2d : out_h;
    if (split >= out_h || split <= 0) return mp_crop_compact(img, r, out_w, out_h, s2d, out);
    helper_job_t *j = &s_eye_job;
    j->kind = JOB_CROP_ROWS;
    j->img = img;
    j->rect = *r;
    j->out_w = out_w;
    j->out_h = out_h;
    j->s2d = s2d;
    j->v0 = split;
    j->v1 = out_h;
    j->out = out;
    xTaskNotifyGive(s_eye_task);
    const int rc = mp_crop_compact_rows(img, r, out_w, out_h, s2d, out, nullptr, 0, split);
    xSemaphoreTake(s_eye_done, portMAX_DELAY);
    *helper_ms += j->ms;
    return rc != 0 ? rc : j->rc;
}

extern "C" int pipeline_init(void)
{
    mp_glue_init();
    pipeline_reset();
#if APP_EYE_ON_BOTH_CORES || APP_CROP_ON_BOTH_CORES
    if (!s_eye_task) {
        static StaticSemaphore_t done_buf;
        static StackType_t stack[APP_EYE_TASK_STACK / sizeof(StackType_t)];
        static StaticTask_t tcb;
        s_eye_done = xSemaphoreCreateBinaryStatic(&done_buf);
        s_eye_task = xTaskCreateStaticPinnedToCore(eye_task, "eye2", APP_EYE_TASK_STACK, nullptr, APP_EYE_TASK_PRIORITY, stack, &tcb,
                                                   APP_EYE_TASK_CORE);
        s_eye2 = APP_EYE_ON_BOTH_CORES && tflm_eye2_input() != nullptr;
        ESP_LOGI(TAG, "helper on core %d: %s%s", APP_EYE_TASK_CORE, s_eye2 ? "the left eye (the right eye on core 1)" : "no eye model (both eyes on core 1)",
                 APP_CROP_ON_BOTH_CORES ? ", the lower rows of the face / detector crops" : "");
    }
#endif
    return 0;
}

extern "C" void pipeline_set_redetect_every(int n) { s_redetect_every = n < 0 ? 0 : n; }

extern "C" void pipeline_set_face_rule(double box, double ratio, double accept_s)
{
    s_rule_box = box;
    s_rule_ratio = ratio;
    s_rule_accept_s = accept_s;
}

extern "C" void pipeline_reset(void)
{
    s_have_prev = 0;
    s_frames_since_detect = 0;
    s_ref.valid = 0;
}

static void set_ref(const mp_roi_t *roi, double t)
{
    s_ref.valid = 1;
    s_ref.cx = roi->cx;
    s_ref.cy = roi->cy;
    s_ref.w = roi->w;
    s_ref.t = t;
}


/* Detector stage: letterbox the frame into the int8 input tensor, run, decode, NMS, then the candidate to acquire
 * (mp_pick_face: the driver first while ref_live; *keep 0 = only another face, to report but not to track). */
static int run_detector(const mp_image_t *img, int ref_live, mp_roi_t *roi, int *keep, pipeline_times_t *times)
{
    status_log_stage("face detector");
    int64_t t0 = esp_timer_get_time();
    mp_roi_t pad = mp_letterbox_roi(img->width, img->height, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE);
    mp_detection_t cand[MP_MAX_DETECTIONS], kept[MP_MAX_DETECTIONS];
    int n = 0;
    if (tflm_detector_compact()) {
        /* the compact detector: the letterbox through the compact crop (space-to-depth 4, the
         * sampling it was trained on), int8 outputs decoded by det_compact.c */
        const mp_rect_t lb = {(float)pad.cx, (float)pad.cy, (float)pad.w, (float)pad.h, 0.0f, 0};
        crop_shared(img, &lb, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, 4, tflm_detector_input(), APP_DET_CROP_CORE1_ROWS_PCT, &times->crop_core0_ms);
        times->crop_ms += ms_since(t0);
        t0 = esp_timer_get_time();
        detc_outputs_t outs;
        if (tflm_detector_run_compact(&outs) != 0) {
            ESP_LOGE(TAG, "detector invoke failed");
            return -1;
        }
        n = detc_decode(&outs, MP_DETECTOR_MIN_SCORE, (detc_detection_t *)cand, MP_MAX_DETECTIONS);
    } else {
        mp_crop_rotated_rect(img, &pad, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, NULL, tflm_detector_input());
        times->crop_ms += ms_since(t0);
        t0 = esp_timer_get_time();
        const float *reg = NULL, *scores = NULL;
        if (tflm_detector_run(&reg, &scores) != 0) {
            ESP_LOGE(TAG, "detector invoke failed");
            return -1;
        }
        n = mp_decode_detections(reg, scores, MP_DETECTOR_MIN_SCORE, cand, MP_MAX_DETECTIONS);
    }
    n = mp_weighted_nms(cand, n, MP_NMS_IOU, kept, MP_MAX_DETECTIONS);
    times->detect_ms += ms_since(t0);
    if (n <= 0) return 0;
    mp_roi_t rois[MP_MAX_DETECTIONS];
    float scores[MP_MAX_DETECTIONS];
    for (int i = 0; i < n; i++) {
        mp_unletterbox(&kept[i], &pad, img->width, img->height);
        rois[i] = mp_detection_to_roi(&kept[i], img->width, img->height);
        scores[i] = kept[i].score;
    }
    /* num_faces 1: the highest score - the driver's face first once one has been tracked */
    const int bi = mp_pick_face(rois, scores, n, &s_ref, ref_live, s_rule_box, s_rule_ratio, img->width, keep);
    *roi = rois[bi];
    return 1;
}

/* Face model on the ROI, then the eye model on both eyes: landmarks (normalized) and presence. */
static int run_landmarks(const mp_image_t *img, const mp_roi_t *roi, float *landmarks, float *presence, pipeline_times_t *times,
                         int8_t (*eye_input)[PIPELINE_EYE_INPUT_BYTES], mp_rect_t *eye_rect, float *closed_p)
{
    status_log_stage("face landmarks");
    const mp_rect_t fr = {(float)roi->cx, (float)roi->cy, (float)roi->w, (float)roi->h, (float)roi->rotation, 0};
    int64_t t0 = esp_timer_get_time();
    const int fs = tflm_face_size();
    if (crop_shared(img, &fr, fs, fs, tflm_face_s2d(), tflm_face_input(), APP_CROP_CORE1_ROWS_PCT, &times->crop_core0_ms) != 0) return -1;
    times->crop_ms += ms_since(t0);
    t0 = esp_timer_get_time();
    EXT_RAM_BSS_ATTR static float raw[MP_NUM_LANDMARKS * 3];
    float logit = 0.0f;
    if (tflm_face_run(raw, &logit) != 0) {
        ESP_LOGE(TAG, "face model invoke failed");
        return -1;
    }
    times->face_ms += ms_since(t0);
    *presence = mp_sigmoid_clipped(logit);
    if (*presence < MP_PRESENCE_MIN) return 0;
    mp_project_points(raw, MP_NUM_LANDMARKS, 3, &fr, fs, fs, img->width, img->height, landmarks, 3);
    const float kz = (float)((double)fr.w / ((double)fs * img->width));   /* z: crop px -> x / W units */
    for (int i = 0; i < MP_NUM_LANDMARKS; ++i) landmarks[3 * i + 2] = raw[3 * i + 2] * kz;

    /* the eyes: lid and iris points from the eye model (both eyes through one model, the right one mirrored) */
    status_log_stage("eye landmarks");
    const float crop_before_eyes = times->crop_ms;
    mp_rect_t er[2];
    mp_eye_rects(landmarks, img->width, img->height, er);
    if (eye_rect) {
        eye_rect[0] = er[0];
        eye_rect[1] = er[1];
    }
    const bool split = s_eye2;
    if (split) {   /* the left eye on the other core meanwhile */
        s_eye_job.kind = JOB_EYE;
        s_eye_job.img = img;
        s_eye_job.rect = er[1];
        s_eye_job.keep = eye_input ? eye_input[1] : nullptr;
        xTaskNotifyGive(s_eye_task);
    }
    const int64_t t_eyes = esp_timer_get_time();
    float pts[2][MP_EYE_POINTS * 2];
    float pc[2] = {NAN, NAN};
    for (int e = 0; e < (split ? 1 : 2); ++e) {
        t0 = esp_timer_get_time();
        if (mp_crop_compact(img, &er[e], MP_EYE_W, MP_EYE_H, tflm_eye_s2d(), tflm_eye_input()) != 0) {
            if (split) xSemaphoreTake(s_eye_done, portMAX_DELAY);
            return -1;
        }
        times->crop_ms += ms_since(t0);
        if (eye_input) memcpy(eye_input[e], tflm_eye_input(), PIPELINE_EYE_INPUT_BYTES);   /* before the invoke reuses the arena */
        if (tflm_eye_run(pts[e], &pc[e]) != 0) {
            ESP_LOGE(TAG, "eye model invoke failed");
            if (split) xSemaphoreTake(s_eye_done, portMAX_DELAY);
            return -1;
        }
    }
    if (split) {
        xSemaphoreTake(s_eye_done, portMAX_DELAY);
        if (s_eye_job.rc != 0) {
            ESP_LOGE(TAG, "eye model invoke failed (core %d)", APP_EYE_TASK_CORE);
            return -1;
        }
        memcpy(pts[1], s_eye_job.pts, sizeof pts[1]);
        pc[1] = s_eye_job.p_closed;
    }
    closed_p[0] = pc[0];   /* [0] right eye (the mirrored crop), [1] left eye: the order of er[] */
    closed_p[1] = pc[1];
    for (int e = 0; e < 2; ++e) {
        float proj[MP_EYE_POINTS * 2];
        mp_project_points(pts[e], MP_EYE_POINTS, 2, &er[e], MP_EYE_W, MP_EYE_H, img->width, img->height, proj, 2);
        const uint16_t *slots = e == 0 ? MP_RIGHT_EYE_SLOTS : MP_LEFT_EYE_SLOTS;
        for (int k = 0; k < MP_EYE_POINTS; ++k) {
            landmarks[3 * slots[k]] = proj[2 * k];
            landmarks[3 * slots[k] + 1] = proj[2 * k + 1];
        }
    }
    /* eye_ms: core 1's eye stage (its eye model(s), waiting for the other core, the projection)
     * without the eye crops, which crop_ms counts */
    times->eye_ms += ms_since(t_eyes) - (times->crop_ms - crop_before_eyes);
    return 0;
}

extern "C" int pipeline_process(const camera_fb_t *fb, double t, pipeline_result_t *out)
{
    memset(&out->times, 0, sizeof(out->times));
    out->face = 0;
    out->presence = 0.0f;
    out->tracked = 0;
    out->ran_detector = 0;
    out->kept_other = 0;
    const int ref_live = mp_face_ref_live(&s_ref, t, s_rule_accept_s);   /* t NaN (the bench): the rule off */
    out->closed_p[0] = out->closed_p[1] = NAN;
    mp_image_t img = {fb->buf, (int)fb->width, (int)fb->height, MP_PIX_RGB565_BE};

    int stale = s_redetect_every > 0 && s_frames_since_detect >= s_redetect_every;
    int attempts = 0;
    for (;;) {
        attempts++;
        mp_roi_t roi;
        int tracked = 0, keep = 1;
        if (s_have_prev && !stale) {
            roi = mp_landmarks_to_roi(s_prev, img.width, img.height);
            tracked = 1;
            s_frames_since_detect++;
        } else {
            out->ran_detector = 1;
            s_frames_since_detect = 0;
            int found = run_detector(&img, ref_live, &roi, &keep, &out->times);
            if (found < 0) return -1;
            if (found == 0) {
                s_have_prev = 0;
                return 0;   /* no face */
            }
        }
        float presence = 0.0f;
        if (run_landmarks(&img, &roi, out->landmarks, &presence, &out->times, out->eye_input, out->eye_rect, out->closed_p) != 0) return -1;
        out->presence = presence;
        out->roi = roi;
        out->tracked = tracked;
        if (presence < MP_PRESENCE_MIN) {
            s_have_prev = 0;
            out->closed_p[0] = out->closed_p[1] = NAN;
            if (tracked && attempts < 2) {
                /* tracking lost: MediaPipe re-runs the detector on the same frame */
                stale = 1;
                continue;
            }
            return 0;
        }
        out->face = 1;
        if (!keep) {
            /* only another face found: reported (the engine calls it another face), not tracked - the detector runs
             * again on the next frame and picks the driver as soon as the driver's face is found */
            s_have_prev = 0;
            out->kept_other = 1;
            return 0;
        }
        memcpy(s_prev, out->landmarks, sizeof(s_prev));
        s_have_prev = 1;
        set_ref(&roi, t);   /* where the kept face is: the detector's ROI on acquisition, the tracking ROI after */
        return 0;
    }
}
