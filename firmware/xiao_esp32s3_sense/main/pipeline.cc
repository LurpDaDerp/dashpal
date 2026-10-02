#include "pipeline.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "status_log.h"
#include "tflm_models.h"

static const char *TAG = "pipeline";

static float s_prev[MP_NUM_LANDMARKS * 3];
static int s_have_prev = 0;
static int s_frames_since_detect = 0;
static int s_redetect_every = APP_REDETECT_EVERY_N_FRAMES;

static inline float ms_since(int64_t t0) { return (float)(esp_timer_get_time() - t0) * 1e-3f; }

extern "C" int pipeline_init(void)
{
    mp_glue_init();
    pipeline_reset();
    return 0;
}

extern "C" void pipeline_set_redetect_every(int n) { s_redetect_every = n < 0 ? 0 : n; }

extern "C" void pipeline_reset(void)
{
    s_have_prev = 0;
    s_frames_since_detect = 0;
}


/* Detector stage: letterbox the frame into the int8 input tensor, run, decode, NMS, keep the best. */
static int run_detector(const mp_image_t *img, mp_detection_t *best, pipeline_times_t *times)
{
    status_log_stage("face detector");
    int64_t t0 = esp_timer_get_time();
    mp_roi_t pad = mp_letterbox_roi(img->width, img->height, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE);
    mp_crop_rotated_rect(img, &pad, MP_DETECTOR_SIZE, MP_DETECTOR_SIZE, NULL, tflm_detector_input());
    times->crop_ms += ms_since(t0);
    t0 = esp_timer_get_time();
    const float *reg = NULL, *scores = NULL;
    if (tflm_detector_run(&reg, &scores) != 0) {
        ESP_LOGE(TAG, "detector invoke failed");
        return -1;
    }
    mp_detection_t cand[MP_MAX_DETECTIONS], kept[MP_MAX_DETECTIONS];
    int n = mp_decode_detections(reg, scores, MP_DETECTOR_MIN_SCORE, cand, MP_MAX_DETECTIONS);
    n = mp_weighted_nms(cand, n, MP_NMS_IOU, kept, MP_MAX_DETECTIONS);
    times->detect_ms += ms_since(t0);
    if (n <= 0) return 0;
    int bi = 0;
    for (int i = 1; i < n; i++) if (kept[i].score > kept[bi].score) bi = i;   /* num_faces 1: the highest score */
    *best = kept[bi];
    mp_unletterbox(best, &pad, img->width, img->height);
    return 1;
}

/* Face model on the ROI, then the eye model on both eyes: landmarks (normalized) and presence. */
static int run_landmarks(const mp_image_t *img, const mp_roi_t *roi, float *landmarks, float *presence, pipeline_times_t *times)
{
    status_log_stage("face landmarks");
    const mp_rect_t fr = {(float)roi->cx, (float)roi->cy, (float)roi->w, (float)roi->h, (float)roi->rotation, 0};
    int64_t t0 = esp_timer_get_time();
    const int fs = tflm_face_size();
    if (mp_crop_compact(img, &fr, fs, fs, tflm_face_s2d(), tflm_face_input()) != 0) return -1;
    times->crop_ms += ms_since(t0);
    t0 = esp_timer_get_time();
    static float raw[MP_NUM_LANDMARKS * 3];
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
    mp_rect_t er[2];
    mp_eye_rects(landmarks, img->width, img->height, er);
    for (int e = 0; e < 2; ++e) {
        t0 = esp_timer_get_time();
        if (mp_crop_compact(img, &er[e], MP_EYE_W, MP_EYE_H, tflm_eye_s2d(), tflm_eye_input()) != 0) return -1;
        times->crop_ms += ms_since(t0);
        t0 = esp_timer_get_time();
        float pts[MP_EYE_POINTS * 2], proj[MP_EYE_POINTS * 2];
        if (tflm_eye_run(pts) != 0) {
            ESP_LOGE(TAG, "eye model invoke failed");
            return -1;
        }
        mp_project_points(pts, MP_EYE_POINTS, 2, &er[e], MP_EYE_W, MP_EYE_H, img->width, img->height, proj, 2);
        const uint16_t *slots = e == 0 ? MP_RIGHT_EYE_SLOTS : MP_LEFT_EYE_SLOTS;
        for (int k = 0; k < MP_EYE_POINTS; ++k) {
            landmarks[3 * slots[k]] = proj[2 * k];
            landmarks[3 * slots[k] + 1] = proj[2 * k + 1];
        }
        times->eye_ms += ms_since(t0);
    }
    return 0;
}

extern "C" int pipeline_process(const camera_fb_t *fb, pipeline_result_t *out)
{
    memset(&out->times, 0, sizeof(out->times));
    out->face = 0;
    out->presence = 0.0f;
    out->tracked = 0;
    out->ran_detector = 0;
    mp_image_t img = {fb->buf, (int)fb->width, (int)fb->height, MP_PIX_RGB565_BE};

    int stale = s_redetect_every > 0 && s_frames_since_detect >= s_redetect_every;
    int attempts = 0;
    for (;;) {
        attempts++;
        mp_roi_t roi;
        int tracked = 0;
        if (s_have_prev && !stale) {
            roi = mp_landmarks_to_roi(s_prev, img.width, img.height);
            tracked = 1;
            s_frames_since_detect++;
        } else {
            mp_detection_t det;
            out->ran_detector = 1;
            s_frames_since_detect = 0;
            int found = run_detector(&img, &det, &out->times);
            if (found < 0) return -1;
            if (found == 0) {
                s_have_prev = 0;
                return 0;   /* no face */
            }
            roi = mp_detection_to_roi(&det, img.width, img.height);
        }
        float presence = 0.0f;
        if (run_landmarks(&img, &roi, out->landmarks, &presence, &out->times) != 0) return -1;
        out->presence = presence;
        out->roi = roi;
        out->tracked = tracked;
        if (presence < MP_PRESENCE_MIN) {
            s_have_prev = 0;
            if (tracked && attempts < 2) {
                /* tracking lost: MediaPipe re-runs the detector on the same frame */
                stale = 1;
                continue;
            }
            return 0;
        }
        memcpy(s_prev, out->landmarks, sizeof(s_prev));
        s_have_prev = 1;
        out->face = 1;
        return 0;
    }
}
