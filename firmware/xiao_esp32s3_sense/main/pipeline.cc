#include "pipeline.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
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

static inline float ms_since(int64_t t0) { return (float)(esp_timer_get_time() - t0) * 1e-3f; }

extern "C" int pipeline_init(void)
{
    mp_glue_init();
    pipeline_reset();
    return 0;
}

static int s_redetect_every = APP_REDETECT_EVERY_N_FRAMES;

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

/* Mesh stage on a ROI: crop into the input tensor, run, project. */
static int run_mesh(const mp_image_t *img, const mp_roi_t *roi, float *landmarks, float *presence, pipeline_times_t *times)
{
    status_log_stage("face mesh");
    int64_t t0 = esp_timer_get_time();
    mp_crop_rotated_rect(img, roi, MP_MESH_SIZE, MP_MESH_SIZE, NULL, tflm_mesh_input());
    times->crop_ms += ms_since(t0);
    t0 = esp_timer_get_time();
    const float *raw = NULL;
    float logit = 0.0f;
    if (tflm_mesh_run(&raw, &logit) != 0) {
        ESP_LOGE(TAG, "mesh invoke failed");
        return -1;
    }
    times->mesh_ms += ms_since(t0);
    *presence = mp_sigmoid_clipped(logit);
    mp_project_landmarks(raw, roi, img->width, img->height, landmarks);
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

    /* 1 = detector every frame; N > 1 = MediaPipe tracking with a re-detection after N tracked frames; 0 = never */
    int stale = (s_redetect_every == 1) || (s_redetect_every > 1 && s_frames_since_detect >= s_redetect_every);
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
        vTaskDelay(1);   /* let IDLE1 / the camera task breathe between the heavy stages */
        float presence = 0.0f;
        if (run_mesh(&img, &roi, out->landmarks, &presence, &out->times) != 0) return -1;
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
