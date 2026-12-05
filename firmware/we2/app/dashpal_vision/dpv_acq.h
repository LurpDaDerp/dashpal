/*
 * Face acquisition and the face window (track T11, docs/rewrite/tracks/T11.md).
 *
 * BlazeFace short range on the whole 640 x 480 frame (one 128 x 128 letterbox) finds a face reliably only when its
 * outer-eye-corner distance (IOD) is about 70 px or more (T11: found on 50 % of frames at 40 px, 77 % at 50 px, 96 % at
 * 70 px; float and int16 detectors alike). The Seeed OV5647-62 lens gives about 41 to 118 px at 0.5 to 1.0 m, the 160-degree
 * lens 22 to 51 px. The models are unchanged; the detector is pointed at a smaller square of the frame instead:
 *
 *   - Face window: while a small face is tracked, the detector runs on a square centred on the tracked ROI with side
 *     DPV_ACQ_WIN_PER_ROI x the ROI side (at least DPV_ACQ_WIN_MIN), so the face fills the detector input as a face with
 *     an IOD of about 90 px fills the full-frame letterbox. "Small" = that side is below DPV_ACQ_WIN_ENTER of the frame's
 *     long side (ROI side below about 173 px, IOD below about 58 to 67 px depending on the face's shape and pose); the
 *     window is left again at DPV_ACQ_WIN_EXIT (ROI side 200 px; hysteresis, so the ROI source does not alternate).
 *     Larger faces keep the full-frame letterbox, i.e. track T10's behaviour, where the full-frame detector finds them on
 *     about 90 % (IOD 60 px) to 96 % (IOD 70 px) of frames or more, and its misses fall back to the tracked ROI. Every
 *     DPV_ACQ_REFRESH_MS the full frame is searched as well, and a larger face elsewhere wins (MediaPipe's largest-face
 *     rule, as with the full-frame detector).
 *   - Acquisition: without a track, a full-frame miss is followed in the same frame by DPV_ACQ_TILES_PER_MISS acquisition
 *     windows: first the face's last place (if it was lost less than DPV_ACQ_LAST_MS ago), then a cycle over a centred
 *     2x window, the half-overlapping 2x grid and the 3x grid (each grid nearest the frame centre first). The cycle
 *     restarts at the centre after every acquisition.
 *   - Driver size: a detection in an acquisition window is taken only if its ROI is at least DPV_ACQ_MIN_SIZE_RATIO of
 *     the last tracked face's ROI side, while that face was seen less than DPV_ACQ_SIZE_MEMORY_MS ago. The acquisition
 *     windows reach faces far smaller than the full frame does, so without this a back-seat passenger is picked up
 *     while the driver looks away (T11: 100-Driver night recordings). Full-frame detections are not filtered (T10).
 *   - A detection in any window becomes a ROI exactly as a full-frame detection does (mpg_detection_project with the
 *     window as the ROI, then mpg_roi_from_detection). Detections the landmark model does not confirm (presence < 0.5)
 *     lose the track as before.
 * No buffer is added: a window is only another ROI for the same detector input warp (zero border outside the frame).
 */
#ifndef DPV_ACQ_H
#define DPV_ACQ_H

#include <stdint.h>

#include "mpgraph.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef DPV_ACQ_ZOOM
#define DPV_ACQ_ZOOM 1                 /* 0 = track T10's front end (full-frame detector only) */
#endif
#define DPV_ACQ_WIN_PER_ROI 2.4f       /* face window side / tracked ROI side (ROI side ~ 3.0 x IOD for a frontal face) */
#define DPV_ACQ_WIN_MIN 128.0f         /* smallest window side, px (no upsampling beyond 1:1 into the detector input) */
#define DPV_ACQ_WIN_ENTER 0.65f        /* face window used when its side < 0.65 x the frame's long side (416 px) ... */
#define DPV_ACQ_WIN_EXIT 0.75f         /* ... and kept until its side >= 0.75 x the long side (480 px) */
#define DPV_ACQ_TILE_2X 320.0f         /* acquisition tiles: 2x and 3x zoom of the 640-px frame */
#define DPV_ACQ_TILE_3X 213.0f
#define DPV_ACQ_LAST_MS 2000u          /* a face lost less than this long ago is looked for at its last place first */
#define DPV_ACQ_REFRESH_MS 1000u       /* full-frame search while the face window is in use */
#ifndef DPV_ACQ_TILES_PER_MISS
#define DPV_ACQ_TILES_PER_MISS 2       /* acquisition windows tried in a frame after a full-frame miss (a frame without
                                        * a face runs no landmark model, so two more detector runs still leave it short) */
#endif
#define DPV_ACQ_MIN_SIZE_RATIO 0.6f    /* acquisition-window detections: ROI side >= 0.6 x the remembered driver ROI side */
#define DPV_ACQ_SIZE_MEMORY_MS 60000u  /* the driver's size is remembered this long after the face was last tracked */
#define DPV_ACQ_MAX_TILES 32           /* 31 used at 640 x 480 */

enum { DPV_WIN_FULL = 0, DPV_WIN_FACE = 1, DPV_WIN_TILE = 2, DPV_WIN_LAST = 3 };

typedef struct {
    uint8_t enabled;
    int vw, vh;                        /* virtual frame size the tile list was built for */
    int n_tiles;
    mpg_roi_t tiles[DPV_ACQ_MAX_TILES];
    uint16_t tile_i;                   /* next tile of the cycle */
    uint8_t have_last;                 /* last place of a face lost at t_lost_ms */
    mpg_roi_t last_roi;
    uint32_t t_lost_ms;
    uint8_t win_mode;                  /* the face window is in use (hysteresis state) */
    uint8_t have_full;                 /* time of the last full-frame search while tracking */
    uint32_t t_full_ms;
    uint8_t have_size;                 /* the driver's ROI side (px) when last tracked, at t_size_ms */
    float size_px;
    uint32_t t_size_ms;
    uint32_t runs[4];                  /* detector runs per window kind (DPV_WIN_*), since init */
    uint32_t rejected;                 /* acquisition-window detections dropped by the driver-size rule, since init */
} dpv_acq_t;

void dpv_acq_init(dpv_acq_t *a, int enabled);
/* Forget the cycle position, the last place and the refresh clock (RESET_TRACKER, orientation switch). */
void dpv_acq_reset(dpv_acq_t *a);
/* Face window side for a ROI: DPV_ACQ_WIN_PER_ROI x its long side, at least DPV_ACQ_WIN_MIN. */
float dpv_acq_window_side(const mpg_roi_t *roi);
/* The face window for a tracked ROI (virtual pixels): 1 and *win when the face is small enough to need it (with the
 * enter / exit hysteresis kept in a), 0 = use the full-frame letterbox. */
int dpv_acq_face_window(dpv_acq_t *a, const mpg_roi_t *roi, int vw, int vh, mpg_roi_t *win);
/* While the face window is in use: 1 when the full frame is due to be searched as well (and marks it done at t_ms). */
int dpv_acq_refresh_due(dpv_acq_t *a, uint32_t t_ms);
/* Next acquisition window after a full-frame miss without a track. Returns its kind (DPV_WIN_LAST or DPV_WIN_TILE). */
int dpv_acq_next(dpv_acq_t *a, int vw, int vh, uint32_t t_ms, mpg_roi_t *win);
/* The landmark model confirmed a face that was not tracked before (acquisition): the cycle restarts; via_full = the
 * detection came from the full frame (the refresh clock starts now), otherwise the full frame is searched next frame. */
void dpv_acq_found(dpv_acq_t *a, int via_full, uint32_t t_ms);
/* The face is tracked on this frame (roi = its next-frame ROI from the landmarks): remember its size. */
void dpv_acq_tracked(dpv_acq_t *a, const mpg_roi_t *roi, uint32_t t_ms);
/* Driver-size rule for a detection from an acquisition window (image-normalised, virtual size vw x vh): 1 = keep. */
int dpv_acq_size_ok(dpv_acq_t *a, const mpg_detection_t *det, int vw, int vh, uint32_t t_ms);
/* A tracked face was lost; roi = the ROI its landmarks were last run on. */
void dpv_acq_lost(dpv_acq_t *a, const mpg_roi_t *roi, uint32_t t_ms);
/* Is the detection's centre inside the tracked ROI (the tracked face)? */
int dpv_acq_inside(const mpg_detection_t *d, const mpg_roi_t *roi, int vw, int vh);
/* Full-frame refresh: switch to the full frame's largest face (image-normalised detection) when it is larger than the
 * windowed one and its centre lies outside the tracked ROI (another face). win may be NULL (the window found nothing). */
int dpv_acq_switch(const mpg_detection_t *full, const mpg_detection_t *win, const mpg_roi_t *roi, int vw, int vh);

#ifdef __cplusplus
}
#endif

#endif /* DPV_ACQ_H */
