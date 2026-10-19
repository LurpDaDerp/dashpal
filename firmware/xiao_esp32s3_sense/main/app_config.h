/* Board / application constants of the XIAO ESP32S3 Sense driver monitor.  Pin map from Seeed's
 * CAMERA_MODEL_XIAO_ESP32S3 (docs/research/xiao_esp32s3_platform.md); everything else is a
 * deployment choice documented in firmware/xiao_esp32s3_sense/README.md. */
#ifndef APP_CONFIG_H
#define APP_CONFIG_H

/* --- camera (OV2640 on the Sense expansion board) --- */
#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_XCLK   10
#define CAM_PIN_SIOD   40
#define CAM_PIN_SIOC   39
#define CAM_PIN_D7     48
#define CAM_PIN_D6     11
#define CAM_PIN_D5     12
#define CAM_PIN_D4     14
#define CAM_PIN_D3     16
#define CAM_PIN_D2     18
#define CAM_PIN_D1     17
#define CAM_PIN_D0     15
#define CAM_PIN_VSYNC  38
#define CAM_PIN_HREF   47
#define CAM_PIN_PCLK   13
#define CAM_XCLK_HZ    20000000

#ifndef APP_USE_QVGA
#define APP_FRAME_SIZE FRAMESIZE_VGA    /* 640 x 480 RGB565: the face at 60-80 cm spans ~150-200 px */
#define APP_FRAME_W 640
#define APP_FRAME_H 480
#else
#define APP_FRAME_SIZE FRAMESIZE_QVGA   /* 320 x 240: half the crop cost, coarser iris */
#define APP_FRAME_W 320
#define APP_FRAME_H 240
#endif
/* Five buffers + CAMERA_GRAB_LATEST (the project's esp32-camera copy: one completed frame waits, a
 * newer one replaces it): the pipeline task holds one frame for the landmarks, the back end up to
 * APP_BACKEND_QUEUE more until it has finished them, and the driver always has a buffer to
 * capture into, so the camera never stops between frames.  The DMA writes an internal-RAM ring and
 * the GDMA copies it into PSRAM (camera_xiao.h): live frames stay intact while both cores run their
 * models ("camcheck": 0 corrupted in 2,220 frames at full load; with CONFIG_CAMERA_PSRAM_DMA 37 %). */
#define APP_CAM_FB_COUNT 5
/* OV3660 (the Sense board's sensor on current revisions): esp32-camera clocks RGB565 above HVGA at
 * SYSCLK = XCLK * 4 / 8 (5.5 fps at VGA).  PLL multiplier 16, PCLK divider 3: SYSCLK 40 MHz,
 * PCLK 26.7 MHz -> 2300 x 783 sensor clocks = 45 ms per VGA frame (22.2 fps).  The sensor runs
 * above the 20 fps the pipeline must hold: every flash erase (~35-65 ms, the cache off) loses the
 * one or two frames captured meanwhile, and the spare frames make up for them.  The pipeline takes
 * the newest frame (GRAB_LATEST).  The OV2640 keeps the driver's clock. */
#define APP_OV3660_PLL_MULT 16
#define APP_OV3660_PCLK_DIV 3
#define APP_CAM_HMIRROR 0              /* 1 if the mount mirrors the driver (the rules use driver-relative zones) */
#define APP_CAM_VFLIP 0

/* fx / width of the OV2640 with the stock XIAO lens.  Seeed quotes a 66 deg horizontal field of
 * view for the module: fx / W = 0.5 / tan(66 / 2 deg) = 0.770.  (The research LBW camera was
 * 1.16, a webcam ~0.75.)  egaze builds each eye's viewing ray with it: for an eye 10 deg off the
 * axis a 10 % error turns the gaze by ~1 deg.  Not yet measured for the OV3660 module the board
 * now has (fx = x_px * Z / w with an object of width w at distance Z). */
#define APP_FOCAL_SCALE 0.770f

/* --- scheduling --- */
/* run the gaze model every Nth landmark frame (the engine holds the last gaze with its age); 1 = every
 * frame.  2: about 10 gaze readings a second at 20 fps, each at most one frame (~50 ms) old - the
 * gaze rules work in seconds - and half of the gaze model's ~27 ms per frame off core 0, which then
 * keeps up with the camera.  The frames are counted from the first after a (HIL) engine reset, as the
 * host twin (tools/hil_twin.py) counts them. */
#define APP_GAZE_EVERY_N_FRAMES 2
#define APP_REDETECT_EVERY_N_FRAMES 0  /* 0 = the face detector only acquires a face (MediaPipe VIDEO policy: the landmarks' presence
                                          output says when the track is lost); N > 0 = also after N tracked frames */
/* the two eye models overlap: core 1 runs the right eye, a task on core 0 (above the back end and
 * the viewer stream) the left one with a second interpreter (tflm_models.cc; arena in PSRAM:
 * internal RAM goes to core 1's face / eye arenas first).  The results are bit-identical to one
 * after the other ("bench" lmcheck hashes).  0: both on core 1. */
#define APP_EYE_ON_BOTH_CORES 1
/* the same helper task on core 0 also crops the lower rows of the face crop (and of the detector's
 * letterbox) while core 1 crops the upper ones: the two halves are the whole crop bit for bit
 * (mp_crop_compact_rows, tests/test_compact_crop.py), and core 1's share of the crop - on the
 * landmark loop every frame waits for - drops to ~APP_CROP_CORE1_ROWS_PCT %.  0: core 1 crops alone.
 * The face crop's split leans on core 1: while a face is tracked core 0 carries the back end and the
 * left eye, and core 1 would otherwise wait for the helper's (slower, preempted) share.  The
 * letterbox (no face: core 0 mostly idle, core 1 runs the detector) is halved. */
#define APP_CROP_ON_BOTH_CORES 1
#define APP_CROP_CORE1_ROWS_PCT 65
#define APP_DET_CROP_CORE1_ROWS_PCT 50
#define APP_EYE2_ARENA_INTERNAL 0
#define APP_EYE_TASK_CORE 0
#define APP_EYE_TASK_PRIORITY 6
#define APP_EYE_TASK_STACK 6144
#define APP_PIPELINE_CORE 1
#define APP_PIPELINE_STACK 12288        /* the status line reports its unused part ("stack free") */
#define APP_PIPELINE_PRIORITY 5
/* the back end (image quality, gaze model, front end, engine, buzzer / LED, stream, logs) runs here
 * on frame k while core 1 runs frame k+1's face and eye models */
#define APP_BACKEND_CORE 0
#define APP_BACKEND_STACK 8192          /* the status line reports its unused part (~4 KB) */
#define APP_BACKEND_PRIORITY 2         /* above the storage writer, the viewer stream and the clip encoder (they use core 0's idle
                                          time: a flash space walk or a JPEG encode no longer delays a frame), below the console,
                                          the JSON writer, the alerts tick and the second-eye task.  (When the back end was
                                          compute-bound at ~90 % of the core it had to be below them all.) */
#define APP_BACKEND_QUEUE 2            /* frames queued for the back end (the pipeline runs ahead by this much: absorbs a slow frame) */
#define APP_BACKEND_POLL_MS 100        /* console commands are served at least this often while no frame arrives */

/* --- outputs --- */
#define APP_ONBOARD_LED_GPIO 21        /* user LED, active LOW (free: no microSD card is used) */
#define APP_BUTTON_GPIO 0              /* BOOT button, active low, RTC GPIO (deep-sleep wake) */
#define APP_BUZZER_GPIO 1              /* D0: KY-012 active buzzer "S" pin (config.json device.buzzer_gpio; -1 = none) */
#define APP_BUZZER_ACTIVE_LOW 0        /* KY-012 sounds while S is HIGH (device.buzzer_active_low for low-trigger modules) */
/* The firmware variant (main/Kconfig.projbuild, CONFIG_DMS_BUZZER_PASSIVE) and device.buzzer_type's
 * default: 0 = active buzzer (on/off rhythms, buzzer_pattern.c), 1 = passive (PWM tones, buzzer_tones.c). */
#if defined(__has_include)
#if __has_include("sdkconfig.h")
#include "sdkconfig.h"
#endif
#endif
#if defined(CONFIG_DMS_BUZZER_PASSIVE)
#define APP_BUZZER_FW_PASSIVE 1
#else
#define APP_BUZZER_FW_PASSIVE 0
#endif
#define APP_BUZZER_TYPE APP_BUZZER_FW_PASSIVE
/* passive buzzer: LEDC low-speed timer / channel (the camera config names timer 0 / channel 0 for its
 * XCLK), 10-bit duty: 50 % = 512 at every frequency (only the clock divider changes with the pitch) */
#define APP_BUZZER_LEDC_TIMER 1
#define APP_BUZZER_LEDC_CHANNEL 1
#define APP_BUZZER_LEDC_RES_BITS 10
#define APP_ALERT_LED_HOLD_MS 1500
#define APP_ALERT_SOUNDS 1             /* device.alert_sounds: 1 = one rhythm per kind of alert (development), 0 = per tier */
#define APP_BEHAVIOR 1                 /* device.behavior: the phone-at-ear model (behavior.h) on the back end, ~1.25 Hz */
#define APP_BEHAVIOR_MARGIN_Q 32       /* device.behavior_margin_q: strict (esp-behavior bhv_config.h BHV_RULE_MARGIN_Q_STRICT) */
/* deprecated alias: the on-board LED (the old single status LED) */
#define APP_LED_GPIO APP_ONBOARD_LED_GPIO

/* --- Bluetooth: the link to the RoadWise phone app (ble_gatt.h, docs/BLE_PROTOCOL.md) --- */
#define APP_BLE 1                      /* device.ble: 1 = on */
#define APP_BLE_ACK_MS 750             /* device.ble_ack_ms: a routed alert must be acknowledged within this, or the buzzer plays */
#define APP_BLE_ACK_MS_MIN 300
#define APP_BLE_ACK_MS_MAX 1500
/* internal RAM the controller + NimBLE host need (controller data and task, host task; the host's pools
 * are in PSRAM: CONFIG_BT_NIMBLE_MEM_ALLOC_MODE_EXTERNAL).  With device.ble = 1 the models' arenas
 * leave this much more internal RAM free at boot (tflm_models_set_internal_reserve), so their
 * placement is the same whether or not Bluetooth then starts; Bluetooth starts only with this much
 * free, and is released again if less than APP_BLE_INTERNAL_FLOOR stays free after its init.
 * Both are estimates, not yet measured on the board: the "ble" console status reports the free internal
 * RAM before and after Bluetooth's init (heap_internal_before / _after; docs/HARDWARE_VALIDATION.md). */
#define APP_BLE_INTERNAL_BUDGET (48 * 1024)
#define APP_BLE_INTERNAL_FLOOR (24 * 1024)
#define APP_BLE_TASK_PRIORITY 5        /* the ble_link task (core 0): ticks, notifies; above the back end */
#define APP_BLE_TASK_STACK 4096        /* internal RAM: it runs NimBLE and the pairing records' NVS calls */
#define APP_BLE_AUTH_PRIORITY 3        /* the pairing worker (core 0): one X25519 and the key derivation per pairing, and the
                                        * window's next key pair; above the back end (2), level with the console, below the
                                        * JSON writer (4), the ble_link task (5) and the eye / alerts tasks (6) */
#define APP_BLE_AUTH_STACK 8192        /* PSRAM: it never touches the flash */

/* --- console diagnostics (status_log.c; the periodic status line in main.cpp) --- */
#define APP_STATUS_LOG_S 10            /* one human-readable status line at most this often */
#define APP_STALL_REPORT_S 15          /* report a boot step / pipeline stage still running after this, and every period after */
#define APP_HALT_REPEAT_S 10           /* a boot failure is logged again this often (for a terminal opened late) */
#define APP_LOG_BOOT_BYTES (8 * 1024)  /* retained log (PSRAM, replayed by "log"): the start of the boot ... */
#define APP_LOG_RING_BYTES (16 * 1024) /* ... and the most recent lines */
#define APP_CAMERA_FAIL_ALARM 3        /* this many failed captures in a row: an error log and the error LED */
/* USB video stream for the PC viewer (stream.c) */
#define APP_STREAM_KEEPALIVE_S 10       /* the stream stops this long after the viewer's last command */
#define APP_STREAM_JPEG_QUALITY 50      /* esp32-camera scale, 1-100 (higher = better, bigger) */
#define APP_STREAM_MAX_FPS 3.0f         /* the encode runs in core 0's idle time (measured: ~2.6 fps at 320 x 240, ~1 at 640 x 480 with a face tracked) */
#define APP_STREAM_MIN_INTERNAL_BYTES (24 * 1024)   /* the viewer's fast JPEG encoder only while this much internal RAM stays free */

/* --- storage: the on-board flash, no microSD card (partitions.csv) --- */
#define APP_DATA_MOUNT_POINT "/data"   /* LittleFS: config.json, dms/trip_NNNN/ */
#define APP_DATA_PARTITION "storage"

/* --- background tasks (core 0) --- */
#define APP_PERIPH_CORE 0
#define APP_ALERTS_TASK_PRIORITY 6     /* 100 Hz LED / button tick: keep the timing tight */
#define APP_CLIPS_TASK_PRIORITY 0      /* JPEG encode of the dashcam ring (~100 ms per 320 x 240 frame, 1 a second): only in core 0's idle time, never delaying a frame (at 2 it preempted the back end for ~100 ms a second) */
#define APP_STORAGE_TASK_PRIORITY 1    /* every flash file-system access, in core 0's idle time: level with the back end, the
                                          once-a-minute LittleFS space walk (~1 s of CPU when the flash is full) halved the back
                                          end's speed for its duration.  Core 0 must not be saturated (it starves then: a console
                                          "set" fails with "storage busy"): see APP_GAZE_EVERY_N_FRAMES */
#define APP_CONSOLE_TASK_PRIORITY 3    /* USB commands (and the file transfers they run) */
#define APP_SERIAL_OUT_PRIORITY 4      /* writes the per-frame JSON lines the back end queues (short bursts; mostly waits for USB) */
/* the viewer stream's JPEG encode + USB write: on core 0 (on core 1, time-sliced with the face / eye
 * models, both ran ~2x slower: cache and PSRAM contention), below the back end: the viewer gets
 * core 0's idle time and never slows the pipeline; at most APP_STREAM_MAX_FPS frames a second */
#define APP_STREAM_CORE 0
#define APP_STREAM_TASK_PRIORITY 1
/* the setup's aiming picture encoder (view_jpeg.c): a 160 x 120 grey JPEG at most 4 times a second, ~10-20 ms each, in core
 * 0's idle time like the viewer stream */
#define APP_VIEW_CORE 0
#define APP_VIEW_TASK_PRIORITY 1

/* --- memory --- */
/* TFLM arenas are measured on the device (tflm_models.cc): a probe arena of at most this size, then
 * the bytes the interpreter really used plus the margin.  The host planner does not see ESP-NN's
 * scratch buffers. */
#define APP_TFLM_PROBE_ARENA_BYTES  (2048 * 1024)   /* the BlazeFace int8 detector used ~600 KB */
#define APP_TFLM_ARENA_MARGIN_BYTES (4 * 1024)
/* PSRAM kept free when deciding to copy a model's weights out of flash */
#define APP_PSRAM_RESERVE_BYTES   (2048 * 1024)
/* internal RAM kept free in all when placing a model's arena there (boot step 7, after the camera's
 * 30 KB DMA ring; in load order: face 90 KB, eye 37 KB, egaze, ...): a ~32 KB transient during the
 * TFLM boot, the viewer stream's task stack, FreeRTOS objects created later.  The pipeline / back-end
 * / second-eye stacks are static (.bss).  Measured: 41 KB free after the boot, 38 KB lowest at run
 * time (the viewer's esp_new_jpeg is used only while APP_STREAM_MIN_INTERNAL_BYTES stay free). */
#define APP_INTERNAL_RESERVE_BYTES (40 * 1024)

#endif /* APP_CONFIG_H */
