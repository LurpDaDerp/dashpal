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
/* Two buffers + CAMERA_GRAB_LATEST: the camera captures continuously, but the pipeline uses only a
 * frame that began after both cores finished their models, with flash writes and JPEG encodes held
 * off (camera_quiet_lock), and copies it out at once (camera_xiao_capture_into).  The camera DMA
 * writes straight into PSRAM and loses bytes while the models stream from PSRAM (rows shifted, false
 * colours: 9 of 10 frames with the detector running, 2 of 10 even at the driver's slow clock); a
 * capture restarted from idle (no free buffer at a VSYNC) garbles its first DMA node (the top 3 rows)
 * and now and then shifts the whole frame by a byte (false colours), so the driver must never run
 * out of free buffers: the pipeline holds no camera buffer, only its copies. */
#define APP_CAM_FB_COUNT 2
/* OV3660 (the Sense board's sensor on current revisions): esp32-camera clocks RGB565 above HVGA at
 * SYSCLK = XCLK * 4 / 8 (5.5 fps at VGA).  PLL multiplier 12, PCLK divider 3: SYSCLK 30 MHz, PCLK
 * 20 MHz -> 60 ms per VGA frame (16.7 fps), measured with "bench 0x2c3"; multiplier 15 dropped
 * frames (FB-SIZE errors).  The OV2640 keeps the driver's clock. */
#define APP_OV3660_PLL_MULT 12
#define APP_OV3660_PCLK_DIV 3
#define APP_CAM_HMIRROR 0              /* 1 if the mount mirrors the driver (the rules use driver-relative zones) */
#define APP_CAM_VFLIP 0

/* fx / width of the OV2640 with the stock XIAO lens.  Seeed quotes a 66 deg horizontal field of
 * view for the module: fx / W = 0.5 / tan(66 / 2 deg) = 0.770.  (The research LBW camera was
 * 1.16, a webcam ~0.75; the gaze network takes this as its camera-context input.) */
#define APP_FOCAL_SCALE 0.770f

/* --- scheduling --- */
#define APP_GAZE_EVERY_N_FRAMES 1      /* run the gaze network every Nth landmark frame; 1 = every frame */
#define APP_REDETECT_EVERY_N_FRAMES 0  /* 0 = the face detector only acquires a face (MediaPipe VIDEO policy: the landmarks' presence
                                          output says when the track is lost); N > 0 = also after N tracked frames */
#define APP_PIPELINE_CORE 1
#define APP_PIPELINE_STACK 12288        /* the status line reports its unused part ("stack free") */
#define APP_PIPELINE_PRIORITY 5
/* the back end (gaze network, front end, engine, buzzer / LED, stream, logs) runs here on frame k
 * while core 1 runs frame k+1's camera capture, face and eye models */
#define APP_BACKEND_CORE 0
#define APP_BACKEND_STACK 8192          /* the status line reports its unused part (~4 KB) */
#define APP_BACKEND_PRIORITY 1         /* below every service task on core 0 (console, storage, clips, stream, alerts: short bounded
                                          work each); the back end is compute-bound at ~90% of the core and would starve them */
#define APP_BACKEND_POLL_MS 100        /* console commands are served at least this often while no frame arrives */

/* --- outputs --- */
#define APP_ONBOARD_LED_GPIO 21        /* user LED, active LOW (free: no microSD card is used) */
#define APP_BUTTON_GPIO 0              /* BOOT button, active low, RTC GPIO (deep-sleep wake) */
#define APP_BUZZER_GPIO 1              /* D0: KY-012 active buzzer "S" pin (config.json device.buzzer_gpio; -1 = none) */
#define APP_BUZZER_ACTIVE_LOW 0        /* KY-012 sounds while S is HIGH (device.buzzer_active_low for low-trigger modules) */
#define APP_ALERT_LED_HOLD_MS 1500
/* deprecated alias: the on-board LED (the old single status LED) */
#define APP_LED_GPIO APP_ONBOARD_LED_GPIO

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
#define APP_STREAM_MAX_FPS 3.0f         /* each streamed frame costs core 0 ~48 ms (the JPEG 32): 3 fps keeps the pipeline above 10 fps */

/* --- storage: the on-board flash, no microSD card (partitions.csv) --- */
#define APP_DATA_MOUNT_POINT "/data"   /* LittleFS: config.json, dms/trip_NNNN/ */
#define APP_DATA_PARTITION "storage"

/* --- background tasks (core 0, above the back end) --- */
#define APP_PERIPH_CORE 0
#define APP_ALERTS_TASK_PRIORITY 6     /* 100 Hz LED / button tick: keep the timing tight */
#define APP_CLIPS_TASK_PRIORITY 2      /* JPEG encode of the dashcam ring */
#define APP_STORAGE_TASK_PRIORITY 2    /* every flash file-system access */
#define APP_CONSOLE_TASK_PRIORITY 3    /* USB commands (and the file transfers they run) */
#define APP_SERIAL_OUT_PRIORITY 4      /* writes the per-frame JSON lines the back end queues (short bursts; mostly waits for USB) */
/* the viewer stream's JPEG encode + USB write: on core 0 above the back end (on core 1, time-sliced with the
 * face / eye models, both ran ~2x slower: cache and PSRAM contention), at most
 * APP_STREAM_MAX_FPS frames a second */
#define APP_STREAM_CORE 0
#define APP_STREAM_TASK_PRIORITY 5

/* --- memory --- */
/* TFLM arenas are measured on the device (tflm_models.cc): a probe arena of at most this size, then
 * the bytes the interpreter really used plus the margin.  The host planner (reference kernels:
 * detector 475,488, mesh 890,768 bytes) does not see ESP-NN's scratch buffers. */
#define APP_TFLM_PROBE_ARENA_BYTES  (4096 * 1024)
#define APP_TFLM_ARENA_MARGIN_BYTES (4 * 1024)
/* PSRAM kept free when deciding to copy the gaze weights out of flash: the camera frame buffer
 * (600 KB), the engine (0.5 MB), its front end and headroom */
#define APP_PSRAM_RESERVE_BYTES   (2048 * 1024)
/* internal RAM kept free when placing the per-frame models' arenas and the gaze workspace there
 * (stacks, the USB / camera DMA buffers, FreeRTOS objects created later) */
#define APP_INTERNAL_RESERVE_BYTES (48 * 1024)
/* the gaze workspace (~100 KB) takes internal RAM first (boot step 6) and leaves at least this much
 * of its block (the pipeline and back-end task stacks are created at the end of the boot) */
#define APP_GAZE_INTERNAL_MARGIN_BYTES (16 * 1024)
/* ... reserved at the very start of the boot so it is one contiguous internal block (the compact
 * network of tools/gen_gaze_compact.py needs ~97 KB; a larger one falls back to PSRAM) */
#define APP_GAZE_WS_RESERVE_BYTES (100 * 1024)   /* the gh_s474 network: 98848 bytes */

#endif /* APP_CONFIG_H */
