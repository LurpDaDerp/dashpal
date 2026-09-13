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
#define APP_CAM_FB_COUNT 1             /* one buffer + CAMERA_GRAB_WHEN_EMPTY: no background copies into PSRAM while the pipeline runs; the buffer is returned at the END of the iteration so the next capture is fresh */
#define APP_CAM_HMIRROR 0              /* 1 if the mount mirrors the driver (the rules use driver-relative zones) */
#define APP_CAM_VFLIP 0

/* fx / width of the OV2640 with the stock XIAO lens.  Seeed quotes a 66 deg horizontal field of
 * view for the module: fx / W = 0.5 / tan(66 / 2 deg) = 0.770.  (The research LBW camera was
 * 1.16, a webcam ~0.75; the gaze network takes this as its camera-context input.) */
#define APP_FOCAL_SCALE 0.770f

/* --- scheduling --- */
#define APP_GAZE_EVERY_N_FRAMES 1      /* run the (slow, float) gaze network every Nth mesh frame; 1 = every frame */
#define APP_REDETECT_EVERY_N_FRAMES 1  /* 1 = detector on EVERY frame (MediaPipe IMAGE mode: validated 6.82 deg); N > 1 = landmark-tracking ROIs with
                                          a re-detection every N frames (7.43 deg at N 5); 0 = never re-detect (MediaPipe VIDEO policy, 7.46 deg) */
#define APP_PIPELINE_CORE 1
#define APP_PIPELINE_STACK 24576
#define APP_PIPELINE_PRIORITY 5

/* --- outputs --- */
#define APP_LED_GPIO 21                /* user LED, active LOW */
#define APP_BUZZER_GPIO 2              /* D1: piezo / buzzer between D1 and GND (LEDC PWM) */
#define APP_BUTTON_GPIO 0              /* BOOT button: acknowledge the active alert */
#define APP_ALERT_LED_HOLD_MS 1500

/* --- memory --- */
#define APP_DETECTOR_ARENA_BYTES  (576 * 1024)    /* host TFLM (same planner): 475,488 bytes used after tools/prune_tflite.py (was 2,474,608 with dangling tensors) + 20 % */
#define APP_MESH_ARENA_BYTES      (1088 * 1024)   /* host TFLM: 890,768 bytes used after pruning (was 2,509,024) + 20 % */

#endif /* APP_CONFIG_H */
