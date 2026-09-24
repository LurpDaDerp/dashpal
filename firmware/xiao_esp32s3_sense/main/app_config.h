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
#define APP_STATUS_LED_GPIO 3          /* D2: external status LED through 330 ohm to GND, active HIGH */
#define APP_ONBOARD_LED_GPIO 21        /* user LED, active LOW (free: no microSD card is used) */
#define APP_BUZZER_GPIO 2              /* D1: passive piezo (LEDC PWM), ideally through an NPN / MOSFET driver */
#define APP_BUTTON_GPIO 0              /* BOOT button, active low, RTC GPIO (deep-sleep wake) */
#define APP_IR_LED_GPIO 4              /* D3: gate of the logic-level MOSFET switching the 850 nm LEDs, active HIGH */
#define APP_ALERT_LED_HOLD_MS 1500
/* deprecated alias: the on-board LED (the old single status LED) */
#define APP_LED_GPIO APP_ONBOARD_LED_GPIO

/* --- peripherals (PERIPHERALS.md) --- */
#define APP_GPS_UART_NUM 1             /* UART1 remapped to the header; the console is USB-Serial-JTAG */
#define APP_GPS_RX_GPIO 44             /* D7 = ESP RX <- GPS TX */
#define APP_GPS_TX_GPIO 43             /* D6 = ESP TX -> GPS RX (optional) */
#define APP_GPS_BAUD 9600              /* u-blox NEO-6M / M8N default */
#define APP_IMU_I2C_PORT 0             /* I2C1 is the camera's SCCB (esp32-camera default) */
#define APP_IMU_SDA_GPIO 5             /* D4 */
#define APP_IMU_SCL_GPIO 6             /* D5 */
#define APP_IMU_INT_GPIO 1             /* D0, RTC GPIO: motion interrupt -> deep-sleep wake (ext1) */
#define APP_IMU_I2C_HZ 400000

/* --- storage: the on-board flash, no microSD card (partitions.csv) --- */
#define APP_DATA_MOUNT_POINT "/data"   /* LittleFS: config.json, dms/profile_N.bin, dms/trip_NNNN/ */
#define APP_DATA_PARTITION "storage"

/* --- background tasks (all on core 0; the pipeline owns core 1) --- */
#define APP_PERIPH_CORE 0
#define APP_ALERTS_TASK_PRIORITY 6     /* 100 Hz tone / LED / button tick: keep the timing tight */
#define APP_IMU_TASK_PRIORITY 5
#define APP_GPS_TASK_PRIORITY 4
#define APP_CLIPS_TASK_PRIORITY 2      /* JPEG encode of the dashcam ring */
#define APP_STORAGE_TASK_PRIORITY 2    /* every flash file-system access */
#define APP_CONSOLE_TASK_PRIORITY 3    /* USB commands (and the file transfers they run) */

/* --- memory --- */
#define APP_DETECTOR_ARENA_BYTES  (576 * 1024)    /* host TFLM (same planner): 475,488 bytes used after tools/prune_tflite.py (was 2,474,608 with dangling tensors) + 20 % */
#define APP_MESH_ARENA_BYTES      (1088 * 1024)   /* host TFLM: 890,768 bytes used after pruning (was 2,509,024) + 20 % */
/* PSRAM kept free when deciding to copy the gaze weights out of flash: the camera frame buffer
 * (600 KB), the engine (557 KB), its front end, 8 driver profiles and headroom */
#define APP_PSRAM_RESERVE_BYTES   (2048 * 1024)

#endif /* APP_CONFIG_H */
