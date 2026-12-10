/* Board / application constants of the DashPal 4.0 XIAO ESP32-S3 firmware. The camera and the vision models are on the
 * vision board (Grove Vision AI V2, called WE2); the XIAO runs the engine, Bluetooth, the buzzer, the LED, the button,
 * settings and trip logs (docs/rewrite/ARCHITECTURE.md section 1). Pins from the header between the two boards
 * (ARCHITECTURE.md section 6, note H 1.6). */
#ifndef APP_CONFIG_H
#define APP_CONFIG_H

/* --- the WE2 link (dp_link v1, docs/LINK_PROTOCOL.md; app_link.c) --- */
#define APP_WE2_UART UART_NUM_1
#define APP_WE2_BAUD 921600
#define APP_WE2_TX_GPIO 43             /* D6 -> WE2 PB6 (RX). The ESP32-S3 ROM prints its boot text here at every reset: the
                                        * WE2's receiver resyncs on the packet sync and CRC */
#define APP_WE2_RX_GPIO 44             /* D7 <- WE2 PB7 (TX) */
#define APP_WE2_RESETN_GPIO 4          /* D3: WE2 RESETN (10 k pull-up on the vision board). An input except for a reset pulse */
#define APP_WE2_RESETN_PULSE_MS 20     /* the low pulse (estimate; the HX6538 reset width is not measured) */
#define APP_WE2_RESET_PULSE 1          /* config.json device.we2_reset_pulse: 1 = the XIAO may pulse RESETN (stall rule, console
                                        * "we2 reset"); 0 = never (the pin stays an input; the stall is still counted) */
#define APP_WE2_RX_BUF 8192            /* UART driver ring: VIEW is at most ~25 KB/s, FRAME ~2.7 KB/s at 15 fps (calculated) */
#define APP_WE2_TX_BUF 1024
#define APP_OVERHEAT_C 80.0           /* device.overheat_c default: pause the vision board at this HX6538 temperature */
#define APP_OVERHEAT_CLEAR_C 70.0     /* device.overheat_clear_c default: resume below this */
#define APP_OVERHEAT_MIN_C 50.0       /* device.overheat_c is accepted in 50-110 C, overheat_clear_c in 45-105 C, and the */
#define APP_OVERHEAT_MAX_C 110.0      /* resume level must sit at least APP_OVERHEAT_GAP_C under the pause level, else */
#define APP_OVERHEAT_GAP_C 5.0        /* both fall back to 80 / 70 (a narrower gap would toggle the pause every second) */
#define APP_WE2_EVQ_LEN 128           /* UART events: one per 64 bytes (0.69 ms at 921600), so 128 cover ~90 ms of a full line;
                                       * a dropped event loses no byte (uart_drain.h) */
#define APP_WE2_RX_TOUT_SYMBOLS 80     /* the driver's receive timeout = the quiet-line idle time: 80 symbols ~ 0.87 ms at 921600 */
#define APP_WE2_RX_FULL_THRESH 64      /* RX FIFO interrupt at 64 of 128 bytes: 64 bytes (~0.69 ms at 921600) of headroom for the ISR
                                        * instead of the driver's default 8 (the ISR is in IRAM: CONFIG_UART_ISR_IN_IRAM) */
#define APP_WE2_LENS_CX_DEFAULT 320.0  /* principal point used when config.json sets lens_fx / lens_fy but not lens_cx / lens_cy: */
#define APP_WE2_LENS_CY_DEFAULT 240.0  /* the frame centre, as the WE2's own default lens (mpg_lens.c, width / 2, height / 2) */
#define APP_WE2_FRAME_QUEUE 8          /* FRAMEs waiting for the engine task */
#define APP_WE2_TICK_MS 20             /* the link task runs its timers at least this often */
#define APP_WE2_TASK_CORE 1
#define APP_WE2_TASK_PRIORITY 6        /* above the engine task: it drains the UART */
#define APP_WE2_TASK_STACK 6144

/* --- the engine task (main.cpp) --- */
#define APP_ENGINE_CORE 1
#define APP_ENGINE_STACK 16384          /* dms_engine_step needs 6.5 KB measured (T7, deepest call chain) plus the C library and the
                                         * output glue (logging, snprintf): T7 asks for at least 12 KB; 16 KB of internal RAM */
#define APP_ENGINE_PRIORITY 4
#define APP_ENGINE_TICK_MS 250         /* without a FRAME for this long the engine is ticked (docs/ENGINE.md asks for <= 500 ms); longer
                                        * than a frame period at the estimated 5-6 fps, so ticks do not interleave with frames */
#define APP_BACKEND_POLL_MS 100        /* console commands are served at least this often */

/* --- legacy settings kept so an old config.json still loads (unused by firmware 4.0: the WE2 runs the vision) --- */
#define APP_FOCAL_SCALE 0.770f
#define APP_GAZE_EVERY_N_FRAMES 2
#define APP_REDETECT_EVERY_N_FRAMES 0
#define APP_BEHAVIOR 0
#define APP_BEHAVIOR_MARGIN_Q 32

/* --- outputs --- */
#define APP_ONBOARD_LED_GPIO 21        /* user LED, active LOW (free: no microSD card is used); mirrors the status LED on / off */
#define APP_BUTTON_GPIO 0              /* BOOT button, active low, RTC GPIO (deep-sleep wake); acts like the external button */
#define APP_EXT_BUTTON_GPIO 2          /* D1: the external push button to GND, active low with the internal pull-up, RTC GPIO
                                        * (deep-sleep wake). Also wired to WE2 PB11, which the WE2 app leaves at its reset
                                        * default (an input) */
#define APP_STATUS_LED_GPIO 3          /* D2: the external status LED (through its resistor to GND), active high, LEDC PWM for its
                                        * brightness. Also wired to WE2 PB8 (SWDIO, an input with no debugger attached) */
/* the status LED's PWM: LEDC low-speed timer / channel (the buzzer has timer 1 / channel 1), 10 bits at 5 kHz */
#define APP_STATUS_LED_LEDC_TIMER 2
#define APP_STATUS_LED_LEDC_CHANNEL 2
#define APP_STATUS_LED_PWM_HZ 5000
#define APP_POWER_OFF_SOUND_WAIT_MS 1500
#define APP_STUCK_WAKE_S 60   /* off with both buttons reading pressed (no wake pin): it wakes itself after this */   /* turning off waits at most this for its sound to end */
#define APP_BUZZER_GPIO 1              /* D0: the passive buzzer's signal pin (config.json device.buzzer_gpio: 1 or -1 = none). Also
                                        * wired to WE2 PA0, which the WE2 leaves an input with no pull */
#define APP_BUZZER_ACTIVE_LOW 0        /* the buzzer sounds while its pin is HIGH (device.buzzer_active_low for low-trigger stages) */
/* device.buzzer_type's default: 1 = passive buzzer (PWM tones, buzzer_tones.c, 2.0-4.0 kHz); 0 = an active buzzer (on/off
 * rhythms, buzzer_pattern.c). */
#define APP_BUZZER_TYPE 1
/* passive buzzer: LEDC low-speed timer / channel, 10-bit duty: 50 % = 512 at every frequency */
#define APP_BUZZER_LEDC_TIMER 1
#define APP_BUZZER_LEDC_CHANNEL 1
#define APP_BUZZER_LEDC_RES_BITS 10
#define APP_ALERT_LED_HOLD_MS 1500
#define APP_ALERT_SOUNDS 1             /* device.alert_sounds: 1 = one rhythm per kind of alert (development), 0 = per tier */
/* deprecated alias: the on-board LED (the old single status LED) */
#define APP_LED_GPIO APP_ONBOARD_LED_GPIO

/* --- the tracking gate (track_gate.h): when the dashcam watches the driver.  config.json track.*, clamped to the ranges --- */
#define APP_TRACK_MOTION_MIN_LEVEL 1   /* track.motion_min_level: a FRAME's scene-motion level that counts as "moved" (1-3) */
#define APP_TRACK_MOTION_ON_FRAC 0.5   /* track.motion_on_frac: this share of the window's samples moved: the scene moves (0.05-1) */
#define APP_TRACK_MOTION_WINDOW_S 3.0  /* track.motion_window_s: the window (1-10 s; at least 12 samples in it) */
#define APP_TRACK_MOTION_HOLD_S 30.0   /* track.motion_hold_s: moving lasts this long after the last such window (5-600 s) */
#define APP_TRACK_NEW_TRIP_IDLE_S 300.0   /* track.new_trip_idle_s: a standby this long or longer starts a new trip (30-3600 s) */

/* --- Bluetooth: the link to the RoadWise phone app (ble_gatt.h, docs/BLE_PROTOCOL.md) --- */
#define APP_BLE 1                      /* device.ble: 1 = on */
#define APP_BLE_ACK_MS 750             /* device.ble_ack_ms: a routed alert must be acknowledged within this, or the buzzer plays */
#define APP_BLE_ACK_MS_MIN 300
#define APP_BLE_ACK_MS_MAX 1500
/* internal RAM the controller + NimBLE host need (the host's pools are in PSRAM: CONFIG_BT_NIMBLE_MEM_ALLOC_MODE_EXTERNAL).
 * Bluetooth starts only with this much free, and is released again if less than APP_BLE_INTERNAL_FLOOR stays free after
 * its init. Estimates, not measured on the board (the "ble" console status reports the free internal RAM before and
 * after Bluetooth's init). Without the vision models on the XIAO there is far more headroom than before. */
#define APP_BLE_INTERNAL_BUDGET (48 * 1024)
#define APP_BLE_INTERNAL_FLOOR (24 * 1024)
#define APP_BLE_TASK_PRIORITY 5        /* the ble_link task (core 0): ticks, notifies */
#define APP_BLE_TASK_STACK 4096        /* internal RAM: it runs NimBLE and the pairing records' NVS calls */
#define APP_BLE_AUTH_PRIORITY 3        /* the pairing worker (core 0): one X25519 and the key derivation per pairing */
#define APP_BLE_AUTH_STACK 8192        /* PSRAM: it never touches the flash */

/* --- console diagnostics (status_log.c; the periodic status line in main.cpp) --- */
#define APP_SUMMARY_S 60               /* summary.json is rewritten this often (and at sleep) */
#define APP_STATUS_LOG_S 10            /* one human-readable status line at most this often */
#define APP_STALL_REPORT_S 15          /* report a boot step still running after this, and every period after */
#define APP_HALT_REPEAT_S 10           /* a boot failure is logged again this often (for a terminal opened late) */
#define APP_LOG_BOOT_BYTES (8 * 1024)  /* retained log (PSRAM, replayed by "log"): the start of the boot ... */
#define APP_LOG_RING_BYTES (16 * 1024) /* ... and the most recent lines */

/* --- storage: the on-board flash, no microSD card (partitions.csv) --- */
#define APP_DATA_MOUNT_POINT "/data"   /* LittleFS: config.json, dms/trip_NNNN/ */
#define APP_DATA_PARTITION "storage"

/* --- background tasks (core 0) --- */
#define APP_PERIPH_CORE 0
#define APP_ALERTS_TASK_PRIORITY 6     /* 100 Hz LED / button tick: keep the timing tight */
#define APP_STORAGE_TASK_PRIORITY 1    /* every flash file-system access, in idle time */
#define APP_CONSOLE_TASK_PRIORITY 3    /* USB commands (and the file transfers they run) */
#define APP_SERIAL_OUT_PRIORITY 4      /* writes the JSON lines the console queues */

#endif /* APP_CONFIG_H */
