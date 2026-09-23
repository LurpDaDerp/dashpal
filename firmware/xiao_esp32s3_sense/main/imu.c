/* IMU driver on the ESP-IDF 5.x I2C master API (I2C0; the camera's SCCB owns I2C1 through the
 * same new driver, so the legacy driver must not be used here).  Register values follow the
 * InvenSense MPU-6000/6050 and MPU-6500/9250 register maps and ST's LSM6DS3 / LSM6DSL / LSM6DSO
 * datasheets and wake-up application notes (AN4650, AN5040, AN5192). */
#include "imu.h"

#include <math.h>
#include <string.h>

#include "app_config.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "imu_math.h"

static const char *TAG = "imu";

#define I2C_TIMEOUT_MS 20
#define PERIOD_MS 10              /* 100 Hz */
#define FAIL_LIMIT 100            /* consecutive read failures before the IMU is declared lost */
#define TASK_STACK 3072

typedef enum { FAM_NONE = 0, FAM_MPU6050, FAM_MPU6500, FAM_LSM6DS3, FAM_LSM6DSL, FAM_LSM6DSO } family_t;

static i2c_master_bus_handle_t s_bus = NULL;
static i2c_master_dev_handle_t s_dev = NULL;
static family_t s_fam = FAM_NONE;
static uint8_t s_addr = 0;
static char s_chip[16] = "";
static imu_math_t s_math;
static imu_state_t s_state;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static TaskHandle_t s_task = NULL;
static volatile bool s_stop = false, s_stopped = false;
static int64_t s_last_us = 0;
static volatile float s_speed_hint = -1.0f;   /* s_math is owned by the reader task */

static esp_err_t wr(uint8_t reg, uint8_t val)
{
    uint8_t b[2] = {reg, val};
    return i2c_master_transmit(s_dev, b, 2, I2C_TIMEOUT_MS);
}

static esp_err_t rd(uint8_t reg, uint8_t *buf, size_t n) { return i2c_master_transmit_receive(s_dev, &reg, 1, buf, n, I2C_TIMEOUT_MS); }

static bool is_lsm(void) { return s_fam == FAM_LSM6DS3 || s_fam == FAM_LSM6DSL || s_fam == FAM_LSM6DSO; }

static esp_err_t attach(uint8_t addr)
{
    if (s_dev) { i2c_master_bus_rm_device(s_dev); s_dev = NULL; }
    i2c_device_config_t dc = {.dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = addr, .scl_speed_hz = APP_IMU_I2C_HZ};
    return i2c_master_bus_add_device(s_bus, &dc, &s_dev);
}

/* find a supported chip: MPU family at 0x68 / 0x69 (WHO_AM_I 0x75), LSM6 family at 0x6A / 0x6B (0x0F) */
static family_t identify(void)
{
    static const uint8_t addrs[] = {0x68, 0x69, 0x6A, 0x6B};
    for (size_t i = 0; i < sizeof(addrs); i++) {
        uint8_t a = addrs[i], who = 0;
        if (i2c_master_probe(s_bus, a, I2C_TIMEOUT_MS) != ESP_OK || attach(a) != ESP_OK) continue;
        if (a <= 0x69) {
            if (rd(0x75, &who, 1) != ESP_OK) continue;
            s_addr = a;
            switch (who) {
            case 0x68: strcpy(s_chip, "MPU-6050"); return FAM_MPU6050;
            case 0x70: strcpy(s_chip, "MPU-6500"); return FAM_MPU6500;
            case 0x71: strcpy(s_chip, "MPU-9250"); return FAM_MPU6500;
            case 0x73: strcpy(s_chip, "MPU-9255"); return FAM_MPU6500;
            default: ESP_LOGW(TAG, "0x%02X: unsupported WHO_AM_I 0x%02X at 0x75", a, who); break;
            }
        } else {
            if (rd(0x0F, &who, 1) != ESP_OK) continue;
            s_addr = a;
            switch (who) {
            case 0x69: strcpy(s_chip, "LSM6DS3"); return FAM_LSM6DS3;
            case 0x6A: strcpy(s_chip, "LSM6DSL/DS3TR-C"); return FAM_LSM6DSL;
            case 0x6C: strcpy(s_chip, "LSM6DSO"); return FAM_LSM6DSO;
            default: ESP_LOGW(TAG, "0x%02X: unsupported WHO_AM_I 0x%02X at 0x0F", a, who); break;
            }
        }
    }
    if (s_dev) { i2c_master_bus_rm_device(s_dev); s_dev = NULL; }
    return FAM_NONE;
}

static esp_err_t configure(void)
{
    esp_err_t e = ESP_OK;
    if (!is_lsm()) {
        e |= wr(0x6B, 0x80);                      /* PWR_MGMT_1: device reset (also clears a latched wake interrupt) */
        vTaskDelay(pdMS_TO_TICKS(100));
        e |= wr(0x6B, 0x01);                      /* wake, PLL on the X gyro */
        e |= wr(0x6C, 0x00);                      /* PWR_MGMT_2: all axes on */
        e |= wr(0x19, 9);                         /* SMPLRT_DIV: 1 kHz / 10 = 100 Hz */
        e |= wr(0x1A, 0x03);                      /* CONFIG: DLPF 3 (gyro ~42 Hz) */
        e |= wr(0x1B, 0x08);                      /* GYRO_CONFIG: +-500 deg/s */
        e |= wr(0x1C, 0x08);                      /* ACCEL_CONFIG: +-4 g, no high-pass */
        if (s_fam == FAM_MPU6500) e |= wr(0x1D, 0x03);   /* ACCEL_CONFIG2: accel DLPF ~45 Hz */
        e |= wr(0x38, 0x00);                      /* INT_ENABLE: none while awake */
    } else {
        e |= wr(0x12, 0x01);                      /* CTRL3_C: software reset */
        vTaskDelay(pdMS_TO_TICKS(20));
        e |= wr(0x12, 0x44);                      /* CTRL3_C: BDU, auto-increment; INT push-pull, active high */
        e |= wr(0x15, 0x00);                      /* CTRL6_C: accelerometer high-performance */
        e |= wr(0x10, 0x48);                      /* CTRL1_XL: 104 Hz, +-4 g */
        e |= wr(0x11, 0x44);                      /* CTRL2_G: 104 Hz, +-500 deg/s */
        e |= wr(0x5E, 0x00);                      /* MD1_CFG: nothing on INT1 while awake */
    }
    return e;
}

/* one sample: accel (g), gyro (deg/s), temperature (C) */
static esp_err_t read_sample(float a[3], float w[3], float *temp)
{
    uint8_t b[14];
    if (!is_lsm()) {
        esp_err_t e = rd(0x3B, b, 14);            /* ACCEL_XOUT_H..GYRO_ZOUT_L, big-endian */
        if (e != ESP_OK) return e;
        for (int i = 0; i < 3; i++) {
            a[i] = (float)(int16_t)(b[2 * i] << 8 | b[2 * i + 1]) / 8192.0f;
            w[i] = (float)(int16_t)(b[8 + 2 * i] << 8 | b[9 + 2 * i]) / 65.5f;
        }
        float t = (float)(int16_t)(b[6] << 8 | b[7]);
        *temp = (s_fam == FAM_MPU6050) ? t / 340.0f + 36.53f : t / 333.87f + 21.0f;
    } else {
        esp_err_t e = rd(0x20, b, 14);            /* OUT_TEMP, OUTX_G..OUTZ_G, OUTX_XL..OUTZ_XL, little-endian */
        if (e != ESP_OK) return e;
        float t = (float)(int16_t)(b[1] << 8 | b[0]);
        *temp = 25.0f + t / (s_fam == FAM_LSM6DS3 ? 16.0f : 256.0f);
        for (int i = 0; i < 3; i++) {
            w[i] = (float)(int16_t)(b[3 + 2 * i] << 8 | b[2 + 2 * i]) * 0.0175f;
            a[i] = (float)(int16_t)(b[9 + 2 * i] << 8 | b[8 + 2 * i]) * 0.000122f;
        }
    }
    return ESP_OK;
}

static void reader_task(void *arg)
{
    (void)arg;
    TickType_t wake = xTaskGetTickCount();
    uint32_t fails = 0;
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(PERIOD_MS));
        if (s_stop) { s_stopped = true; vTaskSuspend(NULL); continue; }
        float a[3], w[3], temp;
        int64_t now = esp_timer_get_time();
        if (read_sample(a, w, &temp) != ESP_OK) {
            portENTER_CRITICAL(&s_mux);
            s_state.errors++;
            portEXIT_CRITICAL(&s_mux);
            if (++fails == FAIL_LIMIT) {
                ESP_LOGE(TAG, "%s stopped answering: yaw rate unavailable (retrying every 5 s)", s_chip);
                portENTER_CRITICAL(&s_mux);
                s_state.present = false;
                s_state.yaw_rate_dps = NAN;
                portEXIT_CRITICAL(&s_mux);
            }
            if (fails >= FAIL_LIMIT) {
                vTaskDelay(pdMS_TO_TICKS(5000));
                if (configure() == ESP_OK) { ESP_LOGI(TAG, "%s back", s_chip); fails = 0; s_last_us = 0; imu_math_init(&s_math, NULL); }
                wake = xTaskGetTickCount();
            }
            continue;
        }
        float dt = s_last_us ? (float)(now - s_last_us) * 1e-6f : 0.0f;
        s_last_us = now;
        fails = 0;
        imu_math_set_speed_hint(&s_math, s_speed_hint);
        imu_math_update(&s_math, a, w, dt);
        portENTER_CRITICAL(&s_mux);
        s_state.present = true;
        s_state.yaw_rate_dps = s_math.initialized ? s_math.yaw_rate_dps : NAN;
        memcpy(s_state.up, s_math.up, sizeof(s_state.up));
        s_state.moving = s_math.moving;
        s_state.bias_valid = s_math.bias_valid;
        s_state.temperature_c = temp;
        memcpy(s_state.accel_g, a, sizeof(s_state.accel_g));
        memcpy(s_state.gyro_dps, w, sizeof(s_state.gyro_dps));
        s_state.samples++;
        portEXIT_CRITICAL(&s_mux);
    }
}

void imu_get(imu_state_t *out)
{
    portENTER_CRITICAL(&s_mux);
    *out = s_state;
    portEXIT_CRITICAL(&s_mux);
    int64_t last = s_last_us;
    out->age_s = last ? (float)(esp_timer_get_time() - last) * 1e-6f : INFINITY;
}

void imu_set_speed_hint(float speed_kmh) { s_speed_hint = speed_kmh; }

int imu_init(void)
{
    memset(&s_state, 0, sizeof(s_state));
    s_state.yaw_rate_dps = NAN;
    s_state.temperature_c = NAN;
    imu_math_init(&s_math, NULL);
    i2c_master_bus_config_t bc = {
        .i2c_port = APP_IMU_I2C_PORT,
        .sda_io_num = APP_IMU_SDA_GPIO,
        .scl_io_num = APP_IMU_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = 1,   /* weak (~45 kOhm): breakout boards carry their own 4.7-10 kOhm */
    };
    esp_err_t err = i2c_new_master_bus(&bc, &s_bus);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "I2C%d bus init failed (%s): no IMU", APP_IMU_I2C_PORT, esp_err_to_name(err));
        return -1;
    }
    s_fam = identify();
    if (s_fam == FAM_NONE || configure() != ESP_OK) {
        ESP_LOGW(TAG, "no supported IMU on I2C (SDA GPIO%d, SCL GPIO%d): yaw rate unavailable", APP_IMU_SDA_GPIO, APP_IMU_SCL_GPIO);
        s_fam = FAM_NONE;
        if (s_dev) { i2c_master_bus_rm_device(s_dev); s_dev = NULL; }
        i2c_del_master_bus(s_bus);
        s_bus = NULL;
        return -1;
    }
    snprintf(s_state.chip, sizeof(s_state.chip), "%s", s_chip);
    s_state.address = s_addr;
    s_stop = s_stopped = false;
    if (xTaskCreatePinnedToCore(reader_task, "imu", TASK_STACK, NULL, APP_IMU_TASK_PRIORITY, &s_task, APP_PERIPH_CORE) != pdPASS) {
        ESP_LOGE(TAG, "reader task creation failed");
        return -1;
    }
    ESP_LOGI(TAG, "%s at 0x%02X: +-4 g, +-500 deg/s, 100 Hz; INT -> GPIO%d", s_chip, s_addr, APP_IMU_INT_GPIO);
    return 0;
}

int imu_arm_wake_on_motion(float threshold_g)
{
    if (s_fam == FAM_NONE || !s_dev) return -1;
    if (threshold_g <= 0.0f) threshold_g = 0.06f;
    if (s_task) {
        s_stop = true;
        for (int i = 0; i < 50 && !s_stopped; i++) vTaskDelay(pdMS_TO_TICKS(5));
    }
    esp_err_t e = ESP_OK;
    uint8_t junk;
    switch (s_fam) {
    case FAM_MPU6050: {
        /* MPU-6050: accel-only low-power cycle at 5 Hz, motion = high-passed accel above MOT_THR (2 mg/LSB) */
        int thr = (int)lrintf(threshold_g / 0.002f);
        e |= wr(0x6B, 0x00);                      /* awake, internal oscillator */
        e |= wr(0x1C, 0x08 | 0x01);               /* ACCEL_CONFIG: +-4 g, high-pass 5 Hz */
        e |= wr(0x1F, (uint8_t)(thr < 1 ? 1 : (thr > 255 ? 255 : thr)));   /* MOT_THR */
        e |= wr(0x20, 1);                         /* MOT_DUR: 1 sample */
        e |= wr(0x69, 0x15);                      /* MOT_DETECT_CTRL: accel on-delay, decrement counters */
        e |= wr(0x37, 0x20);                      /* INT_PIN_CFG: active high, push-pull, latched until INT_STATUS read */
        e |= wr(0x38, 0x40);                      /* INT_ENABLE: motion */
        e |= wr(0x6C, 0x47);                      /* PWR_MGMT_2: wake 5 Hz, gyro axes in standby */
        e |= rd(0x3A, &junk, 1);                  /* INT_STATUS: clear anything pending */
        e |= wr(0x6B, 0x28);                      /* PWR_MGMT_1: CYCLE, temperature sensor off */
        break;
    }
    case FAM_MPU6500: {
        /* MPU-6500 / 9250 wake-on-motion (datasheet 7.x): WOM_THR 4 mg/LSB, accel ODR 7.8 Hz */
        int thr = (int)lrintf(threshold_g / 0.004f);
        e |= wr(0x6B, 0x00);
        e |= wr(0x6C, 0x07);                      /* PWR_MGMT_2: accel on, gyro off */
        e |= wr(0x1D, 0x09);                      /* ACCEL_CONFIG2: FCHOICE_B 1, DLPF 1 (184 Hz) */
        e |= wr(0x37, 0x20);                      /* INT_PIN_CFG: active high, push-pull, latched */
        e |= wr(0x38, 0x40);                      /* INT_ENABLE: wake on motion */
        e |= wr(0x69, 0xC0);                      /* MOT_DETECT_CTRL: ACCEL_INTEL_EN, compare with previous sample */
        e |= wr(0x1F, (uint8_t)(thr < 1 ? 1 : (thr > 255 ? 255 : thr)));   /* WOM_THR */
        e |= wr(0x1E, 0x05);                      /* LP_ACCEL_ODR: 7.81 Hz */
        e |= rd(0x3A, &junk, 1);
        e |= wr(0x6B, 0x20);                      /* PWR_MGMT_1: CYCLE */
        break;
    }
    default: {
        /* LSM6DS3 / DSL / DS3TR-C / DSO: accel 26 Hz low-power at +-2 g, gyro off, slope-filtered
         * wake-up on INT1 (WAKE_UP_THS: FS / 64 = 31.25 mg per LSB), latched */
        int thr = (int)lrintf(threshold_g / 0.03125f);
        e |= wr(0x11, 0x00);                      /* CTRL2_G: gyro power-down */
        e |= wr(0x15, 0x10);                      /* CTRL6_C: XL_HM_MODE = 1 (low-power) */
        e |= wr(0x10, 0x20);                      /* CTRL1_XL: 26 Hz, +-2 g */
        if (s_fam == FAM_LSM6DSO) {
            e |= wr(0x56, 0x51);                  /* TAP_CFG0: INT_CLR_ON_READ, SLOPE_FDS, LIR */
            e |= wr(0x58, 0x80);                  /* TAP_CFG2: INTERRUPTS_ENABLE */
        } else if (s_fam == FAM_LSM6DSL) {
            e |= wr(0x58, 0x91);                  /* TAP_CFG: INTERRUPTS_ENABLE, SLOPE_FDS, LIR */
        } else {
            e |= wr(0x58, 0x11);                  /* LSM6DS3 TAP_CFG: SLOPE_FDS, LIR (no enable bit on this part) */
        }
        e |= wr(0x5C, 0x00);                      /* WAKE_UP_DUR */
        e |= wr(0x5B, (uint8_t)(thr < 1 ? 1 : (thr > 63 ? 63 : thr)));      /* WAKE_UP_THS */
        vTaskDelay(pdMS_TO_TICKS(100));           /* let the slope filter settle before routing */
        e |= rd(0x1B, &junk, 1);                  /* WAKE_UP_SRC: clear */
        e |= wr(0x5E, 0x20);                      /* MD1_CFG: INT1_WU */
        break;
    }
    }
    if (e != ESP_OK) {
        ESP_LOGE(TAG, "%s: wake-on-motion configuration failed", s_chip);
        return -1;
    }
    ESP_LOGI(TAG, "%s: wake on motion armed (%.0f mg) on GPIO%d", s_chip, threshold_g * 1000.0f, APP_IMU_INT_GPIO);
    return 0;
}
