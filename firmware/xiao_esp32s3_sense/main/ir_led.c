/* IR illuminator control.  Hysteresis alone is not enough: with the LEDs on the face can read
 * brighter than off_above, switch them off, fall below on_below and cycle.  A switch-off that is
 * followed by a switch-on within REBOUND_S therefore doubles the minimum on-time (up to 10 min),
 * and every state is held at least MIN_DWELL_S. */
#include "ir_led.h"

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "ir_led";

#define MIN_DWELL_S 5.0
#define REBOUND_S 10.0
#define MAX_ON_HOLD_S 600.0

static int s_gpio = -1;
static bool s_on = false;
static ir_mode_t s_mode = IR_AUTO;
static float s_on_below = 45.0f, s_off_above = 80.0f;
static double s_changed_s = -1e9, s_off_at_s = -1e9, s_on_hold_s = MIN_DWELL_S;

static double now_s(void) { return (double)esp_timer_get_time() * 1e-6; }

static void drive(bool on)
{
    if (s_gpio < 0) return;
    gpio_set_level(s_gpio, on ? 1 : 0);
    if (on != s_on) ESP_LOGI(TAG, "IR illuminator %s", on ? "ON" : "OFF");
    s_on = on;
    s_changed_s = now_s();
}

int ir_led_init(int gpio)
{
    s_gpio = gpio;
    if (gpio < 0) return 0;
    gpio_hold_dis(gpio);
    gpio_config_t io = {.pin_bit_mask = 1ULL << gpio, .mode = GPIO_MODE_OUTPUT, .pull_up_en = 0, .pull_down_en = 1, .intr_type = GPIO_INTR_DISABLE};
    esp_err_t err = gpio_config(&io);
    if (err != ESP_OK) { ESP_LOGW(TAG, "GPIO%d: %s (IR control disabled)", gpio, esp_err_to_name(err)); s_gpio = -1; return -1; }
    gpio_set_level(gpio, 0);
    s_on = false;
    return 0;
}

void ir_led_set_thresholds(float on_below, float off_above)
{
    if (on_below < off_above) { s_on_below = on_below; s_off_above = off_above; }
}

void ir_led_set_mode(ir_mode_t mode)
{
    s_mode = mode;
    if (mode != IR_AUTO) drive(mode == IR_FORCE_ON);
}

bool ir_led_is_on(void) { return s_on; }

bool ir_led_update(float mean_luma)
{
    if (s_gpio < 0 || s_mode != IR_AUTO || !(mean_luma >= 0.0f)) return s_on;
    double t = now_s(), held = t - s_changed_s;
    if (!s_on && mean_luma < s_on_below && held >= MIN_DWELL_S) {
        /* back on soon after switching off: the LEDs were what made it bright */
        s_on_hold_s = (t - s_off_at_s < REBOUND_S) ? (s_on_hold_s * 2 > MAX_ON_HOLD_S ? MAX_ON_HOLD_S : s_on_hold_s * 2) : MIN_DWELL_S;
        drive(true);
    } else if (s_on && mean_luma > s_off_above && held >= s_on_hold_s) {
        s_off_at_s = t;
        drive(false);
    }
    return s_on;
}

void ir_led_prepare_sleep(void)
{
    if (s_gpio < 0) return;
    gpio_set_level(s_gpio, 0);
    s_on = false;
    gpio_hold_en(s_gpio);
    gpio_deep_sleep_hold_en();
}
