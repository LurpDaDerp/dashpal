/* The status LEDs (status_led.h).  The external LED's PWM is a LEDC low-speed timer / channel of its own (the passive buzzer
 * has another); both use the APB clock, as LEDC wants for timers of one speed mode.  The LEDC driver here never touches the
 * buzzer pin: a DASHPAL_DEV_SILENT build compiles this file unchanged (tests/test_fw_silent.py). */
#include "status_led.h"

#include "app_config.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "esp_log.h"

static const char *TAG = "status_led";

#define LED_MODE LEDC_LOW_SPEED_MODE
#define LED_TIMER ((ledc_timer_t)APP_STATUS_LED_LEDC_TIMER)
#define LED_CHANNEL ((ledc_channel_t)APP_STATUS_LED_LEDC_CHANNEL)
#define LED_RES_BITS 10
#define LED_DUTY_MAX ((1u << LED_RES_BITS) - 1u)

static int s_pwm = 0;              /* the PWM runs on D2 (else D2 is a plain on / off output) */
static uint32_t s_cur = UINT32_MAX;

int status_led_init(void)
{
    /* both pins may still be held off by status_led_prepare_sleep from before a deep sleep */
    gpio_hold_dis(APP_ONBOARD_LED_GPIO);
    gpio_hold_dis(APP_STATUS_LED_GPIO);
    gpio_set_level(APP_ONBOARD_LED_GPIO, 1);   /* active low: off */
    gpio_set_level(APP_STATUS_LED_GPIO, 0);
    gpio_config_t io = {.pin_bit_mask = (1ULL << APP_ONBOARD_LED_GPIO) | (1ULL << APP_STATUS_LED_GPIO), .mode = GPIO_MODE_OUTPUT,
                        .intr_type = GPIO_INTR_DISABLE};
    gpio_config(&io);
    gpio_set_level(APP_ONBOARD_LED_GPIO, 1);
    gpio_set_level(APP_STATUS_LED_GPIO, 0);

    ledc_timer_config_t t = {.speed_mode = LED_MODE, .duty_resolution = (ledc_timer_bit_t)LED_RES_BITS, .timer_num = LED_TIMER,
                             .freq_hz = APP_STATUS_LED_PWM_HZ, .clk_cfg = LEDC_USE_APB_CLK};
    ledc_channel_config_t c = {.gpio_num = APP_STATUS_LED_GPIO, .speed_mode = LED_MODE, .channel = LED_CHANNEL,
                               .intr_type = LEDC_INTR_DISABLE, .timer_sel = LED_TIMER, .duty = 0, .hpoint = 0};
    s_pwm = ledc_timer_config(&t) == ESP_OK && ledc_channel_config(&c) == ESP_OK;
    if (!s_pwm) ESP_LOGE(TAG, "status LED GPIO%d: PWM setup failed: on / off only", APP_STATUS_LED_GPIO);
    s_cur = UINT32_MAX;
    status_led_set(0);
    return s_pwm ? 0 : -1;
}

void status_led_set(uint32_t permille)
{
    if (permille > 1000u) permille = 1000u;
    if (permille == s_cur) return;
    s_cur = permille;
    gpio_set_level(APP_ONBOARD_LED_GPIO, permille ? 0 : 1);
    if (s_pwm) {
        uint32_t duty = (permille * LED_DUTY_MAX + 500u) / 1000u;
        if (permille && !duty) duty = 1;
        ledc_set_duty(LED_MODE, LED_CHANNEL, duty);
        ledc_update_duty(LED_MODE, LED_CHANNEL);
    } else {
        gpio_set_level(APP_STATUS_LED_GPIO, permille ? 1 : 0);
    }
}

void status_led_prepare_sleep(void)
{
    if (s_pwm) ledc_stop(LED_MODE, LED_CHANNEL, 0);   /* idle level 0: dark */
    gpio_set_level(APP_STATUS_LED_GPIO, 0);
    gpio_set_direction(APP_STATUS_LED_GPIO, GPIO_MODE_OUTPUT);
    gpio_set_level(APP_STATUS_LED_GPIO, 0);
    gpio_hold_en(APP_STATUS_LED_GPIO);
    gpio_set_level(APP_ONBOARD_LED_GPIO, 1);
    gpio_hold_en(APP_ONBOARD_LED_GPIO);
    s_cur = 0;
}
