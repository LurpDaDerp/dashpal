// Build smoke test: the managed components link and PSRAM is visible.
#include <cstdio>
#include "esp_heap_caps.h"
#include "esp_chip_info.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

extern "C" void app_main(void)
{
    esp_chip_info_t info;
    esp_chip_info(&info);
    printf("dms smoke: cores %d, internal free %u, psram free %u\n", info.cores,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    tflite::MicroMutableOpResolver<4> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddPrelu();
    resolver.AddLogistic();
}
