# kernel_check: the dashcam's own kernels, bit for bit, on the board

A development tool, not shipped. It runs on the XIAO ESP32S3 Sense in place of the dashcam's
application and checks, byte for byte:

1. the driver monitor's int8 kernels (`../xiao_esp32s3_sense/components/esp-nn`, `esp_nn_dms.h`: the
   1 × 1 pointwise and 3 × 3 depthwise kernels) against the ESP-NN kernels they replace and ESP-NN's
   ANSI C reference, on every layer shape of the five models and 600 random layers of each kind, with
   the operands in internal RAM and in PSRAM, guard bytes after every buffer;
2. every `.tflite` of the board's `models` partition through TFLM with both kernel sets, every output
   tensor, and their invoke times (internal and PSRAM arenas);
3. the per-pixel passes over a camera frame (`main/pixel_check.inc`): the image-quality statistics and
   the compact crop against frozen copies of the firmware 3.5 code (`main/ref_*.c`).

One JSON line per result, `{"kc":"done","fail":N}` at the end (N must be 0). It runs at boot and
again on `go`.

## Run

```
. ~/esp/esp-idf/export.sh
cd firmware/kernel_check
idf.py build
# only the application image: the partition table, the models and the storage stay
python -m esptool --chip esp32s3 -p COM3 -b 921600 write_flash 0x10000 build/dms_kernel_check.bin
```

Read its output on the USB serial port (115200 baud) for about two minutes. Afterwards flash the
dashcam's application again (`firmware/xiao_esp32s3_sense`, `idf.py flash` or its
`dms_xiao_esp32s3_sense.bin` at 0x10000).
