# XIAO ESP32S3 Sense firmware research memo (MediaPipe face landmarks + ~870k-param transformer on-device)

Current deployment (2026-09-27): firmware 2.4 requires the XIAO ESP32S3 Sense with its supplied
camera, a KY-012 active buzzer on header D0 (GPIO1) and USB power. Its microphone and microSD slot
are unused. Alerts sound on the buzzer and show on the built-in GPIO21 LED and USB/flash events;
GPIO0 BOOT handles control and explicit sleep wake. No GPS, IMU, external status light or IR
hardware is supported. The research notes below preserve
platform background; [the installation guide](../../firmware/xiao_esp32s3_sense/README.md) is
authoritative for deployment. Seeed now lists the supplied camera as OV3660, replacing OV2640;
this build's esp32-camera configuration includes both sensors. The existing optical defaults and
model validation came from the OV2640 setup and have not been revalidated on hardware.
[Seeed board specifications](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/).

Checked 2026-09-12. Every fact carries a URL. Where I measured something myself (downloaded files, parsed flatbuffers, GitHub API) it is marked **[measured]**; where sources disagree it is called out.

---

## 1. Board: Seeed Studio XIAO ESP32S3 Sense

| Item | Fact | Source |
|---|---|---|
| SoC | **ESP32-S3R8**, dual-core Xtensa LX7 up to 240 MHz | https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/ |
| PSRAM | 8 MB, **Octal (OPI)** — "ESP32-S3R8 with 8 MB Octal PSRAM die inside"; 8/16 MB PSRAM on S3 modules is octal | https://www.mouser.com/en/ProductDetail/Espressif-Systems/ESP32-S3R8?qs=Rp5uXu7WBW%2Bto4RqH8CMng%3D%3D ; https://www.electromaker.io/shop/product/smd-module-esp32-s3r8-with-8-mb-octal-psram-die-8-mb-quad-spi-flash-pcb-antenna ; https://www.espboards.dev/esp32/xiao-esp32s3/ ("8MB OPI (octal) PSRAM, off by default in Arduino IDE") |
| PSRAM speed | Octal PSRAM runs 80 MHz DDR (paired with 80 MHz quad flash); 120 MHz is experimental | https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/flash_psram_config.html |
| Flash | 8 MB (Sense/standard), quad SPI; 16 MB only on the "Plus" | https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/ |
| Internal SRAM | 512 KB (chip), "configurable data and instruction cache", vector instructions for NN | https://www.espressif.com/en/products/socs/esp32-s3 |
| Camera | OV2640 (1600×1200) on the Sense expansion; wiki code also supports OV5640/OV3660 | https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/ ; https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/ |
| Arduino board def | `XIAO_ESP32S3.build.bootloader_addr=0x0`, `cdc_on_boot=1` (USB CDC On Boot **Enabled** by default), `flash_size=8MB`, `flash_freq=80m`, `flash_mode=dio` with `boot=qio`/`boot_freq=80m` ("QIO 80MHz" menu), `partitions=default_8MB`, `f_cpu=240000000L`, **PSRAM menu first entry = Disabled** (select "OPI PSRAM" → `psram_type=opi`, `-DBOARD_HAS_PSRAM`), USB Mode first entry = "Hardware CDC and JTAG" | https://raw.githubusercontent.com/espressif/arduino-esp32/master/boards.txt **[measured]** |
| pins_arduino.h | `USB_VID 0x2886`, `USB_PID 0x0056`; `LED_BUILTIN = 21`; `TX=43 RX=44`; `SDA=5 SCL=6`; `SCK=7 MISO=8 MOSI=9 SS=44`; `D0..D10 = 1,2,3,4,5,6,43,44,7,8,9` | https://raw.githubusercontent.com/espressif/arduino-esp32/master/variants/XIAO_ESP32S3/pins_arduino.h **[measured]** |

### Camera pin map (esp32-camera `CAMERA_MODEL_XIAO_ESP32S3`)
Verbatim from Espressif's Arduino `camera_pins.h` (same numbers the Seeed wiki uses):
```
PWDN_GPIO_NUM  -1     RESET_GPIO_NUM -1
XCLK_GPIO_NUM  10     SIOD_GPIO_NUM  40     SIOC_GPIO_NUM  39
Y9_GPIO_NUM    48     Y8_GPIO_NUM    11     Y7_GPIO_NUM    12     Y6_GPIO_NUM 14
Y5_GPIO_NUM    16     Y4_GPIO_NUM    18     Y3_GPIO_NUM    17     Y2_GPIO_NUM 15
VSYNC_GPIO_NUM 38     HREF_GPIO_NUM  47     PCLK_GPIO_NUM  13
```
Source: https://raw.githubusercontent.com/espressif/arduino-esp32/master/libraries/ESP32/examples/Camera/CameraWebServer/camera_pins.h **[measured]**. `config.pin_d0 = Y2 … pin_d7 = Y9`, `pin_sscb_sda = SIOD`, `pin_sscb_scl = SIOC`. Seeed's own example: `xclk_freq_hz = 20000000`, `pixel_format = PIXFORMAT_JPEG`, `frame_size = FRAMESIZE_UXGA`, `grab_mode = CAMERA_GRAB_WHEN_EMPTY`, `fb_location = CAMERA_FB_IN_PSRAM`, `jpeg_quality = 12`, `fb_count = 1`, and "You need to turn on the PSRAM function … to ensure that the camera works" — https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/. The camera occupies GPIO10–18, 38–40, 47–48 (DVP) — https://wiki.seeedstudio.com/xiao_esp32s3_pin_multiplexing/.

### User LED
GPIO21, **active-LOW**. Seeed getting-started: the LED "will only turn off when the pin is set to high level" (https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/); MakerGuides: "connected to GPIO21 but is inverted. LOW means the LED is on and HIGH means the LED is off" (https://www.makerguides.com/getting-started-with-xiao-esp32-s3-and-arduino-ide/ and https://www.makerguides.com/getting-started-with-xiao-esp32-s3-sense/); espboards.dev: "GPIO21, active LOW" (https://www.espboards.dev/esp32/xiao-esp32s3/). **Disagreement:** my extraction of the Seeed pin-multiplexing page summarised "GPIO21 User Light (active high)" — treat as an extraction error; three independent sources plus Seeed's own getting-started page say active-low. **Gotcha:** GPIO21 is also the SD-card CS on the Sense board (below), so the LED flickers with SD traffic.

### Header GPIOs

The firmware configures one header GPIO: the KY-012 buzzer's signal pin, D0 / GPIO1 by default
(`device.buzzer_gpio`: D0–D5, D7–D10 accepted; D6 / GPIO43 refused because the ROM bootloader prints
on it at reset). GPIO1 is not a strapping pin (the S3 straps are GPIO0, 3, 45, 46). D8–D10 are the
microSD SPI lines, free while the slot is empty. Leave the other pins unconnected; no board jumpers
need to be cut. The on-board LED and BOOT button provide status and control.

### SD-card slot (Sense)
CS = GPIO21, SCK = GPIO7 (D8), MISO = GPIO8 (D9), MOSI = GPIO9 (D10); up to 32 GB, FAT32; "if you choose to use the microSD card function … you cannot also use the SPI function of the XIAO" (cut J3 to disable). https://wiki.seeedstudio.com/xiao_esp32s3_sense_filesystem/ (verbatim table row quoted in that page: "D8 / A8 / Qt7 / GPIO7 | SCK", "D9 / … / GPIO8 | MISO", "D10 / … / GPIO9 | MOSI"). Matches `pins_arduino.h` (SCK 7 / MISO 8 / MOSI 9).

### PDM microphone (Sense)
CLK = GPIO42, DATA = GPIO41; ESP32-S3 I2S supports only `PDM_MONO_MODE`, 16-bit, example at 16 kHz. https://wiki.seeedstudio.com/xiao_esp32s3_sense_mic/

### USB-CDC behaviour
- No USB-UART bridge chip; USB-C goes straight to the S3's native USB (GPIO19/20) — https://www.espboards.dev/esp32/xiao-esp32s3/ ; https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/establish-serial-connection.html
- The USB Serial/JTAG controller enumerates as `COM*` (Windows), `/dev/ttyACM*` (Linux), `/dev/cu*` (macOS); flashing works "as usual" through it (`idf.py flash -p PORT`) — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html
- Arduino: "USB CDC On Boot" defaults to Enabled and "USB Mode" to "Hardware CDC and JTAG" for XIAO_ESP32S3 (boards.txt above). In ESP-IDF the equivalent is `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y`.
- If the firmware sleeps or reconfigures the USB pins the port disappears (deep sleep powers the controller off) — same page.

### BOOT / RESET buttons
Seeed: hold **BOOT** while plugging in USB (or hold BOOT, press **RESET** once) to enter the bootloader; RESET alone restarts — https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/. Chip-level: the S3 enters the serial bootloader when GPIO0 is low at reset; GPIO46 must be floating or low — https://docs.espressif.com/projects/esptool/en/latest/esp32s3/advanced-topics/boot-mode-selection.html

---

## 2. Flashing without the Arduino IDE

### esptool (v5 naming; latest PyPI = 5.4.0 on 2026-09-12 per https://pypi.org/pypi/esptool/json)
- v5 renamed everything to hyphens: `write_flash → write-flash`, `merge_bin → merge-bin`, `erase_flash → erase-flash`, `--flash_mode/--flash_size/--flash_freq → --flash-mode/--flash-size/--flash-freq`, `default_reset → default-reset`; the old spellings "will work for now with a warning"; entry point `esptool.py → esptool` (`.py` still works with a deprecation warning); `merge-bin --fill-flash-size → --pad-to-size`; `--verify` is now automatic. https://docs.espressif.com/projects/esptool/en/latest/esp32s3/migration-guide.html
- ESP-IDF's documented S3 flash command (offsets **0x0 bootloader, 0x8000 partition table, 0x10000 app**):
  ```
  python -m esptool --chip esp32s3 -b 460800 --before default-reset --after hard-reset write-flash --flash-mode dio --flash-size 2MB --flash-freq 40m 0x0 build/bootloader/bootloader.bin 0x8000 build/partition_table/partition-table.bin 0x10000 build/hello_world.bin
  ```
  https://docs.espressif.com/projects/esptool/en/latest/esp32s3/esptool/flashing-firmware.html — "ESP-IDF outputs the full esptool command used for flashing after the build is finished" (or use `@flash_args`).
  For the XIAO substitute `--flash-mode dio --flash-freq 80m --flash-size 8MB` (Arduino's board def uses boot=qio/80m, 8MB; QIO "almost doubles" flash speed vs DIO per https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/performance/speed.html). Bootloader at 0x0 and app at 0x10000 (64 KB-aligned) are confirmed by https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/partition-tables.html.
- Entering download mode: automatic on boards with DTR/RTS; on native USB-Serial/JTAG esptool uses a "custom reset sequence for USB-JTAG-Serial" (`--before usb-reset`, auto-detected). Manual: hold BOOT, press RESET. https://docs.espressif.com/projects/esptool/en/latest/esp32s3/esptool/advanced-options.html ; https://docs.espressif.com/projects/esptool/en/latest/esp32s3/advanced-topics/boot-mode-selection.html
- **After flashing:** default `--after hard-reset` toggles RTS. If you entered download mode *manually* on a USB-Serial/JTAG board, "esptool cannot exit download mode using the default reset behavior" → pass `--after watchdog-reset` ("useful when the RTS control line is not available, especially in the USB-OTG and USB-Serial/JTAG modes") or press RESET. https://docs.espressif.com/projects/esptool/en/latest/esp32s3/troubleshooting.html ; https://docs.espressif.com/projects/esptool/en/latest/esp32s3/esptool/advanced-options.html. Zephyr's XIAO page says the same ("the chip can stay in download mode after `west flash`" → `--reset-type watchdog-reset`): https://docs.zephyrproject.org/latest/boards/seeed/xiao_esp32s3/doc/index.html
- Wrong `--flash-mode` (qio on a chip that only supports dio) "writes succeed but the program won't run" — troubleshooting page above.

### One merged binary
- esptool: `esptool --chip esp32s3 merge-bin -o merged-flash.bin --flash-mode dio --flash-freq 80m --flash-size 8MB 0x0 bootloader.bin 0x8000 partition-table.bin 0x10000 app.bin` (formats `--format raw|hex|uf2`, `--pad-to-size`, `--target-offset`) — https://docs.espressif.com/projects/esptool/en/latest/esp32s3/esptool/basic-commands.html
- ESP-IDF: `idf.py merge-bin [-o file] [-f raw|hex|uf2]` → `build/merged-binary.bin`; raw options `--flash-offset`, `--pad-to-size`; uf2 `--md5-disable`. Documented in v5.3, v5.4 and v6.1 docs: https://docs.espressif.com/projects/esp-idf/en/v5.3/esp32s3/api-guides/tools/idf-py.html ; https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/tools/idf-py.html
- Flash the merged file with `esptool --chip esp32s3 write-flash 0x0 merged-flash.bin`.

### Browser flashing
- **ESP Web Tools** (https://esphome.github.io/esp-web-tools/): `manifest.json` → `builds[{chipFamily:"ESP32-S3", parts:[{path:"merged-firmware.bin", offset:0}]}]`; "you will need to create a merged version of your firmware"; Chrome/Edge (Web Serial), HTTPS or localhost, no iOS; `<script type="module" src="https://unpkg.com/esp-web-tools@10/dist/web/install-button.js?module">` + `<esp-web-install-button manifest="…">`. npm latest 10.4.0 (https://registry.npmjs.org/esp-web-tools/latest). Known S3 thread: https://github.com/esphome/esp-web-tools/issues/377
- **esptool-js** (https://github.com/espressif/esptool-js): demo https://espressif.github.io/esptool-js/ ; npm `esptool-js` 0.6.1 (https://registry.npmjs.org/esptool-js/latest); Chrome/Edge ≥ 89; `ESPLoader.main()` then `writeFlash({fileArray:[{data, address}]})`.
- **ESP Launchpad** https://espressif.github.io/esp-launchpad/ — "DIY" mode: connect, pick a local firmware image, "choose the memory address where to flash" (https://github.com/espressif/esp-launchpad).

### Windows driver situation
USB-Serial/JTAG: before the driver, Device Manager shows two "USB JTAG/serial debug unit" under *Universal Serial Bus devices*; after it, one remains and a "USB Serial Device (COMx)" appears under *Ports (COM & LPT)*. Espressif's `idf-driver-esp32-usb-jtag-2021-07-15.zip`; the page warns "even when using Windows 10 or above, the driver will not be automatically installed" in some cases. https://docs.espressif.com/projects/esp-techpedia/en/latest/esp-friends/get-started/try-firmware/try-firmware-usb-driver.html. Interface 0 = JTAG (WinUSB), interface 2 = serial: https://github.com/probe-rs/probe-rs/discussions/3193. If the app breaks USB, hold BOOT + RESET and `esptool erase-flash` (troubleshooting page above).

---

## 3. ESP-IDF

### Version to use
- GitHub release dates **[measured via API]**: v6.1 = 2026-08-27 ("minor update for ESP-IDF v6.0"), v6.0 = 2026-03-20, v5.5 = 2025-07-21, v5.5.4 = 2026-03-27, v5.4 = 2025-01-04 (https://api.github.com/repos/espressif/esp-idf/releases/tags/v6.1 etc.; https://github.com/espressif/esp-idf/releases). Docs "stable" = v6.1 (https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/versions.html). Policy: 30 months support (12 service + 18 maintenance); "Using an 'In Service' version is recommended when starting a new project" (same page). Roadmap: release/5.5 goes to maintenance from July 2026 (https://github.com/espressif/esp-idf/blob/master/ROADMAP.md).
- **Component compatibility gate:** esp-tflite-micro's README lists `release/v6.0, v5.5, v5.4, v5.3, v5.2 (no CI), v5.1`; v6.1 is *not yet* listed (https://github.com/espressif/esp-tflite-micro ; https://components.espressif.com/components/espressif/esp-tflite-micro). Its `idf_component.yml`: version 1.4.0, `idf: ">=5.1"`, `esp-nn: ">=1.1.1"` (https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/idf_component.yml). ESP-DL needs "release/v5.3 or above" (https://raw.githubusercontent.com/espressif/esp-dl/master/README.md). **Recommendation: v5.5.x (in service until July 2026 per roadmap, then maintenance) or v6.0.x — both are in every component's tested list; v6.1 is only weeks old and untested by esp-tflite-micro CI.**

### `main/idf_component.yml`
```yaml
dependencies:
  idf: ">=5.3"
  espressif/esp-tflite-micro: "^1.4.0"    # https://components.espressif.com/components/espressif/esp-tflite-micro
  espressif/esp32-camera: "^2.1.7"        # https://components.espressif.com/components/espressif/esp32-camera
  # optional: espressif/esp-dl: "^3.3.11" # https://components.espressif.com/components/espressif/esp-dl
```
`idf.py add-dependency "espressif/esp-tflite-micro^1.4.0"` / `"espressif/esp32-camera^2.1.7"` are the registry's own lines. esp32-camera 2.1.7 supports ESP32/S2/S3, 16 sensors incl. OV2640, "PSRAM installation required … except CIF or lower resolution with JPEG". Espressif's person_detection example pins `esp32-camera: ">=2.0.15,<3.0.0"` (https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/examples/person_detection/main/idf_component.yml).

### sdkconfig.defaults for the XIAO ESP32S3 Sense
Option names verified in the ESP-IDF Kconfig sources (https://raw.githubusercontent.com/espressif/esp-idf/master/components/esp_psram/Kconfig , https://raw.githubusercontent.com/espressif/esp-idf/master/components/esp_psram/esp32s3/Kconfig.spiram , https://raw.githubusercontent.com/espressif/esp-idf/master/components/esp_system/port/soc/esp32s3/Kconfig.cache , https://raw.githubusercontent.com/espressif/esp-idf/master/components/esptool_py/Kconfig.projbuild , https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/kconfig-reference.html) and Espressif's own `sdkconfig.defaults.esp32s3` for person_detection (https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/examples/person_detection/sdkconfig.defaults.esp32s3):
```
CONFIG_IDF_TARGET="esp32s3"
CONFIG_ESPTOOLPY_FLASHSIZE_8MB=y
CONFIG_ESPTOOLPY_FLASHMODE_QIO=y          # DIO also works; QIO ~2x flash fetch speed
CONFIG_ESPTOOLPY_FLASHFREQ_80M=y          # flash and PSRAM share one clock -> both 80 MHz
CONFIG_SPIRAM=y                           # (legacy alias CONFIG_ESP32S3_SPIRAM_SUPPORT still appears in Espressif's example)
CONFIG_SPIRAM_MODE_OCT=y                  # XIAO = octal (default in Kconfig is QUAD)
CONFIG_SPIRAM_SPEED_80M=y                 # Kconfig default is 40M; 120M is experimental
CONFIG_SPIRAM_USE_MALLOC=y                # or CONFIG_SPIRAM_USE_CAPS_ALLOC=y
CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL=16384 # small allocs stay internal
CONFIG_SPIRAM_MALLOC_RESERVE_INTERNAL=32768
CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y     # (legacy alias CONFIG_ESP32S3_DEFAULT_CPU_FREQ_240 in the example)
CONFIG_ESP32S3_INSTRUCTION_CACHE_32KB=y   # default is 16KB
CONFIG_ESP32S3_DATA_CACHE_64KB=y          # default is 32KB; 64KB costs 32KB of SRAM
CONFIG_ESP32S3_DATA_CACHE_8WAYS=y
CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y
CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y      # XIAO has no UART bridge
CONFIG_COMPILER_OPTIMIZATION_PERF=y
CONFIG_PARTITION_TABLE_CUSTOM=y
CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"
CONFIG_CAMERA_CORE1=y                     # esp32-camera task on core 1 (example)
CONFIG_ESP_TASK_WDT_TIMEOUT_S=10          # default 5 s; see §7
```
Flash/PSRAM combos for an F4R8 part (quad flash + octal PSRAM = the XIAO): flash 80 MHz SDR ↔ PSRAM 80 MHz DDR is the supported production combo; 120/120 is "Group A" experimental; "Flash and PSRAM share the same internal clock" — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/flash_psram_config.html. Cache: "Increasing the cache size will also result in reducing the amount of available RAM" — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/performance/speed.html ; the 16 KB icache option leaves "the other 16KB … managed by heap allocator" (kconfig reference). PSRAM allocation: `heap_caps_malloc(size, MALLOC_CAP_SPIRAM)`; "accessing large chunks of data (> 32 KB)" defeats the cache — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html

### partitions.csv (8 MB, 4 MB app + raw model partition)
Rules from https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/partition-tables.html : table at 0x8000 (0xC00 bytes, ≤95 entries, MD5 appended), bootloader at 0x0, app partitions 0x10000-aligned, sizes 4 KB-aligned, types `app`=0x00 `data`=0x01 (`0x40-0xFE are reserved for custom partition types`), data subtypes `ota 0x00, phy 0x01, nvs 0x02, coredump 0x03, nvs_keys 0x04, efuse 0x05, undefined 0x06, fat 0x81, spiffs 0x82, littlefs 0x83`, and "`undefined` (0x06) is implicitly used for data partitions with unspecified (empty) subtype".
```
# Name,     Type, SubType,   Offset,   Size,  Flags
nvs,        data, nvs,       0x9000,   0x6000,
phy_init,   data, phy,       0xf000,   0x1000,
factory,    app,  factory,   0x10000,  4M,
model,      data, undefined, 0x410000, 3M,
storage,    data, spiffs,    ,         0x7E0000-0x710000,   # optional; total must stay <= 8 MB
```
(4M app ends at 0x410000; 3M model ends at 0x710000; remaining ≈ 0xF0000 = 960 KB for storage.) Validate with `idf.py partition-table`. Flash the model file separately: `esptool --chip esp32s3 write-flash 0x410000 model.bin`.

### Memory-mapping the model partition
```c
const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
const void *model_ptr; esp_partition_mmap_handle_t h;
ESP_ERROR_CHECK(esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &model_ptr, &h));
```
`ESP_PARTITION_MMAP_DATA` = "map to data memory (Vaddr0), allows byte-aligned access"; unlike `spi_flash_mmap`, no 64 KB-aligned base is required (it rounds internally) — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/storage/partition.html. Total mmap space: "ESP32-S3 has the ability to use up to 32 MB of virtual addresses for external PSRAM memory. The 32 MB virtual addresses are shared with flash instructions and rodata." — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html

### Embedding instead
`idf_component_register(... EMBED_FILES model.tflite)` puts the bytes in `.rodata` (flash) with symbols `_binary_model_tflite_start/_end` (non-alphanumerics → `_`); project-level `target_add_binary_data(${PROJECT_NAME}.elf "main/model.tflite" BINARY)` — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/build-system.html. **Alignment:** `target_add_binary_data(... ALIGN 16)` exists ("ALIGN optionally sets the alignment of the embedded data's start symbol", power of two) — https://raw.githubusercontent.com/espressif/esp-idf/master/tools/cmake/utilities.cmake. TFLM's generated arrays use `alignas(16)` (https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/tools/generate_cc_arrays.py); Espressif's example uses `alignas(8)` (https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/examples/person_detection/main/person_detect_model_data.cc). Use `ALIGN 16`.

---

## 4. esp-tflite-micro / ESP-NN

- **Which kernels ESP-NN replaces** (directory `tensorflow/lite/micro/kernels/esp_nn/`): `add.cc, conv.cc, depthwise_conv.cc, fully_connected.cc, mul.cc, pooling.cc, softmax.cc` — https://api.github.com/repos/espressif/esp-tflite-micro/contents/tensorflow/lite/micro/kernels/esp_nn **[measured]**. ESP-NN's own list for S3: conv2d (incl. 1×1/3×3 special cases), depthwise conv, fully connected, max/avg pool, add, mul, relu/relu6/prelu/hard-swish, softmax, mean; **int8 and int16** — https://github.com/espressif/esp-nn. Per-op S3 speedups from the same README: conv 1×1 14.24×, depthwise 4.49–6.30×, max-pool 7.83×, FC 5.47×, PReLU 11.48×.
- **int8 only is accelerated:** in `esp_nn/conv.cc` only the `kTfLiteInt8` branch calls `esp_nn_conv_s8(...)`; `case kTfLiteFloat32:` calls `tflite::reference_ops::Conv(...)` — https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/tensorflow/lite/micro/kernels/esp_nn/conv.cc **[measured]**. Kconfig: choice `NN_OPTIMIZED` (default) / `NN_ANSI_C`, plus `NN_SKIP_NUDGE` — https://raw.githubusercontent.com/espressif/esp-nn/master/Kconfig.projbuild.
- **Float32 kernels exist** (reference, unaccelerated). Grep of upstream TFLM kernel sources for accepted tensor types **[measured]** (https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/kernels/<file>): `batch_matmul.cc` f32/i8/i16; `gather.cc` f32/i8; `prelu.cc` f32/i8/i16; `resize_bilinear.cc` f32/i8; `pad.cc` f32/i8/i16; `transpose.cc` f32/i8/i16; `logistic.cc` f32/i8/i16; `reduce_common.cc` (MEAN) f32/i8; `elementwise.cc` (RSQRT etc.) f32/i8; `squared_difference.cc` f32/i8/i16; `softmax.cc` f32/i8/i16; `conv.cc`/`depthwise_conv.cc`/`fully_connected.cc` f32/i8/i16. **No `kTfLiteFloat16` anywhere.**
- **Resolver methods present** in esp-tflite-micro's vendored `micro_mutable_op_resolver.h` **[measured]**: `AddBatchMatMul, AddGather, AddGatherNd, AddPrelu, AddResizeBilinear, AddPad, AddPadV2, AddTranspose, AddLogistic, AddMean, AddRsqrt, AddSquaredDifference, AddSoftmax, AddDequantize, AddQuantize, AddDiv, AddNeg, AddSqrt, AddSum, AddSub, AddStridedSlice, AddConcatenation, AddReshape, AddMaxPool2D, AddMul, AddAdd, AddRelu, AddConv2D, AddDepthwiseConv2D, AddFullyConnected, AddCustom` — https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/tensorflow/lite/micro/micro_mutable_op_resolver.h. Full upstream list (also has ResizeNearestNeighbor, TransposeConv, Unpack/Pack, Split, Slice, ExpandDims, Squeeze, L2Normalization, Cast, Exp, Log, Tanh, LeakyRelu, HardSwish, Maximum/Minimum, ReduceMax, Elu, Gelu, MirrorPad, UnidirectionalSequenceLSTM, …): https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/micro_mutable_op_resolver.h
- **Critical:** TFLM's `DEQUANTIZE` requires `input->type == kTfLiteInt8 || kTfLiteInt16 || kTfLiteUInt8` and float32 output (`TF_LITE_ENSURE` in Prepare) — https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/kernels/dequantize_common.cc and identical in esp-tflite-micro's copy (https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/tensorflow/lite/micro/kernels/dequantize_common.cc) **[measured]**. Every MediaPipe face model except `iris_landmark.tflite` stores float16 weights behind DEQUANTIZE nodes (§5), so **they will fail at `AllocateTensors()` on TFLM as shipped** — re-convert to float32 weights (or to int8) first.
- **Custom op registration:** `template <unsigned int tOpCount> class MicroMutableOpResolver`; `TfLiteStatus AddCustom(const char* name, const TFLMRegistration* registration)`; `AddBuiltin(tflite::BuiltinOperator op, const TFLMRegistration& registration, TfLiteBridgeBuiltinParseFunction parser)` — header above. Espressif's example: `MicroMutableOpResolver<5>` with `AddAveragePool2D/AddConv2D/AddDepthwiseConv2D/AddReshape/AddSoftmax`, arena `100*1024 + 60 KB scratch` allocated with `heap_caps_malloc_prefer(... MALLOC_CAP_SPIRAM ...)` ("prefer PSRAM, fall back to internal RAM") — https://raw.githubusercontent.com/espressif/esp-tflite-micro/master/examples/person_detection/main/main_functions.cc
- **Benchmarks:** person_detection (MobileNetV1-0.25, 96×96 int8, ~250 kB) on ESP32-S3 @240 MHz: **54 ms with ESP-NN vs 2300 ms without**; ESP32-P4 73 ms vs 1395 ms — https://github.com/espressif/esp-tflite-micro. No Espressif face-detection benchmark under TFLM; community MTCNN on S3 with TFLM: P-Net 65 + R-Net 232 + O-Net 789 = **1088 ms/frame**, "PSRAM is mandatory" — https://github.com/mauriciobarroso/mtcnn_esp32s3. Independent numbers on S3: MobileNetV1-0.25 96×96 gray 145 ms, person-detection 175 ms (https://zbotic.in/esp32-edge-ai-run-tensorflow-lite-micro-on-microcontroller/). Espressif blog on ESP32 (single core): "detection well under 1 second (~700 ms)" — https://blog.tensorflow.org/2020/08/announcing-tensorflow-lite-micro-esp32.html

---

## 5. MediaPipe face models — downloaded and parsed on 2026-09-12 **[measured]**

The GitHub repo directories (`mediapipe/modules/face_detection`, `face_landmark`, `iris_landmark`) contain only `.pbtxt` graph files now; the `.tflite` binaries live on GCS (https://api.github.com/repos/google-ai-edge/mediapipe/contents/mediapipe/modules/face_landmark etc.). Parsed with the `tflite` flatbuffer schema package; MACs counted over CONV_2D/DEPTHWISE_CONV_2D/FULLY_CONNECTED only.

| File / URL | Bytes | Input | Outputs | Ops (count) | Weights | ≈MACs | Custom ops |
|---|---|---|---|---|---|---|---|
| `face_detection_short_range.tflite` https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite | 229,032 | [1,128,128,3] f32 | regressors [1,896,16], classificators [1,896,1] | ADD 16, CONCAT 2, CONV 21, DWCONV 16, **DEQUANTIZE 74**, MAXPOOL 3, PAD 11, RELU 17, RESHAPE 4 (164) | **float16**, 101,390 params (202,780 B) | 30.8 M | none |
| `blaze_face_short_range.tflite` (Tasks) https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite | 229,746 | [1,128,128,3] f32 | same | identical graph | float16, 101,390 | 30.8 M | none |
| `face_landmark.tflite` (468 pts) https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite | 1,242,398 | [1,192,192,3] f32 | conv2d_21 [1,1,1,1404] (468×3), conv2d_31 [1,1,1,1] face-flag | ADD 20, CONV 25, DWCONV 20, **DEQUANTIZE 113**, MAXPOOL 6, PAD 3, PRELU 23 (210) | **float16**, 604,685 params (1,209,370 B) | 35.0 M | none |
| `face_landmark_with_attention.tflite` (478 pts) https://storage.googleapis.com/mediapipe-assets/face_landmark_with_attention.tflite | 2,495,952 | [1,192,192,3] f32 | mesh 1404, lips 160, left_eye 142, right_eye 142, left_iris 10, right_iris 10, faceflag 1 | ADD 66, CONV 80, DWCONV 66, **DEQUANTIZE 371**, MAXPOOL 16, MUL 6, PAD 9, PRELU 73, RESHAPE 13, STRIDED_SLICE 1 + custom (712) | **float16**, 1,189,328 params (2,378,656 B) | 43.5 M | **Landmarks2TransformMatrix ×3, TransformLandmarks ×5, TransformTensorBilinear ×3** |
| `face_landmarker.task` (float16 bundle) https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task (docs link uses `/latest/`) | 3,758,596 (zip) | — | — | contains `face_detector.tflite` 229,746 B (= blaze_face_short_range), `face_landmarks_detector.tflite` 2,553,590 B, `face_blendshapes.tflite` 955,312 B, `geometry_pipeline_metadata_landmarks.binarypb` 19,376 B | | | |
| ↳ `face_landmarks_detector.tflite` (Face Mesh V2, 478 pts) | 2,553,590 | **[1,256,256,3] f32** | Identity [1,1,1,1434] (478×3), Identity_1 [1,1,1,1] faceflag, Identity_2 [1,1] | ADD 34, CONV 72, DWCONV 34, **DEQUANTIZE 251**, LOGISTIC 1, MAXPOOL 6, PAD 3, PRELU 69, RESHAPE 1 (471) | **float16**, 1,199,316 params (2,398,632 B) | **112.9 M** | **none** (only built-in ops) |
| ↳ `face_blendshapes.tflite` | 955,312 | [1,146,2] f32 | [52] | ADD 24, CONCAT 1, CONV 19, DEQUANTIZE 49, DIV 1, LOGISTIC 1, MEAN 18, MUL 26, NEG 8, RESHAPE 2, RSQRT 8, SQRT 1, SQUARED_DIFFERENCE 8, STRIDED_SLICE 4, SUB 1, SUM 1, TRANSPOSE 10 (182) | float16, 450,522 params (901,044 B) | 31.8 M | none |
| `iris_landmark.tflite` https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite | 2,640,568 | [1,64,64,3] f32 | eyes_contours_and_brows [1,213] (71×3), iris [1,15] (5×3) | ADD 26, CONV 55, DWCONV 26, MAXPOOL 6, PAD 1, PRELU 53, RESHAPE 2 (169) | **float32**, 651,300 params (2,605,200 B) | 53.7 M | none |
| `face_blendshapes.tflite` at mediapipe-assets | **404** — only shipped inside the .task | | | | | | |

Notes:
- Custom-op implementations for the attention model: `mediapipe/util/tflite/operations/{landmarks_to_transform_matrix.cc, transform_landmarks.cc, transform_tensor_bilinear.cc}` (plus max_pool_argmax, max_unpooling, resampler, transpose_conv_bias) — https://api.github.com/repos/google-ai-edge/mediapipe/contents/mediapipe/util/tflite/operations ; loading it in stock TFLite fails with "unresolved custom op: Landmarks2TransformMatrix" at node 192 — https://github.com/google-ai-edge/mediapipe/issues/3498. Since the Tasks-era `face_landmarks_detector.tflite` reaches 478 points (iris included) with **no custom ops**, it is the one to port, at the cost of 256×256 input and ~113 M MACs vs ~44 M.
- Official docs: bundle = BlazeFace short-range detector + "Face Mesh-V2" (256×256, 478 landmarks) + blendshape model (1×146×2); "float16"; model cards linked (FaceDetector, FaceMesh-V2, Blendshape) — https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker. Face Mesh V2 card text: input "resized to 256x256", "478 3D landmarks", "Model version 09/15/2022 retains the same size and 10 additional iris landmarks" — https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf. BlazeFace short-range card: 128×128 input, bounding box + 6 keypoints — https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf
- **int8 versions:** none official. Google issues requesting fp16/int8 variants: https://github.com/google-ai-edge/mediapipe/issues/5773 , https://github.com/google/mediapipe/issues/3243 , https://github.com/google-ai-edge/mediapipe/issues/6082. Community: PINTO model zoo `032_FaceMesh` has folders `03_integer_quantization`, `04_full_integer_quantization`, `05_float16_quantization`, `06_edgetpu` — https://github.com/PINTO0309/PINTO_model_zoo/tree/main/032_FaceMesh (contents not individually verified). Qualcomm ships w8a8 "MediaPipe-Face-Detection-Quantized" / "Facial-Landmark-Detection-Quantized" on Hugging Face for Qualcomm targets — https://huggingface.co/qualcomm/MediaPipe-Face-Detection-Quantized (page returned 401 to my fetch; formats unverified). No ESP-DL/`.espdl` port of any MediaPipe face model was found.

---

## 6. Prior art on ESP32-S3

**TFLite-Micro / community**
- MTCNN (three cascaded CNNs) on ESP32-S3-DevKitC-1-N8R8, ESP-IDF ≥ 5.0: **1088 ms/frame** (P-Net 65, R-Net 232, O-Net 789); 8 MB PSRAM mandatory; factory partition 1.5 MB — https://github.com/mauriciobarroso/mtcnn_esp32s3 ; https://www.hackster.io/mauriciobarroso/face-detection-with-mtcnn-and-tensorflow-lite-for-esp32-s3-30b242
- Espressif person_detection (MobileNetV1-0.25 96×96 int8): 54 ms on S3 — https://github.com/espressif/esp-tflite-micro
- ~2 MB YOLO with ~5 MB arena on S3 N16R8 (everything in PSRAM): "approximately 60 seconds on the device versus 50 milliseconds on a PC" — https://github.com/espressif/esp-tflite-micro/issues/94
- **On the exact XIAO ESP32S3 Sense (Edge Impulse, int8, EON):** MobileNetV2-0.35 96×96 RGB **219 ms**; MobileNetV2-0.05 **135 ms**; MobileNetV1-0.10 96×96 gray ~317 ms est., ~60 KB RAM; SenseCraft "Preprocess 4 ms; Inference 106 ms" — https://mjrovai.github.io/XIAO_Big_Power_Small_Board-ebook/chapter_4-4.html. FOMO MobileNetV2-0.35 96×96: **143 ms (~7 fps)**, ~250 KB RAM / 80 KB flash, camera QVGA 320×240 RGB565 resized to 96×96 — https://mjrovai.github.io/XIAO_Big_Power_Small_Board-ebook/chapter_4-5.html
- **Transformer on S3:** FTerViT-Small (DeiT-III-S-based, ternary weights, 5.81 MB in flash, custom C engine) on ESP32-S3-EYE: attention **551 ms per block ×12**, LayerNorm 38 ms/block, FFN 549 ms/block, **21,062 ms end-to-end**, peak PSRAM 2.83 MB — https://arxiv.org/html/2605.21171 (abstract: https://arxiv.org/abs/2605.21171). A "smaller transformer … under 200 KB parameter count" is described as the practical envelope in https://openelab.io/blogs/learn/esp32-s3-tinyml-image-audio-sensor-models.
- Two-layer CNN 64×64 on "Seeed Studio ESP32-S3 XIAO ML Kit (8 MB PSRAM)": 6.3 FPS with a 1,750-line custom C++ engine — https://arxiv.org/abs/2604.23012

**ESP-DL (Espressif's int8 engine, PIE SIMD)**
- human_face_detect on S3: `msr_s8_v1_s3` 120×160: pre 3.8 / model **33.1** / post 0.3 ms; `mnp_s8_v1_s3` 48×48: 0.6 / **5.8** / 0.1 ms; `espdet_pico_224_224_face_s8_s3`: 7.2 / 131.6 / 0.8 ms; `..._416_416_...`: 21.8 / 437.0 / 1.3 ms — https://raw.githubusercontent.com/espressif/esp-dl/master/models/human_face_detect/README.md ; "~37–40 ms per frame with one face" — https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-2/
- human_face_recognition on S3, 112×112: `MFN_S8_V1` 5.6 / **248.8** / 0.1 ms (1.2 M params); `MBF_S8_V1` 5.6 / **1072.4** / 0.1 ms (3.4 M params) — https://raw.githubusercontent.com/espressif/esp-dl/master/models/human_face_recognition/README.md
- MobileNetV2 s8 224×224 on S3: **1309.5 ms single-core, 867.0 ms multi-core** (P4: 326.6 / 223.0) — https://raw.githubusercontent.com/espressif/esp-dl/master/models/imagenet_cls/README.md
- ESP-DL 3.3.11, IDF ≥ 5.3, `.espdl` flatbuffer format, w8a8 / w16a16 / w8a16 quantization, "All activation functions except ReLU and PReLU are implemented using an 8-bit LUT" — https://components.espressif.com/components/espressif/esp-dl ; https://raw.githubusercontent.com/espressif/esp-dl/master/README.md

**PSRAM vs flash-mmap vs internal RAM**
- Measured on ESP32-S3-WROOM-1-N8R8 (https://github.com/project-x51/esp32-s3-memorycopy): IRAM→IRAM memcpy **366 MB/s** (PIE 128-bit 1830 MB/s); **PSRAM→IRAM 56.8 MB/s**; IRAM→PSRAM 32.5 MB/s; PSRAM→PSRAM 21.2 MB/s (async_memcpy 26.4). I.e. ~6–17× slower than SRAM for streaming.
- ESP-IDF: cache regions are shared between flash and PSRAM; chunks > 32 KB fall back to external-RAM speed and evict cached flash code; DMA descriptors cannot live in PSRAM — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html. "Flash accessed via the MMU is cached … as fast as … internal memory" on a hit; QIO nearly doubles flash fetch vs DIO — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/memory-types.html ; https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/performance/speed.html. Theoretical: octal DDR PSRAM at 80 MHz = 8 bit×80 MHz×2 = 160 MB/s, realistically 50–60 MB/s (forum thread https://esp32.com/viewtopic.php?t=24315 — captcha-blocked for me; quoted via search snippet); quad flash at 80 MHz SDR = 4 bit×80 MHz = 40 MB/s peak (arithmetic from the bus width in the flash_psram_config doc). **Implication:** put weights (~0.9 MB int8 for the transformer) in flash-mmap/rodata or PSRAM — both are cache-fed; keep the *tensor arena* activations as small as possible and prefer internal RAM (`MALLOC_CAP_INTERNAL`) for the hot scratch, PSRAM for the rest. ESP-DL exposes this directly: `param_copy` ("Set to false to avoid copy model parameters from FLASH to PSRAM … sacrifices the performance") and `max_internal_size` — https://docs.espressif.com/projects/esp-dl/en/latest/api_reference/model_api.html

**Dual-core**
- TFLM is single-threaded; the standard trick is capture/JPEG on one core, inference pinned to the other (`CONFIG_CAMERA_CORE1=y` in Espressif's example; `CONFIG_ESP_MAIN_TASK_AFFINITY`). ESP-DL has true operator-level dual-core: `Model::run(..., dl::runtime_mode_t)` default `RUNTIME_MODE_SINGLE_CORE`, `RUNTIME_MODE_MULTI_CORE` on S3/P4, "Currently, Conv2D and DepthwiseConv2D support dual-core scheduling" → MobileNetV2 1309.5 → 867 ms — https://raw.githubusercontent.com/espressif/esp-dl/master/README.md ; https://raw.githubusercontent.com/espressif/esp-dl/master/models/imagenet_cls/README.md

---

## 7. Pitfalls

1. **float16 models do not load on TFLM.** DEQUANTIZE accepts only int8/int16/uint8 inputs (§4). All MediaPipe face models except `iris_landmark.tflite` are float16-weight. Re-export to float32 (≈2× the bytes: face_landmarks_detector ≈ 4.8 MB, face_landmark ≈ 2.4 MB, BlazeFace ≈ 0.4 MB) or quantize to int8 (which is also the only path to ESP-NN acceleration).
2. **Custom ops:** only `face_landmark_with_attention.tflite` needs them (Landmarks2TransformMatrix / TransformTensorBilinear / TransformLandmarks); port from `mediapipe/util/tflite/operations/*.cc` and register with `AddCustom("Landmarks2TransformMatrix", &reg)` — or use `face_landmarks_detector.tflite` (478 pts, built-in ops only, 256×256).
3. **Max static model size:** the whole app image incl. `EMBED_FILES` must fit the app partition (default `factory` = 1 MB; use the custom table in §3). Flash is 8 MB total; the S3 maps at most 32 MB of virtual space shared by PSRAM + flash code/rodata (external-ram doc). A 4 MB app + 3 MB model partition leaves ≈960 KB.
4. **Tensor arena placement:** allocate with `heap_caps_malloc(size, MALLOC_CAP_SPIRAM)` / `heap_caps_malloc_prefer` as Espressif does; size with `interpreter.arena_used_bytes()` after the first `Invoke()`; a PSRAM arena has produced "CORRUPT HEAP" reports (https://forum.edgeimpulse.com/t/esp32-s3-eye-tensor-arena-too-small-corrupt-heap-when-using-psram/18428) and micro_wake_word arena failures (https://github.com/esphome/issues/issues/7242) — keep the arena 16-byte aligned and away from cache-line-shared buffers. Internal SRAM is 512 KB, ~300 KB free in practice (issue #94), minus 32 KB if you choose the 64 KB data cache.
5. **Task watchdog:** default `CONFIG_ESP_TASK_WDT_TIMEOUT_S=5`, IDLE tasks on both cores are watched; a long `Invoke()` that starves IDLE prints "Task watchdog got triggered. The following tasks/users did not reset the watchdog in time" and panics only if `CONFIG_ESP_TASK_WDT_PANIC`. Fix: run inference in its own task with `esp_task_wdt_add()`+`esp_task_wdt_reset()`, or `esp_task_wdt_reconfigure()`, or raise the timeout; `CONFIG_ESP_INT_WDT_TIMEOUT_MS` must stay ≥ 2 tick periods — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/system/wdts.html
6. **Camera frame buffer must be in PSRAM** except "CIF or lower resolution with JPEG"; "Using YUV or RGB puts a lot of strain on the chip because writing to PSRAM is not particularly fast … image data might be missing … particularly true if WiFi is enabled" → capture JPEG and convert with `fmt2rgb888`; "For ESP32, do not use sizes above QVGA when not JPEG. The performance of the ESP32-S series has improved a lot, but JPEG mode always gives better frame rates"; `fb_count > 1` = continuous mode, "Please use only with JPEG" — https://raw.githubusercontent.com/espressif/esp32-camera/master/README.md. Frame sizes available: `96X96, QQVGA 160×120, 128X128, QCIF 176×144, HQVGA 240×176, 240X240, QVGA 320×240, 320X320, CIF 400×296, HVGA 480×320, VGA, SVGA, XGA, HD, SXGA, UXGA 1600×1200` (OV2640 max UXGA); pixel formats `RGB565, YUV422, YUV420, GRAYSCALE, JPEG, RGB888, RAW, RGB444, RGB555, RAW8` — https://raw.githubusercontent.com/espressif/esp32-camera/master/driver/include/sensor.h. Edge Impulse on the XIAO uses QVGA RGB565 → resize (chapter 4-5 above). Kconfig knobs: `CAMERA_TASK_PINNED_TO_CORE` (CORE0 default / CORE1 / NO_AFFINITY), `CAMERA_TASK_STACK_SIZE` 4096, `CAMERA_DMA_BUFFER_SIZE_MAX` 8192–32768 (default 32768), `CAMERA_PSRAM_DMA` (S2/S3, default off; runtime `esp_camera_set_psram_mode()`), `CAMERA_JPEG_MODE_FRAME_SIZE_AUTO` ("in very low resolutions like QQVGA, the default calculation tends to result in insufficient buffer size") — https://raw.githubusercontent.com/espressif/esp32-camera/master/Kconfig. `grab_mode`: `CAMERA_GRAB_WHEN_EMPTY` (Seeed default) vs `CAMERA_GRAB_LATEST`; `fb_location = CAMERA_FB_IN_PSRAM` (Seeed).
7. **XCLK:** 20 MHz in both Seeed's and Espressif's examples; the README's "EXPERIMENTAL: Set to 16MHz on ESP32-S2 or ESP32-S3 to enable EDMA mode" produced corrupted images on S3 (https://github.com/espressif/esp32-camera/issues/574); users fall back to 10 MHz when frames time out ("Failed to get the frame on time!" reported across 20/10/5 MHz — https://esp32.com/viewtopic.php?t=38781); occasional corrupt JPEG scan data at 20 MHz with OV2640 (https://github.com/espressif/esp32-camera/issues/244). Start at 20 MHz, drop to 10 MHz only if you see timeouts/tearing.
8. **Brownout:** `CONFIG_ESP_BROWNOUT_DET` is on by default and resets the chip (kconfig reference); "Brownout detector was triggered" is a power-quality symptom (weak USB port/cable, ~2.44 V threshold) — fixes are a solid 5 V source and a 100–220 µF cap on 3V3 (https://randomnerdtutorials.com/esp32-cam-troubleshooting-guide/ ; https://www.esp32.com/viewtopic.php?t=16299). XIAO code in the wild disables it with `WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0)` (https://github.com/espressif/arduino-esp32/issues/10588) — a workaround, not a fix. esptool warns FTDI/Arduino 3V3 pins can't supply enough current during flashing (troubleshooting page).
9. **USB console fragility:** if the app reconfigures GPIO19/20 or sleeps, the COM port vanishes — manual BOOT+RESET and `erase-flash` to recover; USB-Serial/JTAG output can stall up to 50 ms when the host isn't reading — https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html
10. **PSRAM off by default in Arduino** (`ESP.getPsramSize()` returns 0 until "OPI PSRAM" is selected) — https://www.espboards.dev/esp32/xiao-esp32s3/. In ESP-IDF you must set `CONFIG_SPIRAM_MODE_OCT` (default is QUAD) and `CONFIG_SPIRAM_SPEED_80M` (default 40M).
11. **GPIO21 = LED = SD CS**; GPIO7/8/9 = SD SPI; GPIO41/42 = mic (§1). Leave the card slot empty; the microphone is unused.
12. **Selection heuristics vs ESP-DL:** ESP-DL's MSR+MNP detector (33 + 6 ms) is ~30× faster than any TFLM CNN of similar work on this chip because it is int8 on PIE; if BlazeFace at 128×128 float32 is too slow (30.8 M MACs float, reference kernels), ESP-DL face detect → crop → your landmark net is the measured fast path.

