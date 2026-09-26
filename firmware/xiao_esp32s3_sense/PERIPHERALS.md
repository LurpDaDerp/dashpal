# Built-in hardware only — XIAO ESP32S3 Sense

The supported system is the XIAO ESP32S3 Sense with its supplied camera and USB power.
Install the camera expansion board, leave the microSD slot empty, and connect a USB-C data cable
for flashing. Follow [the installation guide](README.md#3-flash-the-firmware).

| Built-in resource | Use |
|---|---|
| Camera | Face detection, 478 landmarks, gaze direction, head pose, eye/mouth features, image quality and event clips |
| ESP32-S3 + 8 MB PSRAM | All inference and decision rules locally |
| 8 MB flash | Firmware, models, settings, logs and clips; same partition layout |
| GPIO21 user LED, active low | Status patterns and alert indications |
| GPIO0 BOOT button | Short press tags an alert; 3-s press recalibrates; wake after explicit sleep |
| Native USB-C | Power, flashing, settings, live JSON and file downloads |
| Chip temperature sensor | Existing thermal protection only, not behavior inference |

No GPS, IMU, external LED, piezo/speaker, IR light, or other addon is supported by this build.
The built-in microphone is unused. There are no addon wiring instructions or sensor tasks;
header pins previously assigned to addons are no longer configured by the application.
The camera still uses its own control bus and clock.

The camera cannot measure vehicle speed or determine whether the car is parked. Monitoring
stays active while powered and uses the existing conservative 3-second default look-away budget.
No automatic parked sleep, motion wake, turn-based adjustment or wall-clock night multiplier is
applied. Use `sleep` over USB explicitly; press BOOT or RESET to resume. Use the button while parked.

Alerts are visible on the built-in LED and recorded in USB event lines and flash logs.
The device has no audible alert output. Adequate visible light is required; dark or occluded
faces are reported as limited/lost monitoring. Model and frame-rate limitations are unchanged.
