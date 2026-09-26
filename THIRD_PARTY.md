# Third-party components and their licenses

The camera-only 2.3 release keeps the existing face/landmark/gaze model assets and inference
libraries. No GPS, IMU or external alert/illumination hardware library is required. Hardware setup
and flashing are documented in [the firmware guide](firmware/xiao_esp32s3_sense/README.md).

| component | where | license | note |
|---|---|---|---|
| MediaPipe Face Landmarker task bundle (`face_landmarker.task`: BlazeFace short-range detector, Face Mesh V2 attention mesh, blendshapes) | `models/`, extracted / re-quantized copies in `firmware/xiao_esp32s3_sense/models/` (`face_detector_int8.tflite`, `face_landmarks_detector_int8.tflite` are derived works: float16 → float32 rewrite, cross-layer equalization, quantization-aware distillation) | Apache License 2.0 (Google LLC) | model cards: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker |
| TensorFlow Lite Micro (`espressif/esp-tflite-micro` 1.4.0) | fetched into `firmware/xiao_esp32s3_sense/managed_components/` at build time | Apache License 2.0 (Google LLC / Espressif) | |
| ESP-NN (`espressif/esp-nn` 1.4.1) | managed component | Apache License 2.0 (Espressif) | int8 kernels for the ESP32-S3 |
| esp32-camera (`espressif/esp32-camera` 2.1.7), esp_jpeg | managed components | Apache License 2.0 (Espressif) | |
| ESP-IDF v5.5 | toolchain (`~/esp/esp-idf`) | Apache License 2.0 (Espressif) | |
| ONNX Runtime | Python dependency (PC / demo) | MIT | |
| MediaPipe Python (`mediapipe` 0.10.35), OpenCV, NumPy | Python dependencies | Apache 2.0 / Apache 2.0 / BSD | |
| ESP Web Tools | `firmware/webflash/index.html` loads it from unpkg | Apache License 2.0 (ESPHome) | |
| Look Both Ways, Columbia Gaze datasets | evaluation / calibration data only, not redistributed | their respective research licenses | no dataset frames are shipped |

The gaze network (`models/gaze_direct.onnx`, `firmware/xiao_esp32s3_sense/models/gazenet_weights_*.bin`) and everything else in this repository are the owner's own work.
