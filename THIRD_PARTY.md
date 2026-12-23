# Third-party components and their licenses

DashPal 4.0: the vision board (Grove Vision AI V2) runs the MediaPipe models and the gaze model; the XIAO ESP32-S3 runs the engine and the Bluetooth link. Architecture: [`docs/rewrite/ARCHITECTURE.md`](docs/rewrite/ARCHITECTURE.md).

| component | where | license | note |
|---|---|---|---|
| MediaPipe Face Landmarker task bundle (`face_landmarker.task`: BlazeFace short-range detector, Face Mesh V2 attention mesh, blendshapes) | `models/`, extracted / re-quantized copies in `firmware/xiao_esp32s3_sense/models/` (`face_detector_int8.tflite`, `face_landmarks_detector_int8.tflite` are derived works: float16 → float32 rewrite, cross-layer equalization, quantization-aware distillation) | Apache License 2.0 (Google LLC) | model cards: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker |
| Seeed Grove Vision AI Module V2 SDK (Himax) | fetched into `firmware/we2/third_party/` by `firmware/we2/tools/fetch_sdk.sh` (not redistributed here) | MIT License (Himax Technologies, Inc.) | the WE2 build; includes TensorFlow Lite Micro and the Arm Ethos-U driver under their own licences |
| Arm Ethos-U Vela (`ethos-u-vela` 5.2.0) | model tool (`.venv-models`) | Apache License 2.0 (Arm) | compiles the models in `firmware/we2/models/` |
| LittleFS (`joltwallet/littlefs`) | managed component of the XIAO app | MIT License (Brian Pugh; the bundled littlefs core has its own BSD-3-Clause licence) | |
| ESP-IDF v5.5 | toolchain (`~/esp/esp-idf`) | Apache License 2.0 (Espressif) | |
| ONNX Runtime | Python dependency (PC / demo) | MIT | |
| MediaPipe Python (`mediapipe` 0.10.35), OpenCV, NumPy | Python dependencies | Apache 2.0 / Apache 2.0 / BSD | |
| ESP Web Tools | `firmware/webflash/index.html` loads it from unpkg | Apache License 2.0 (ESPHome) | |
| Look Both Ways, Columbia Gaze datasets | evaluation / calibration data only, not redistributed | their respective research licenses | no dataset frames are shipped |

The gaze model (from the owner's gaze-deploy project, compiled into `firmware/we2/models/`) and everything else in this repository are the owner's own work.
