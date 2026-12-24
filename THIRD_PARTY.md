# Third-party components and licenses

This file lists the third-party software, models, and datasets that this repository uses, and their licenses.

| Component | Where | License | Note |
|---|---|---|---|
| MediaPipe Face Landmarker task bundle (`face_landmarker.task`: BlazeFace short-range detector, Face Mesh V2 attention mesh, blendshapes) | `models/`, extracted / re-quantized copies in `firmware/xiao_esp32s3_sense/models/` (`face_detector_int8.tflite`, `face_landmarks_detector_int8.tflite` are derived works: float16 → float32 rewrite, cross-layer equalization, quantization-aware distillation), `firmware/we2/models/`, `build_models/student/`, and `build_models/f4/flash/` (the face detector and face mesh files there are derived works too) | Apache License 2.0 (Google LLC) | model cards: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker |
| Seeed Grove Vision AI Module V2 SDK (Himax) | fetched into `firmware/we2/third_party/` by `firmware/we2/tools/fetch_sdk.sh` (not redistributed here) | MIT License (Himax Technologies, Inc.) | the WE2 build; includes TensorFlow Lite Micro and the Arm Ethos-U driver under their own licenses |
| Arm Ethos-U Vela (`ethos-u-vela`) | model tool (`.venv-models`) | Apache License 2.0 (Arm) | compiles the models in `firmware/we2/models/` and `build_models/f4/flash/` |
| LittleFS (`joltwallet/littlefs`) | managed component of the XIAO app | MIT License (Brian Pugh; the bundled littlefs core has its own BSD-3-Clause license) | |
| ESP-IDF | toolchain (`~/esp/esp-idf`) | Apache License 2.0 (Espressif) | |
| ONNX Runtime | Python dependency (PC) | MIT | |
| MediaPipe Python (`mediapipe`), OpenCV, NumPy | Python dependencies | Apache 2.0 / Apache 2.0 / BSD | |
| ESP Web Tools | `firmware/webflash/index.html` loads it from unpkg | Apache License 2.0 (ESPHome) | |
| Look Both Ways, Columbia Gaze datasets | evaluation / calibration data only, not redistributed | their respective research licenses | no dataset frames are shipped |

The gaze models in `firmware/we2/models/` (from the owner's gaze-deploy project) and `build_models/gaze/` and everything else in this repository are the owner's own work.
