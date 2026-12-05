# F. MediaPipe Face Landmarker internals, for a faithful C re-implementation

Scope: what the stock MediaPipe Face Landmarker does between a camera frame and its outputs (478 landmarks, 52 blendshapes, 4x4 facial transformation matrix), stated exactly enough to re-write it in C on the Grove Vision AI V2 (HX6538: Cortex-M55 + Ethos-U55). Also: the local model files, and which parts the gaze-deploy runtime actually uses.

All source citations are pinned to mediapipe commit `2f787dbfe2cb65152d3be409aaff8484a4e8f21b` (master on 2026-11-29). Base URL below is `MP = https://github.com/google-ai-edge/mediapipe/blob/2f787dbfe2cb65152d3be409aaff8484a4e8f21b/`. Line ranges are from that commit.

## 0. Bottom line

A plain re-implementation of the CPU IMAGE-mode path (letterbox, BlazeFace, anchors, decode, weighted NMS, projection, ROI, 256x256 crop, landmark model, un-projection, blendshapes, Procrustes geometry) was written in numpy and run against the real MediaPipe Tasks library (mediapipe 1.2.2 in the gaze-deploy venv) on `firmware/xiao_esp32s3_sense/models/bench_face.png` (640x480). Result: detection score identical (0.912865), keypoints within 1.2e-7 (normalised), landmarks within 0.034 px max and 0.009 px mean (eye and iris points within 0.012 px), blendshapes identical (max diff 0.0 when fed MediaPipe's landmarks), facial transformation matrix within 2.5e-5. So every formula in this note is checked, not just read. The script is in Appendix A.

The gaze-deploy product front end (`data/frontend.py`, CHOSEN = `H_hyb`) runs MediaPipe in VIDEO mode with `num_faces=2`. With two face slots and one face in view, MediaPipe runs the face detector on every frame, never smooths the landmarks, and only falls back to the previous frame's landmark-derived ROI when the detector misses (see section 4). That is the behaviour the firmware must copy to match what gaze-deploy validated, not the "detector only when tracking is lost" behaviour of `num_faces=1`.

The bundled task file is the same file in both repos: `sha256 64184e229b263107...` for `/home/lurpd/dev/dashpal/models/face_landmarker.task` and `/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/face_landmarker.task`.

## 1. Local model files (inspected with /home/lurpd/dev/dashpal/.venv/bin/python, ai_edge_litert 2.4.0)

`models/face_landmarker.task` is a zip with 4 members: `face_detector.tflite` (229,746 B), `face_landmarks_detector.tflite` (2,553,590 B), `geometry_pipeline_metadata_landmarks.binarypb` (19,376 B), `face_blendshapes.tflite` (955,312 B). No nested task files.

Parameter counts below are the element counts of constant tensors (weights, biases, PReLU slopes), excluding the int32 shape constants. All three stock models store weights as float16 and run them through DEQUANTIZE ops to float32; the DEQUANTIZE ops disappear when the model is re-quantised.

| Model | Input | Outputs | Params | Ops (count) |
|---|---|---|---|---|
| face_detector.tflite ("Short Range Face Detection", `facedetector_front_blaze_2019_10_17_v0`) | `input` [1,128,128,3] float32 | `regressors` [1,896,16] float32; `classificators` [1,896,1] float32 (raw logits) | 101,390 | CONV_2D 21, DEPTHWISE_CONV_2D 16, ADD 16, RELU 17, PAD 11, MAX_POOL_2D 3, RESHAPE 4, CONCATENATION 2, DEQUANTIZE 74 |
| face_landmarks_detector.tflite ("Face mesh detection model v2", `facemesh2_faceflag_blendshapes_full_2022_11_08`) | `input_12` [1,256,256,3] float32 | `Identity` [1,1,1,1434] = 478 x (x,y,z); `Identity_1` [1,1,1,1] face presence logit (no sigmoid inside the model); `Identity_2` [1,1] tongue_out score (sigmoid inside the model) | 1,199,316 | CONV_2D 72, PRELU 69, DEPTHWISE_CONV_2D 34, ADD 34, MAX_POOL_2D 6, PAD 3, LOGISTIC 1, RESHAPE 1, DEQUANTIZE 251 |
| face_blendshapes.tflite | `serving_default_input_points:0` [1,146,2] float32 | `StatefulPartitionedCall:0` [52] float32 (ends in LOGISTIC, so 0..1) | 450,522 | CONV_2D 19, MUL 26, ADD 24, MEAN 18, TRANSPOSE 10, NEG 8, SQUARED_DIFFERENCE 8, RSQRT 8, STRIDED_SLICE 4, RESHAPE 2, SUB 1, SUM 1, SQRT 1, DIV 1, CONCATENATION 1, LOGISTIC 1, DEQUANTIZE 49 |

The graph-op trace confirms the output roles: `Identity_1` comes straight out of a CONV_2D (`conv2d_151`), and `Identity_2` is LOGISTIC then RESHAPE. The model metadata names them `face_landmarks`, `presence` ("Prersence score of the face", sic) and `tongue_out`.

TFLite metadata (parsed from the `TFLITE_METADATA` flatbuffer): face detector input NormalizationOptions mean 127.5, std 127.5 (stats min -1, max 1). Landmark model input mean 0.0, std 255.0 (stats min 0, max 1). The blendshapes model carries no TFLITE_METADATA (only `min_runtime_version` and `CONVERSION_METADATA`). The face detector has no `FACE_DETECTOR_METADATA` custom metadata, so MediaPipe uses the hard-coded short-range defaults in section 2.

`models/face_landmarks_detector.tflite` and `firmware/xiao_esp32s3_sense/models/face_landmarks_detector.tflite` are byte-identical to the task member (sha256 `c7d54204ce044847...`). `firmware/xiao_esp32s3_sense/models/face_detector.tflite` is byte-identical to the task's detector (sha256 `b4578f35940bf5a1...`, same size and ops).

Other files in `firmware/xiao_esp32s3_sense/models/` (old firmware, being replaced):

- `face_detector_f32.tflite` (633,860 B): same graph, float32 weights, 101,390 params.
- `face_detector_int8.tflite` (217,360 B): input int8 [1,128,128,3] scale 0.0078431 zp 0; outputs float32. Its `.quant.json` says: scheme int8, range_mode mse, 63 int ops, 10 float ops (4 CONV_2D, 4 RESHAPE, 2 CONCATENATION kept float at the heads), 86,418 int8 weights, calibration `tests/data/calib_crops.npz`.
- `face_landmarks_detector_f32.tflite` (7,345,868 B): float32 weights; its landmark output equals the stock model exactly (max diff 0.0 on one crop), so it is just the fp16 weights widened.
- `face_landmarks_detector_int8.tflite` (3,675,336 B): input int8 scale 1/255 zp -128. `.quant.json`: scheme int8, minmax ranges, 215 int ops, 5 float ops (3 head CONV_2D, LOGISTIC, RESHAPE), source file name `mesh_qatB_f32.tflite` (the name suggests a quantisation-aware-trained variant; provenance not verified here). On one 256x256 face crop it differs from the stock model by up to 3.45 px (mean 0.75 px) in 256-pixel tensor space, eye and iris points up to 0.98 px. One image only: not a measurement, but it shows plain int8 is not free for eye detail.
- `face_detector_compact.tflite` (98,568 B): a different, distilled detector (input `crop_s2d` [1,32,32,48] int8, outputs cls8/reg8 [1,16,16,2]/[1,16,16,32] and cls16/reg16 [1,8,8,6]/[1,8,8,96] int8; CONV_2D 12, DEPTHWISE_CONV_2D 7; 60,032 int8 weights). It is part of the old "compact" pipeline and is not MediaPipe; it does not belong in the new design (no distillation of MediaPipe allowed).

## 2. Face detector (BlazeFace short range)

Source: `MP/mediapipe/tasks/cc/vision/face_detector/face_detector_graph.cc`.

Input size 128x128 (`kShortRangeImageSize = 128`, L75-L76). The graph picks short- or long-range settings by the model's input width (L386).

Preprocessing (L344-L366, plus `MP/mediapipe/tasks/cc/components/processors/image_preprocessing_graph.cc` L77-L115): ImageToTensor with `keep_aspect_ratio = true` and `border_mode = BORDER_ZERO` (L359-L361). The ROI is the whole image unless a NORM_RECT is given (`MP/mediapipe/calculators/tensor/image_to_tensor_utils.cc` `GetRoi` L38-L52). Output float range is derived from the metadata: min = (0 - mean)/std = -1, max = (255 - mean)/std = +1, so pixel_float = p/127.5 - 1.

Letterbox (`PadRoi`, image_to_tensor_utils.cc L54-L90): the ROI is enlarged (never cropped) to the tensor aspect ratio (1:1 here), centred. For a 640x480 frame the ROI becomes 640x640 centred on the frame, so 80 rows of zeros above and below in source pixels. Padding fractions are returned as [left, top, right, bottom] but the detector graph does not use them; it projects through the transform MATRIX instead (below).

Pixel sampling (CPU path, `MP/mediapipe/calculators/tensor/image_to_tensor_converter_opencv.cc` L135-L173; default `cv::INTER_LINEAR` in `image_to_tensor_converter_opencv.h` L29-L32): `cv::boxPoints` of the rotated ROI are mapped to destination corners (0,H),(0,0),(W,0),(W,H) with `getPerspectiveTransform`, then `warpPerspective` bilinear. OpenCV samples destination pixel (u,v) at integer coordinates, so tensor pixel (u,v) reads the source point `centre + R(theta) * ((u/Wt - 0.5)*roi_w, (v/Ht - 0.5)*roi_h)` with no half-pixel offset. A C sampler must use this exact convention; a pixel-centre convention (u+0.5) shifts everything by half a tensor pixel (about 0.47 image px for a 240 px face ROI at 256), which is large next to iris detail. Value mapping is `convertTo(dst, scale, offset)` with scale = (max-min)/255, offset = min (L166-L173). BORDER_ZERO means cv::BORDER_CONSTANT with 0 in source pixel units (so -1.0 after normalisation).

Anchors (`SsdAnchorsCalculator` options, face_detector_graph.cc L126-L142; algorithm `MP/mediapipe/calculators/tflite/ssd_anchors_calculator.cc` L45-L53 and L267-L382): num_layers 4, min_scale 0.1484375, max_scale 0.75, input 128x128, anchor_offset 0.5/0.5, strides [8, 16, 16, 16], aspect_ratios [1.0], fixed_anchor_size true, interpolated_scale_aspect_ratio 1.0, reduce_boxes_in_lowest_layer false (proto default). Layers with the same stride are merged; each layer contributes 2 anchors per cell (aspect 1.0 plus the interpolated one). Result: stride 8 gives a 16x16 grid with 2 anchors per cell (512), stride 16 gives an 8x8 grid with 6 anchors per cell (384), total 896. Order: grid row y, then column x, then anchor index. Centre = ((x + 0.5)/fm_w, (y + 0.5)/fm_h); because fixed_anchor_size is true every anchor has w = h = 1, so the scales never matter. In C this is a 896-entry table of (xc, yc) you can precompute.

Decoding (`TensorsToDetectionsCalculator`; options face_detector_graph.cc L207-L223; code `MP/mediapipe/calculators/tensor/tensors_to_detections_calculator.cc`): num_classes 1, num_boxes 896, num_coords 16, box_coord_offset 0, keypoint_coord_offset 4, num_keypoints 6, num_values_per_keypoint 2, sigmoid_score true, score_clipping_thresh 100, reverse_output_order true, x/y/w/h_scale 128, min_score_thresh = `min_detection_confidence` (default 0.5, `face_detector_graph_options.proto` L37). `reverse_output_order` selects box format XYWH (L136-L143). Per anchor i (L822-L905): xc = r[0]/128 + a.xc, yc = r[1]/128 + a.yc, w = r[2]/128, h = r[3]/128 (no exp: `apply_exponential_on_box_size` is false), box = (xc - w/2, yc - h/2, xc + w/2, yc + h/2); keypoint k: x = r[4+2k]/128 + a.xc, y = r[5+2k]/128 + a.yc. Score (L438-L462): clip the logit to [-100, 100], then sigmoid. A box is dropped if score < min_score_thresh (strictly less, L968-L970) or if w or h is negative or NaN (L926-L934). All coordinates here are normalised to the 128x128 letterboxed tensor.

Keypoint order (6): 0 right eye, 1 left eye, 2 nose tip, 3 mouth centre, 4 right ear tragion, 5 left ear tragion (subject's right/left; `MP/mediapipe/python/solutions/face_detection.py` L46-L53).

NMS (face_detector_graph.cc L228-L237; `MP/mediapipe/calculators/util/non_max_suppression_calculator.cc`): algorithm WEIGHTED, overlap INTERSECTION_OVER_UNION, min_suppression_threshold = `min_suppression_threshold` (default 0.5, options proto L41). No max count and no score floor at this stage. Algorithm (L336-L418): sort by score descending (L41-L61); take the top box; every remaining box (top included) with IoU > threshold is a candidate (L358-L367); output box corners and keypoints are the score-weighted mean of the candidates, the output score is the top box's score (L368-L409); remove the candidates and repeat; stop when nothing is left or nothing was removed. IoU = inter / (area1 + area2 - inter) (L80-L100), computed in the letterboxed tensor space, before projection.

Projection back to the image (`DetectionProjectionCalculator`, `MP/mediapipe/calculators/util/detection_projection_calculator.cc` L66-L110) with the 4x4 MATRIX from ImageToTensor (`GetRotatedSubRectToRectTransformMatrix`, image_to_tensor_utils.cc L116-L199): keypoints are mapped by the matrix; the box's 4 corners are mapped and the new box is their axis-aligned hull. For the unrotated letterbox ROI the matrix reduces to x_img = (x_t - 0.5)*roi_w/W + roi_cx/W, y likewise with H (normalised image coordinates; z row scales by roi_w/W).

Then (optional) `ClipDetectionVectorSizeCalculator` keeps the first `num_faces` detections (L412-L422), which are the highest-score ones because NMS output is score-ordered.

## 3. Detection to landmark ROI, and the landmark model input

Detection to rect (face_detector_graph.cc L239-L246; `MP/mediapipe/calculators/util/detections_to_rects_calculator.cc`): conversion mode DEFAULT = use the bounding box: centre = box centre, w/h = box w/h, normalised (L69-L75, L111-L132). Rotation (L309-L326): with keypoint 0 (right eye) as start and keypoint 1 (left eye) as end, both converted to pixels, `rotation = NormalizeRadians(target - atan2(-(y1 - y0), x1 - x0))` with target 0. A level face gives 0. The angle is positive when the eye line slopes downward from image-left to image-right (y grows downward), which is a clockwise roll as seen on screen. `NormalizeRadians` maps to [-pi, pi).

Rect transformation in the Tasks detector graph (L248-L252; `MP/mediapipe/calculators/util/rect_transformation_calculator.cc` L206-L245): scale_x 1.5, scale_y 1.5, no shift, and no `square_long`. This differs from the legacy graph (`MP/mediapipe/modules/face_landmark/face_detection_front_detection_to_roi.pbtxt` L35-L47), which also sets `square_long: true`. In practice BlazeFace boxes come out square in pixels (161.14 x 161.14 px on the bench image), so the difference is small, but a faithful port of the Tasks API must not square here.

Landmark model input (`MP/mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_detector_graph.cc` L265-L285): ImagePreprocessingGraph with only the defaults from metadata. That means 256x256 (from the model input shape; the v2 model in the task is 256, the legacy pipelines used 192), `keep_aspect_ratio` unset = false (stretch to fill, `image_to_tensor_calculator.proto` L65-L68), `border_mode` unset = BORDER_REPLICATE (proto L86-L89, `GetBorderMode` image_to_tensor_utils.cc L242-L253), float range (0-0)/255 .. (255-0)/255 = [0, 1]. The ROI is rotated by the rect rotation; the sampler is the same warpPerspective bilinear as in section 2. With keep_aspect_ratio false the letterbox padding is [0,0,0,0], so `LandmarkLetterboxRemovalCalculator` (`MP/mediapipe/calculators/util/landmark_letterbox_removal_calculator.cc` L100-L130) is the identity in this path.

Colour order: the models take RGB. MediaPipe accepts SRGB images; a grey (1-channel) CPU image produces a 1-channel tensor (image_to_tensor_utils.cc L255-L273), which these 3-channel models would not accept, so on the device a near-monochrome IR frame must be fed as R = G = B.

## 4. Landmark outputs, un-projection, tracking and when the detector reruns

Output split (face_landmarks_detector_graph.cc L91-L131): tensor 0 = landmarks, tensor 1 = presence; tensor 2 (tongue_out) is not used by the graph.

Landmark decode (`TensorsToFaceLandmarksGraph`, `MP/mediapipe/tasks/cc/vision/face_landmarker/tensors_to_face_landmarks_graph.cc` L184-L197 and L241-L249; `MP/mediapipe/calculators/tensor/tensors_to_landmarks_calculator.cc` L135-L203): 478 landmarks x 3 values, raw values are in tensor pixels. Normalised: x = raw_x/256, y = raw_y/256, z = raw_z/256/normalize_z with normalize_z = 1.0 (proto default L58); no flips, no activation. The model outputs 478 points directly (468 mesh + 10 iris, 468..472 subject's right iris centre/right/top/left/bottom, 473..477 left iris), so no landmark-refinement merge step runs in the Tasks pipeline; the 468/71/80/5 index tables in that file (L45-L182) are only used by the older attention model path.

Presence (L309-L324): `TensorsToFloatsCalculator` with SIGMOID on `Identity_1`, then `ThresholdingCalculator` with threshold = FaceLandmarksDetectorGraphOptions.min_detection_confidence, which the public API fills from `min_face_presence_confidence` (default 0.5; `MP/mediapipe/tasks/cc/vision/face_landmarker/face_landmarker.cc` L110-L133, defaults in `face_landmarker.h` L53-L75). The landmarks and the next-frame rect are only emitted when presence is true (`AllowIf`, L343-L345 and L370-L372).

Un-projection to the image (`LandmarkProjectionCalculator` with NORM_RECT and IMAGE_DIMENSIONS, `MP/mediapipe/calculators/util/landmark_projection_calculator.cc` L103-L127, L38-L62): build the ROI matrix in pixels with `GetRotatedSubRectToRectTransformMatrix(roi_cx_px, roi_cy_px, roi_w_px, roi_h_px, rotation, W, H)`. With a = roi_w_px, b = roi_h_px, c = cos(rot), d = sin(rot), e = roi_cx_px, f = roi_cy_px: x_img_norm = (a*c*x - b*d*y + (-0.5*a*c + 0.5*b*d + e)) / W; y_img_norm = (a*d*x + b*c*y + (-0.5*b*c - 0.5*a*d + f)) / H, where x, y are the 0..1 tensor-normalised landmark. Z: z_img = z_norm * zscale with zscale = length of the projected unit segment = |(a*c/W, a*d/H)|, i.e. the ROI width relative to the image width when the frame is square, and a mix of W and H when it is not (exactly reproduced in Appendix A). Final landmark convention: x/W, y/H, z in the same scale as x ("z/W").

Landmarks to next-frame ROI (face_landmarks_detector_graph.cc L347-L372): `LandmarksToDetectionCalculator` over all 478 projected landmarks (no subset; `MP/mediapipe/calculators/util/landmarks_to_detection_calculator.cc` L31-L61) gives the min/max box plus all points as keypoints. `DetectionsToRectsCalculator` with keypoints 33 (start, outer corner of the subject's right eye, "left side of left eye" in the source comment) and 263 (end), target angle 0 (L140-L147) gives centre, w, h and rotation. Note the box is the axis-aligned box of the landmarks in image coordinates, not a box in the rotated frame. `RectTransformationCalculator` scale 1.5 x 1.5 with `square_long = true` (L149-L156): long side in pixels = max(w*W, h*H), then w = h = 1.5*long side (normalised separately by W and H). Small quirk: `LandmarksToDetectionCalculator` starts x_max/y_max at `numeric_limits<float>::min()` (the smallest positive float, L36-L38), which only matters if every landmark has a negative coordinate.

When the detector runs (`MP/mediapipe/tasks/cc/vision/face_landmarker/face_landmarker_graph.cc` L427-L527):

- IMAGE mode (`use_stream_mode` false, set from running mode, face_landmarker.cc L116-L117): the detector runs on every call and its expanded rects feed the landmark model; no tracking, no smoothing.
- VIDEO and LIVE_STREAM modes: a `PreviousLoopbackCalculator` returns the previous frame's next-frame rects (L476-L480). `NormalizedRectVectorHasMinSizeCalculator` with min_size = num_faces (L482-L487): if there are at least num_faces tracked rects, the detector is skipped for this frame (L489-L501). Otherwise the detector runs and `AssociationNormRectCalculator` merges the tracked rects (input 0) with the detector rects (input 1) using `min_similarity_threshold = min_tracking_confidence` (default 0.5, `face_landmarker_graph_options.proto` L46-L48) (L502-L513). So min_tracking_confidence is an IoU threshold, not a landmark confidence. Association rule (`MP/mediapipe/calculators/util/association_calculator.h` L179-L199): for each detector rect, any earlier rect with IoU > threshold is removed and the detector rect is added; rotation is ignored in the IoU (`association_norm_rect_calculator.cc`, "TODO: Support rotation"). Then `ClipNormalizedRectVectorSizeCalculator` keeps the first num_faces rects (L436-L440).
- Tracking is lost when presence < min_face_presence_confidence: that frame yields no landmarks and no next-frame rect, so the next frame has fewer than num_faces rects and runs the detector. There is no separate tracking-confidence gate.
- With num_faces = 1 (the API default, face_landmarker.h L53), the detector runs only on the first frame and after a lost track. With num_faces = 2 and one face present (gaze-deploy's setting), the tracked list never reaches 2 entries, so the detector runs on every frame; when it finds the face, the association replaces the tracked rect with the detector rect, so the landmarks come from the detector ROI (identical to IMAGE mode); when it misses, the tracked rect from the previous frame's landmarks is used. If two faces are in view, the landmark model runs twice.

Smoothing (face_landmarker_graph.cc L462-L474; face_landmarks_detector_graph.cc L158-L169 and L587-L619): only when num_faces == 1 and the running mode is VIDEO or LIVE_STREAM. Then the first face's landmarks pass through `LandmarksSmoothingCalculator` with a one-euro filter: min_cutoff 0.05, beta 80.0, derivate_cutoff 1.0, other fields default (frequency 30, min_allowed_object_scale 1e-6, disable_value_scaling false; `MP/mediapipe/calculators/util/landmarks_smoothing_calculator.proto`, message OneEuroFilter). Details (`landmarks_smoothing_calculator.cc` L58-L98, `landmarks_smoothing_calculator_utils.cc` L51-L68, L205-L262, L270-L288, L308-L318; `MP/mediapipe/util/filtering/one_euro_filter.cc`; `MP/mediapipe/util/filtering/low_pass_filter.cc`): landmarks are converted to pixels (x*W, y*H, z*W); value_scale = 1/object_scale with object_scale = mean of the landmark box width and height in pixels; each of the 478 x 3 coordinates has its own filter; frequency is re-estimated from timestamps each frame; dvalue = (x - previous raw x) * value_scale * frequency; edvalue = low-pass(dvalue, alpha(derivate_cutoff)); cutoff = min_cutoff + beta*|edvalue|; x_out = low-pass(x, alpha(cutoff)); alpha(fc) = 1/(1 + (1/(2*pi*fc)) * frequency). At 15 fps that gives alpha 0.020 for a still landmark and 0.295 for the derivative filter (the source comments give 0.01 and 0.17 at 30 fps). The filter resets when landmarks are empty or the image size changes. Smoothing changes only the output landmarks (and therefore the blendshapes and the matrix, which are computed from the smoothed list); the next-frame ROI is computed from the unsmoothed landmarks inside the per-face subgraph. No velocity filter is used in the face landmarker.

## 5. Face geometry: the 4x4 facial transformation matrix

Graph (`MP/mediapipe/tasks/cc/vision/face_geometry/face_geometry_from_landmarks_graph.cc` L59-L76): take landmarks 0..467 (iris dropped); default environment: origin TOP_LEFT_CORNER, perspective camera vertical FOV 63 degrees, near 1.0 (cm), far 10000 (cm). The pipeline gets the frame width and height of the landmarker's input image (`geometry_pipeline_calculator.cc` L177-L220).

Canonical model: `geometry_pipeline_metadata_landmarks.binarypb` in the task, the binary form of `MP/mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.pbtxt`. Decoded and compared: input_source FACE_LANDMARK_PIPELINE; canonical mesh VERTEX_PT (x, y, z, u, v per vertex), 468 vertices, 2694 indices (898 triangles), vertex positions equal to the pbtxt within 4.7e-7; 33 Procrustes basis landmarks with weights (sum 1.055): 4 0.0709, 6 0.0321, 10 0.00845, 33 0.0587, 54 0.00767, 67 0.00908, 117 0.00979, 119 0.01457, 121 0.01859, 127 0.00520, 129 0.1206, 132 0.00556, 133 0.0533, 136 0.0669, 143 0.01482, 147 0.01426, 198 0.02546, 205 0.04725, and the mirror set 263, 284, 297, 346, 348, 350, 356, 358, 361, 362, 365, 372, 376, 420, 425 with the same weights. All other landmarks have weight 0. Canonical units are cm, y up, z out of the face (right-handed). The `.obj` version is `MP/mediapipe/tasks/cc/vision/face_geometry/data/canonical_face_model.obj`.

Algorithm (`MP/mediapipe/tasks/cc/vision/face_geometry/libs/geometry_pipeline.cc`):

1. Frustum (L43-L70): height_at_near = 2*near*tan(0.5*63 deg); width_at_near = W*height_at_near/H; left/right = -/+ width/2, bottom/top = -/+ height/2.
2. Skip faces whose landmarks are all within 1e-3 (normalised) of their mean (L373-L392).
3. ProjectXY (L216-L230): y = 1 - y (top-left origin), then x' = x*(right-left) + left, y' = y*(top-bottom) + bottom, z' = z*(right-left).
4. depth_offset = mean of z' (L137).
5. First scale (L143-L148): copy, flip z sign (handedness), weighted Procrustes canonical -> landmarks, s1 = norm of the first column of the 3x3 part (L232-L240).
6. Second pass (L150-L173): z'' = (z' - depth_offset + near)/s1; x'' = x'*z''/near, y'' = y'*z''/near (UnprojectXY L249-L255); flip z; Procrustes again, s2.
7. Final metric landmarks (L175-L179): same as step 6 with scale s1*s2 applied to the original projected points.
8. pose_transform_mat = weighted Procrustes canonical -> metric landmarks (L184-L187). This 4x4 is the facial transformation matrix the API returns (face_landmarker.cc L150-L160). The metric mesh output is the landmarks multiplied by its inverse (L206-L208).

Procrustes solver (`MP/mediapipe/tasks/cc/vision/face_geometry/libs/procrustes_solver.cc` L141-L255): weighted orthogonal Procrustes with uniform scale (Akca 2003, section 2.4). sw = sqrt(weights); A = source.*sw, B = target.*sw; centre of mass c = sum(A.*sw)/sum(w); Ac = A - c*sw^T; SVD of B*Ac^T = U S V^T; if det(U)*det(V^T) < 0 flip U's 3rd column; R = U*V^T; scale = sum((R*Ac).*B)/sum(Ac.*A); t = sum((B - scale*R*A).*sw)/sum(w); result [[scale*R, t],[0,0,0,1]]. Errors if the design-matrix norm, the scale denominator or the scale is below 1e-9. In C this needs one 3x3 SVD (Jacobi) per call and three calls per frame; cost is negligible next to the networks.

The matrix depends on W/H (the frustum) and on the fixed 63-degree virtual camera, not on the real lens. gaze-deploy's `dms/head.py` `matrix_head(mode='ray')` corrects for that by using the matrix's own translation direction as MediaPipe's virtual ray and the real camera ray from the lens file. So the firmware must pass the same frame width and height (the frame the landmarks are normalised to) that gaze-deploy's lens file describes.

## 6. Face blendshapes

Source: `MP/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc`. Input is a fixed list of 146 landmark indices (`kLandmarksSubsetIdxs`, L53-L63): 0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477 (all 10 iris points included).

Normalisation outside the model: only x and y, multiplied by the image width and height (`LandmarksToTensorCalculator` with attributes X, Y and the image size, L137-L148; scaling in `MP/mediapipe/calculators/tensor/landmarks_to_tensor_calculator.cc` L39-L47), so the input is [1,146,2] in pixels of the full input image. Any centring and scaling happens inside the model (its MEAN, SUB, SQUARED_DIFFERENCE, RSQRT, SQRT, DIV ops). Output: the first output tensor through `TensorsToClassificationCalculator` with top_k 0 and min_score_threshold -1, so all 52 scores in model order (L150-L178).

Output order (L64-L116; same list in face_landmarks_detector_graph.cc L416-L468): 0 _neutral, 1 browDownLeft, 2 browDownRight, 3 browInnerUp, 4 browOuterUpLeft, 5 browOuterUpRight, 6 cheekPuff, 7 cheekSquintLeft, 8 cheekSquintRight, 9 eyeBlinkLeft, 10 eyeBlinkRight, 11 eyeLookDownLeft, 12 eyeLookDownRight, 13 eyeLookInLeft, 14 eyeLookInRight, 15 eyeLookOutLeft, 16 eyeLookOutRight, 17 eyeLookUpLeft, 18 eyeLookUpRight, 19 eyeSquintLeft, 20 eyeSquintRight, 21 eyeWideLeft, 22 eyeWideRight, 23 jawForward, 24 jawLeft, 25 jawOpen, 26 jawRight, 27 mouthClose, 28 mouthDimpleLeft, 29 mouthDimpleRight, 30 mouthFrownLeft, 31 mouthFrownRight, 32 mouthFunnel, 33 mouthLeft, 34 mouthLowerDownLeft, 35 mouthLowerDownRight, 36 mouthPressLeft, 37 mouthPressRight, 38 mouthPucker, 39 mouthRight, 40 mouthRollLower, 41 mouthRollUpper, 42 mouthShrugLower, 43 mouthShrugUpper, 44 mouthSmileLeft, 45 mouthSmileRight, 46 mouthStretchLeft, 47 mouthStretchRight, 48 mouthUpperUpLeft, 49 mouthUpperUpRight, 50 noseSneerLeft, 51 noseSneerRight.

Blendshapes run per face on the (smoothed, if smoothing is on) landmark list (face_landmarks_detector_graph.cc L623-L656). The task forces the blendshapes model onto the CPU (XNNPACK) by default (face_landmarker_graph.cc L161-L190).

## 7. What gaze-deploy uses (read-only look at /home/lurpd/DevelopmentWSL2/gaze-deploy)

Front end (`data/frontend.py`, `CHOSEN = "H_hyb"`, L345; configuration L318-L336): MediaPipe Tasks FaceLandmarker, stock `cache/face_landmarker.task` (same file as dashpal's), VIDEO mode on the full frame every frame, `num_faces=2`, min_face_detection_confidence 0.5, min_face_presence_confidence 0.5, min_tracking_confidence 0.5, blendshapes on, facial transformation matrix on, preprocess "none" (L113-L132). Consequences from section 4: detector every frame, detector ROI whenever the detector finds the face, tracked ROI only when it misses, no one-euro smoothing. If several faces come back, it keeps the largest landmark box (L290-L297).

Fallback when the VIDEO call returns no face (L206-L280, acquisition `ACQ_H = ("tiles", "centre", "pad")`): IMAGE-mode MediaPipe on a square crop of side 2.4 x the last landmark box's long side (min 64 px) around the last good face; if that fails, four overlapping tiles (each (1 + 0.25)/2 of the frame side, only for frames with long side > 400 px), then a centre crop (60 % of each side), then for small frames (long side <= 400 px) the frame pasted on black square canvases of 1.6x and 2.0x. Each step is a full detector + landmark run. Landmarks are mapped back to full-frame normalised coordinates (z scaled by crop width / frame width, L177-L179). The matrix in fallback frames is computed for the crop, not the full frame (docstring L12), so it is inconsistent with full-frame frames.

Per-frame validity in the front end (L282-L310): found; eye corners 33, 133, 263, 362 inside the frame; outer-corner distance |33 - 263| >= 10 px; finite landmarks and matrix and landmark box aspect within 0.5..2.0.

Downstream use (dms/):

- Landmarks x, y of 98 points feed the gaze model (`gaze2/landmarks.py` L15-L26: eye contours 16 points per eye, 5 iris points per eye, 10 brow points per eye, 36 rigid points; MediaPipe z is not used, L57).
- Eye aspect ratio from 33/160/158/133/153/144 and 362/385/387/263/373/380 (`dms/eyes.py` L23-L24), used when the stream has no blendshapes.
- Blendshapes 9 eyeBlinkLeft and 10 eyeBlinkRight (`dms/system.py` L64; `dms/drowsy.py` L317-L325) for eye openness when blendshapes are present (`lid_source` "auto").
- The 4x4 matrix for head rotation (`dms/system.py` L285-L290, `dms/head.py` `matrix_head` mode "ray", L220-L245: rotation part and translation direction) and head pitch in drowsiness (`dms/drowsy.py` L98-L101). Without a matrix, gaze-deploy falls back to its own rigid fit of the canonical mesh (`dms/head.py` mesh_fit), which it also uses for the validity residual (`dms/validity.py`).
- Not used: tongue_out, MediaPipe's one-euro smoothing, the metric face mesh, landmark z (except EAR with use_z=False default).

So the firmware needs all four stages (detector, landmark model, blendshapes, geometry) to reproduce the validated inputs exactly, unless the drowsiness path is switched to the EAR source (`drowsy_no_blend` thresholds exist in `configs/dms_default.json`) and the head path to the mesh fit; both alternatives change validated behaviour and would need re-checking in gaze-deploy.

## 8. Notes for the C port on the HX6538

- Per frame in the gaze-deploy configuration: one BlazeFace run (128x128) every frame, one landmark run (256x256) per face, one blendshapes run per face, three small Procrustes solves. Fallback frames cost several extra detector + landmark runs; at a 15 fps target that needs a budget or a cap per frame.
- Two image warps per frame (128x128 letterbox with zero border; rotated 256x256 crop with replicate border), bilinear, OpenCV integer-coordinate convention. Feed RGB (IR frames as R = G = B). Normalise in the quantised input domain: for int8 inputs, choose the input scale/zero-point so that the uint8 pixel maps exactly (the old firmware's int8 detector used scale 1/127.5, zp 0 for [-1, 1]; its int8 landmark model used scale 1/255, zp -128 for [0, 1]).
- Keep the decode, NMS, ROI, projection and geometry in float32 on the M55 (it has an FPU and Helium); they are tiny. Keep sigmoid on the presence logit outside the model as MediaPipe does.
- Detector anchors: precompute the 896 centres; skip the box/keypoint decode for anchors whose logit is below logit(0.5) = 0 to save work (equivalent because sigmoid is monotonic and the threshold test is score < 0.5).
- Quantisation sensitivity: the presence logit and the 1434-value landmark head are the last CONV_2D layers; the old int8 conversion kept those heads in float. Whether Vela maps PRELU, LOGISTIC and the blendshapes model's MEAN / SQUARED_DIFFERENCE / RSQRT / TRANSPOSE ops to the Ethos-U55 was not checked here (separate task).
- Timestamps: MediaPipe's smoothing is off in the gaze-deploy configuration, so no temporal filter is needed in the front end; all temporal logic lives in the DMS engine.
- The legacy (non-Tasks) graphs differ: NMS IoU 0.3 (`MP/mediapipe/modules/face_detection/face_detection.pbtxt` L150), `square_long` on the detection ROI, 192x192 landmark input with an attention model and landmark refinement. Do not mix them with the Tasks values above.

## Appendix A. Parity script (numpy re-implementation, checked against MediaPipe)

Run: reference outputs from MediaPipe with the gaze-deploy venv (FaceLandmarker IMAGE mode, num_faces 1, blendshapes and matrix on; FaceDetector on the task's detector), then the script below with the dashpal venv (ai_edge_litert + cv2 + numpy). Measured on bench_face.png 640x480: detection score 0.91286534 both; box 249.9, 171.9, 161.1, 161.1 px (MediaPipe rounds to 249, 171, 161, 161); keypoints max diff 1.2e-7; ROI w = h = 241.7 px, rotation -0.0432 rad; presence 0.99999996; landmarks max 0.034 px, mean 0.0088 px, eye+iris max 0.012 px (IOD 98 px); blendshapes max diff 0.0; matrix max diff 2.5e-5.

```python
import sys, zipfile, math, numpy as np, cv2
from ai_edge_litert.interpreter import Interpreter
task, img, refp = sys.argv[1:4]            # face_landmarker.task, image, MediaPipe reference npz (lm, blend, matrix, det_*)
z = zipfile.ZipFile(task)
def interp(name):
    it = Interpreter(model_content=z.read(name)); it.allocate_tensors(); return it
det_it, lmk_it, bs_it = interp('face_detector.tflite'), interp('face_landmarks_detector.tflite'), interp('face_blendshapes.tflite')
ref = np.load(refp)
rgb = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB).astype(np.float32); H, W = rgb.shape[:2]

def warp(src, cx, cy, w, h, rot, ow, oh, border):          # ImageToTensorOpenCvConverter
    srcp = cv2.boxPoints(((cx, cy), (w, h), rot * 180 / math.pi)).astype(np.float32)
    M = cv2.getPerspectiveTransform(srcp, np.float32([[0, oh], [0, 0], [ow, 0], [ow, oh]]))
    return cv2.warpPerspective(src, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)
def roi_matrix(cx, cy, w, h, rot, iw, ih):                 # GetRotatedSubRectToRectTransformMatrix
    a, b, c, d = w, h, math.cos(rot), math.sin(rot)
    return np.array([[a*c/iw, -b*d/iw, 0, (-0.5*a*c + 0.5*b*d + cx)/iw],
                     [a*d/ih, b*c/ih, 0, (-0.5*b*c - 0.5*a*d + cy)/ih], [0, 0, a/iw, 0], [0, 0, 0, 1]])
# detector: whole-image ROI, keep aspect (pad to square), zero border, [-1, 1]
cx, cy, rw, rh = W/2, H/2, float(W), float(H)
rw, rh = (rw, rw) if 1.0 > rh/rw else (rh, rh)
x = warp(rgb, cx, cy, rw, rh, 0.0, 128, 128, cv2.BORDER_CONSTANT)/127.5 - 1.0
det_it.set_tensor(det_it.get_input_details()[0]['index'], x[None].astype(np.float32)); det_it.invoke()
o = {d['name']: det_it.get_tensor(d['index']) for d in det_it.get_output_details()}
rb, rs = o['regressors'][0], o['classificators'][0, :, 0]
anchors = []                                               # 16x16x2 then 8x8x6, (x+0.5)/fm, w=h=1
for fm, n in ((16, 2), (8, 6)):
    anchors += [((xx + 0.5)/fm, (yy + 0.5)/fm) for yy in range(fm) for xx in range(fm) for _ in range(n)]
A = np.array(anchors)
xc, yc, bw, bh = rb[:, 0]/128 + A[:, 0], rb[:, 1]/128 + A[:, 1], rb[:, 2]/128, rb[:, 3]/128
kp = rb[:, 4:16].reshape(-1, 6, 2)/128 + A[:, None]
sc = 1/(1 + np.exp(-np.clip(rs, -100, 100)))
dets = [dict(s=sc[i], box=np.array([xc[i]-bw[i]/2, yc[i]-bh[i]/2, xc[i]+bw[i]/2, yc[i]+bh[i]/2]), kp=kp[i])
        for i in np.where((sc >= 0.5) & (bw >= 0) & (bh >= 0))[0]]
def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i/u if u > 0 else 0
rem, out = sorted(dets, key=lambda d: -d['s']), []        # weighted NMS, IoU > 0.5
while rem:
    t = rem[0]; cand = [d for d in rem if iou(d['box'], t['box']) > 0.5]; rest = [d for d in rem if iou(d['box'], t['box']) <= 0.5]
    tw = sum(d['s'] for d in cand)
    out.append(dict(s=t['s'], box=sum(d['box']*d['s'] for d in cand)/tw, kp=sum(d['kp']*d['s'] for d in cand)/tw))
    if len(rest) == len(rem): break
    rem = rest
d = out[0]; M = roi_matrix(cx, cy, rw, rh, 0.0, W, H)
P = lambda p: np.array([M[0, 0]*p[0] + M[0, 1]*p[1] + M[0, 3], M[1, 0]*p[0] + M[1, 1]*p[1] + M[1, 3]])
cs = np.array([P(p) for p in [(d['box'][0], d['box'][1]), (d['box'][2], d['box'][1]), (d['box'][2], d['box'][3]), (d['box'][0], d['box'][3])]])
box = np.r_[cs.min(0), cs.max(0)]; kps = np.array([P(p) for p in d['kp']])
nr = lambda a: a - 2*math.pi*math.floor((a + math.pi)/(2*math.pi))
rot = nr(-math.atan2(-(kps[1, 1]-kps[0, 1])*H, (kps[1, 0]-kps[0, 0])*W))     # keypoint 0 -> 1, target 0
ncx, ncy, nw, nh = (box[0]+box[2])/2, (box[1]+box[3])/2, (box[2]-box[0])*1.5, (box[3]-box[1])*1.5   # no square_long
crop = warp(rgb, ncx*W, ncy*H, nw*W, nh*H, rot, 256, 256, cv2.BORDER_REPLICATE)/255.0
lmk_it.set_tensor(lmk_it.get_input_details()[0]['index'], crop[None].astype(np.float32)); lmk_it.invoke()
lo = {dd['name']: lmk_it.get_tensor(dd['index']) for dd in lmk_it.get_output_details()}
presence = 1/(1 + math.exp(-float(lo['Identity_1'].ravel()[0])))
n = lo['Identity'].reshape(478, 3)/256.0
R = roi_matrix(ncx*W, ncy*H, nw*W, nh*H, rot, W, H)
lm = np.c_[n[:, 0]*R[0, 0] + n[:, 1]*R[0, 1] + R[0, 3], n[:, 0]*R[1, 0] + n[:, 1]*R[1, 1] + R[1, 3],
           n[:, 2]*math.hypot(R[0, 0], R[1, 0])]
print('presence', presence, 'max px diff', (np.abs(lm - ref['lm'])[:, :2]*[W, H]).max())
# blendshapes: 146 indices (section 6), pixels
IDX = [0,1,4,5,6,7,8,10,13,14,17,21,33,37,39,40,46,52,53,54,55,58,61,63,65,66,67,70,78,80,81,82,84,87,88,91,93,95,103,105,107,109,127,132,133,136,144,145,146,148,149,150,152,153,154,155,157,158,159,160,161,162,163,168,172,173,176,178,181,185,191,195,197,234,246,249,251,263,267,269,270,276,282,283,284,285,288,291,293,295,296,297,300,308,310,311,312,314,317,318,321,323,324,332,334,336,338,356,361,362,365,373,374,375,377,378,379,380,381,382,384,385,386,387,388,389,390,397,398,400,402,405,409,415,454,466,468,469,470,471,472,473,474,475,476,477]
bs_it.set_tensor(bs_it.get_input_details()[0]['index'], (ref['lm'][IDX, :2]*[W, H]).astype(np.float32)[None]); bs_it.invoke()
print('blend max diff', np.abs(bs_it.get_tensor(bs_it.get_output_details()[0]['index']) - ref['blend']).max())
# geometry: canon (3x468, cm) and wts (468,) decoded from geometry_pipeline_metadata_landmarks.binarypb (protobuf wire format:
# field 1 Mesh3d {3: packed float vertex_buffer, 5 floats per vertex}, field 2 {1: landmark_id, 2: weight}), decoder omitted here.
def weop(src, tgt, w):
    sw = np.sqrt(w); A_ = src*sw; B_ = tgt*sw; tot = (sw*sw).sum()
    Ac = A_ - ((A_*sw).sum(1)/tot)[:, None]*sw[None]
    U, S, Vt = np.linalg.svd(B_ @ Ac.T)
    if np.linalg.det(U)*np.linalg.det(Vt) < 0: U[:, 2] *= -1
    Rm = U @ Vt; s = ((Rm @ Ac)*B_).sum()/(Ac*A_).sum(); t = ((B_ - s*Rm @ A_)*sw).sum(1)/tot
    T = np.eye(4); T[:3, :3] = s*Rm; T[:3, 3] = t; return T
def geometry(lm468, W, H, canon, wts, fov=63.0, near=1.0):
    hn = 2*near*math.tan(0.5*math.radians(fov)); wn = W*hn/H
    Pm = lm468.T.astype(np.float64).copy(); Pm[1] = 1 - Pm[1]
    Pm *= np.array([[wn], [hn], [wn]]); Pm[0] -= wn/2; Pm[1] -= hn/2
    depth = Pm[2].mean()
    def unproject(scale):
        Q = Pm.copy(); Q[2] = (Q[2] - depth + near)/scale; Q[0] *= Q[2]/near; Q[1] *= Q[2]/near; Q[2] *= -1; return Q
    I = Pm.copy(); I[2] *= -1
    s1 = np.linalg.norm(weop(canon, I, wts)[:3, 0])
    s2 = np.linalg.norm(weop(canon, unproject(s1), wts)[:3, 0])
    return weop(canon, unproject(s1*s2), wts)       # = facial transformation matrix
```
