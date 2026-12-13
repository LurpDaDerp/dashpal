# WE2 to XIAO link protocol (dp_link), version 1

This document describes the bytes that pass between the vision board (Grove Vision AI V2, HX6538, called WE2) and the XIAO ESP32-S3. The contract is `docs/rewrite/ARCHITECTURE.md` section 6; this file adds the byte offsets and the details the contract leaves open. The C codec is `firmware/common/dp_link/` and its Python twin is `dms/dp_link.py`. `tests/test_dp_link.py` checks that the tables below match the code.

The device is not assembled. Nothing here has run on the boards. Every rate and time below is a calculation, not a measurement.

## 1. Physical link

- WE2 UART1: PB6 receives from XIAO D6 (GPIO43), PB7 sends to XIAO D7 (GPIO44).
- 921600 baud, 8 data bits, no parity, 1 stop bit, no flow control. That is 92,160 bytes per second at most in each direction (calculated).
- XIAO GPIO43 is also the ESP32-S3 ROM console. At every XIAO reset the ROM prints boot text at 115200 baud on this line. The WE2 sees it as garbage bytes and must skip it (section 4).

## 2. Packet layout

The contract calls this unit a "frame". The code calls it a "packet" so it is not confused with the FRAME message.

| Offset | Size | Field | Meaning |
|---|---|---|---|
| 0 | 2 | sync | always `A5 5A` |
| 2 | 1 | ver | link version, always 1 |
| 3 | 1 | type | message type (section 5) |
| 4 | 1 | seq | sender's packet counter, 0 to 255, then wraps to 0 |
| 5 | 2 | len | payload length in bytes, little-endian, 0 to 1024 |
| 7 | len | payload | the message |
| 7 + len | 2 | crc | CRC-16/CCITT-FALSE over bytes 2 to 6 + len (ver to the end of the payload), little-endian |

- A packet is 9 bytes plus the payload, so 9 to 1033 bytes.
- All numbers are little-endian. Floats are IEEE-754 32-bit. There is no padding: every field starts right after the one before it.
- An invalid float value is sent as a quiet NaN. Senders must not send signalling NaNs: some hosts, Python among them, turn them into quiet NaNs.
- Each side keeps its own `seq` counter and adds 1 for every packet it sends.

## 3. CRC

CRC-16/CCITT-FALSE: polynomial 0x1021, start value 0xFFFF, no bit reflection, no final XOR. Known answers (checked by the tests in C and Python, and against Python's `binascii.crc_hqx`, an independent implementation):

| Input | CRC |
|---|---|
| empty | 0xFFFF |
| `A` | 0xB915 |
| `123456789` | 0x29B1 |
| one zero byte | 0xE1F0 |
| bytes 0 to 255 | 0x3FBD |

## 4. How the receiver finds packets

The receiver reads one byte at a time and keeps the bytes of the packet it is collecting (at most 1033).

1. Skip bytes until it sees `A5` followed by `5A`.
2. Read `ver`. If it is not 1, this is an error.
3. Read `len`. If it is over 1024, this is an error.
4. Wait for the payload and the CRC. If the CRC does not match, this is an error.
5. If all checks pass, hand the packet to the caller and start again after its last byte.
6. On any error, start the search again at the byte after the failed `A5`. The bytes already collected are searched again, so a real packet that arrived behind a false sync is still found.

Because of rule 6, one error can uncover more than one packet. In C, call `dp_rx_poll` in a loop after every `dp_rx_push` until it returns 0.

Quiet-line rule (receiver only; it does not change the bytes on the wire): a false sync in garbage can claim up to 1024 bytes. The receiver would then hold back a short packet that follows it until about 1 KB more bytes arrive. That matters for the XIAO-to-WE2 direction, where CONTROL packets are short and rare. So when the line has been quiet for a while (suggested: 2 ms, about 180 byte times at 921600) and bytes are still pending, the receiver calls `dp_rx_idle`. If the candidate at the front is still incomplete, it counts a timeout error and searches the collected bytes again from the byte after the stale `A5`. A candidate that is already complete is left for `dp_rx_poll`, so calling `dp_rx_idle` before `dp_rx_poll` never loses a packet. The tests show that a CONTROL hidden this way comes out after one idle call.

The quiet-line rule needs two more rules, one on each side:

- The sender writes each packet in one piece: one DMA transfer on the WE2, one `uart_write_bytes` call on the XIAO. The line must never be quiet inside a packet for longer than the idle time. A packet that pauses that long is failed by the receiver, and the tests check that it is.
- The receiver measures the quiet time from the last byte that really arrived on the wire. On the WE2 that is the UART DMA idle-line event. On the XIAO it is the ESP-IDF UART driver's receive timeout (`UART_RX_TOUT`). Do not use gaps in task scheduling or in FIFO delivery as the quiet time: a task that runs late would see a "quiet" line in the middle of a packet that is still arriving, and fail it.

Rules for the code that uses the decoder:

- Use each decoder from one context only. `dp_rx_push`, `dp_rx_poll`, `dp_rx_idle` and `dp_rx_reset` share one buffer, and `dp_rx_push` can move it. Call them all from the same task, for example the task that drains the UART driver. Do not call `dp_rx_push` from a UART interrupt while a task polls. The decoder has no locks.
- A returned packet points into the decoder's buffer. It stays valid until the next call on that decoder, and that call also wipes it. Copy what you need first.
- The decoder keeps no aiming-picture bytes. Every byte it is done with is overwritten with zeros: a returned packet at the next call, a skipped byte at once. `dp_rx_reset` wipes the whole buffer. At every view stop the XIAO calls `dp_rx_reset` and `dp_view_rx_reset` after the last VIEW packet, so a half-received chunk is wiped too. The WE2 wipes its JPEG buffer and the packet buffer it gave to `dp_view_encode_chunk` with `dp_wipe` when VIEW_STOP arrives (ARCHITECTURE.md section 8: picture buffers are wiped at every stop).

The receiver keeps counters: packets accepted, `ver` errors, `len` errors, CRC errors, timeouts, and bytes skipped. A version mismatch between the boards shows up as a growing `ver` error count with no packets.

## 5. Messages

| Type | Name | Direction | When | Payload size |
|---|---|---|---|---|
| 0x01 | HELLO | WE2 to XIAO | at boot, then every 1 s until a CONTROL arrives | 36 |
| 0x02 | FRAME | WE2 to XIAO | every processed camera frame | 171 |
| 0x03 | HEALTH | WE2 to XIAO | once a second | 23 |
| 0x04 | VIEW | WE2 to XIAO | aiming picture chunks, only while requested | 9 to 1008 |
| 0x05 | LOG | WE2 to XIAO | text, rate-limited by the sender | 0 to 1024 |
| 0x06 | ACK | WE2 to XIAO | answer to every CONTROL | 2 |
| 0x81 | CONTROL | XIAO to WE2 | commands | 1, 2 or 25 |

Fixed-size messages must have exactly the size above; a payload of any other size is refused. A packet of an unknown type passes the packet checks and is then refused by the message decoder, so a newer sender cannot crash an older receiver.

### 0x01 HELLO

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 1 | u8 | `fw_major` | WE2 firmware version, major |
| 1 | 1 | u8 | `fw_minor` | minor |
| 2 | 1 | u8 | `fw_patch` | patch |
| 3 | 1 | u8 | `link_ver` | link version, 1 |
| 4 | 8 | u8[8] | `hash_det` | first 8 bytes of the SHA-256 of the face detector model file |
| 12 | 8 | u8[8] | `hash_lm` | the same for the landmark model |
| 20 | 8 | u8[8] | `hash_gaze` | the same for the gaze model |
| 28 | 2 | u16 | `img_w` | camera frame width, pixels |
| 30 | 2 | u16 | `img_h` | camera frame height, pixels |
| 32 | 4 | u32 | `caps` | capability bits, below |

Capability bits: bit 0 gaze model present, bit 1 aiming picture available, bit 2 automatic mount-orientation search, bit 3 accepts SET_LENS, bit 4 aim mode (while VIEW runs the WE2 sends detector-only aiming frames, FRAME bit 12, and the square picture at up to 30 per second; set with bit 1), bit 5 scene motion (every FRAME that is not an aiming frame carries the scene-motion level, FRAME bits 13-15). Other bits are 0.

### 0x02 FRAME

The field order is the contract's. Flag bits say which values are valid; an invalid float is NaN.

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 4 | u32 | `frame_id` | camera frame counter |
| 4 | 8 | u64 | `t_cap_us` | WE2 capture time, microseconds |
| 12 | 2 | u16 | `flags` | validity and state bits, below |
| 14 | 12 | f32[3] | `gaze` | gaze unit vector in the camera frame: x right, y down, z away from the camera |
| 26 | 12 | f32[3] | `ray` | face ray, same frame |
| 38 | 36 | f32[9] | `head_R` | head rotation matrix, row by row |
| 74 | 8 | f32[2] | `lid` | eye openness (EAR), subject's right then left |
| 82 | 4 | f32 | `resid` | landmark fit residual |
| 86 | 4 | f32 | `r_drowsy` | mean EAR used by the drowsiness rules |
| 90 | 4 | f32 | `head_pitch_deg` | head pitch, degrees |
| 94 | 16 | f32[4] | `face_box` | face box x0, y0, x1, y1, pixels |
| 110 | 8 | f32[2] | `eye_px` | midpoint between the eyes, pixels |
| 118 | 4 | f32 | `iod_px` | distance between the eyes, pixels |
| 122 | 12 | f32[3] | `head_ypr_deg` | head yaw, pitch, roll for the aiming score, degrees, against the camera-to-face line of sight (FRAME conventions) |
| 134 | 16 | f32[4] | `lm_box` | box around the 478 landmarks, as a share of the frame size |
| 150 | 4 | f32 | `mar` | mouth aspect ratio |
| 154 | 4 | f32 | `presence` | landmark model face presence score |
| 158 | 4 | f32 | `det_score` | face detector score |
| 162 | 1 | u8 | `face_luma` | mean brightness of the face, 0 to 255 |
| 163 | 1 | u8 | `scene_luma` | mean brightness of the frame, 0 to 255 |
| 164 | 1 | u8 | `orient_k` | mount orientation in quarter turns, 0 to 3 (the virtual camera of `gaze`, `ray` and `head_R`; a change invalidates the engine's attentive centre) |
| 165 | 2 | u16 | `img_w` | frame width, pixels |
| 167 | 2 | u16 | `img_h` | frame height, pixels |
| 169 | 2 | u16 | `proc_ms` | time to process this frame, milliseconds |

FRAME flag bits:

| Bit | Meaning |
|---|---|
| 0 | face found |
| 1 | gaze valid |
| 2 | head_R valid |
| 3 | right eye readable |
| 4 | left eye readable |
| 5 | lid values valid |
| 6 | r_drowsy valid |
| 7 | head_pitch valid |
| 8 | the face detector ran on this frame |
| 9 | infrared scene |
| 10 | the gaze stage decided this frame: set on every face frame except one its rate skipped (the gaze model ran, or the gaze was judged unreadable: stage off, rule a or b failed, no camera-to-face ray, or the face is clipped by the frame edge, "Clipped face" below) |
| 11 | mirrored picture: the measurements are in the picture as the sensor gives it (FRAME conventions) |
| 12 | aiming frame: sent while VIEW runs, from the face detector alone ("Aiming frames" below) |
| 13-14 | scene-motion level 0-3 of this frame against the last one, measured on the picture outside the driver (0 none, 3 strong); read only with bit 15. Definition below the table |
| 15 | the scene-motion level is valid (HELLO capability bit 5). Clear on the first frame after a start, a pause, an orientation change, a tracker reset or an aiming stream; when the last frame is more than 250 ms old; while the driver is not located (no face ROI on this frame and none in the last 3 s); when fewer than 8 cells remain outside the driver; and on every aiming frame |

Scene-motion level (bits 13-15; `firmware/we2/app/dashpal_vision/dpv_motion.h`, values in `dpv_config.h` `DPV_MOT_*`). The WE2 reads the Y plane at every 8th pixel of every 8th sensor row (80 x 60 samples at 640 x 480; the same read gives `scene_luma`) and keeps the samples of the last frame. For each sample d = this frame - last frame (saturated at +-127).

1. Driver mask, from the face ROI of this frame (the last ROI for up to 3 s if this frame has none; ex, ey are the half-extents of the rotated ROI, upright pixels): a head box 1.5 ex either side of the ROI centre from 1.2 ey above the centre down to the ROI's bottom edge, and a body box 2.5 ex either side from the ROI's bottom edge to the bottom of the picture, both mapped to sensor coordinates for `orient_k`. Samples inside are left out.
2. Per sensor row, the median of the row's remaining differences is subtracted (exposure and gain steps, mains-light banding); a row with fewer than 8 remaining samples uses the row above's median. Residual r = |d - median|.
3. Noise n = the lower quartile of the residuals of samples valued 6 to 249, interpolated inside its 1-DN histogram bin (1/16 DN units). Threshold t = round(n x 104 / 16) DN, clamped to 6 .. 48 (about 2 standard deviations of the frame-to-frame noise).
4. Cells of 10 x 10 samples (80 x 80 pixels; 8 x 6 cells). A cell with fewer than 30 remaining samples does not count; a counted cell is active when at least 15 % of its remaining samples have r > t.
5. Level = 0 with 0-1 active cells, 1 with 2-3, 2 with 4-7, 3 with 8 or more.

The XIAO's use (BLE side): the car counts as moving when at least half of the valid levels of the last 3 s are 1 or more and there are at least 12 of them; that state is held for 30 s.

Bits 10 and 1 together: bit 10 clear and bit 1 clear on a face frame is a frame the gaze rate skipped (the engine may reuse the previous gaze for up to 0.25 s); bit 10 set and bit 1 clear is an unreadable gaze (the engine falls to the head channel); bit 1 set is a valid gaze.

Clipped face. The WE2 does not run the eye network and the gaze stage on a face that the frame edge cuts off beyond the point where their output is accurate (`firmware/we2/app/dashpal_vision/dpv_clip.h`; cut-offs from `docs/CLIP_BENCH.md`, constants `DPV_CLIP_*` in `dpv_config.h`). It decides on every tracked face frame from the face mesh's own points, before the eye network:

- Overhang per side, in box sizes: with the box of the 468 mesh points normalised to the frame (x0, y0, x1, y1; the same box as `face_box` / (`img_w`, `img_h`), and the same overhang as `lm_box` gives), w = x1 - x0, h = y1 - y0: left = -x0 / w, right = (x1 - 1) / w, top = -y0 / h, bottom = (y1 - 1) / h. A value of 0 or less means that side is inside.
- Cut-offs (an output is withheld while any side is above its value; corners count through their left / right side):

| output | left / right | top | bottom |
|---|---|---|---|
| gaze (and both eyes readable) | 0.06 | 0.25 | 0.35 |
| lids (and r_drowsy) | 0.06 | 0.25 | 0.50 |
| head pose (only with the head gate on, below) | 0.125 | 0.25 | 0.30 |

- Hysteresis: a withheld output comes back only when every side is at least 0.02 below its cut-off.
- Mesh collapse (withholds gaze): when the face mesh pulls itself inside the frame its box shrinks. With the box within 0.10 box sizes of an edge, a box size sqrt(w h) below 0.85 times the size held from this track's frames with every side at or below 0.02 (an exponential mean, weight 1/8, armed after 3 such frames) withholds gaze until the ratio is back at 0.87 or the box leaves the edge.
- One iris out (withholds gaze and lids): all 16 contour points of one eye (lids and corners) outside the frame. A closed eye keeps its points inside the frame, so a closure is never withheld.
- The state (hysteresis, held size) starts afresh with every new track, on a frame without a tracked face and on a tracker reset.

A frame with gaze withheld has bit 0 set, **bit 10 set and bits 1, 3 and 4 clear**, `gaze` NaN: "gaze decided: none on this frame", not a rate skip, so the engine does not reuse the previous gaze and falls to the head channel. When lids are also withheld (always so on the left, right and top, and with one iris out), the eye network does not run either; `ray`, `eye_px`, `iod_px`, `head_R`, `head_ypr_deg` and `lm_box` are then measured on the face mesh's own eye corners instead of the eye network's (a sub-pixel to pixel difference). A frame with lids withheld has bits 5 and 6 clear and `lid`, `r_drowsy` NaN (the drowsiness rules get no sample). With the head gate on, a frame with head pose withheld has bits 2 and 7 clear and `head_R`, `head_pitch_deg` NaN; `head_ypr_deg` (the aiming score's angles) stays. The head gate is off in the shipped build (`DPV_CLIP_HEAD_GATE 0`): the engine takes a face frame with neither gaze nor `head_R` for a lost face, and the aim watch would stop observing the clipped face it should report. `face_box`, `lm_box`, `iod_px`, `eye_px`, `presence`, `det_score`, `mar`, the lumas and bits 8-15 are sent on every face frame, clipped or not, so the XIAO computes the same overhang for the re-aim severity. Every 10 s statistics window in which the gate acted adds a LOG line `clip g=<frames with gaze withheld> l=<lids withheld> h=<past the head cut-off> e=<eye network not run> shrink=<collapse frames since boot> iris=<one-iris frames since boot> hg=<head gate> on=<gate>` after the timing line. The shipped production image has the gate; the WE2 console twins are built without it unless asked (`DPV_CLIP_GATE`, ITCM room).

The WE2 sends no FRAME for a frame on which the detector's or the landmark model's Invoke failed: that frame has no measurement, and a FRAME with flags 0 would read as an absent driver. HEALTH bit 18 reports a run of them.

A FRAME packet is 180 bytes. At 15 frames per second that is 2,700 bytes per second, about 3 % of the link (calculated).

Aiming frames (bit 12). While VIEW runs, the WE2 runs only the face detector on each frame (no landmark model, eye network, gaze stage, mesh fit or tracker) and sends one FRAME with bit 12 per frame:

- Bits: 12, 8 when the detector ran at the frame's `orient_k`, 0 when its best detection scores at least the detector threshold (0.5), 9 and 11 as on other frames. Bits 1 to 7 and 10 are clear.
- `face_box`: the detector box in pixels; `lm_box`: the same box divided by `img_w` and `img_h` (not the landmark box).
- `eye_px`: the midpoint of the detector's two eye keypoints. `iod_px`: the keypoint distance x 1.43 (an estimate of the outer-eye-corner distance, which the aiming score's size limits are set on, from the pupil distance).
- `head_ypr_deg`: yaw and pitch NaN; roll = atan2(dy, dx) of the eye line from the subject's right-eye keypoint to the left-eye keypoint, in degrees, positive when the head tilts clockwise on screen (the convention of the other frames' roll).
- `det_score`, `scene_luma`, `orient_k`, `img_w`, `img_h` and `proc_ms` as on other frames; `face_luma` is the mean luma inside the detector box (from a 16 x 16-pixel grid of the frame); `presence` and every other float are NaN, `lid` NaN.
- `orient_k` in aim mode: `SET_ORIENT` auto is expected at VIEW_START; k is never locked while VIEW runs. The detector never runs more than once per frame: a frame that checks another quarter-turn runs it there instead of at k. The other quarter-turns are tried in rounds of three: first the side the last face at k leaned to (roll 35 degrees or more clockwise: k+1; counter-clockwise: k+3), otherwise the half-turn k+2; then the half-turn (or k+1); then the last one.
  - Roll: an eye-line roll beyond 55 degrees that points to the same quarter-turn (counted modulo 4, so -179 and +179 degrees are one run) for 200 ms (detector misses under 200 ms keep the run) moves k to that quarter-turn, except back to the quarter-turn k last left (the detector misreads the eye keypoints of a head turned far to the side, which can read beyond 55 degrees at two quarter-turns in turn; the probe still turns back to it when the face there reads upright with a clearly higher score).
  - Probe: the detector finds an upside-down face as an upright one and reads a sideways face's roll unreliably, so while a face is seen at k some frames check another quarter-turn. After a frame with a face at k, the next frame checks one; the first 3 checks after VIEW_START or a k change come on every second frame, then one frame in 8. A face there counts only when its roll reads within 35 degrees of upright. It moves k at once when its detector odds s / (1 - s) are at least 2.117 times those of the last face at k (a logit margin of 0.75); that frame's FRAME reports the face at the new k, and its picture, made at the old k, is not sent. At 1.419 times or more (logit 0.35) it is a candidate, and at the end of a round the best candidate moves k. A checking frame that does not report a face sends no FRAME and no picture (its detector ran at another quarter-turn; a FRAME without a face would read as the face gone).
  - Search: with no face at k for 200 ms, every second frame runs the detector at the next other quarter-turn instead. A face there moves k at once to that quarter-turn, turned further by the roll rule's nearest quarter-turn when the face reads beyond 55 degrees. When k moves to the quarter-turn where the face was found, that FRAME reports the face at the new k. Otherwise, and on a miss, the FRAME has no face and bit 8 clear.
  - Lock: at VIEW_STOP or PAUSE, k is locked when a face was seen at it for 1 s in total since VIEW_START or since k last moved (a checking frame that kept k counts when the frame at k before it had the face); otherwise k stays automatic. The tracker starts afresh after the view.

### 0x03 HEALTH

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 1 | i8 | `temp_c` | HX6538 temperature, degrees C |
| 1 | 2 | u16 | `fps_x10` | processed frames per second x 10 |
| 3 | 2 | u16 | `t_det_x10` | detector time, units of 0.1 ms |
| 5 | 2 | u16 | `t_lm_x10` | landmark model time, units of 0.1 ms |
| 7 | 2 | u16 | `t_gaze_x10` | gaze model time, units of 0.1 ms |
| 9 | 4 | u32 | `frames_dropped` | camera frames dropped since boot |
| 13 | 4 | u32 | `err_flags` | error bits, table below |
| 17 | 1 | u8 | `orient_k` | mount orientation in quarter turns, 0 to 3 |
| 18 | 1 | u8 | `orient_locked` | 1 once the orientation is locked |
| 19 | 4 | u32 | `uptime_s` | WE2 uptime, seconds |

### 0x04 VIEW

One chunk of the aiming picture: a greyscale square 128 x 128 JPEG of at most 6,144 bytes. The picture is the centred square (side min(width, height), 480 x 480 from 640 x 480) of the virtual upright image at the frame's `orient_k`. Output pixel (i, j) is the rounded mean ((sum + 8) >> 4) of the 4 x 4 source pixels whose first row and column are s_i = floor(((2 i + 1) side - 3 x 128) / 256) from the square's corner (the box centred on the output pixel's centre), moved inside the image at the edges. It is encoded with the 4X table; when the 4X picture's entropy-coded data (the bytes after the SOS segment) is over 430 bytes, it is encoded again with the 10X table and the 10X picture is sent. A picture over 6,144 bytes is not sent (at 128 x 128 the encoder's 5,120-byte buffer is below that, so this does not happen). The WE2 sends no picture for a frame whose `orient_k` moved during that frame. (A build with `DPV_AIM_SIDE=192` sends 192 x 192 with 3 x 3 means.)

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 2 | u16 | `pic_id` | picture counter |
| 2 | 1 | u8 | `chunk` | chunk number, 0 to nchunks - 1 |
| 3 | 1 | u8 | `nchunks` | number of chunks in this picture, at least 1 |
| 4 | 4 | u32 | `frame_id` | the camera frame whose FRAME message carries the aiming inputs |
| 8 | 1 to 1000 | bytes | `data` | JPEG bytes |

Sender rule: a picture of n bytes is cut into ceil(n / 1000) chunks; chunk i carries bytes 1000 i up to 1000 (i + 1). So a full 6,144-byte picture is 7 chunks.

Receiver rules (the reassembler, `dp_view_rx_t` in C and `ViewReassembler` in Python):

- Chunk 0 starts a picture. A picture that was not finished is dropped.
- Every next chunk must carry the same `pic_id`, `nchunks` and `frame_id` and the next chunk number. Otherwise the picture is dropped.
- The total may not pass 6,144 bytes. A picture that would is dropped.
- The picture is complete after chunk `nchunks - 1`. The caller sends it on and then releases it.
- A dropped or released picture is wiped (overwritten with zeros) at once. A reset wipes the whole buffer; the XIAO resets the reassembler at every view stop.
- A chunk with `nchunks` 0, a chunk number not below `nchunks`, or 0 or more than 1000 data bytes is refused.

The rate is 1 to 30 pictures per second, at most one per camera frame. A picture is a JPEG header (to the end of the SOS segment; its length is fixed by the hardware encoder, estimated at 0.3 to 0.6 KB and not yet measured, the `pic` LOG line reports it) plus entropy-coded data of at most 430 bytes with 4X, or with 10X (estimated 0.2 to 0.4 KB for cabin pictures). Each chunk costs 17 bytes more on the wire. A 1,000-byte picture is 1 chunk, 1,017 bytes on the wire: at 24 pictures per second (one with every frame at the sensor's 41.6 ms frame period) 24,408 bytes per second, about 26 % of the link, and with the aiming FRAMEs (4,320 bytes per second) about 31 %; at 30 per second 30,510 bytes per second, about 38 % with the FRAMEs (calculated). The largest 128 x 128 picture the encoder can produce (4X worst case, 17.5 bytes per 8 x 8 block: 4,480 bytes, 5 chunks, 4,565 bytes on the wire) does not fit 24 per second: pictures that do not fit the WE2's transmit queue are skipped, never sent in part.

### 0x05 LOG

The payload is plain text, 0 to 1024 bytes, with no terminating zero byte. The WE2 limits how often it sends LOG packets.

### 0x06 ACK

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 1 | u8 | `ack_seq` | the `seq` of the CONTROL packet being answered |
| 1 | 1 | u8 | `status` | 0 done, 1 unknown op, 2 bad argument (wrong length or out of range), 3 busy |

### 0x81 CONTROL

Byte 0 is the op. The arguments follow it.

| Op | Name | Payload size | Arguments (offset in the payload: type, meaning) |
|---|---|---|---|
| 1 | RUN | 1 | none |
| 2 | PAUSE | 1 | none; camera and NPU go idle |
| 3 | VIEW_START | 2 | 1: u8 pictures per second, 1 to 30 |
| 4 | VIEW_STOP | 1 | none; the WE2 wipes its picture buffers |
| 5 | SET_ORIENT | 2 | 1: u8 quarter turns 0 to 3, or 255 for automatic |
| 6 | SET_LENS | 25 | 1: f32 fx, 5: f32 fy, 9: f32 cx, 13: f32 cy, 17: f32 k1, 21: f32 k2, for the 640x480 frame |
| 7 | RESET_TRACKER | 1 | none |
| 8 | HELLO_REQ | 1 | none; the WE2 answers with HELLO |

Checks on receipt: an op that is not 1 to 8 gets status 1. A payload of the wrong size for its op gets status 2. A VIEW_START rate of 0 or over 30, a SET_ORIENT value other than 0 to 3 or 255, or a SET_LENS with a NaN or infinite value or with fx or fy not above 0 gets status 2. `dp_control_ack_status` turns the decoder's result into the ACK status.

HEALTH `err_flags` bits (the WE2 application's `DPV_ERR_*`, `firmware/we2/app/dashpal_vision/dpv_core.h`). "State" bits stay set while the condition lasts; "event" bits report something that happened since the previous HEALTH. "Camera path" marks the bits the XIAO counts as a broken camera path (`WE2_CAMERA_ERR_MASK`: STATUS 6 camera error, the engine is not stepped with the FRAMEs, the aim watch's edges are ignored); "holds RESETN" marks those for which the XIAO also holds back its RESETN pulses (`WE2_RESET_HOLD_MASK`: the WE2 retries itself, or a reset cannot help). `tests/test_audit_fw.py` checks both masks against `dpv_core.h`.

| Bit | Kind | Meaning | Camera path | Holds RESETN |
|---|---|---|---|---|
| 0 | state | camera or datapath initialisation failed (also: camera dead after the deliberate watchdog reset) | yes | yes |
| 1 | event | camera stall: running and no frame for 1 s | yes | yes |
| 2 | event | datapath abnormal interrupt or unrequested frame-ready | no | no |
| 3 | state | Ethos-U55 initialisation failed | yes | yes |
| 4 | event | a model Invoke failed | no | no |
| 5 | state | the detector or the landmark model is missing, not as expected, or fails its SHA-256 (then not loaded) | yes | yes |
| 6 | state | a model's SHA-256 differs from the build's (the reason; that model is not loaded) | no (bit 5 or 13 says what it costs) | no |
| 7 | state | the detector or the landmark model does not fit its arena or its shared limit | yes | yes |
| 8 | event | aiming-picture encode failed or timed out | no | no |
| 9 | event | a packet was dropped, transmit queue full | no | no |
| 10 | event | receive ring overflow | no | no |
| 11 | event | the stall watchdog restarted the camera | no | no |
| 12 | state | temperature sensor not readable | no | no |
| 13 | state | gaze stage off (a gaze graph missing, failing its hash, over its arena limit or its I/O not as expected): head-only FRAMEs keep coming | no | no |
| 14 | event | dp_link receive errors or UART line errors | no | no |
| 15 | state | this boot follows the stall watchdog's deliberate reset | no | no |
| 16 | event | the UART receive path had to be armed again | no | no |
| 17 | state | this boot follows a reset while running that was not the deliberate one | no | no |
| 18 | state | NPU fault: 5 frames in a row with a failed detector or landmark Invoke (no FRAMEs for them); a frame whose Invokes succeed clears it | yes | no (no FRAMEs: the RESETN rule may restart the board) |
| 19-31 | | 0 | | |

## 6. Choices this document adds to the contract

The contract fixes the packet layout, the message types, the FRAME and HEALTH fields, and the VIEW header. These details were left open and are set here for version 1. The architecture owner should confirm them.

- HELLO field sizes and order (section 5), and the four capability bits.
- The ACK status codes 0 to 3.
- CONTROL argument sizes: VIEW_START rate and SET_ORIENT value are one byte each.
- LOG is bare text with no level byte.
- Fixed-size messages must have exactly their size (no extra trailing bytes). Any new field needs a new link version.
- The receiver checks `ver` = 1 before reading `len`, and treats any other value as an error. A future version 2 sender will therefore be ignored by a version 1 receiver, apart from the growing `ver` error count.
- Decision needed on version mismatch. Because of the rule above, a WE2 with a different link version looks to the XIAO like a silent camera. Under the liveness rule in ARCHITECTURE.md section 6 (5 s without a FRAME means the XIAO pulses WE2 RESETN), the XIAO would then reset the WE2 every 5 s without end, and the fault would look like a camera fault. The architecture owner must choose one of these: (a) the decoder passes packets of any `ver` up and the application refuses them, or (b) the XIAO firmware treats a growing `err_ver` with no valid packets as its own fault ("link version mismatch"), logs it, reports it, and stops the reset pulses. Proposal: (b), because it keeps the wire rules as they are. Until the owner decides, the codec does not change.
- The quiet-line rule in section 4, and the sender and receiver rules that go with it.

### FRAME conventions (proposed; the architecture owner must confirm)

The contract gives the gaze axes but leaves the others open. The WE2 and XIAO tracks must use the same rules. These proposals follow the WE2 measurement library (`firmware/we2/mpgraph/include/mpgraph.h`), which follows gaze-deploy `DriverMonitor.inputs()`.

- Image frame of the pixel fields: `face_box`, `eye_px`, `iod_px`, `lm_box`, `img_w` and `img_h` are all in the virtual upright image, that is, after the mount rotation `orient_k` is applied (ARCHITECTURE.md section 3). For `orient_k` 1 or 3, `img_w` and `img_h` are the physical frame size swapped. Pixel index i sits at coordinate i (MediaPipe and OpenCV convention). x grows to the right and y grows down.
- `lm_box` is x0, y0, x1, y1 of all 478 landmarks, divided by the virtual upright `img_w` and `img_h`.
- Camera frame of `gaze`, `ray` and `head_R`: the virtual upright camera, with x right, y down and z away from the camera (OpenCV). Gaze and head directions point out of the face, so a driver who looks into the lens has gaze (0, 0, -1). `ray` is the unit ray from the camera to the face, through the pixel midpoint of landmarks 33 and 263.
- `head_R` is gaze-deploy's `matrix_head(mode="ray")` rotation `R_cam`, row-major. Its columns are the head's axes in camera coordinates, so it maps a head-frame vector to the camera frame. The identity means the face looks straight into the lens. The face's forward direction is minus the third column.
- `head_ypr_deg` is yaw, pitch, roll in that order of `Rl = Rn(ray) head_R`, the head rotation against the camera-to-face line of sight (`Rn`: the roll-free rotation that takes `ray` to the optical axis; `mpg_measure.c`, `mpg_euler`, the frame of the old weak-perspective estimator the aiming limits were set with): forward `f = -Rl[:, 2]`, yaw = atan2(f_x, -f_z), positive when the face turns toward image right; pitch = asin(-f_y), positive when the face turns up; roll from the first column, positive when the head tilts clockwise on screen. It is for the aiming score only: the engine's "not frontal enough to read both eyes" test (`drowsy.non_frontal_yaw_deg`) uses the yaw of `head_R` against the optical axis, atan2(-f_x, -f_z) of `f = -head_R[:, 2]`, which is the yaw that limit was measured on (`dms/frame.py` `head_yaw_cam`). NaN without a ray.
- `head_pitch_deg` is gaze-deploy `dms/drowsy.py` `head_pitch_deg` of the MediaPipe face matrix: positive when the face turns up. It is computed in MediaPipe's y-up frame, but the sign meaning (up is positive) is the same as `head_ypr_deg` pitch.
- Eye order: "right" and "left" always mean the subject's own right and left eye. Index 0 of `lid` and flag bit 3 are the subject's right eye (landmark 33 side, image left on an unmirrored image); index 1 and bit 4 are the subject's left eye (landmark 263 side).
- Mirrored picture (bit 11): the WE2 measures in the picture as the sensor gives it and sends it unchanged, so the aiming picture and its AIM record agree. On a mirrored picture every x is flipped and so is every subject side: landmark 33 is then the subject's left eye, `lid[0]` and bit 3 belong to the subject's left eye, `gaze`, `ray` and `head_R` are mirror images. The XIAO's engine brings such a frame back to the conventions above before it uses it (`dms/frame.py` `Frame.unmirrored`, `dms_engine.c` `unmirror`): x of `gaze` and `ray` negated, `head_R` -> M `head_R` M with M = diag(-1, 1, 1), the lids and bits 3 and 4 swapped, `face_box` and `eye_px` x -> `img_w` - 1 - x, `lm_box` x -> (`img_w` - 1) / `img_w` - x, `head_ypr_deg` yaw and roll negated. The gaze model then saw a mirror image of the driver, which is a valid face; un-mirroring its output gives the driver's own gaze.
- Mount quarter-turn (`orient_k`): `gaze`, `ray` and `head_R` are in the virtual upright camera of `orient_k`. When `orient_k` differs from the previous FRAME's, the engine's attentive centre, head centre, outlier guard and distraction timers no longer apply and are learned again (event CALIBRATION_RESET; the drowsiness state and the alert machine are kept). A locked `orient_k` moves on the WE2 only after a face roll beyond 60 degrees held for 30 s (1 s while not locked).

## 7. Known limits, measured on the host

These come from `firmware/host/dp_link/build/dp_link_host fuzz` (see `docs/rewrite/tracks/T3.md` for the commands and full numbers).

- A packet with 1, 2 or 3 flipped bits outside the `len` field is always refused. CRC-16/CCITT-FALSE has a Hamming distance of 4 at these lengths.
- A packet with 4 flipped bits can pass. The fuzzer measured 9 in 200,000 such packets.
- A damaged `len` field or a false sync makes the receiver check a CRC against unrelated bytes. That passes about 1 time in 65,536, as expected for a 16-bit CRC.
- A packet that loses only its last byte, followed at once by another packet, is accepted 1 time in 256. The missing CRC byte is replaced by the next packet's `A5`, which matches 1 time in 256. The accepted payload is the right one, but the next packet loses its first sync byte and is lost. This follows from the packet layout and cannot be fixed in the receiver. In the large fuzz run, 2,131 of 59,666 truncated packets lost only their last byte, and 12 packets were accepted this way (about 8 expected).
- Worst-case CPU: every false sync that claims 1024 bytes costs one CRC over 1029 bytes. The CRC uses a 256-entry table (512 bytes of constant data). A flood with a false header every 7 bytes (26,184 failed CRCs in 2 s of line time) took 0.056 s of host CPU at -O2 (0.158 s before, with a bit-by-bit CRC). On the 240 MHz ESP32-S3 this is estimated at roughly half of one core (an estimate, not measured). Boot noise cannot make such a flood, because it has no `A5` bytes.
