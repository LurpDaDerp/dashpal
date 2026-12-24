# Link between the vision board and the control board

This reference defines the serial protocol, dp_link version 1, between the vision board (called _WE2_ in the code) and the control board (called _XIAO_ in the code). The vision board sends measurements, health reports, and the aiming picture. The control board sends commands.

The C codec is `firmware/common/dp_link/`, and the Python codec is `dms/dp_link.py`. `tests/test_dp_link.py` checks that the tables in this document match both. Rates in this document are calculated, unless the text says otherwise.

## 1. Physical link

| Signal | Vision board | Control board |
|---|---|---|
| Commands | PB6, UART1 receive | D6 (GPIO43), transmit |
| Measurements | PB7, UART1 transmit | D7 (GPIO44), receive |

- The line runs at 921,600 baud, with 8 data bits, no parity, 1 stop bit, and no flow control. It carries at most 92,160 bytes per second in each direction.
- At every reset, the control board's ROM prints boot text at 115,200 baud on GPIO43. The vision board receives this text as garbage and skips it (section 4).

## 2. Packet layout

A packet carries one message.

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
- All numbers are little-endian. Floats are IEEE-754 32-bit. There is no padding between fields.
- An invalid float is a quiet NaN. Don't send signaling NaNs, because some hosts, such as Python, turn them into quiet NaNs.
- Each side has its own `seq` counter, and adds 1 for every packet that it sends.

## 3. CRC

The CRC is CRC-16/CCITT-FALSE: polynomial 0x1021, start value 0xFFFF, no bit reflection, and no final XOR. Use these values to check an implementation:

| Input | CRC |
|---|---|
| empty | 0xFFFF |
| `A` | 0xB915 |
| `123456789` | 0x29B1 |
| one zero byte | 0xE1F0 |
| bytes 0 to 255 | 0x3FBD |

## 4. How the receiver finds packets

The receiver reads one byte at a time, and keeps the bytes of the packet that it is collecting.

1. Skip bytes until `A5` followed by `5A`.
2. Read `ver`. Any value other than 1 is an error.
3. Read `len`. A value over 1024 is an error.
4. Wait for the payload and the CRC. A CRC that doesn't match is an error.
5. If every check passes, give the packet to the caller, and start again after its last byte.
6. On an error, start the search again at the byte after the failed `A5`. The receiver searches the bytes that it already has, so it still finds a real packet behind a false sync.

One error can uncover more than one packet. In C, call `dp_rx_poll` in a loop after every `dp_rx_push`, until it returns 0.

### Quiet-line rule

A false sync in garbage can claim up to 1024 bytes, and hold back a short packet that follows it. To prevent this, call `dp_rx_idle` when the line is quiet for 2 ms, about 180 byte times, and bytes are still pending. If the packet at the front is incomplete, `dp_rx_idle` counts a timeout error and searches the bytes again from the byte after the stale `A5`. It leaves a complete packet for `dp_rx_poll`, so calling it first never loses a packet.

Both sides must also follow these rules:

- **Sender:** write each packet in one piece. The vision board uses one DMA transfer, and the control board uses one `uart_write_bytes` call. The receiver fails a packet that pauses for longer than the quiet time.
- **Receiver:** measure the quiet time from the last byte that arrived on the wire. The vision board uses the UART DMA idle-line event. The control board uses the receive timeout of the ESP-IDF UART driver (`UART_RX_TOUT`). Don't use gaps in task scheduling, because a late task sees a quiet line in the middle of a packet.

### Decoder rules

- Use each decoder from one task only. `dp_rx_push`, `dp_rx_poll`, `dp_rx_idle`, and `dp_rx_reset` share a buffer and have no locks. Don't call `dp_rx_push` from an interrupt while a task polls.
- A packet that the decoder returns points into its buffer, and is valid until the next call on that decoder. Copy what you need first.
- The decoder overwrites every byte with zeros when it is done with it, so it keeps no part of an aiming picture. `dp_rx_reset` clears the whole buffer.
- When the aiming picture stops, the control board calls `dp_rx_reset` and `dp_view_rx_reset`. The vision board clears its JPEG buffer and packet buffer with `dp_wipe`.

The receiver counts accepted packets, `ver` errors, `len` errors, CRC errors, timeouts, and skipped bytes.

## 5. Messages

| Type | Name | Direction | When | Payload size |
|---|---|---|---|---|
| 0x01 | HELLO | Vision board to control board | at boot, then every 1 s until a CONTROL arrives | 36 |
| 0x02 | FRAME | Vision board to control board | every processed camera frame | 171 |
| 0x03 | HEALTH | Vision board to control board | once a second | 23 |
| 0x04 | VIEW | Vision board to control board | aiming picture chunks, only while requested | 9 to 1008 |
| 0x05 | LOG | Vision board to control board | text, rate-limited by the sender | 0 to 1024 |
| 0x06 | ACK | Vision board to control board | answer to every CONTROL | 2 |
| 0x81 | CONTROL | Control board to vision board | commands | 1, 2 or 25 |

A fixed-size message must have exactly this size. The message decoder refuses any other size, and any unknown type.

### 0x01 HELLO

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 1 | u8 | `fw_major` | firmware version, major |
| 1 | 1 | u8 | `fw_minor` | minor |
| 2 | 1 | u8 | `fw_patch` | patch |
| 3 | 1 | u8 | `link_ver` | link version, 1 |
| 4 | 8 | u8[8] | `hash_det` | first 8 bytes of the SHA-256 of the face detector model file |
| 12 | 8 | u8[8] | `hash_lm` | the same for the 256-pixel face mesh |
| 20 | 8 | u8[8] | `hash_gaze` | the same for gaze graph A |
| 28 | 2 | u16 | `img_w` | camera frame width, pixels |
| 30 | 2 | u16 | `img_h` | camera frame height, pixels |
| 32 | 4 | u32 | `caps` | capability bits, below |

`hash_lm` and `hash_gaze` identify the base models also when the vision board runs its production models.

| Capability bit | Meaning |
|---|---|
| 0 | gaze model present |
| 1 | aiming picture available |
| 2 | searches for the mount orientation |
| 3 | accepts SET_LENS |
| 4 | aiming mode: while VIEW runs, the vision board sends [aiming frames](#aiming-frames), and up to 30 square pictures per second |
| 5 | scene motion: every FRAME that isn't an aiming frame carries the [scene-motion level](#scene-motion-level) |

Other bits are 0.

### 0x02 FRAME

Flag bits say which values are valid. An invalid float is NaN.

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 4 | u32 | `frame_id` | camera frame counter |
| 4 | 8 | u64 | `t_cap_us` | Capture time on the vision board's clock, microseconds |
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
| 122 | 12 | f32[3] | `head_ypr_deg` | head yaw, pitch, roll for the aiming score, degrees, against the camera-to-face line of sight (see [FRAME conventions](#frame-conventions)) |
| 134 | 16 | f32[4] | `lm_box` | box around the 478 landmarks, as a share of the frame size |
| 150 | 4 | f32 | `mar` | mouth aspect ratio |
| 154 | 4 | f32 | `presence` | landmark model face presence score |
| 158 | 4 | f32 | `det_score` | face detector score |
| 162 | 1 | u8 | `face_luma` | mean brightness of the face, 0 to 255 |
| 163 | 1 | u8 | `scene_luma` | mean brightness of the frame, 0 to 255 |
| 164 | 1 | u8 | `orient_k` | mount orientation in quarter turns, 0 to 3 (see [FRAME conventions](#frame-conventions)) |
| 165 | 2 | u16 | `img_w` | frame width, pixels |
| 167 | 2 | u16 | `img_h` | frame height, pixels |
| 169 | 2 | u16 | `proc_ms` | time to process this frame, milliseconds |

| Flag bit | Meaning |
|---|---|
| 0 | face found |
| 1 | gaze valid |
| 2 | `head_R` valid |
| 3 | right eye readable |
| 4 | left eye readable |
| 5 | `lid` valid |
| 6 | `r_drowsy` valid |
| 7 | `head_pitch_deg` valid |
| 8 | the face detector ran on this frame |
| 9 | infrared scene |
| 10 | the gaze stage decided this frame |
| 11 | mirrored picture (see [FRAME conventions](#frame-conventions)) |
| 12 | [aiming frame](#aiming-frames) |
| 13-14 | [scene-motion level](#scene-motion-level), 0 to 3. Read it only with bit 15. |
| 15 | scene-motion level valid |

Read bits 1 and 10 of a face frame together:

| Bit 10 | Bit 1 | Meaning |
|---|---|---|
| set | set | The gaze is valid. |
| set | clear | The gaze is unreadable: the gaze stage is off, a validity check failed, there is no face ray, or the frame edge clips the face. The engine uses the head pose. |
| clear | clear | The gaze rate skipped this frame. The engine can reuse the previous gaze for up to 0.25 s. |

The vision board sends no FRAME when the detector or the face mesh fails to run, because a FRAME without a face means that the driver is absent. HEALTH bit 18 reports a run of such failures.

A FRAME packet is 180 bytes. At 15 frames per second, FRAMEs use about 3% of the link.

### Scene-motion level

The scene-motion level says how much the picture outside the driver changed since the last frame, from 0 (none) to 3 (strong). The code is `firmware/we2/app/dashpal_vision/dpv_motion.h`, and the values are `DPV_MOT_*` in `dpv_config.h`.

The vision board reads the gray picture at every 8th pixel of every 8th row, which gives 80 x 60 samples. It subtracts the samples of the last frame, and limits each difference to between -127 and 127. It then does these steps:

1. **Leave out the driver.** The mask comes from this frame's face region, or from the last one for up to 3 s. With `ex` and `ey` as half the region's width and height, the head box reaches 1.5 `ex` to each side, from 1.2 `ey` above the center to the bottom of the region. The body box reaches 2.5 `ex` to each side, from the bottom of the region to the bottom of the picture. Both boxes follow `orient_k`.
2. **Remove brightness steps.** Subtract the median of each row's remaining differences. A row with fewer than 8 samples uses the median of the row above. The absolute result is the residual.
3. **Set the threshold.** The noise is the lower quartile of the residuals of samples with values from 6 to 249, in units of 1/16. The threshold is `round(noise x 104 / 16)`, limited to between 6 and 48.
4. **Count the active cells.** The picture has 8 x 6 cells of 10 x 10 samples. A cell counts when it has at least 30 samples left. It is active when at least 15% of them are above the threshold.
5. **Set the level:** 0 for 0 or 1 active cells, 1 for 2 or 3, 2 for 4 to 7, and 3 for 8 or more.

Bit 15 is clear in these cases:

- On the first frame after a start, a pause, an orientation change, a tracker reset, or an aiming picture
- When the last frame is more than 250 ms old
- When there was no face region in the last 3 s
- When fewer than 8 cells count
- On every aiming frame

On the control board, the car counts as moving when at least half of the valid levels of the last 3 s are 1 or more, and there are at least 12 of them. This state lasts for 30 s.

### Clipped face

When the frame edge cuts off part of the face, the vision board withholds the values that become unreliable. The code is `firmware/we2/app/dashpal_vision/dpv_clip.h`, and the values are `DPV_CLIP_*` in `dpv_config.h`. [`CLIP_BENCH.md`](CLIP_BENCH.md) has the measurements behind them.

The vision board decides on every tracked face frame, before it runs the eye model. It uses the box around the first 468 points of the face mesh, with sides `x0`, `y0`, `x1`, and `y1` from 0 to 1. The overhang of each side is in box widths or heights:

```
w = x1 - x0,  h = y1 - y0
left = -x0 / w,  right = (x1 - 1) / w,  top = -y0 / h,  bottom = (y1 - 1) / h
```

An overhang of 0 or less means that the side is inside the frame. The vision board withholds a value while any side is above its limit:

| Value | Left or right | Top | Bottom |
|---|---|---|---|
| Gaze, and both eyes readable | 0.06 | 0.25 | 0.35 |
| `lid` and `r_drowsy` | 0.06 | 0.25 | 0.50 |
| Head pose, only with `DPV_CLIP_HEAD_GATE` 1 | 0.125 | 0.25 | 0.30 |

Three more rules apply:

- **Return:** a value comes back when every side is at least 0.02 below its limit.
- **Shrunken mesh:** the vision board withholds the gaze when a box within 0.10 box sizes of an edge has a size, `sqrt(w h)`, below 0.85 of the held size. The gaze comes back when the size reaches 0.87, or when the box leaves the edge. The held size is an exponential mean, with weight 1/8, over the frames with every side at or below 0.02. The rule starts after 3 such frames.
- **Eye outside the frame:** the vision board withholds the gaze and the lids when all 16 contour points of one eye are outside the frame. The points of a closed eye stay inside, so this rule never hides a closure.

These states start again with every new track, on a frame without a tracked face, and on a tracker reset.

The FRAME then has these flags:

| Withheld | Flags | Values |
|---|---|---|
| Gaze | Bits 0 and 10 set. Bits 1, 3, and 4 clear. | `gaze` is NaN |
| Lids | Bits 5 and 6 clear | `lid` and `r_drowsy` are NaN |
| Head pose | Bits 2 and 7 clear | `head_R` and `head_pitch_deg` are NaN. `head_ypr_deg` stays. |

When both the gaze and the lids are withheld, the eye model doesn't run. The vision board then measures `ray`, `eye_px`, `iod_px`, `head_R`, `head_ypr_deg`, and `lm_box` on the face mesh's own eye corners. The other fields and bits 8 to 15 don't change, so the control board can calculate the same overhang from `lm_box`.

The head pose gate is off in the production image, because the engine treats a face frame with neither gaze nor `head_R` as a lost face. The aim watch would then ignore the clipped face that it must report. The console builds leave out the whole gate by default.

### Aiming frames

While VIEW runs, the vision board runs only the face detector on each frame, and sends one FRAME with bit 12.

| Field | Value in an aiming frame |
|---|---|
| Flags | Bit 12, and bit 8 when the detector ran at the frame's `orient_k`. Bit 0 when the best detection scores 0.5 or more. Bits 9 and 11 as on other frames. Bits 1 to 7 and 10 are clear. |
| `face_box` | The detector box in pixels |
| `lm_box` | The same box divided by `img_w` and `img_h` |
| `eye_px` | The midpoint of the detector's two eye points |
| `iod_px` | The distance between those points x 1.43, an estimate of the distance between the outer eye corners |
| `head_ypr_deg` | Yaw and pitch are NaN. Roll is the angle of the eye line, positive when the head tilts clockwise on the screen. |
| `face_luma` | The mean brightness inside the detector box |
| `det_score`, `scene_luma`, `orient_k`, `img_w`, `img_h`, `proc_ms` | As on other frames |
| Other floats | NaN |

#### Orientation while aiming

The control board sends SET_ORIENT automatic at VIEW_START. The vision board doesn't lock the orientation while VIEW runs. The detector runs at most once per frame, so a frame that checks another quarter turn doesn't check the current one, _k_. Four rules move or lock _k_:

- **Roll:** _k_ moves to a quarter turn when the eye line points to it, beyond 55 degrees, for 200 ms. Detector misses shorter than 200 ms don't end this time. The rule never moves _k_ back to the quarter turn that it left last.
- **Check:** while the detector sees a face at _k_, some frames check another quarter turn. The first 3 checks after VIEW_START or a change of _k_ come on every second frame, and later checks on one frame in 8.
  - A face there counts only when its roll is within 35 degrees of upright.
  - The vision board compares the detector odds, `s / (1 - s)`, with those of the last face at _k_. At 2.117 times or more, _k_ moves at once. That FRAME reports the face at the new _k_, and its picture isn't sent. At 1.419 times or more, the quarter turn is a candidate, and the best candidate moves _k_ at the end of a round of three checks.
  - A checking frame that doesn't report a face sends no FRAME and no picture.
- **Search:** after 200 ms with no face at _k_, every second frame checks the next quarter turn. A face there moves _k_ at once, turned further by the roll rule when the face reads beyond 55 degrees. If _k_ becomes the quarter turn where the detector found the face, that FRAME reports the face. Otherwise the FRAME has no face, and bit 8 is clear.
- **Lock:** at VIEW_STOP or PAUSE, the vision board locks _k_ if it saw a face there for 1 s in total since VIEW_START or the last move. Otherwise the orientation stays automatic. The tracker starts again after the picture stops.

A round of checks starts with the side that the last face leaned to: _k_ + 1 for a roll of 35 degrees or more clockwise, and _k_ + 3 for counterclockwise. Without such a roll, it starts with the half turn, _k_ + 2. The next check is the half turn, or _k_ + 1 if the round started with the half turn. The remaining quarter turn is last.

### 0x03 HEALTH

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 1 | i8 | `temp_c` | vision board chip temperature, degrees C |
| 1 | 2 | u16 | `fps_x10` | processed frames per second x 10 |
| 3 | 2 | u16 | `t_det_x10` | detector time, units of 0.1 ms |
| 5 | 2 | u16 | `t_lm_x10` | face mesh time, units of 0.1 ms |
| 7 | 2 | u16 | `t_gaze_x10` | gaze model time, units of 0.1 ms |
| 9 | 4 | u32 | `frames_dropped` | camera frames dropped since boot |
| 13 | 4 | u32 | `err_flags` | error bits, table below |
| 17 | 1 | u8 | `orient_k` | mount orientation in quarter turns, 0 to 3 |
| 18 | 1 | u8 | `orient_locked` | 1 once the orientation is locked |
| 19 | 4 | u32 | `uptime_s` | uptime, seconds |

#### Error bits

The names of these bits are `DPV_ERR_*` in `firmware/we2/app/dashpal_vision/dpv_core.h`. A _state_ bit stays set while the condition lasts. An _event_ bit reports something that happened since the previous HEALTH.

- **Camera path** marks the bits that the control board treats as a camera error (`WE2_CAMERA_ERR_MASK`). It reports STATUS 6 to the phone, and doesn't pass the FRAMEs to the engine.
- **Holds RESETN** marks the bits that also stop the control board's reset pulses (`WE2_RESET_HOLD_MASK`), because the vision board retries by itself or a reset can't help.

`tests/test_audit_fw.py` checks both masks.

| Bit | Kind | Meaning | Camera path | Holds RESETN |
|---|---|---|---|---|
| 0 | state | camera or datapath start failed (also: camera dead after the deliberate watchdog reset) | yes | yes |
| 1 | event | camera stall: running and no frame for 1 s | yes | yes |
| 2 | event | datapath abnormal interrupt or unrequested frame-ready | no | no |
| 3 | state | NPU start failed | yes | yes |
| 4 | event | a model Invoke failed | no | no |
| 5 | state | the detector or the landmark model is missing, not as expected, or fails its SHA-256 (then not loaded) | yes | yes |
| 6 | state | a model's SHA-256 differs from the build's (the reason; that model is not loaded) | no (bit 5 or 13 says what it costs) | no |
| 7 | state | the detector or the landmark model does not fit its arena or its shared limit | yes | yes |
| 8 | event | aiming-picture encode failed or timed out | no | no |
| 9 | event | a packet was dropped, transmit queue full | no | no |
| 10 | event | receive ring overflow | no | no |
| 11 | event | the stall watchdog restarted the camera | no | no |
| 12 | state | temperature sensor not readable | no | no |
| 13 | state | gaze stage off (a gaze graph is missing, fails its hash, or doesn't fit): the FRAMEs carry the head pose only | no | no |
| 14 | event | dp_link receive errors or UART line errors | no | no |
| 15 | state | this boot follows the stall watchdog's deliberate reset | no | no |
| 16 | event | the UART receive path had to be armed again | no | no |
| 17 | state | this boot follows a reset while running that was not the deliberate one | no | no |
| 18 | state | NPU fault: 5 frames in a row with a failed detector or landmark Invoke (no FRAMEs for them); a frame whose Invokes succeed clears it | yes | no (no FRAMEs: the RESETN rule may restart the board) |
| 19-31 | | 0 | | |

### 0x04 VIEW

A VIEW message is one chunk of the aiming picture. The picture is a gray 128 x 128 JPEG of at most 6,144 bytes.

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 2 | u16 | `pic_id` | picture counter |
| 2 | 1 | u8 | `chunk` | chunk number, 0 to nchunks - 1 |
| 3 | 1 | u8 | `nchunks` | number of chunks in this picture, at least 1 |
| 4 | 4 | u32 | `frame_id` | the camera frame whose FRAME message carries the aiming inputs |
| 8 | 1 to 1000 | bytes | `data` | JPEG bytes |

The vision board makes the picture like this:

1. It takes the centered square of the upright image at the frame's `orient_k`: 480 x 480 pixels of a 640 x 480 frame.
2. Output pixel (i, j) is the rounded mean, `(sum + 8) >> 4`, of 4 x 4 source pixels. The first row and column are `floor(((2 i + 1) side - 3 x 128) / 256)`, measured from the square's corner and limited to the image.
3. It encodes the picture with the 4X table. If the data after the JPEG header is over 430 bytes, it encodes the picture again with the coarser 10X table.

The vision board sends no picture for a frame in which `orient_k` changed. A build with `DPV_AIM_SIDE=192` sends 192 x 192 pictures from 3 x 3 means.

**Sender:** cut a picture of n bytes into `ceil(n / 1000)` chunks. Chunk i carries bytes 1000 i up to 1000 (i + 1). A 6,144-byte picture has 7 chunks.

**Receiver** (`dp_view_rx_t` in C, and `ViewReassembler` in Python):

- Chunk 0 starts a picture, and drops an unfinished one.
- Every next chunk must have the same `pic_id`, `nchunks`, and `frame_id`, and the next chunk number. Otherwise the receiver drops the picture.
- The receiver drops a picture that grows over 6,144 bytes.
- The picture is complete after chunk `nchunks - 1`. The caller sends it on and then releases it.
- The receiver overwrites a dropped or released picture with zeros at once. A reset clears the whole buffer.
- The receiver refuses a chunk with `nchunks` 0, a chunk number that isn't below `nchunks`, no data, or more than 1000 data bytes.

The rate is 1 to 30 pictures per second, with at most one picture per camera frame. Each chunk adds 17 bytes on the wire. These rates are for 1,000-byte pictures:

| Pictures per second | Pictures | Pictures and aiming frames |
|---|---|---|
| 24 | 24,408 bytes per second, 26% of the link | 31% |
| 30 | 30,510 bytes per second, 33% of the link | 39% |

If a picture doesn't fit the vision board's transmit queue, the vision board skips it. It never sends part of a picture. The largest 128 x 128 picture that the encoder can make is 4,480 bytes, or 5 chunks. The length of the JPEG header is fixed by the encoder. The `pic` log line reports it.

### 0x05 LOG

The payload is plain text, 0 to 1024 bytes, with no zero byte at the end. The vision board limits how often it sends LOG messages.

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
| 4 | VIEW_STOP | 1 | none; the vision board wipes its picture buffers |
| 5 | SET_ORIENT | 2 | 1: u8 quarter turns 0 to 3, or 255 for automatic |
| 6 | SET_LENS | 25 | 1: f32 fx, 5: f32 fy, 9: f32 cx, 13: f32 cy, 17: f32 k1, 21: f32 k2, for the 640x480 frame |
| 7 | RESET_TRACKER | 1 | none |
| 8 | HELLO_REQ | 1 | none; the vision board answers with HELLO |

The vision board answers a CONTROL that it can't do with one of these statuses. `dp_control_ack_status` in the codec gives the status.

| Status | Cause |
|---|---|
| 1 | The op isn't 1 to 8. |
| 2 | The payload has the wrong size for its op. |
| 2 | The VIEW_START rate is 0 or over 30. |
| 2 | The SET_ORIENT value isn't 0 to 3 or 255. |
| 2 | SET_LENS has a NaN or infinite value, or `fx` or `fy` isn't above 0. |

## 6. Link versions, resets, and FRAME conventions

A new or changed field needs a new link version, because fixed-size messages have no room for extra bytes. The receiver checks `ver` before it reads `len`, so it skips every packet of another version and counts a `ver` error.

The control board reports a version mismatch in either of these cases (`we2_link.h`):

- A HELLO names another link version.
- The decoder counted at least 3 `ver` errors, the last one within 1 s, and no valid packet arrived for 2 s.

During a mismatch, the control board reports a camera error, prints the reason on its console, and stops the reset pulses. The mismatch ends when a valid packet with link version 1 arrives, or after 2 s without a new `ver` error.

### Reset pulses

When no FRAME arrives for 5 s, the control board pulses the vision board's reset line (RESETN). It waits 10, 20, and 40 s before the next pulses, and then 60 s between pulses. It sends no pulse during a version mismatch, or while a HEALTH bit marked "Holds RESETN" is set.

### FRAME conventions

These conventions follow `firmware/we2/mpgraph/include/mpgraph.h`.

- **Pixel fields:** `face_box`, `eye_px`, `iod_px`, `lm_box`, `img_w`, and `img_h` are in the upright image, after the mount rotation `orient_k`. For `orient_k` 1 or 3, `img_w` and `img_h` are the camera's width and height swapped. Pixel index i is at coordinate i. x grows to the right, and y grows down.
- **`lm_box`** is x0, y0, x1, y1 of all 478 landmarks, divided by `img_w` and `img_h`.
- **Camera axes:** `gaze`, `ray`, and `head_R` use the upright camera, with x to the right, y down, and z away from the camera. Gaze and head directions point out of the face, so a driver who looks into the lens has the gaze (0, 0, -1). `ray` is the unit vector from the camera to the midpoint of landmarks 33 and 263.
- **`head_R`** is row-major. Its columns are the head's axes in camera coordinates, so it maps a head vector to the camera frame. The identity means that the face looks straight into the lens. The face's forward direction is minus the third column.
- **`head_ypr_deg`** is yaw, pitch, and roll of `Rl = Rn(ray) head_R`, the head rotation against the line from the camera to the face. `Rn` is the rotation without roll that turns `ray` to the optical axis. With `f = -Rl[:, 2]`:
  - yaw = `atan2(f_x, -f_z)`, positive when the face turns toward the right of the image
  - pitch = `asin(-f_y)`, positive when the face turns up
  - roll comes from the first column, positive when the head tilts clockwise on the screen

  These angles are for the aim score. The engine's `drowsy.non_frontal_yaw_deg` test uses the yaw of `head_R` against the optical axis instead: `atan2(-f_x, -f_z)` with `f = -head_R[:, 2]` (`head_yaw_cam` in `dms/frame.py`). The angles are NaN without a ray.
- **`head_pitch_deg`** is the pitch of MediaPipe's face matrix, positive when the face turns up.
- **Eyes:** right and left are the driver's own right and left. Index 0 of `lid` and flag bit 3 are the right eye (landmark 33). Index 1 and bit 4 are the left eye (landmark 263).
- **Mirrored picture (bit 11):** the vision board measures the picture as the sensor gives it. In a mirrored picture, every x and every side is swapped. Before the engine uses the frame, the control board swaps them back (`Frame.unmirrored` in `dms/frame.py`, `unmirror` in `dms_engine.c`):
  - negates the x of `gaze` and `ray`
  - replaces `head_R` with `M head_R M`, where `M = diag(-1, 1, 1)`
  - swaps the lids and bits 3 and 4
  - changes the x of `face_box` and `eye_px` to `img_w - 1 - x`, and of `lm_box` to `(img_w - 1) / img_w - x`
  - negates the yaw and roll of `head_ypr_deg`
- **Mount orientation (`orient_k`):** when it changes, the engine learns the attentive center again, resets its outlier guard and distraction timers, and logs CALIBRATION_RESET. It keeps the drowsiness state and the alert state. After the vision board locks the orientation, `orient_k` moves only when the face's roll is beyond 60 degrees for 30 s. Before the lock, 1 s is enough.

## 7. Known limits

These results come from the codec's fuzz test on a PC. To repeat it, build `firmware/host/dp_link/` and run `dp_link_host fuzz`.

- **Flipped bits:** the receiver always refuses a packet with 1, 2, or 3 flipped bits outside `len`. A packet with 4 flipped bits can pass: 9 of 200,000 did.
- **Damaged `len` or false sync:** the receiver checks a CRC against unrelated bytes, which passes about 1 time in 65,536.
- **Missing last byte:** if a packet loses only its last byte and another packet follows at once, the receiver accepts it 1 time in 256, because the next packet's `A5` replaces the missing CRC byte. The payload is right, but the next packet is lost.
- **CPU time:** every false sync that claims 1024 bytes costs one CRC over 1029 bytes. A flood of false headers, one every 7 bytes, is estimated to use about half of one control board core. Boot text can't cause this, because it has no `A5` bytes.
