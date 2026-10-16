# DashPal BLE protocol v1

The Bluetooth Low Energy link between the DashPal dashcam (this repository's firmware, XIAO ESP32S3
Sense, NimBLE peripheral) and the RoadWise phone app (central). This file is the authoritative
description. The RoadWise copy (`src/dashcam/PROTOCOL.md`) points here.

- Golden vectors: `tests/ble_vectors.json`. A byte-identical copy lives in RoadWise at
  `src/dashcam/__fixtures__/ble_vectors.json`. Both codecs encode and decode every vector.
- Firmware codec: `firmware/xiao_esp32s3_sense/main/ble_proto.c` (pure C99).
- Firmware link logic: `main/ble_link.c` (pure C99: routing, acknowledgements, event ring,
  pairing window, setup claim, authorization timers). The NimBLE glue is `main/ble_gatt.c`.
- Host simulator: `firmware/host/ble_sim.c` (section 9).

## 1. Why the design looks like this

- **The dashcam sends every alert to its connected phone, and the phone acknowledges each one.**
  While a phone is connected (authorized and synced), the dashcam routes each new alert, tier 1
  to 3, to its primary phone and keeps its buzzer silent while it waits for the phone's answer and
  while the phone plays it.
  The ALERT itself wakes a suspended iOS app; the Android app keeps a foreground service while a
  DashPal is paired. "Connected" never means "the phone can play sound": a BLE link can stay up while
  the app is suspended, and a silent link loss is detected only after the supervision timeout (6 s or
  more on iOS). So the phone must answer each routed alert within `device.ble_ack_ms` (default
  750 ms; a critical alert within `min(ble_ack_ms, 400 ms)`) or the buzzer plays it, a phone whose
  fresh STATE says it cannot play gets nothing routed, and a confirmed alert whose phone sends
  nothing for more than 3 s (1.5 s for a critical) goes to the buzzer.
- **The buzzer is the fallback, never a second speaker.** It plays an alert only when no phone is
  connected, the phone cannot play it, does not answer in time, goes quiet or disconnects, or the
  driver turned on "Also beep on DashPal". Critical alerts follow the same rule, with the shorter
  deadline and quiet time above.
- **The no-face alert sounds only through a live phone.** The dashcam raises it only while the phone
  reports the car moving (STATE `speed_valid` at 10 km/h or more for 3 s with three different readings,
  or for 6 s, until below 10 km/h for 3 s or no speed for 3 s), and it plays it only while a phone is live (the primary link, its last STATE
  within its TTL). With no phone, or one whose STATEs stopped, it is silent on both outputs; a phone
  that is live but cannot play hands it to the buzzer like any other alert.
  Advisories (tier 1, one-shots) stay phone-only while the phone acknowledges them.
- **Events are delivered at least once.** Every engine event gets a per-boot sequence number. The
  dashcam keeps the last 256 in a ring and replays them after a reconnect. The phone persists an
  event before it acknowledges it and de-duplicates on `(dashcam_id, boot_id, seq)`.
- **Every frame is 20 bytes or less**, so the protocol works at the default ATT MTU of 23.
- **Only the phone that made the dashcam beep can pair, and one pairing window admits one phone.**
  Pairing is "Just Works" (the dashcam has no display or keypad), so the dashcam itself decides who
  may bond: the link that wrote `IDENTIFY 0x01` holds the setup claim, a new bond is accepted only
  on that link, and the first accepted bond closes the window. Every accepted bond plays the paired
  chime, so the owner hears it.

## 2. GATT and advertising

Base UUID `d5a1xxxx-7b3e-4c8a-9f21-0c6e5a7d2b10`.

| Item | xxxx | Full UUID | Properties | Access |
|---|---|---|---|---|
| DashPal service | `0001` | `d5a10001-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while the pairing window is closed | |
| Pairing service (no characteristics) | `00f0` | `d5a100f0-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised instead of `0001` while the window is open | |
| `INFO` | `0002` | `d5a10002-7b3e-4c8a-9f21-0c6e5a7d2b10` | read | open |
| `IDENTIFY` | `0003` | `d5a10003-7b3e-4c8a-9f21-0c6e5a7d2b10` | write with response | open. From an authorized link: always accepted. From any other link: accepted only while the pairing window is open and no other link holds the setup claim (or while this link holds it); otherwise ATT error `0x80`. A `0x01` write from a link that is not authorized takes (or restarts) the setup claim |
| `TX` | `0004` | `d5a10004-7b3e-4c8a-9f21-0c6e5a7d2b10` | notify + read | encrypted read and notify (an unencrypted access gets Insufficient Encryption, which makes iOS pair); an encrypted read is refused with ATT error `0x80` unless the link is authorized (a new bond accepted on the link holding the setup claim is authorized at once); subscribing needs encryption only, but frames go to authorized links only |
| `RX` | `0005` | `d5a10005-7b3e-4c8a-9f21-0c6e5a7d2b10` | write + write without response | encrypted write; frames are dropped unless the link is authorized |

Both services sit in the attribute table at all times (the table never changes shape between the
two states). Only the advertised UUID changes. The firmware also serves the Device Information
Service `0x180A` (manufacturer "DashPal", model "DP-1", firmware revision "dms-core x.y"). It is not
advertised. The attribute table is stable across firmware versions; if it ever changes, the
firmware sends Service Changed to bonded peers.

A `TX` read returns the empty value (it exists so that an iOS read can start pairing during setup).

### INFO (read, 14 bytes)

| Byte | Field | Meaning |
|---|---|---|
| 0 | `ver` | INFO layout version, `1` |
| 1 | `proto_min` | lowest protocol version the firmware speaks (`1`) |
| 2 | `proto_max` | highest protocol version the firmware speaks (`1`) |
| 3 | `fw_major` | firmware version, major (`3` for dms-core 3.3) |
| 4 | `fw_minor` | firmware version, minor (`3`) |
| 5-10 | `mac` | the Bluetooth identity address (public), most significant byte first |
| 11 | `peer_bonded` | 1 if this link's peer is in the bond store |
| 12 | `bond_count` | bonds stored (0-4) |
| 13 | `flags` | bit 0: the pairing window is open; bit 1: another link holds the setup claim (a phone is setting this dashcam up) |

- `dashcam_id` (the phone's key for this dashcam) is the lowercase hex of `mac`, 12 characters.
- The advertised name is `DashPal-XXXX`: the last 2 bytes of the same address, uppercase hex.
- A reader accepts 14 bytes or more (it ignores trailing bytes) with `ver = 1`. Anything shorter, or
  another `ver`, is rejected.

### Advertising

- ADV: flags + one complete 128-bit service UUID (`0001`, or `00f0` while the window is open).
- Scan response: complete local name `DashPal-XXXX`.
- Public identity address, no peripheral privacy, all three channels, connectable undirected.
- Interval: 20 ms for the first 30 s after boot, for 30 s after every disconnect, and while the
  pairing window is open; 152.5 ms otherwise; 1022.5 ms while one phone is connected. Advertising
  stops while 2 phones are connected. Default TX power.

### Security

- NimBLE peripheral, at most 2 connections, at most 4 bonds (stored in NVS).
- LE Secure Connections "Just Works": IO capability NoInputNoOutput, bonding, secure connections, no
  MITM, legacy pairing off. Key distribution ENC and ID in both directions (the phone's IRK is
  stored, so its private addresses resolve).
- A link is **authorized** when it is encrypted, bonded, and its peer identity address is in the
  bond store. Only authorized links get frames, alerts or commands.
- **Setup claim.** While the pairing window is open, the first link that is not authorized and
  writes `IDENTIFY 0x01` holds the setup claim. While another link holds it, `IDENTIFY` from any
  other link that is not authorized gets ATT `0x80` and makes no sound. Writing `0x01` again
  restarts the claim. The claim ends when that link disconnects or becomes authorized, when its bond
  is accepted, 180 s after its last `IDENTIFY 0x01`, or whenever the window is opened or explicitly
  closed. A window that times out does not end a claim that is already held.
- **A new bond is accepted only on the link holding the setup claim.** Any other new bond (outside
  the window, with no identify, or on another link) is deleted and the link disconnected.
- **The first accepted bond closes the pairing window**, so one window admits one phone.
- A link that is not authorized is disconnected:
  - if it holds the setup claim, when the claim expires (180 s after its last `IDENTIFY 0x01`).
    When the claim ends because the window is opened again or explicitly closed, the link falls
    under the two rules below, counted from when it connected: after a close it goes at once (if
    it connected more than 2 s before); after a reopen a link that connected inside the window
    stays until 30 s after connecting, and while it does it can write `IDENTIFY 0x01` again and
    take the free claim;
  - otherwise, if it connected while the window was open, 30 s after connecting (time to
    identify), as long as the window stays open;
  - otherwise, 2 s after connecting.
- Repeat pairing (the phone lost its keys) is allowed only on the link holding the setup claim: the
  old bond is deleted and the pairing retried. Otherwise the request is ignored, so the phone fails
  encryption and the app shows "needs pairing again".
- Bond store full: a pairing request from a link without the setup claim is refused before any key
  is exchanged. For the claiming link, the oldest bond whose peer is not connected is deleted first.
- Every accepted bond plays the paired chime and the pairing LED pattern on the dashcam itself, so
  the owner hears any new pairing.
- Just Works authenticates neither side: a relay present during the owner's setup is not detected.
- After encryption the firmware asks for interval 15-30 ms, latency 0, supervision timeout 6 s, and
  MTU 247. It logs what it actually got (`ble` console command).

### Pairing window

- Zero bonds: open for the first 10 minutes after each boot.
- Otherwise it opens for 120 s on: 5 presses of the BOOT button (section 8), 10 presses (after
  every bond is deleted), the `ble pair` console command, or COMMAND 3 from an authorized phone
  ("Add another phone").
- Opening it (again) ends any setup claim.
- It closes when the time is up or at the first accepted bond, whichever comes first.
- While open, the pairing service UUID is advertised. `IDENTIFY` from a link that is not authorized
  is accepted unless another link holds the setup claim, and one new bond is accepted from the link
  holding the claim.

## 3. Framing

- Little-endian. Byte 0 = frame type, byte 1 = protocol version `1`. Fields follow in table order.
- `rsv` bytes are reserved: a sender writes 0 and a receiver ignores them.
- A sender never sends more than 20 bytes.
- A receiver **accepts a frame whose length is at least the v1 length for its type and ignores any
  trailing bytes** (it does not enforce the 20-byte maximum). Everything else is dropped and
  counted, never a crash. A receiver checks, in this order:
  1. length < 2: rejected `short`;
  2. the type is not a known type of this direction (dashcam-to-phone types are `0x01`-`0x08`,
     phone-to-dashcam types `0x81`-`0x86`): rejected `type`;
  3. version byte other than 1: rejected `version`;
  4. length < the type's v1 length: rejected `short`.
- Field validity (for example a COMMAND `op` the firmware does not know) is the receiver's logic,
  not the codec's: such frames are decoded and then ignored and counted.

### 3.1 Dashcam to phone (TX notify)

| Type | Name | Fields after `[type][ver]` | Length |
|---|---|---|---|
| `0x01` | HELLO | `boot_id u32, next_seq u32, oldest_seq u32, uptime_ms u32` | 18 |
| `0x02` | STATUS | `uptime_ms u32, state u8, flags u8, fps_x10 u8, temp_c i8, bond_count u8` | 11 |
| `0x03` | EVENT | `seq u32, t_ms u32, dur_ds u16, ev u8, tier_aud u8, detail u8, value_x10 i16, rsv u8` | 18 |
| `0x04` | ALERT | `alert_id u16, sound u8, tier u8, level u8, mode u8, route u8, rsv u8, uptime_ms u32` | 14 |
| `0x05` | ALERT_STOP | `alert_id u16, reason u8` | 5 |
| `0x06` | ALERT_FALLBACK | `alert_id u16, cause u8` | 5 |
| `0x07` | TIME_ECHO | `req_id u16, uptime_ms u32` | 8 |
| `0x08` | PAIRED | `bond_count u8` | 3 |

- `boot_id`: a random non-zero u32 drawn at every boot (hardware RNG). Never a counter: a merged-image
  flash erases NVS. The phone only compares it for equality.
- `seq`: per-boot event counter from 0. `next_seq` = the seq the next new event will get.
  `oldest_seq` = the oldest seq still in the replay ring (`oldest_seq = next_seq` when the ring is
  empty).
- `uptime_ms`, `t_ms`: dashcam uptime in ms (u32; it wraps after 49.7 days. The phone treats a
  decrease of `uptime_ms` within one boot as a new offset epoch).
- EVENT `t_ms` = uptime when the rule fired. `dur_ds` = how long the condition had lasted, in 0.1 s,
  saturating at 65535. The condition started at `t_ms - dur_ds * 100`.
- EVENT `ev` = the engine event id in the frozen `dms/alerts.py` `EventType` order (append-only):

  | id | event | id | event | id | event |
  |---|---|---|---|---|---|
  | 0 | MICROSLEEP | 11 | MONITORING_LIMITED | 22 | CALIBRATION_RESET |
  | 1 | SLEEP | 12 | GLANCE | 23 | CAMERA_BUMP |
  | 2 | UNRESPONSIVE | 13 | LOOK_BACK | 24 | DRIVER_CHANGE |
  | 3 | LONG_GLANCE | 14 | YAWN | 25 | RECENTRED |
  | 4 | VATS | 15 | HEAD_NOD | 26 | POSTURE_CHANGE |
  | 5 | FACE_LOST | 16 | REPEAT_MICROSLEEP | 27 | ZONE_LEARNED |
  | 6 | FATIGUE_DROWSY | 17 | GAZE_CONCENTRATION | 28 | NUISANCE_TAG |
  | 7 | FATIGUE_SEVERE | 18 | NO_SCANNING | 29 | MONITORING_RESTORED |
  | 8 | FATIGUE_EARLY | 19 | FATIGUE_LEVEL | 30 | PHONE_HANDHELD |
  | 9 | PHONE_PATTERN | 20 | CALIBRATED | 31 | CRITICAL_STAND_DOWN |
  | 10 | REPEATED_DISTRACTION | 21 | CALIBRATION_LOW_CONFIDENCE | | |

  31 CRITICAL_STAND_DOWN is tier 0 (log only, never audible, never scored): a critical alert stopped
  because the face had been gone `alerts.face_gone_stop_s` (30 s) with no known speed >= 10 km/h
  (the driver left the car); `value` = seconds gone, the condition start = when the face went.
  The phone stores an unknown id as `UNKNOWN_<n>` and never scores it.
- EVENT `tier_aud`: bits 0-1 = tier (0 log, 1 advisory, 2 warning, 3 critical), bit 7 = `audible`
  (the engine would sound it; independent of mute, shadow mode and routing).
- EVENT `detail`: 0 none. UNRESPONSIVE: 1 `no_return` (D4, no return after a distraction warning),
  2 `eyes_closed`, 3 `no_return_critical` (F3, no return after a critical alert). MICROSLEEP: 4
  `nod`. CRITICAL_STAND_DOWN: 5 `face_gone`. Any other engine detail text (or one of these texts on
  another event) is sent as 0.
- EVENT `value_x10` = the engine event's `value` x 10, rounded, clamped to the i16 range (NaN = 0).
- STATUS `state`: 0 booting, 1 no_face, 2 calibrating, 3 monitoring, 4 limited, 5 paused (overheat,
  camera preview, bench, HIL replay, camcheck, replay frame), 6 camera_error (runtime camera failure).
- STATUS `flags`: bit 0 muted (mute command or shadow mode), bit 1 pairing window open, bit 2 time
  synced (a TIME_PING arrived this boot), bit 3 calibrated (detection ready), bit 4 primary (this
  link is the dashcam's primary link), bit 5 buzzer active (the buzzer is sounding an alert), bit 6
  live (a blink was detected in the last 60 s). Bit 7 is 0.
- STATUS `fps_x10`: the frame rate x 10 (saturating at 255). `temp_c`: chip temperature, clamped.
- STATUS is sent after every HELLO, on any change of `state` or `flags` (per link: bit 4 differs
  between links), every 500 ms to a link any alert is routed to (a continuous alert or a one-shot
  waiting for its ALERT_ACK or confirmed; a confirmed one-shot for 3 s after its confirm), whatever
  the age of its STATE, and periodically: every 2 s (every 1 s while an alert is active) to links
  whose last STATE arrived less than 10 s ago. Other links get STATUS on change only. The 500-ms
  STATUS wakes a suspended iOS app and ticks an Android app whose timers are paused, so the phone's
  repeats, its playback-failure timers and its STATEs keep going while it plays the alert.
- ALERT `sound` (the same in the tier and the typed sound modes):

  | sound | name | what |
  |---|---|---|
  | 1 | glance | a distraction warning: LONG_GLANCE, VATS (buzzer sounds SOUND_DISTRACTION or SOUND_WARNING) |
  | 2 | drowsy | a drowsiness warning (SOUND_DROWSY, the fatigue warning) |
  | 3 | wake | a critical alert (SOUND_CRITICAL, SOUND_DROWSY_CRITICAL) |
  | 4 | phone | phone use (SOUND_UNSAFE, SOUND_UNSAFE_ONCE, or a chime caused by PHONE_PATTERN / PHONE_HANDHELD) |
  | 5 | chime | any other audible advisory one-shot |
  | 6 | no_face | the no-face alert: the driver's face out of view while the phone reports the car moving (FACE_LOST; buzzer SOUND_NO_FACE, two beeps every 5 s). Continuous, tier 2, silent on both outputs while no phone is live |

  A phone treats a `sound` it does not know as the chime (level 1, every 2.5 s). An app that
  predates sound 6 therefore plays the no-face alert as a continuous chime and, because it is
  continuous, holds other audio ducked and mutes its own event tones for as long as the face is out
  of view. The app and the firmware ship together; there is no capability negotiation.

  Never routed, gated or sent as ALERT: the ready, calibration, boot, button, test, identify and
  paired sounds and the COMMAND 6 test sounds.
- ALERT `tier` 1-3. `level` 0-3 (the critical escalation step, else 0). `mode` 0 one-shot, 1
  continuous. `route` 1 = routed to this phone: it must answer ALERT_ACK within the firmware's
  `device.ble_ack_ms`; 0 = informational: visual and haptic only, never acknowledged, never played
  as sound. `alert_id` counts per boot, wraps, and is never 0.
- **Alert identity.** A change of `tier` or `sound` ends the alert (ALERT_STOP reason 1) and starts a
  new `alert_id`. A `level` change re-sends ALERT with the same id and the same `route`; it needs no
  new acknowledgement.
- ALERT_STOP `reason`: 0 cleared (also: monitoring paused, sleep, overheat), 1 superseded by a new
  alert, 2 muted.
- ALERT_FALLBACK `cause`: 1 no acknowledgement in time, 2 the phone said it cannot play (at any
  time, also after a confirm), 3 the phone was lost (another link became primary, the phone
  disconnected, its fresh STATE dropped `can_play`, a confirmed continuous alert's phone sent
  nothing for more than 3 s, 1.5 s for a critical, or the phone sent COMMAND 7 hello again: its app
  started over and forgot the alert), 4 reserved: the dashcam does not send it; a
  phone that receives it keeps playing.
- PAIRED is the answer to COMMAND 5.

### 3.2 Phone to dashcam (RX write)

| Type | Name | Fields after `[type][ver]` | Length |
|---|---|---|---|
| `0x81` | STATE | `flags u8, ttl_ds u8, speed_cms u16, local_min u16, boot_id u32, ack_seq u32` | 16 |
| `0x82` | ACK | `boot_id u32, ack_seq u32` | 10 |
| `0x83` | ALERT_ACK | `alert_id u16, outcome u8` | 5 |
| `0x84` | TIME_PING | `req_id u16, epoch_ms u64` | 12 |
| `0x85` | RESUME | `boot_id u32, next_seq u32` | 10 |
| `0x86` | COMMAND | `op u8, arg u8` | 4 |

- STATE is the phone's context and its "cannot play" signal. `flags`: bit 0 `can_play`, bit 1
  `buzzer_too` ("Also beep on DashPal"), bit 2 `drive_active`, bit 3 `speed_valid`. `ttl_ds`: how
  long the STATE counts as fresh, in 0.1 s; the phone sends 30 and the dashcam clamps it to 10-50.
  A fresh STATE without `can_play` stops routing to that phone; a stale or missing STATE does not.
  `speed_cms`: GPS speed in cm/s,
  meaningful only with `speed_valid`. `local_min`: local time of day in minutes, 0-1439, or `0xFFFF`
  unknown. `boot_id` + `ack_seq`: cumulative acknowledgement for that boot (every `seq < ack_seq` is
  persisted; 0 = nothing yet). The dashcam ignores an acknowledgement whose `boot_id` is not its
  current one, and uses acknowledgements for diagnostics only (`unacked` in the `ble` status).
  Replay happens only on RESUME (or after a hello, section 5).
- ALERT_ACK `outcome`: 1 playing, 0 cannot (any other value counts as 0). The phone answers every
  `route = 1` ALERT at once with 1 or 0, and sends 0 later if playback fails or is interrupted.
  A new `route = 1` ALERT the phone handles more than 750 ms after its `uptime_ms` (400 ms for tier
  3, the dashcam's default deadlines; the phone's app woke late, past the ACK deadline) gets
  ALERT_ACK(0) and is shown without sound, so a one-shot never sounds on both the phone and the
  buzzer. The phone judges an ALERT late only with a clock offset measured on this connection in the
  last 10 minutes; without one it does not judge it, sends TIME_PINGs at once, and the dashcam's
  deadline and ALERT_FALLBACK decide. A new `route = 1` ALERT that arrives before the phone has a
  clock offset for the dashcam's boot on this connection gets ALERT_ACK(0) and is shown without
  sound.
  The dashcam accepts an ALERT_ACK only from the link the alert was routed to.
- TIME_PING: the phone's epoch ms at sending. The dashcam answers TIME_ECHO (`req_id`, its uptime at
  receipt) and stores `epoch_offset = epoch_ms - uptime_ms` for its own logs (`events.jsonl` `unix`).
  Within a burst (pings less than 2 s apart) it keeps the largest offset, the sample with the
  shortest one-way delay.
- RESUME: the phone's per-boot cursor. If `boot_id` is the current boot and
  `next_seq <= dashcam next_seq`: HELLO + STATUS, then every ring event with `seq >= next_seq`
  (from `oldest_seq` when `next_seq` is below it). Otherwise: HELLO + STATUS, then the whole ring from
  `oldest_seq`.
- COMMAND `op`:

  | op | name | what the dashcam does |
  |---|---|---|
  | 1 | identify | identify melody + LED pattern, ~3 s |
  | 2 | recalibrate | restarts the road-centre calibration |
  | 3 | open pairing window | opens the window for 120 s (until one new phone pairs); ends any setup claim |
  | 4 | forget me | deletes this peer's bond, then disconnects |
  | 5 | pair confirm | plays the paired chime unless the bond chime played in the last 10 s, then sends PAIRED |
  | 6 | test sound | `arg` = ALERT sound 1-5, played on the buzzer (ignored while an alert sounds) |
  | 7 | hello | sends HELLO + STATUS and, if an alert is active, ALERT with `route = 0`; an alert routed to this phone falls back to the buzzer first (cause 3) |

  Unknown `op` values and COMMAND 6 with `arg` outside 1-5 are ignored and counted.
- The `IDENTIFY` characteristic takes 1 byte, `0x01` = identify (other values are ignored, but a
  link that is refused gets ATT `0x80` whatever the value; see section 2).

## 4. Connection sequence (phone)

1. Connect: iOS pending connect by peripheral identifier; Android `connect(id, {autoconnect: true})`,
   re-issued after every disconnect, or a direct connect after a foreground scan.
2. Android `requestMTU(247)`; both platforms `retrieveServices`.
3. **Read INFO** (open). Outside the setup flow: if `peer_bonded = 0`, the phone marks the dashcam
   "needs pairing again", disconnects, stops reconnecting, and never touches an encrypted attribute
   (that would raise an OS pairing dialog, possibly while driving).
4. `startNotification(TX)`, then **COMMAND 7 hello** (always: the CCCDs of bonded peers are restored
   silently, so the subscription alone does not produce HELLO).
5. On HELLO: TIME_PING x3 (100 ms apart); **RESUME after the 3 echoes or 500 ms**, whichever comes
   first; then STATE at least every second while the app is in the foreground, a drive is open, or
   the phone is sounding a DashPal alert (every 450 ms while it sounds a critical one); otherwise
   only when its flags change.
6. TIME_PING x3 again every 10 minutes.

Setup (a new phone, while the window is open): on Android, if the OS still holds a bond for the
dashcam (it was reflashed, wiped by 10 presses, or forgot the phone), remove it **before the
identify**: removing a bond drops the link, and with it the setup claim, so a bond made after it
would be on a new connection without the claim and would be refused. For any dashcam but the paired
one, remove it before connecting. For the paired dashcam, whose bond may still work, connect keeping
it and read INFO: if `peer_bonded = 0`, disconnect, remove it and connect again; otherwise keep it
(the link encrypts with it, `IDENTIFY` from the authorized link is accepted and `createBond` finds
the bond already made), so a setup answered No, failed or cancelled leaves a working pairing as it
was. Then, with INFO read: if `flags` bit 1 is set, another phone is setting the dashcam up: do
not write `IDENTIFY`. Otherwise `IDENTIFY 0x01`; ask the driver whether the dashcam beeps; bond on
**the same connection** within 180 s of the identify; then COMMAND 7, COMMAND 5, PAIRED. If the
connection drops between the identify and the bond, reconnect and write `IDENTIFY 0x01` again
before bonding.

## 5. Dashcam behaviour (`ble_link.c`)

### Links and sync

- A link gets no frames until its first COMMAND 7 hello or RESUME ("synced").
- COMMAND 7: HELLO + STATUS (+ ALERT `route = 0` if an alert is active). A hello on a link that
  already has alerts routed to it means the phone's app started over (a new process, iOS state
  restoration) and forgot them: the continuous alert, confirmed or not, and every one-shot still
  waiting for its ALERT_ACK fall back to the buzzer (ALERT_FALLBACK cause 3) before the STATUS, so
  the STATUS shows the buzzer playing; a one-shot already confirmed stays as it is. Live events are then held
  back for that link until its RESUME arrives. With no RESUME within 2 s the dashcam sends the whole
  ring from `oldest_seq` and then live events.
- RESUME: as in section 3.2, then live events.
- Outgoing frames wait in a per-link queue until NimBLE has taken them ("keep until sent"): a notify
  that fails for lack of buffers is retried with a freshly built buffer, in order. Alerts, STATUS,
  HELLO, TIME_ECHO and PAIRED go before events.
- If a link's event cursor falls behind the ring (more than 256 events waiting), it skips to
  `oldest_seq` and the dashcam sends a HELLO first, so the phone moves its floor past the gap.
- 256 events in the ring (4 KB, PSRAM).

### Primary link, routing target and context

- **Primary link** (at most one) among authorized, synced links, by the first rule that has a
  candidate: (1) links whose STATE is under 10 s old and has `drive_active`; (2) links whose STATE
  is under 10 s old and has `can_play`; in both the current primary if it qualifies, else the one
  whose STATE arrived last; (3) the current primary, for as long as it stays connected, authorized
  and synced; (4) the link heard from last (any valid RX frame). STATUS bit 4 tells each link
  whether it is primary. A primary change while an alert is routed hands that alert to the buzzer
  (cause 3). So a phone in a drive wins, a phone that just said it can play beats a primary gone
  quiet in the background, a phone that just said it cannot play never takes the primary from
  another, and two quiet phones keep the current primary.
- **Routing target** = the primary, unless its last STATE is within its TTL and lacks `can_play`.
  A primary with no STATE yet, or an older one, is the target: the ALERT wakes it and its
  ALERT_ACK decides.
- **Live phone** = the primary with its last STATE within its TTL, whether or not it can play (the
  no-face alert and the engine's `phone_live` input).
- Context for the engine (`ble_link_context`): `speed_kmh` = the primary's last STATE speed if that
  STATE had `speed_valid` and is at most 10 s old; a STATE with `speed_valid = 0` makes it unknown at
  once; no primary = unknown. `local_min` = the last received value (from any authorized link)
  advanced by the elapsed uptime, unknown if never received. `yaw_rate_dps` is always unknown.

### Alert routing

An **episode** runs from the moment a continuous sound starts to the moment no continuous sound is
requested. Inside it the alert may change sound, tier or level.

- Every new alert, tier 1 to 3, continuous or one-shot, with a routing target and the episode not
  fallen back: ALERT `route = 1` to the target. A continuous sound is gated on the buzzer (silent;
  its rhythm keeps running underneath); a one-shot is held back. The acknowledgement deadline is
  armed when NimBLE accepts the ALERT: `ble_ack_ms` later (`min(ble_ack_ms, 400)` for tier 3). If
  NimBLE has not accepted it within that time of the alert's start, that counts as a missed
  deadline too.
  - ALERT_ACK(1): confirmed. The buzzer stays silent for as long as the phone plays it; it never
    joins.
  - **Fallback**: ALERT_ACK(0) at any time, a missed deadline, the routing target changing
    (another primary, a disconnect, a fresh STATE without `can_play`), a hello from the routed link
    (its app started over), or a confirmed continuous
    alert other than sound 6 whose link has sent no valid frame for more than 3 s (1.5 s for tier 3;
    the quiet guard). The gate opens (the buzzer continues in phase), ALERT_FALLBACK goes to every
    synced link, and the episode is fallen back: every later alert in it stays on the buzzer and
    goes out with `route = 0`.
- While the continuous sound is critical, no one-shot sounds on the buzzer, whether the critical is
  gated or not.
- **The no-face alert (sound 6) is phone-only.** It is routed as above while a phone is live: the
  primary link, its last STATE within its TTL (`ttl_ds`), whether or not it can play. A fallback
  while the phone is live (ALERT_ACK(0), a missed deadline, a fresh STATE without `can_play`) hands
  it to the buzzer as usual; the quiet guard does not apply to it. When no phone is live (a disconnect, or the primary's
  STATE older than its TTL) the dashcam ends it with ALERT_STOP(0) to every remaining synced link and
  holds the buzzer silent: no ALERT_FALLBACK, in the same call for a disconnect, within one tick for
  a lapsed TTL. A sound-6 episode that starts with no live phone sends no ALERT and stays silent. When
  a phone is live again while the engine still requests it, a new alert starts with normal routing.
- `buzzer_too` (the routed link's last STATE, whatever its age): the buzzer always plays as well,
  warnings, critical alerts and one-shots alike (a one-shot at once, never again at fallback); ALERT
  is still `route = 1`. It is the only case where both sound.
- No routing target: the buzzer plays at once; ALERT `route = 0` to every synced link.
- Other synced links always get the same ALERT with `route = 0`.
- **One-shots** (advisories): with a routing target, outside a fallen-back episode, the sound is
  held back from the buzzer and sent as ALERT `mode = 0`, `route = 1`. ALERT_ACK(0), a missed
  deadline, the routing target changing or a disconnect before the confirm: the buzzer plays it at
  that moment and ALERT_FALLBACK is sent. After a confirm the dashcam still honours ALERT_ACK(0) for
  3 s (the phone could not finish it). Without a routing target, the buzzer plays it at once.
- The sound clears: ALERT_STOP(0). Monitoring pausing (overheat, camera preview, bench, HIL replay),
  deep sleep and the HIL engine reset all go through the same path and send ALERT_STOP(0).
- Mute (the `mute` command or shadow mode): ALERT_STOP(2), and no ALERT while muted. Unmute while a
  sound is active starts a new alert (a new episode, normal routing).
- On a (re)connect while an alert is active: after HELLO and STATUS the link gets ALERT `route = 0`
  (visual only, never re-routed).

## 6. Alert handling (phone)

- `route = 1`: ALERT_ACK(1) **before** starting playback if the phone can play now, else
  ALERT_ACK(0); then play (or haptic + visual only). `route = 0`: haptic + visual only, no
  acknowledgement, no sound.
- Continuous: repeat until ALERT_STOP, ALERT_FALLBACK cause 1-3, a disconnect, or **3 s without any
  frame from the dashcam**. Cause 4 (never sent by the dashcam): keep playing.
- The phone can play when its alert player works, its alert style allows sound, no call is active
  or ringing, its media volume is at least a quarter of the maximum and no wired, USB or LE-audio
  headphones are connected, whether the app is in front, in the background, or woken by the ALERT
  itself; after a playback failure it answers ALERT_ACK(0) for 30 s. A critical alert whose tone has
  neither loaded nor started 500 ms after it was asked to play counts as a playback failure.
- Repeat cadence (start to start, never faster than an item finishes): glance 2.5 s, drowsy 4 s,
  no face 5 s, wake 1.5 s at level 0 down to 1.0 s at level 2 or more. One-shots play once.
- A HELLO with a different `boot_id`, or a new connection, clears the phone's alert table.

## 7. Events and timeline (phone)

- Per `(dashcam_id, boot_id)` the phone keeps the best clock offset (`epoch - uptime`) with its
  round-trip time, and `floor_seq` (= max(floor, HELLO.oldest_seq)). The offset starts from HELLO
  (`receive_time - uptime_ms`, discarded if the HELLO arrived more than 1 s after the connect or
  hello request) and is replaced by any TIME_PING sample with a lower round trip
  (`(send + receive) / 2 - echo.uptime_ms`). The HELLO sample ranks as twice its round trip (its
  error can be the whole round trip, a ping's at most half), so a ping over the same link always
  replaces it.
- Each EVENT is stored with `INSERT OR IGNORE` on `(dashcam_id, boot_id, seq)`, then acknowledged:
  cursor = the lowest seq at or above `floor_seq` not yet stored (gaps below `oldest_seq` are
  permanent and advance the floor). RESUME uses the same cursor.
- A HELLO whose `boot_id` matches a stored boot but whose `next_seq` is below the stored max seq + 1
  is treated as a new boot.
- Wall times are derived when needed from `t_ms`, `dur_ds` and the best offset at that moment.

## 8. Dashcam controls

- BOOT button: a press sequence starts at the first press. Presses at most 700 ms apart belong to the
  sequence; it ends 700 ms after the last release. 1 press = tag the last alert (acted on when the
  sequence ends). 5 or more presses within 3 s of the first press = open the pairing window. 10 or
  more presses within 6 s of the first press = delete every bond, disconnect every phone, then open
  the pairing window. 2-4 presses = nothing. Holding 3 s recalibrates (and ends the sequence).
- Console: `ble` (status JSON), `ble pair` (open the window), `ble unpair` (delete every bond),
  `ble off` / `ble on` (sets `device.ble`; takes effect after `reboot`).
- Settings: `device.ble` (1 = Bluetooth on), `device.ble_ack_ms` (750; 300-1500).

## 9. Host simulator

`firmware/host/ble_sim.c` runs the real `ble_link.c` and `ble_proto.c` on a PC: one command per line
on stdin, results on stdout. The cross-repository test (RoadWise `npm run e2e:dashpal`) drives it.

Build (WSL or any Linux with gcc), from the repository root:

```
gcc -O2 -std=c99 -Wall -Wextra -Werror -Ifirmware/xiao_esp32s3_sense/main firmware/host/ble_sim.c \
    firmware/xiao_esp32s3_sense/main/ble_link.c firmware/xiao_esp32s3_sense/main/ble_proto.c -lm -o firmware/host/build/ble_sim
# or with cmake (the ESP-IDF environment provides it):
cmake -S firmware/host -B firmware/host/build -DCMAKE_BUILD_TYPE=Release && cmake --build firmware/host/build --target ble_sim
```

`tests/test_ble_sim.py` builds it with gcc whenever a source is newer than the binary.

Run: `build/ble_sim [--boot-id HEX] [--ack-ms N] [--bonds N]`. Without `--boot-id` it draws a random
non-zero boot id, like the device at every boot. `--bonds` is the bond count at boot (default 1;
0 opens the pairing window for 10 minutes). The clock starts at 0.

Input (numbers decimal unless named hex):

| Line | Meaning |
|---|---|
| `T <ms>` | set the clock (dashcam uptime, ms; never goes back) and run the link tick |
| `C <conn> <bonded 0\|1> <encrypted 0\|1>` | a phone connects; authorized when bonded and encrypted |
| `D <conn>` | the phone disconnects |
| `RX <conn> <hex>` | a frame written to RX |
| `EV <ev> <tier> <audible> <detail> <t_ms> <dur_ds> <value_x10>` | an engine event |
| `SND <cont_sound_code> <tier> <level>` | the continuous sound the engine requests (ALERT sound code 1-4 or 6) |
| `SNDOFF` | no continuous sound |
| `ONCE <sound_code>` | an advisory one-shot (ALERT sound code 4 or 5) |
| `STATE <state> <flags> [fps_x10] [temp_c]` | the dashcam's STATUS `state` and the device flags it reports (only bit 3 calibrated and bit 6 live are taken; the others are the link's own) |
| `MUTE 0\|1` | mute / unmute |
| `PAIRWIN 0\|1` | open (120 s) / close the pairing window |
| `ID <conn> <value>` | an `IDENTIFY` write (value decimal); answered `ID <conn> ok\|busy\|closed` (ok = accepted; busy and closed = ATT `0x80`) |
| `BOND <conn>` | a pairing completed on that link (accepted only on the link holding the setup claim: the link becomes authorized, the chime plays and the window closes) |
| `BLOCK <conn> 0\|1` | 1: notifies to that phone fail (as with ENOMEM) until `BLOCK <conn> 0` |
| `CTXQ` | print the engine context |
| `Q` | quit |

Output:

| Line | Meaning |
|---|---|
| `BOOT <boot_id hex>` | the first line |
| `TX <conn> <hex>` | a frame notified to that phone (NimBLE accepted it) |
| `PLAY cont <code> <level>` | the buzzer audibly plays a continuous sound (code = ALERT sound code) |
| `PLAY once <code>` | the buzzer plays a one-shot (code = ALERT sound code; 6 = paired chime, 7 = identify); never a one-shot or the identify sound while the requested continuous sound is tier 3, gated or not |
| `STOP` | the buzzer's continuous sound is no longer audible |
| `TERM <conn> auth\|unpair\|forget` | the dashcam disconnects that link: not authorized in time / a new bond without the setup claim (deleted) / COMMAND 4 (bond deleted) |
| `WINDOW 1\|0` | the pairing window opened / closed |
| `ID <conn> ok\|busy\|closed` | the answer to `ID` (printed after the identify sound's `PLAY once 7`, if any) |
| `CLAIM <conn>\|-` | the setup claim changed holder / ended (printed after the line that changed it, before its `TX` lines) |
| `CMD recalibrate <conn>` | COMMAND 2 reached the engine |
| `CTX <speed_kmh\|nan> <local_min\|nan>` | the answer to `CTXQ` |
| `ERR <msg>` | a malformed input line |

`PLAY cont` / `STOP` describe what is audible: the requested sound combined with the gate. A gated
sound (routed to the phone, a critical one included) prints nothing until it falls back.
