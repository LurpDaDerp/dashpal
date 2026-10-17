# DashPal BLE protocol v2

The Bluetooth Low Energy link between the DashPal dashcam (this repository's firmware, XIAO ESP32S3
Sense, NimBLE peripheral) and the RoadWise phone app (central). This file is the authoritative
description. The RoadWise copy (`src/dashcam/PROTOCOL.md`) points here.

- Golden vectors: `tests/ble_vectors.json`. A byte-identical copy lives in RoadWise at
  `src/dashcam/__fixtures__/ble_vectors.json`. Both codecs encode and decode every vector; its
  `v2` section (pairing code, INFO, the handshakes, sealed frames) is reproduced byte for byte by
  the firmware (mbedTLS) and the app. `tools/make_auth_vectors.py` writes that section. The file
  is append-only.
- Firmware codec: `firmware/xiao_esp32s3_sense/main/ble_proto.c` (pure C99).
- Firmware link logic: `main/ble_link.c` (pure C99: routing, acknowledgements, event ring,
  pairing window, setup claim, authentication deadlines). Authentication: `main/ble_auth.c` (pure
  C99: the pairing code, the phone records, the AUTH handshakes, sealed frames) over
  `main/ble_crypto.h` (mbedTLS, `ble_crypto_mbedtls.c`). The NimBLE glue is `main/ble_gatt.c`; the
  eFuse code is `main/ble_label.c`.
- Host simulator: `firmware/host/ble_sim.c` (section 9).

## 1. Why the design looks like this

- **The dashcam sends every alert to its connected phone, and the phone acknowledges each one.**
  While a phone is connected (authenticated and synced), the dashcam routes each new alert, tier 1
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
- **Every frame is 20 bytes or less, and travels sealed.** Once a phone has authenticated, every
  frame in both directions is encrypted and authenticated with AES-128-GCM under keys new for that
  connection, and carries a counter, so it can be neither read, changed nor replayed. A sealed frame
  is at most 40 bytes; pairing and sessions need an ATT MTU of 43 or more.
- **Only a phone that knows the DashPal's pairing code can pair, and every connection proves both
  sides.** Each DashPal has a random 128-bit pairing code in its eFuse, printed as a QR code under
  its mount and on its box card. Pairing proves the code on both sides, bound to a fresh nonce of
  the dashcam's, and agrees a per-phone key by X25519. Every connection proves that key on both
  sides with fresh nonces, and a phone may run that proof again on a connection that is already up.
  There is no Bluetooth bonding. Pairing happens only in the pairing window, one phone per window,
  and every pairing plays the paired chime.

## 2. GATT and advertising

Base UUID `d5a1xxxx-7b3e-4c8a-9f21-0c6e5a7d2b10`.

| Item | xxxx | Full UUID | Properties | Access |
|---|---|---|---|---|
| DashPal service | `0001` | `d5a10001-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while the pairing window is closed | |
| Pairing service (no characteristics) | `00f0` | `d5a100f0-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised instead of `0001` while the window is open | |
| `INFO` | `0002` | `d5a10002-7b3e-4c8a-9f21-0c6e5a7d2b10` | read | open |
| `IDENTIFY` | `0003` | `d5a10003-7b3e-4c8a-9f21-0c6e5a7d2b10` | write with response | always refused with ATT `0x80` (kept so the attribute handles stay stable); an authenticated phone makes the dashcam beep with COMMAND 1 |
| `TX` | `0004` | `d5a10004-7b3e-4c8a-9f21-0c6e5a7d2b10` | notify + read | notify (and a read that returns the empty value); frames go only to an authenticated link, sealed (section 3.3) |
| `RX` | `0005` | `d5a10005-7b3e-4c8a-9f21-0c6e5a7d2b10` | write + write without response | dropped unless the link is authenticated; a frame that does not open is dropped and counted, and 32 in one session end the link |
| `AUTH` | `0006` | `d5a10006-7b3e-4c8a-9f21-0c6e5a7d2b10` | write with response + read | open; the pairing and session handshakes (section 2.2) |

Both services sit in the attribute table at all times (the table never changes shape between the
two states). Only the advertised UUID changes. The firmware also serves the Device Information
Service `0x180A` (manufacturer "DashPal", model "DP-1", firmware revision "dms-core x.y"). It is not
advertised. `AUTH` is the last characteristic, so no handle of the others moved when it was added.

### INFO (read, 30 bytes)

| Byte | Field | Meaning |
|---|---|---|
| 0 | `ver` | INFO layout version, `1` |
| 1 | `proto_min` | lowest link version the firmware speaks (`2`) |
| 2 | `proto_max` | highest link version the firmware speaks (`2`) |
| 3 | `fw_major` | firmware version, major (`3` for dms-core 3.4) |
| 4 | `fw_minor` | firmware version, minor (`4`) |
| 5-10 | `mac` | the Bluetooth identity address (public), most significant byte first |
| 11 | `peer_bonded` | always `0` (there is no Bluetooth bonding) |
| 12 | `bond_count` | phones paired (0-4) |
| 13 | `flags` | bit 0: the pairing window is open; bit 1: another link holds the setup claim (a phone is setting this dashcam up); bit 2: keyed (the board has a pairing code) |
| 14-29 | `Nc` | 16 random bytes for the reader's connection: drawn at connect, redrawn every time a PAIR_REQ on that connection reaches its code check (pass or fail), wiped on disconnect |

- `dashcam_id` (the phone's key for this dashcam) is the lowercase hex of `mac`, 12 characters.
- The advertised name is `DashPal-XXXX`: the last 2 bytes of the same address, uppercase hex.
- A reader accepts 14 bytes or more (it ignores trailing bytes) with `ver = 1`. Anything shorter, or
  another `ver`, is rejected. `Nc` is read only from 30 bytes or more.
- `Nc` is public: it makes a captured PAIR_REQ useless anywhere else and blinds the phone's session
  id. A phone reads INFO again before every SESSION_REQ, so it always uses the current `Nc`.

### Advertising

- ADV: flags + one complete 128-bit service UUID (`0001`, or `00f0` while the window is open).
- Scan response: complete local name `DashPal-XXXX`.
- Public identity address, no peripheral privacy, all three channels, connectable undirected.
- Interval: 20 ms for the first 30 s after boot, for 30 s after every disconnect, and while the
  pairing window is open; 152.5 ms otherwise; 1022.5 ms while one phone is connected. Advertising
  stops while 2 phones are connected. Default TX power.

### Security

- No Bluetooth pairing or bonding: the NimBLE security manager is off and the link layer is not
  encrypted. All security is in the AUTH handshakes (section 2.2) and the sealed frames (section 3.3).
- **Pairing code:** 16 random bytes `S` in eFuse `BLOCK_USR_DATA` bytes 4-19 (bytes 0-3 `DPK1`, 20-23
  the CRC-32 of bytes 0-19, little-endian), written once on the board by `ble keygen confirm` from
  its hardware random number generator, then write-protected. A DashPal without a valid block is
  unkeyed (INFO flags bit 2 = 0) and refuses pairing (`R_UNKEYED`). The code text is the Crockford
  base32 (`0123456789ABCDEFGHJKMNPQRSTVWXYZ`) of `S` and a check byte, `SHA-256("DashPal code v1" || S)[0]`:
  136 bits as 28 characters, the last 4 padding bits zero, shown in 7 groups of 4. Typed input is
  case-insensitive, ignores spaces and `-`, reads `I` and `L` as `1` and `O` as `0`, and refuses `U`.
  The label link is `https://<LINK_DOMAIN>/dashpal#d=<dashcam_id>&k=<code, 28 characters>` (the
  parameters in the fragment never reach a web server; `LINK_DOMAIN` is the firmware build's
  `CONFIG_DMS_LINK_DOMAIN`). `ble label` prints it only while no phone is paired.
- **One-time code:** an authenticated phone's `ADD_PHONE` opens the window and arms a 16-byte code `S1`
  for it; a PAIR_REQ may prove `S1` instead of `S`. Its check byte is
  `SHA-256("DashPal once v1" || S1)[0]`, and the phone draws `S1` again until its two check bytes
  differ, so a code text is exactly one kind. `S1` lives in RAM and is wiped when the window ends.
- **AUTH answers:** every well-formed AUTH write is answered with ATT 0, and its verdict is the AUTH read
  value (a RESULT record `[0xE0][2][code]`, or PAIR_RESP / SESSION_RESP). A malformed write is
  answered ATT `0x80` and changes nothing. The dashcam never answers 5, 15 or 0x89 on any
  characteristic (those collide with Android's own statuses).
- **Authenticated** = the connection completed SESSION_FIN. Only authenticated connections get
  frames, may be primary, and may send commands. The phone names itself in SESSION_REQ by `bid`, an
  HMAC under its key over the connection's `Nc`, so its id never travels in clear after the
  PAIR_REQ that created it.
- **Setup claim:** taken by a PAIR_REQ whose code tag checks, while the window is open and no other
  connection holds it. It ends when its connection drops, when its pairing is stored, 15 s after the
  PAIR_REQ that took it (later requests never extend it), or when the window is opened or explicitly
  closed (a window timeout does not end it).
- A new pairing is stored only from the claimant's valid PAIR_FIN, and the first one closes the
  window. Up to 4 phones are kept (NVS namespace `dp_pair`). A new one replaces `prev_id` only when
  `prev_proof` proves that record's key; otherwise it is a new phone and replaces the oldest whose
  phone is not authenticated now. No new pairing may use a stored id.
- A connection that is not authenticated is disconnected: 1 s after a failed code tag or proof on it;
  the claim holder when its claim ends; otherwise 30 s after connecting if it connected while the
  window was open (as long as it stays open); otherwise 5 s after connecting, or 10 s once a
  SESSION_REQ was accepted on it, and 10 s after a stored pairing. A failure never affects another
  connection.
- A PAIR_REQ on an authenticated connection is allowed; a valid one drops that connection's session
  first, and a failed one only counts toward the connection's 32.
- Every stored pairing plays `SOUND_PAIRED` and the LED pattern.
- After the first authentication the firmware asks for interval 15-30 ms, latency 0, supervision
  timeout 6 s. It logs what it actually got (`ble` console command).
- Not covered: someone who has read the pairing code and is in range during an open window can pair
  (the chime, the phone count and the phone's new-phone notice expose it; 10 presses remove every
  phone); a phone that paired from the label can pair again in a later window; physical access with a
  computer (reflashing, a flash dump); a device that holds a code it made itself cannot be told from
  a genuine DashPal; no forward secrecy between sessions of one pairing; denial of service, including
  ending a live connection by over-the-air injection.

### Pairing window

- No phones paired: open for the first 10 minutes after each boot.
- Otherwise it opens for 120 s on: 5 presses of the BOOT button (section 8), 10 presses (after
  every phone is forgotten), the `ble pair` console command, COMMAND 3 or ADD_PHONE from an
  authenticated phone ("Add another phone").
- Opening it (again) ends any setup claim and wipes any one-time code; ADD_PHONE then arms its own.
- It closes when the time is up or at the first stored pairing, whichever comes first.
- While open, the pairing service UUID is advertised, and a PAIR_REQ whose code tag checks takes the
  claim unless another connection holds it.

### 2.2 AUTH handshakes

All integers little-endian. Labels are ASCII without a terminator. `mac` is the 6 INFO bytes, most
significant first. Primitives: X25519 (RFC 7748; an all-zero shared secret is refused), SHA-256,
HMAC-SHA-256, HKDF-SHA-256 (RFC 5869), AES-128-GCM (12-byte nonce, 16-byte tag); every tag and proof
is compared in constant time. Proofs and tags are HMAC-SHA-256 truncated to 16 bytes.

**AUTH read value** (the record of the connection's last well-formed write, unchanged across reads
and blob reads until the next one):

| First byte | Record | Size |
|---|---|---|
| `0x00` | pending (a pairing is being computed) or no request yet | 1 |
| `0x90` | PAIR_RESP `[0x90][2][B 32][Nd 16][proof_d 16]` | 66 |
| `0xA0` | SESSION_RESP `[0xA0][2][Nd 16][proof_d 16]` | 34 |
| `0xE0` | RESULT `[0xE0][2][code]` | 3 |

**Result codes** (never ATT statuses): `0x00` R_OK; `0x01` R_NOT_NOW (window closed, wrong state, a
condemned connection); `0x02` R_UNKNOWN_PHONE (no record matches); `0x03` R_BUSY (another connection
holds the claim); `0x04` R_WRONG_PROOF; `0x05` R_WRONG_CODE (the PAIR_REQ tag matches no armed code);
`0x06` R_UNKEYED; `0x07` R_ID_IN_USE (`id_p` zero or stored); `0x08` R_STORE_FAILED; `0x09` R_MTU
(below 43).

#### Pairing

**PAIR_REQ** (98 bytes): `[0x10][0x02][id_p 8][prev_id 8][prev_proof 16][A 32][Np 16][tag 16]`

```
code       = S (the label code) or S1 (this window's one-time code, when one is armed)
tag        = HMAC(code, "DPv2 pair-req" || mac || Nc || id_p || prev_id || prev_proof || A || Np)[0..16]
prev_proof = HMAC(K_pair of prev_id, "DPv2 replace" || mac || Nc || id_p)[0..16]   (all zero for no prev_id)
Nc         = the connection's current Nc
```

Checked in order; the first failure decides the RESULT, and only check 1 is answered with an ATT error:

| # | Check | Failure |
|---|---|---|
| 1 | length 98, byte 0 = 0x10, byte 1 = 2 | ATT `0x80`; nothing changes |
| 2 | keyed | R_UNKEYED |
| 3 | connection MTU >= 43 | R_MTU |
| 4 | the connection is not condemned and not computing a pairing | R_NOT_NOW |
| 5 | the window is open, or this connection holds the live claim | R_NOT_NOW |
| 6 | no other connection holds a live claim | R_BUSY |
| 7 | `id_p` is not zero and not a stored id | R_ID_IN_USE (`Nc` is kept, so the phone draws a new `id_p` and retries at once) |
| 8 | `tag` matches under `S1` (when armed) or `S`; `Nc` is redrawn now, pass or fail, after the code and the `Nc` checked are captured | R_WRONG_CODE; a connection not authenticated is condemned (disconnected 1 s later); an authenticated one keeps its session and the failure counts toward its 32 |

A failure at checks 2-7 changes nothing but the connection's AUTH read value. `prev_id` only decides
replacement: it is honoured only when it is a stored id and `prev_proof` verifies under that record's
key; otherwise the request is a new phone. On success: an authenticated connection's session is
dropped first; the connection takes the claim (its end fixed at this request + 15 s; a later request
from the holder never moves it); the read value is `[0x00]` until the dashcam's answer is ready:

```
b, B   = the dashcam's key pair for this request (precomputed while the window is open; used once)
Nd     = 16 random bytes
Z      = X25519(b, A)                    (A refused, a low-order point or an all-zero Z: R_WRONG_CODE, condemned)
T_pair = SHA-256("DPv2 pair" || mac || Nc || id_p || prev_id || prev_proof || A || Np || B || Nd)
OKM    = HKDF-SHA-256(salt = code, IKM = Z, info = T_pair, L = 64)
K_pair = OKM[0..32], k_conf = OKM[32..64]
proof_d = HMAC(k_conf, "DPv2 dashcam" || T_pair)[0..16]
proof_p = HMAC(k_conf, "DPv2 phone"   || T_pair)[0..16]
```

When the dashcam cannot compute its answer itself (its worker is busy, or its own key pair, X25519 or
HKDF fails on an internal error such as memory), the RESULT is R_NOT_NOW: nothing is counted, the
connection is not condemned and keeps the claim to its end, so the phone reads INFO again (a new
`Nc`) and sends a new PAIR_REQ, at most twice (section 4). The phone cannot tell this R_NOT_NOW from
check 4's or 5's; INFO tells it whether a new request can pass.

`Nc` here is the one the tag was checked against (the phone's, read before its request). The phone
checks `proof_d` (a wrong one: it disconnects and stores nothing), then writes **PAIR_FIN** (18 bytes)
`[0x11][0x02][proof_p 16]` and reads the RESULT:

| Case | RESULT |
|---|---|
| no answer pending, the claim no longer live, or the connection condemned | R_NOT_NOW |
| `proof_p` wrong | R_WRONG_PROOF, condemned, nothing stored |
| right, but the records could not be persisted | R_STORE_FAILED: nothing stored, no chime, the window as it was; the claim runs to its end, so the phone may send a new PAIR_REQ after reading INFO again |
| right | the record `{id_p, K_pair}` is stored and persisted (a proven `prev_id`'s record removed first; with 4 left, the oldest whose phone is not authenticated now), then the claim is used up, the paired chime plays, the window closes, the one-time code is wiped, the connection has 10 s for its first session: R_OK |

The connection is not authenticated yet: the phone reads INFO again (its `Nc` was redrawn) and runs
the session on it at once. The dashcam never ends a connection at the moment of a verdict; a
disconnect before the phone read a verdict is a plain link failure, never a verdict.

#### Session (every connection, and again on one already up)

**SESSION_REQ** (26 bytes): `[0x20][0x02][bid 8][Np 16]`, `bid = HMAC(K_pair, "DPv2 id" || mac || Nc)[0..8]`.
The dashcam computes `bid` for each record (constant-time compares); the first match names the phone.

| Case | RESULT |
|---|---|
| length, type or version wrong | ATT `0x80`; nothing changes |
| MTU below 43 | R_MTU |
| a pairing is computing or awaiting its FIN, or the connection is condemned | R_NOT_NOW |
| no record's `bid` matches | R_UNKNOWN_PHONE |
| the connection is authenticated and the record is another phone's | R_NOT_NOW |
| otherwise | SESSION_RESP; a connection not authenticated has until 10 s after connecting; a second SESSION_REQ replaces the pending one |

```
T_s    = SHA-256("DPv2 session" || mac || id_p || Np || Nd)
OKM    = HKDF-SHA-256(salt = Np || Nd, IKM = K_pair, info = T_s, L = 48)
k_dp = OKM[0..16] (dashcam -> phone), k_pd = OKM[16..32] (phone -> dashcam), k_conf = OKM[32..48]
proof_d = HMAC(k_conf, "DPv2 dashcam" || T_s)[0..16], proof_p = HMAC(k_conf, "DPv2 phone" || T_s)[0..16]
```

**SESSION_FIN** (18 bytes): `[0x21][0x02][proof_p 16]`, then the phone reads the RESULT:

| Case | RESULT |
|---|---|
| no pending session, or the connection condemned | R_NOT_NOW |
| wrong, connection not authenticated | R_WRONG_PROOF, condemned |
| wrong, a re-handshake | R_WRONG_PROOF; the pending session is dropped, the current keys stay and the failure counts toward 32 |
| right, the first session | the keys installed (counters 0): authenticated, may be primary; the same phone authenticated on the other connection is disconnected: R_OK |
| right, a re-handshake | the new keys and counters replace the old: the connection is not synced until its next COMMAND 7, so an alert routed to it goes to the buzzer: R_OK |

The dashcam switches keys when the FIN verifies; the phone tries the new receive key first and the
old one for frames sealed before the switch, and seals with the new key only after reading R_OK. An
iOS state-restoration relaunch with the connection kept simply runs the session again on it.

#### Deadlines of a connection not authenticated

A condemned connection: 1 s after its verdict (meanwhile every AUTH write answers R_NOT_NOW). The
claim holder: its claim's fixed end. A connection made while the window was open: 30 s after
connecting while that window stays open. Any other, and one whose window has closed (closed by its
time, by another phone's pairing or by a command): 5 s after connecting, or 10 s after connecting
once a SESSION_REQ was accepted, and 10 s after a stored pairing (from the pairing); a deadline
already passed when the window closes ends the connection at the link's next tick (within 50 ms).

## 3. Framing

- Little-endian. Byte 0 = frame type, byte 1 = protocol version `1`. Fields follow in table order.
  The frame version byte stays 1; the link version (INFO `proto`) is 2: every frame travels sealed
  (section 3.3).
- `rsv` bytes are reserved: a sender writes 0 and a receiver ignores them.
- A sender never sends more than 20 bytes.
- A receiver **accepts a frame whose length is at least the v1 length for its type and ignores any
  trailing bytes** (it does not enforce the 20-byte maximum). Everything else is dropped and
  counted, never a crash. A receiver checks, in this order:
  1. length < 2: rejected `short`;
  2. the type is not a known type of this direction (dashcam-to-phone types are `0x01`-`0x08` and
     `0x0a`-`0x0c`, phone-to-dashcam types `0x81`-`0x86`; ADD_PHONE `0x88` is handled before the
     codec, section 3.2): rejected `type`;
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
| `0x0a` | AIM | `seq u8, score u8, hint u8, flags u8, iod u8, yaw i8, pitch i8` | 9 |
| `0x0b` | VIEW_STATE | `on u8, reason u8, left_s u16` | 6 |
| `0x0c` | SETUP_RESULT | `op u8, code u8, bond_count u8` | 5 |

Type `0x09` is never used.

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

- `ADD_PHONE` `0x88`, 18 bytes, `[0x88][1][code 16]`: accepted only sealed from an authenticated
  phone (the table codec does not list it); opens the pairing window for 120 s and arms this
  one-time code for it (an all-zero or short code is ignored and the window still opens); the code
  is wiped when the window ends.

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
  | 1 | identify | identify melody + LED pattern, ~3 s (an authenticated phone's "beep my DashPal") |
  | 2 | recalibrate | restarts the road-centre calibration |
  | 3 | open pairing window | opens the window for 120 s (until one new phone pairs); ends any setup claim |
  | 4 | forget me | deletes this phone's pairing record (persisted), then disconnects |
  | 5 | pair confirm | plays the paired chime unless a pairing chime played in the last 10 s, then sends PAIRED |
  | 6 | test sound | `arg` = ALERT sound 1-5, played on the buzzer (ignored while an alert sounds) |
  | 7 | hello | sends HELLO + STATUS and, if an alert is active, ALERT with `route = 0`; an alert routed to this phone falls back to the buzzer first (cause 3) |

  Unknown `op` values and COMMAND 6 with `arg` outside 1-5 are ignored and counted.

### 3.3 Sealed frames

Envelope (TX notify and RX write): `[ctr u32 LE][AES-128-GCM ciphertext of the frame][tag 16]`.

| Part | Value |
|---|---|
| inner frame | an unchanged frame of section 3, 2-20 bytes, byte 1 = 1 |
| dashcam -> phone | key `k_dp`, `dir = 0x01` |
| phone -> dashcam | key `k_pd`, `dir = 0x02` |
| nonce (12 bytes) | `[dir][0 x 7][ctr u32 LE]` |
| aad (2 bytes) | `[0x02][dir]` |
| `ctr` | 0 at each session start, per direction; +1 for every seal, never reused (a notify NimBLE refused or a write that failed included); at 2^32 - 1 the sender ends the connection |

- The dashcam seals just before NimBLE takes the notification (one counter per attempt); a
  connection that is not authenticated gets nothing.
- Opening: fewer than 22 bytes, or a tag that does not verify: dropped and counted; 32 such frames,
  failed re-handshake FINs or failed PAIR_REQ tags in one session end the connection. Then the
  replay window (after the tag): accepted if `ctr` is above the highest seen, or up to 63 below it
  and not seen; otherwise dropped and counted, the connection kept.
- A sealed frame is at most 40 bytes (an ATT MTU of 43). The phone drops TX notifications that arrive
  before its session.

## 4. Connection sequence (phone)

1. Connect: iOS pending connect by peripheral identifier; Android `connect(id, {autoconnect: true})`,
   re-issued after every disconnect, or a direct connect after a foreground scan.
2. Android `requestMTU(247)`; both platforms `retrieveServices` (no `AUTH`: Android refreshes its
   cache once; still missing, the attempt fails).
3. **Read INFO** (`Nc`); SESSION_REQ, SESSION_RESP, SESSION_FIN, RESULT (section 2.2), within 5 s. On
   R_UNKNOWN_PHONE, or INFO `proto` below 2, the phone shows it needs setting up again but keeps
   retrying (30 s, then every 60 s); on a wrong dashcam proof or another `mac` it disconnects and
   sends nothing. A non-zero ATT status on an AUTH write is a transport fault, never a verdict.
4. `startNotification(TX)`, then sealed **COMMAND 7 hello**.
5. On HELLO: TIME_PING x3 (100 ms apart); **RESUME after the 3 echoes or 500 ms**, whichever comes
   first; then STATE at least every second while the app is in the foreground, a drive is open, or
   the phone is sounding a DashPal alert (every 450 ms while it sounds a critical one); otherwise
   only when its flags change.
6. TIME_PING x3 again every 10 minutes.

Setup (a new phone, while the window is open; no system pairing dialog): read INFO (keyed, window
open, not busy, `Nc`); PAIR_REQ; read AUTH until it is not pending (every 100 ms, up to 3 s); check
the proof; PAIR_FIN; read the RESULT; read INFO again (new `Nc`); the session on the same connection;
COMMAND 7, COMMAND 5, PAIRED. Busy (flags bit 1 or R_BUSY): read INFO again every second for up to
16 s. R_NOT_NOW to a PAIR_REQ (its first verdict, or in place of the pending answer): read INFO
again; when it is keyed and not busy, and the window is open or the phone holds the claim (a request
of its own was answered pending or PAIR_RESP less than 15 s ago), wait 300 ms and send a new PAIR_REQ
(a new key pair and `Np`, the same `id_p`, the new `Nc`). At most 2 such retries per setup
connection; after them, or when INFO does not allow one, the window closed means the phone asks for
the button, anything else is a failed setup. A retry never extends the claim. Add another phone:
the paired phone sends ADD_PHONE with a fresh one-time code and shows it as a QR code; the new phone
pairs under it.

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

- **Primary link** (at most one) among authenticated, synced links, by the first rule that has a
  candidate: (1) links whose STATE is under 10 s old and has `drive_active`; (2) links whose STATE
  is under 10 s old and has `can_play`; in both the current primary if it qualifies, else the one
  whose STATE arrived last; (3) the current primary, for as long as it stays connected, authenticated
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
  once; no primary = unknown. `local_min` = the last received value (from any authenticated link)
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
  or ringing, its media volume is at least a quarter of the maximum and no wired or USB headphones
  (on Android also an LE-audio headset) are connected, whether the app is in front, in the
  background, or woken by the ALERT itself, with or without a drive open. On Android, with the app
  in the background and no drive recording, it can play only while its DashPal link service runs
  (the service keeps the app running, so Android lets it take audio focus); otherwise it answers
  ALERT_ACK(0).
  After a playback failure it answers ALERT_ACK(0) for 30 s. A critical alert counts as a playback
  failure when the phone's audio session is not active 500 ms after the alert was asked to play, or
  its tone has neither loaded nor started 500 ms after that.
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
  more presses within 6 s of the first press = forget every phone, disconnect every phone, then open
  the pairing window. 2-4 presses = nothing. Holding 3 s recalibrates (and ends the sequence).
- Console: `ble` (status JSON: keyed, `link_domain`, phones paired, each link's auth state, the auth counters
  `auth_ok`, `auth_fail`, `pair_ok`, `seal_fail`, `rx_replay`, `rekey_ok`, `nimble_stack_free` (the
  NimBLE host task's stack high-water mark in bytes, -1 while it is not running); never the code), `ble pair`
  (open the window; beeps), `ble unpair` (forget every phone; beeps), `ble label` (the pairing code,
  the name and the link, only while no phone is paired), `ble keygen confirm` (burns a new board's
  pairing code into eFuse once, irreversibly, then prints it as `ble label`; refused on a block that
  is not blank), `ble selftest` (the cryptography against published values and the `v2` vectors, a
  timed X25519 and a timed pairing answer through the worker: `{"ok":true,"x25519_ms":N,"pair_resp_ms":M}`),
  `ble off` / `ble on` (sets `device.ble`; takes effect after `reboot`). The console is the board's
  USB-C power port, so `ble pair` and `ble unpair` beep and `ble label` never prints while a phone is
  paired. `tools/provision_dashpal.py` runs keygen and label and prints the labels; it reads `ble`'s
  `link_domain` (the build's CONFIG_DMS_LINK_DOMAIN, null when empty) and checks the domain and its
  label rendering before keygen.
- Settings: `device.ble` (1 = Bluetooth on), `device.ble_ack_ms` (750; 300-1500).

## 9. Host simulator

`firmware/host/ble_sim.c` runs the real `ble_link.c`, `ble_auth.c` and `ble_proto.c` (with mbedTLS)
on a PC: one command per line on stdin, results on stdout. The cross-repository test (RoadWise
`npm run e2e:dashpal`) drives it.

Build (WSL or any Linux with gcc and the ESP-IDF tree for mbedTLS), from the repository root:

```
firmware/host/build_ble.sh        # prints BUILT when it built; exit 3 missing sources / mbedTLS, 4 compile error
# or with cmake (the ESP-IDF environment provides it):
cmake -S firmware/host -B firmware/host/build -DCMAKE_BUILD_TYPE=Release && cmake --build firmware/host/build --target ble_sim
```

`tests/test_ble_sim.py` builds it with `build_ble.sh` whenever a source is newer than the binary.

Run: `build/ble_sim [--boot-id HEX] [--ack-ms N] [--mac 12HEX] [--phone 16HEX:64HEX ...] [--seed HEX]`.
Without `--boot-id` it draws a random non-zero boot id, like the device at every boot. `--mac` is the
identity address (default `f412fa0c9e01`).
`--phone id:K_pair` is a pairing stored before boot (repeatable, 4 at most); with none the pairing
window is open for 10 minutes. `--seed` makes every random value (Nc, Nd, the dashcam's key pairs)
repeat. The clock starts at 0. A pairing is computed at once inside its `AW` (the device's worker),
and the window's next key pair is computed after every command.

Input (numbers decimal unless named hex):

| Line | Meaning |
|---|---|
| `T <ms>` | set the clock (dashcam uptime, ms; never goes back) and run the link tick |
| `C <conn> [mtu]` | a phone connects (ATT MTU, default 247) |
| `MTU <conn> <mtu>` | the connection's MTU changes |
| `D <conn>` | the phone disconnects |
| `INFO <conn>` | an INFO read: answered `INFO <conn> <30-byte hex>` |
| `AW <conn> <hex>` | an AUTH write: answered `AW <conn> 00` (well-formed) or `AW <conn> 80` (malformed) |
| `AR <conn>` | an AUTH read: answered `AR <conn> <hex>` (PAIR_RESP, SESSION_RESP, RESULT or `00`) |
| `RX <conn> <hex>` | a sealed frame written to RX |
| `EV <ev> <tier> <audible> <detail> <t_ms> <dur_ds> <value_x10>` | an engine event |
| `SND <cont_sound_code> <tier> <level>` | the continuous sound the engine requests (ALERT sound code 1-4 or 6) |
| `SNDOFF` | no continuous sound |
| `ONCE <sound_code>` | an advisory one-shot (ALERT sound code 4 or 5) |
| `STATE <state> <flags> [fps_x10] [temp_c]` | the dashcam's STATUS `state` and the device flags it reports (only bit 3 calibrated and bit 6 live are taken; the others are the link's own) |
| `MUTE 0\|1` | mute / unmute |
| `PAIRWIN 0\|1` | open (120 s, source console, as `ble pair`) / close the pairing window |
| `PAIRFAIL <n>` | the next `n` pairings (0-255; 0 cancels) fail as the dashcam's own internal error: the PAIR_OPEN is accepted and the claim taken, and the AUTH read gives R_NOT_NOW instead of PAIR_RESP |
| `WIPE` | every phone forgotten and every connection ended ("ble unpair"); answered `PHONES 0` |
| `PRESS5` | the button pressed 5 times: the pairing window for 120 s, source button (a setup in progress is undone) |
| `PRESS10` | the button pressed 10 times within 6 s: every phone forgotten and every connection ended, then the window for 120 s, source button |
| `FACE <ms>` | the engine tracked a face for `ms` more (a boot window with no setup closes once that adds up to 5 minutes) |
| `HOLDQ` | answered `HOLD <conn>\|- <source> <left_s>`: the setup hold's link (`-` while its phone is away), the window source it was taken in (`boot`, `button`, `console`, `command`) and the seconds left of its 10 minutes; `HOLD - none 0` with no hold |
| `PHONES` | answered `PHONES <n> <id hex>...` |
| `BLOCK <conn> 0\|1` | 1: notifies to that phone fail (as with ENOMEM) until `BLOCK <conn> 0` |
| `CTXQ` | print the engine context |
| `Q` | quit |

Output:

| Line | Meaning |
|---|---|
| `BOOT <boot_id hex>` | the first line |
| `TX <conn> <sealed hex> <frame hex>` | a frame notified to that phone, sealed (as on the air) and in clear |
| `PLAY cont <code> <level>` | the buzzer audibly plays a continuous sound (code = ALERT sound code) |
| `PLAY once <code>` | the buzzer plays a one-shot (code = ALERT sound code; 6 = paired chime, 7 = identify); never a one-shot or the identify sound while the requested continuous sound is tier 3, gated or not |
| `STOP` | the buzzer's continuous sound is no longer audible |
| `PAIRED <conn> <id hex>` | that phone paired (PAIR_FIN verified): held provisionally under the setup hold |
| `COMMIT <conn> <id hex>` | the provisional phone was committed (COMMAND 8) and stored |
| `UNDO <id hex> cancel\|expired\|max\|window\|wipe` | the setup hold was undone and its phone forgotten: COMMAND 9 or 4 from its link / its phone away 60 s / 10 minutes / the window opened or closed / every phone forgotten |
| `HOLD <conn>` / `HOLD -` | a setup hold started (or its phone came back) on that link / ended |
| `ADV <suffix>` | the advertised service changed: `0001` closed, `00f0` open with no phone paired, `00f1` being set up, `00f2` open with phones paired (also once at boot) |
| `AUTH <conn> up\|rekey\|dropped` | the connection authenticated / re-keyed / lost its session to a PAIR_OPEN |
| `TERM <conn> auth\|seal\|proof\|key\|claim\|forget\|replaced` | the dashcam disconnects that link: not authenticated in time (or no free slot) / 32 bad frames or its counter ran out / a wrong proof (1 s after the verdict) / a refused key (1 s after) / its claim ended or its setup hold was undone (1 s after) / its phone forgotten / the same phone authenticated on the other link |
| `DROP <conn> bad\|replay` | an RX write that did not open / a replayed counter (dropped, counted) |
| `WINDOW 1\|0` | the pairing window opened / closed |
| `CLAIM <conn>\|-` | the setup claim changed holder / ended (printed after the line that changed it, before its `TX` lines; `HOLD` and `ADV` follow in that order) |
| `CMD recalibrate <conn>` | COMMAND 2 reached the engine |
| `CTX <speed_kmh\|nan> <local_min\|nan>` | the answer to `CTXQ` |
| `ERR <msg>` | a malformed input line |

`PLAY cont` / `STOP` describe what is audible: the requested sound combined with the gate. A gated
sound (routed to the phone, a critical one included) prints nothing until it falls back.
