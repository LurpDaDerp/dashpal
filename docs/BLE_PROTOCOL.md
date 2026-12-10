# DashPal BLE protocol v3

The Bluetooth Low Energy link between the DashPal dashcam (this repository's firmware: in DashPal 4.0
the XIAO ESP32-S3 runs the link, NimBLE peripheral, and the Grove Vision AI V2 supplies the camera) and the RoadWise phone app (central). This file is the authoritative
description. The RoadWise copy (`src/dashcam/PROTOCOL.md`) points here.

- Golden vectors: `tests/ble_vectors.json`. A byte-identical copy lives in RoadWise at
  `src/dashcam/__fixtures__/ble_vectors.json`. Both codecs encode and decode every vector of the
  top-level schema and of the `v3` section's. Its `v3` section (the advertised services, INFO, a
  one-tap pairing with a replacement and a refused key, the session after it, the result codes v3
  adds, the setup and aiming frames, VIEW records sealed in direction 3) is reproduced byte for byte
  by the firmware (mbedTLS) and the app. Its `v2` section describes link v2 and is frozen (its
  canonical SHA-256 is pinned); `v2.session`, `v2.sealed`, `v2.sealed_invalid` and `v2.x25519` apply
  unchanged. `tools/make_auth_vectors.py` writes `v3`. The file is append-only.
- Firmware codec: `firmware/xiao_esp32s3_sense/main/ble_proto.c` (pure C99).
- Firmware link logic: `main/ble_link.c` (pure C99: routing, acknowledgements, event ring, the
  pairing window and its source, the setup claim and the setup hold, the advertised state,
  authentication deadlines). Authentication: `main/ble_auth.c` (pure C99: the phone records and the
  provisional phone, the AUTH handshakes, the commit and undo of a setup, sealed frames) over
  `main/ble_crypto.h` (mbedTLS, `ble_crypto_mbedtls.c`). The NimBLE glue is `main/ble_gatt.c`.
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
  or for 6 s, until below 10 km/h for 3 s or no speed for 3 s) at 20 km/h or more (until below 15 km/h
  for 2 s), and it plays it only while a phone is live (the primary link, its last STATE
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
- **A phone pairs with one tap, and every connection proves both sides.** While the pairing window
  is open, a phone sends an ephemeral X25519 key; the dashcam answers with its own and both confirm
  the agreed key. There is no shared secret: the driver checks that the DashPal is theirs by seeing
  their own face in the setup's aiming picture. The new phone is kept provisionally, in RAM, under a
  setup hold that blocks every other phone, until it commits at the end of setup; a cancel, a lost
  phone or a reboot undoes it and opens pairing again. Every connection then proves the agreed key
  on both sides with fresh nonces, and a phone may run that proof again on a connection that is
  already up. There is no Bluetooth bonding. Pairing happens only in the pairing window, one phone
  per window, and every pairing plays the paired chime.
- **The camera picture leaves the dashcam in one case: the aiming picture.** To the phone holding
  the setup hold (a setup stream), or to a paired phone while no setup hold lasts (a re-aim stream:
  the driver aims the camera again from the app), and never while a connected phone reports the car
  moving or a drive, the dashcam sends a small grey picture (a 128 x 128 JPEG, up to 30 a second)
  sealed in a direction of its own, with an aim score, so the driver can aim it and see that it is
  theirs (section 3.5). It is never stored, a phone mid-setup in a window "Add another phone" opened
  never gets it, it is limited to 10 minutes per power-on, and the status LED blinks dash-dot while it
  goes out. Every re-aim stream starts with the camera-view sound (two pips, also when muted), so a
  paired phone never watches unheard. A phone that is not paired cannot open it without a new setup,
  and a new setup needs the pairing window: the button, the console, or, with no phone paired, the
  first minutes after every power-on (section 2, Not covered).

## 2. GATT and advertising

Base UUID `d5a1xxxx-7b3e-4c8a-9f21-0c6e5a7d2b10`.

| Item | xxxx | Full UUID | Properties | Access |
|---|---|---|---|---|
| DashPal service | `0001` | `d5a10001-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while the pairing window is closed and no setup is live | |
| Pairing service "new" (no characteristics) | `00f0` | `d5a100f0-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while the window is open, no phone is paired and no setup claim or hold is live | |
| Pairing service "setup" (no characteristics) | `00f1` | `d5a100f1-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while a setup claim or setup hold is live | |
| Pairing service "open" (no characteristics) | `00f2` | `d5a100f2-7b3e-4c8a-9f21-0c6e5a7d2b10` | primary service; advertised while the window is open, phones are paired and no setup claim or hold is live | |
| `INFO` | `0002` | `d5a10002-7b3e-4c8a-9f21-0c6e5a7d2b10` | read | open |
| `IDENTIFY` | `0003` | `d5a10003-7b3e-4c8a-9f21-0c6e5a7d2b10` | write with response | always refused with ATT `0x80` (kept so the attribute handles stay stable); an authenticated phone makes the dashcam beep with COMMAND 1 |
| `TX` | `0004` | `d5a10004-7b3e-4c8a-9f21-0c6e5a7d2b10` | notify + read | notify (and a read that returns the empty value); frames go only to an authenticated link, sealed (section 3.3) |
| `RX` | `0005` | `d5a10005-7b3e-4c8a-9f21-0c6e5a7d2b10` | write + write without response | dropped unless the link is authenticated; a frame that does not open is dropped and counted, and 32 in one session end the link |
| `AUTH` | `0006` | `d5a10006-7b3e-4c8a-9f21-0c6e5a7d2b10` | write with response + read | open; the pairing and session handshakes (section 2.2) |
| `VIEW` | `0007` | `d5a10007-7b3e-4c8a-9f21-0c6e5a7d2b10` | notify | the aiming picture, sealed in direction 3 (section 3.3), only to the streaming connection (the setup hold's, or a paired phone's re-aim) while its stream is on (sections 3.4 and 3.5) |

Every service sits in the attribute table at all times (the table never changes shape between the
states). Only the advertised UUID changes. The firmware also serves the Device Information
Service `0x180A` (manufacturer "DashPal", model "DP-1", firmware revision "dms-core x.y"). It is not
advertised. `AUTH` and then `VIEW` are the last characteristics and the pairing services follow
`0001`, so the handles of the others stay put.

### INFO (read, 30 bytes)

| Byte | Field | Meaning |
|---|---|---|
| 0 | `ver` | INFO layout version, `1` |
| 1 | `proto_min` | lowest link version the firmware speaks (`3`) |
| 2 | `proto_max` | highest link version the firmware speaks (`3`) |
| 3 | `fw_major` | firmware version, major (`4` for dms-core 4.0) |
| 4 | `fw_minor` | firmware version, minor (`0`) |
| 5-10 | `mac` | the Bluetooth identity address (public), most significant byte first |
| 11 | `peer_bonded` | always `0` (there is no Bluetooth bonding) |
| 12 | `bond_count` | phones paired and stored (0-4), plus 1 for the provisional phone while a setup hold lasts |
| 13 | `flags` | bit 0: the pairing window is open (also while a setup hold lasts); bit 1: another connection holds the setup claim or the setup hold (a phone is setting this dashcam up; also while the hold's phone is away); bits 2-7: 0 |
| 14-29 | `Nc` | 16 random bytes for the reader's connection: drawn at connect, redrawn every time a PAIR_OPEN on that connection is accepted, wiped on disconnect |

- `dashcam_id` (the phone's key for this dashcam) is the lowercase hex of `mac`, 12 characters.
- The advertised name is `DashPal-XXXX`: the last 2 bytes of the same address, uppercase hex.
- A reader accepts 14 bytes or more (it ignores trailing bytes) with `ver = 1`. Anything shorter, or
  another `ver`, is rejected. `Nc` is read only from 30 bytes or more.
- `Nc` is public: it binds a pairing's answer to its connection and blinds the phone's session id. A
  phone reads INFO again before every PAIR_OPEN and SESSION_REQ, so it always uses the current `Nc`.
- A phone checks `proto_min <= 3 <= proto_max`: with `proto_max` below 3 it asks to update the
  DashPal's firmware, with `proto_min` above 3 to update RoadWise. There is no negotiation.

### Advertising

- ADV: flags + one complete 128-bit service UUID: `00f1` while a setup claim or hold is live; else,
  while the window is open, `00f0` with no phone paired or `00f2` with phones paired; else `0001`.
  So a phone finds a DashPal ready to pair by filtering its scan for the pairing services, without
  connecting.
- Scan response: complete local name `DashPal-XXXX`.
- Public identity address, no peripheral privacy, all three channels, connectable undirected.
- Interval: 20 ms for the first 30 s after boot, for 30 s after every disconnect, and while the
  pairing window is open or a setup claim or hold is live; 152.5 ms otherwise; 1022.5 ms while one
  phone is connected. Advertising stops while 2 phones are connected. Default TX power.

### Security

- No Bluetooth pairing or bonding: the NimBLE security manager is off and the link layer is not
  encrypted. All security is in the AUTH handshakes (section 2.2) and the sealed frames (section 3.3).
- **Pairing:** a phone pairs with one tap while the pairing window is open: an ephemeral X25519 key
  from each side and a key confirmation (section 2.2, PAIR_OPEN). There is no pairing code and no
  system dialog.
- **AUTH answers:** every well-formed AUTH write is answered with ATT 0, and its verdict is the AUTH read
  value (a RESULT record `[0xE0][2][code]`, or PAIR_RESP / SESSION_RESP). A malformed write is
  answered ATT `0x80` and changes nothing. The dashcam never answers 5, 15 or 0x89 on any
  characteristic (those collide with Android's own statuses).
- **Authenticated** = the connection completed SESSION_FIN. Only authenticated connections get
  frames, may be primary, and may send commands. The phone names itself in SESSION_REQ by `bid`, an
  HMAC under its key over the connection's `Nc`, so its id never travels in clear after the
  PAIR_OPEN that created it.
- **Setup claim:** taken by an accepted PAIR_OPEN while the window is open, no other connection
  holds it and no setup hold is live; at most 4 PAIR_OPENs are accepted on one claim. It ends when
  its connection drops or authenticates, when its phone pairs (it becomes the setup hold), 15 s after
  the PAIR_OPEN that took it (later requests never extend it), or when the window is opened or
  explicitly closed (a window timeout does not end it).
- **Setup hold:** a verified PAIR_FIN keeps the new phone provisionally, in RAM only (never
  persisted), and turns the claim into the setup hold, which keeps the source of the window it was
  taken in. While it lasts the window counts as open (its own time does not close it), every other
  connection's PAIR_OPEN gets R_BUSY, INFO bit 1 is set for every other reader, `00f1` is advertised,
  and the engine takes the car as stopped unless a phone reports a speed (section 5). The hold's
  connection is the one its phone paired on, or the one where that phone next completes a session
  under the provisional record. At most one hold is live.
  - **Commit:** COMMAND 8 from the hold's connection stores the phone (the record a proven `prev_id`
    named removed first; with 4 left, the oldest whose phone is not authenticated now) and persists
    the records (NVS namespace `dp_pair`); then the hold ends and the window closes:
    SETUP_RESULT(8, R_OK, phones). If the records cannot be persisted nothing changes and the hold
    stays: SETUP_RESULT(8, R_STORE_FAILED, phones), and the phone may send COMMAND 8 again. COMMAND 8
    from any other authenticated connection (one whose commit went through but whose answer was lost)
    is answered SETUP_RESULT(8, R_OK, phones) and changes nothing.
  - **Undo:** the provisional phone is forgotten and the hold ends when the hold's connection sends
    COMMAND 9 or COMMAND 4 (answered SETUP_RESULT(9, R_OK, phones) first), its phone has been away
    60 s, 10 minutes have passed since the pairing (a connected phone gets SETUP_RESULT(9,
    R_EXPIRED, phones) first), the window is opened (the button's double press, `ble pair`, COMMAND 3 from
    another phone) or closed, or every phone is forgotten (the button's 10-s hold, `ble unpair`); a reboot leaves nothing
    to undo. After a cancel or an expiry the window opens again until the later of its own end and
    120 s from then, with the hold's source, at most 3 times per opening of the window (after that it
    keeps its own end, closed if that has passed). The hold's connection, if connected, gets nothing
    more routed, its commands are ignored, and it is disconnected 1 s later (after its last
    SETUP_RESULT). COMMAND 9 from any other connection: SETUP_RESULT(9, R_NOT_NOW, phones).
- Up to 4 phones are stored. A new one replaces `prev_id` only when `prev_proof` proves that record's
  key; otherwise it is a new phone and, with 4 stored, replaces the oldest whose phone is not
  authenticated now. No new pairing may use a stored id or the provisional one.
- A connection that is not authenticated is disconnected: 1 s after a wrong proof or a refused key on
  it; the claim holder when its claim ends; otherwise 30 s after connecting if it connected while the
  window was open (as long as it stays open; a setup hold keeps it open), or else 5 s after
  connecting, 10 s after connecting once a SESSION_REQ was accepted on it, or 10 s after a pairing on
  it, whichever is latest. A failure never affects another connection.
- A PAIR_OPEN on an authenticated connection is allowed; an accepted one drops that connection's
  session first.
- Every pairing (a verified PAIR_FIN) plays `SOUND_PAIRED` and four bright LED blinks. An authentication (a
  connection up) when no phone had been authenticated for 30 s plays `SOUND_CONNECTED` and the same blinks, unless
  `SOUND_PAIRED` played in the last 5 s.
- After the first authentication the firmware asks for interval 15-30 ms, latency 0, supervision
  timeout 6 s. It logs what it actually got (`ble` console command).
- Not covered: with no shared secret, pairing is unauthenticated Diffie-Hellman. Someone in range
  while the window is open can pair (with no phone paired, that is the first minutes after every
  power-on, until the boot window closes) and, under that pairing's setup hold or later as a paired
  phone (a re-aim stream, which the camera-view sound announces), watch the aiming picture (section
  3.5) for up to 10 minutes per power-on, also while the car drives: the dashcam knows the car's speed
  only from phones, and a phone alone on the link can leave it out. A
  phone paired alone can also forget itself (COMMAND 4) and pair again at the next power-on. A
  device that relays the real DashPal during setup can
  stand in the middle unseen (it can pair as a new phone, never take a stored phone's place:
  `prev_proof`, section 2.2); the chime, the LED, the phone count and the phones' new-phone notice
  show a pairing, and the button's 10-s hold forgets every phone. Whoever pairs can also make the engine take the
  car as stopped while it drives, which holds its other warnings and its calibration's learning
  (`SLEEP` and `UNRESPONSIVE` still sound): a setup hold is a known stop unless a phone reports a
  speed (section 5), each hold lasts up to 10 minutes and a hold that runs out or is cancelled
  reopens the window up to 3 times, so with no phone paired that is up to 4 holds, 40 minutes in
  all, after a power-on; and a phone whose setup committed can report a stop in its STATEs. Also
  not covered: physical access with a computer (reflashing, a flash dump), forward secrecy between
  sessions of one pairing, and denial of service (including ending a live connection by
  over-the-air injection, or holding the setup hold; the button's double press undoes a hold).

### Pairing window

- No phones paired (the no-phone window): open until 10 minutes after each boot, after the forget that left no
  phone (COMMAND 4 from the last one) and after the button's 10-s hold or `ble unpair` (source boot: silent, no
  pairing tick). A window opened on purpose meanwhile keeps its own source for its own time, a setup claim and its
  hold run as always, and when they end the no-phone window opens again for what is left of its 10 minutes. It
  closes sooner once the engine has tracked a face for 5 minutes in total while it is open with no setup claim
  or hold live (a driver is using the DashPal; the count starts again at every opening), at a single press of the
  button, at an explicit close and when a phone is paired.
- Otherwise it opens for 120 s on: the button's double press (section 8; source button), its 10-s hold
  (after every phone is forgotten; button), the `ble pair` console command and `ble unpair` (after
  every phone is forgotten; console), COMMAND 3 from an authenticated phone ("Add another phone";
  command). After the 10-s hold and `ble unpair` no phone is left, so the no-phone window follows the 120 s.
- Opening it (again) never shortens it (the no-phone window gives way, see above), undoes a setup hold and ends
  any setup claim; an explicit close does the same.
- It closes when its time is up (a setup hold keeps it open meanwhile), when a setup commits, and
  the no-phone window after the 5 minutes of a tracked face. A setup claim and its hold keep the source
  of the window they were taken in; a reopen after an undo keeps the hold's.
- Forgetting one phone of several opens no window (the button's double press, `ble pair` or COMMAND 3 from a
  remaining phone does).
- While open, the pairing services are advertised, and an accepted PAIR_OPEN takes the claim unless
  another connection holds it or a setup hold is live.

### 2.2 AUTH handshakes

All integers little-endian. Labels are ASCII without a terminator. `mac` is the 6 INFO bytes, most
significant first. Primitives: X25519 (RFC 7748; an all-zero shared secret is refused), SHA-256,
HMAC-SHA-256, HKDF-SHA-256 (RFC 5869), AES-128-GCM (12-byte nonce, 16-byte tag); every proof is
compared in constant time. Proofs are HMAC-SHA-256 truncated to 16 bytes.

**AUTH read value** (the record of the connection's last well-formed write, unchanged across reads
and blob reads until the next one):

| First byte | Record | Size |
|---|---|---|
| `0x00` | pending (a pairing is being computed) or no request yet | 1 |
| `0x90` | PAIR_RESP `[0x90][2][B 32][Nd 16][proof_d 16]` | 66 |
| `0xA0` | SESSION_RESP `[0xA0][2][Nd 16][proof_d 16]` | 34 |
| `0xE0` | RESULT `[0xE0][2][code]` | 3 |

**Result codes** (never ATT statuses; also the `code` of SETUP_RESULT): `0x00` R_OK; `0x01` R_NOT_NOW
(window closed, wrong state, a condemned connection, the dashcam's own computation failed, 4
PAIR_OPENs on one claim; for SETUP_RESULT, a COMMAND 8 or 9 from a connection that is neither the
hold's nor, for 8, already committed); `0x02` R_UNKNOWN_PHONE (no record, stored or provisional,
matches); `0x03` R_BUSY (another connection holds the claim, or a setup hold is live); `0x04`
R_WRONG_PROOF; `0x07` R_ID_IN_USE (`id_p` zero, stored or the provisional one); `0x08`
R_STORE_FAILED (a commit could not be persisted); `0x09` R_MTU (below 43); `0x0a` R_BAD_KEY
(PAIR_OPEN's `A` refused); `0x0b` R_EXPIRED (the setup hold ran out with its phone connected;
SETUP_RESULT only). `0x05` and `0x06` are reserved and never sent.

#### Pairing

**PAIR_OPEN** (82 bytes): `[0x12][0x02][id_p 8][prev_id 8][prev_proof 16][A 32][Np 16]`

```
prev_proof = HMAC(K_pair of prev_id, "DPv3 replace" || mac || Nc || id_p || prev_id || A || Np)[0..16]   (all zero for no prev_id)
Nc         = the connection's current Nc
```

`prev_proof` covers the rest of the request in its order, so it proves that one request only: a device
relaying the DashPal at setup time (section 2, Not covered) that puts its own key pair or `Np` behind a
phone's proof is unproven and pairs as a new phone, and the phone's record stays. An accepted request
consumes the connection's `Nc` (below), so a proof is never good twice, on that connection or any
other; a request refused at checks 2-6 keeps `Nc`, but its proof fits no other `id_p`, `A` or `Np`.

Link v2's PAIR_REQ (`0x10`, 98 bytes) is not a known type: ATT `0x80`, nothing changes.

Checked in order; the first failure decides the RESULT, and only check 1 is answered with an ATT error:

| # | Check | Failure |
|---|---|---|
| 1 | length 82, byte 0 = 0x12, byte 1 = 2 | ATT `0x80`; nothing changes |
| 2 | connection MTU >= 43 | R_MTU |
| 3 | the connection is not condemned, not computing a pairing, and fewer than 4 PAIR_OPENs were accepted on its live claim | R_NOT_NOW |
| 4 | the window is open, or this connection holds the live claim | R_NOT_NOW |
| 5 | no other connection holds a live claim, and no setup hold is live | R_BUSY |
| 6 | `id_p` is not zero, not a stored id and not the provisional one | R_ID_IN_USE (`Nc` is kept, so the phone draws a new `id_p` and retries at once) |

A failure at checks 2-6 changes nothing but the connection's AUTH read value. On passing, the `Nc`
the request was made over is captured for its answer and the connection's `Nc` is redrawn, so a
request is answered over one `Nc` only. `prev_id` only decides replacement: it is honoured only when
it is a stored id and `prev_proof` verifies under that record's key over the captured `Nc` and the
request's `id_p`, `prev_id`, `A` and `Np`; otherwise the request is a new phone. Then an authenticated connection's session is dropped first; the
connection takes the claim (its end fixed at this request + 15 s, a later request from the holder
never moves it; it keeps the window's source); the read value is `[0x00]` until the dashcam's answer
is ready:

```
b, B    = the dashcam's key pair for this request (precomputed while the window is open; used once)
Nd      = 16 random bytes
Z       = X25519(b, A)                    (A refused, a low-order point or an all-zero Z: R_BAD_KEY, condemned)
T_pair  = SHA-256("DPv3 pair" || mac || Nc || id_p || prev_id || prev_proof || A || Np || B || Nd)
OKM     = HKDF-SHA-256(salt = Nc || Nd, IKM = Z, info = T_pair, L = 64)
K_pair  = OKM[0..32], k_conf = OKM[32..64]
proof_d = HMAC(k_conf, "DPv3 dashcam" || T_pair)[0..16]
proof_p = HMAC(k_conf, "DPv3 phone"   || T_pair)[0..16]
```

The proofs confirm the key: anyone who changes `A`, `B` or `Nd` in flight without running both ends
fails them. They do not tell the phone which device answered (section 2, Not covered).

When the dashcam cannot compute its answer itself (its worker is busy, or its own key pair, X25519 or
HKDF fails on an internal error such as memory), the RESULT is R_NOT_NOW: nothing is counted, the
connection is not condemned and keeps the claim to its end, so the phone reads INFO again (a new
`Nc`) and sends a new PAIR_OPEN, at most twice (section 4). The phone cannot tell this R_NOT_NOW from
check 3's or 4's; INFO tells it whether a new request can pass.

`Nc` here is the captured one (the phone's, read before its request). The phone checks `proof_d` (a
wrong one: it disconnects and stores nothing), then writes **PAIR_FIN** (18 bytes)
`[0x11][0x02][proof_p 16]` and reads the RESULT:

| Case | RESULT |
|---|---|
| no answer pending, the claim no longer live, or the connection condemned | R_NOT_NOW |
| `proof_p` wrong | R_WRONG_PROOF, condemned, nothing kept |
| right | the phone `{id_p, K_pair}` (with a proven `prev_id`) is kept provisionally in RAM and nothing is persisted; the claim becomes the setup hold, the paired chime plays, and the connection has until 10 s from now (or its 30 s in the open window, whichever is later) for its first session: R_OK |

The connection is not authenticated yet: the phone reads INFO again (its `Nc` was redrawn) and runs
the session on it at once. The phone keeps the pairing only once SETUP_RESULT(8, R_OK) answers its
COMMAND 8 (section 2, Setup hold). The dashcam never ends a connection at the moment of a verdict; a
disconnect before the phone read a verdict is a plain link failure, never a verdict.

#### Session (every connection, and again on one already up)

**SESSION_REQ** (26 bytes): `[0x20][0x02][bid 8][Np 16]`, `bid = HMAC(K_pair, "DPv2 id" || mac || Nc)[0..8]`.
The dashcam computes `bid` for each stored record and the provisional one (constant-time compares);
the first match names the phone.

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
| right, the first session | the keys installed (counters 0): authenticated, may be primary; under the provisional record it is the setup hold's connection again; the same phone authenticated on the other connection is disconnected: R_OK |
| right, a re-handshake | the new keys and counters replace the old: the connection is not synced until its next COMMAND 7, so an alert routed to it goes to the buzzer: R_OK |

The dashcam switches keys when the FIN verifies; the phone tries the new receive key first and the
old one for frames sealed before the switch, and seals with the new key only after reading R_OK. An
iOS state-restoration relaunch with the connection kept simply runs the session again on it.

#### Deadlines of a connection not authenticated

A condemned connection: 1 s after its verdict (meanwhile every AUTH write answers R_NOT_NOW). The
claim holder: its claim's fixed end. A connection made while the window was open: 30 s after
connecting while that window stays open (a setup hold keeps it open). Any other, and one whose window
has closed (by its time, a commit or a command): 5 s after connecting, or 10 s after connecting once a
SESSION_REQ was accepted. 10 s after a pairing on it, from the pairing, when that is later. A deadline
already passed when the window closes ends the connection at the link's next tick (within 50 ms).

## 3. Framing

- Little-endian. Byte 0 = frame type, byte 1 = protocol version `1`. Fields follow in table order.
  The frame version byte stays 1; the link version (INFO `proto`) is 3: every frame travels sealed
  (section 3.3).
- `rsv` bytes are reserved: a sender writes 0 and a receiver ignores them.
- A sender never sends more than 20 bytes.
- A receiver **accepts a frame whose length is at least the v1 length for its type and ignores any
  trailing bytes** (it does not enforce the 20-byte maximum). Everything else is dropped and
  counted, never a crash. A receiver checks, in this order:
  1. length < 2: rejected `short`;
  2. the type is not a known type of this direction (dashcam-to-phone types are `0x01`-`0x08` and
     `0x0a`-`0x0c`, phone-to-dashcam types `0x81`-`0x86`): rejected `type`;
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
  | 10 | REPEATED_DISTRACTION | 21 | CALIBRATION_LOW_CONFIDENCE | 32 | CAMERA_AIM |

  32 CAMERA_AIM is tier 1 (an advisory, the chime; stored, never scored): the engine's aim watch found the camera's
  placement clearly bad, or the face out of view at speed, for `aim.watch_raise_s` (120 s); its detail text (frame, size,
  angle, roll, no_face) has no code and is sent as 0.
  31 CRITICAL_STAND_DOWN is tier 0 (log only, never audible, never scored): a critical alert stopped
  because the face had been gone `alerts.face_gone_stop_s` (30 s) with no known speed >= 10 km/h
  (the driver left the car); `value` = seconds gone, the condition start = when the face went.
  The XIAO's own events follow the engine's, tier 0 (log only, never audible, never scored), sent to the phone only
  (not in `events.jsonl`): 33 POWER_OFF, the dashcam turning off (`value` 1 = the button's 3-s hold, 2 = the `sleep`
  command); 34 POWER_OFF_REFUSED, the button's turn-off refused because a connected phone reports the car moving
  (`value` = that phone's speed in km/h). Both have `dur_ds` 0 and `detail` 0.
  The phone stores an unknown id as `UNKNOWN_<n>` and never scores it.
- EVENT `tier_aud`: bits 0-1 = tier (0 log, 1 advisory, 2 warning, 3 critical), bit 7 = `audible`
  (the engine would sound it; independent of mute, shadow mode and routing).
- EVENT `detail`: 0 none. UNRESPONSIVE: 1 `no_return` (D4, no return after a distraction warning),
  2 `eyes_closed`, 3 `no_return_critical` (F3, no return after a critical alert). MICROSLEEP: 4
  `nod`. CRITICAL_STAND_DOWN: 5 `face_gone`. Any other engine detail text (or one of these texts on
  another event) is sent as 0.
- EVENT `value_x10` = the engine event's `value` x 10, rounded, clamped to the i16 range (NaN = 0).
- STATUS `state`: 0 booting, 1 no_face, 2 calibrating, 3 monitoring, 4 limited, 5 paused (overheat of the
  vision board; an aiming stream on: in 4.0 monitoring pauses while the aiming picture is sent; or standing by:
  the dashcam is not tracking the driver because a connected phone reports no drive active, a pairing window
  opened on purpose is open or a phone is being set up, or with no phone answer the scene is still; section 5,
  "Tracking"), 6 camera_error (the vision board silent for 1 s, reporting a camera error, or speaking another link version).
- STATUS `flags`: bit 0 muted (mute command or shadow mode), bit 1 pairing window open, bit 2 time
  synced (a TIME_PING arrived this boot), bit 3 calibrated (detection ready), bit 4 primary (this
  link is the dashcam's primary link), bit 5 buzzer active (the buzzer is sounding an alert), bit 6
  live (a blink was detected in the last 60 s), bit 7 re-aim (the camera needs re-aiming: the
  engine's aim watch raised CAMERA_AIM; kept in NVS across power cycles until the watch finds the
  placement good again or an aiming stream that was on stops; sent on every STATUS, at boot and
  while monitoring is paused too; 0 on firmware before 3.6).
- STATUS `fps_x10`: the frame rate x 10 (saturating at 255; in 4.0 the vision board's processed frame rate from its
  HEALTH, 0 once that is 3 s old). `temp_c`: chip temperature, clamped (in 4.0 the vision board's HX6538).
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
  | 6 | no_face | the no-face alert: the driver's face out of view while the phone reports the car moving at 20 km/h or more (FACE_LOST; buzzer SOUND_NO_FACE, two beeps every 5 s). Continuous, tier 2, silent on both outputs while no phone is live |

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
- SETUP_RESULT answers COMMAND 8 and 9 (section 2, Setup hold): `op` 8 commit or 9 cancel, `code` a
  result code (section 2.2), `bond_count` the phones stored after it. The dashcam also sends
  SETUP_RESULT(9, R_EXPIRED) unasked to the setup hold's connection when the hold's 10 minutes run out.
- AIM and VIEW_STATE carry the setup's aiming stream (section 3.5), only to the connection that streams or asks.
  AIM: `seq` the camera frame counter mod 256; `score` floor(100 x the aim score), 0-100, never
  rounded up to the good mark: it is ceil(100 x `aim.good_score`) (90) or more exactly when bit 2 is
  set and `hint` is 0 (a receiver clamps anything above 100 to 100); `hint` what limits the score
  (section 3.5; a receiver shows generic text for a value it does not know); `flags` bit 0 a face,
  bit 1 the face fully in the frame, bit 2 a good aim (the aim score at or above `aim.good_score`),
  bits 3-7 0; `iod` round(500 x the
  outer-eye-corner distance in frame widths), saturating at 255; `yaw`, `pitch` the head pose against
  the camera in degrees, rounded and clamped to +-127, 0 with no face.
  VIEW_STATE: `on` 1 on (or still on, or for a query: would start), 0 stopped or refused; `reason`
  the gate (section 3.5); `left_s` the whole seconds the stream may still run: the aiming budget left,
  capped by the setup hold left while a hold lasts (0 for a setup stream whose hold has ended).

### 3.2 Phone to dashcam (RX write)

| Type | Name | Fields after `[type][ver]` | Length |
|---|---|---|---|
| `0x81` | STATE | `flags u8, ttl_ds u8, speed_cms u16, local_min u16, boot_id u32, ack_seq u32` | 16 |
| `0x82` | ACK | `boot_id u32, ack_seq u32` | 10 |
| `0x83` | ALERT_ACK | `alert_id u16, outcome u8` | 5 |
| `0x84` | TIME_PING | `req_id u16, epoch_ms u64` | 12 |
| `0x85` | RESUME | `boot_id u32, next_seq u32` | 10 |
| `0x86` | COMMAND | `op u8, arg u8` | 4 |

- `0x87` and `0x88` are not types: dropped and counted.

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
  | 3 | open pairing window | opens the window for 120 s, source command ("Add another phone"; until one new phone commits); undoes another phone's setup hold and ends any setup claim; ignored from the setup hold's own connection |
  | 4 | forget me | deletes this phone's pairing record (persisted), then disconnects (within 1 s; from then on the link takes no more commands and no PAIR_OPEN: a new pairing needs a new connection); the last phone forgotten opens the no-phone window (section 2); from the setup hold's connection it cancels the setup instead (as op 9) |
  | 5 | pair confirm | plays the paired chime unless a pairing chime played in the last 10 s, then sends PAIRED |
  | 6 | test sound | `arg` = ALERT sound 1-5, played on the buzzer (ignored while an alert sounds) |
  | 7 | hello | sends HELLO + STATUS and, if an alert is active, ALERT with `route = 0`; an alert routed to this phone falls back to the buzzer first (cause 3) |
  | 8 | setup done | commits the setup hold (section 2, Setup hold): SETUP_RESULT(8, ...) |
  | 9 | setup cancel | undoes the setup hold: SETUP_RESULT(9, R_OK, phones), then the connection ends 1 s later |
  | 10 | aim | the aiming stream (section 3.5): `arg` 1 start (a setup stream from the setup hold's connection, a re-aim stream from a paired phone while no hold lasts), 3 start as 1 does and the phone takes compact pictures (section 3.4), 0 stop, 2 query (answers whether it would start, never starts); 1 or 3 on a stream already on for that connection switches it to whole pictures only (1) or compact ones too (3); each answered VIEW_STATE; another `arg` is ignored and counted |
  | 11 | view ack | the aiming stream's image acknowledgement (`arg` the image number, section 3.4); ignored and counted with no stream on that connection |

  Unknown `op` values and COMMAND 6 with `arg` outside 1-5 are ignored and counted.

### 3.3 Sealed frames

Envelope (TX notify and RX write): `[ctr u32 LE][AES-128-GCM ciphertext of the frame][tag 16]`.

| Part | Value |
|---|---|
| inner frame | an unchanged frame of section 3, 2-20 bytes, byte 1 = 1 |
| dashcam -> phone | key `k_dp`, `dir = 0x01` |
| phone -> dashcam | key `k_pd`, `dir = 0x02` |
| the aiming stream (`VIEW` notifications) | key `k_dp`, `dir = 0x03`, a record of 1-488 bytes instead of a frame |
| nonce (12 bytes) | `[dir][0 x 7][ctr u32 LE]` |
| aad (2 bytes) | `[0x02][dir]` |
| `ctr` | 0 at each session start (and re-key), per direction, `VIEW` with a counter of its own; +1 for every seal, never reused (a notify NimBLE refused or a write that failed included); at 2^32 - 1 the sender ends the connection |

- The dashcam seals just before NimBLE takes the notification (one counter per attempt); a
  connection that is not authenticated gets nothing.
- Opening: fewer than 22 bytes, or a tag that does not verify: dropped and counted; 32 such frames or
  failed re-handshake FINs in one session end the connection. Then the replay window (after the
  tag): accepted if `ctr` is above the highest seen, or up to 63 below it and not seen; otherwise
  dropped and counted, the connection kept. The phone keeps a replay window of its own for `VIEW`.
- A sealed frame is at most 40 bytes (an ATT MTU of 43). The phone drops TX notifications that arrive
  before its session.

### 3.4 VIEW records

The `VIEW` characteristic carries the setup's aiming picture as JPEG images cut into records, one
record per notification, each sealed in direction 3 (section 3.3), while the stream of section 3.5
is on. The layout is the one the v3 vectors pin (`v3.view` in `tests/ble_vectors.json`).

- Record: `[kind 0x01][ver 1][frame u8][orient u8][total u16][offset u16][data]`, an 8-byte header and
  then the image bytes from `offset`: a whole JPEG, `total` its length and `offset` counted from its first byte. A
  compact picture's record is the same with `kind` 0x02: the JPEG without its header (below), `total` and `offset`
  counting the body bytes only. Every record of an image carries the same `kind`.
- `orient` is `0x80 | k`, k = 0-3 the quarter turns of the mount orientation the vision board made the
  picture at (the `orient_k` of the FRAME the picture comes from), or 0 when it is not known. Every
  record of an image carries the same value. A receiver that does not use it ignores it, as any `rsv`
  byte.
- `frame` numbers the images of a stream 1-255, then wraps from 255 to 1 (never 0), whole and compact ones alike. `total`
  is 1-6144 bytes. An image's records go in offset order, back to back, and images go strictly one after another.
- `data` is as long as the MTU allows: `min(total - offset, MTU - 3 - 20 - 8)` (ATT, the counter and
  tag, the header), so MTU 247: 216, MTU 185: 154, MTU 100: 69 bytes a record; an MTU above 511 counts as 511 (480).
- **Header.** A JPEG's header is its first H bytes, H the offset just past its start-of-scan segment: from `FF D8`,
  segments `FF xx len_hi len_lo ...` (the big-endian length counts its own 2 bytes and the segment's) up to and including
  the `FF DA` segment, whose length gives its end. A JPEG that does not parse that way (another byte where a segment
  starts, a marker without a length, a length below 2, the image ending first, no body byte after the header) or whose H
  is above 1024 has no header.
- **Compact pictures** go only in a stream the phone started with COMMAND 10 `arg` 3 (section 3.5). The phone shows a
  `kind` 0x02 image as header + body, the header being the first H bytes of the most recent `kind` 0x01 image of this
  stream it completed; with none (no whole image completed yet in this stream, or that image had no header) it
  acknowledges the `kind` 0x02 image and drops it.
- The dashcam decides at an image's first record. It sends the image whole when the stream is on with `arg` 1, for the
  first picture of a stream, when the picture has no header or its header differs in any byte from the header of the
  last whole picture it sent (the bytes are compared, never assumed), when 15 compact pictures went since the last whole
  one (at least every 16th picture is whole, so a phone that missed the header image recovers within a second), after a
  whole image was lost (no COMMAND 11 within 1.5 s), and first after a COMMAND 10 `arg` 3 that switched a running stream
  to compact pictures; otherwise compact. `frame` numbering, COMMAND 11, the loss timer and `orient` are shared by both
  kinds. The header copy the dashcam compares against lives in the stream's state only and is zeroed with the image
  buffer at every stop.
- The phone opens a `VIEW` notification under the session's receive key in direction 3 with a replay
  window of its own (section 3.3), and reassembles with at most 2 images open: a record with another
  `kind` (a phone that asked with `arg` 1: any but 0x01; with `arg` 3: any but 0x01 and 0x02) or `ver`, or `frame` 0, or a
  frame among the last 128 it completed, is ignored; a record
  whose `offset` is not where its image stands, that runs past `total`, whose `total` is above 6144
  or differs from its image's gives that image up; a new image while 2 are open gives up the older.
  An image completes when every byte of `[0, total)` has arrived. A completed or given-up image is
  acknowledged once with COMMAND 11 (`arg` = `frame`).
- Every stream numbers its images from 1 again (section 3.5), so at each new session, and each time
  it asks for a start (COMMAND 10 `arg` 1 or 3) while its stream is not on, the phone forgets the frames it completed
  and drops its open images unacknowledged, and forgets the header it holds. A phone that kept the frames would ignore the
  new stream's first images, leave them unacknowledged and get no picture until each had been lost.

### 3.5 The aiming stream

The aiming picture (`main/ble_view.c` through `ble_link.c`) is the one way the camera picture leaves the
dashcam (in 4.0 it comes from the vision board over the board link and the XIAO relays it). COMMAND 10 `arg` 1 (whole
pictures only) or `arg` 3 (compact pictures too, section 3.4) opens it, only while no connected phone reports the car
moving or a drive, as one of two kinds fixed at its start:

- a **setup stream**, from the connection holding the setup hold;
- a **re-aim stream**, from a paired phone (an authenticated connection that is not ending and is not a
  setup hold's provisional phone) while no setup hold lasts. The device plays the camera-view sound
  (two 80-ms pips 120 ms apart, also when muted or in shadow mode) and lights the dash-dot LED at its
  start.

When any stream that was on stops, for whatever reason, the device recalibrates (as COMMAND 2: the
camera may have moved) and clears the re-aim flag (STATUS bit 7): the driver has looked at the picture.

Gates, checked on every COMMAND 10, every link tick (50 ms, 10 ms while a stream is on), every STATE and every
change of the device's inputs; the first that fails is the VIEW_STATE `reason`, a refusal (`on` 0) or the stop of
a running stream, in this order:

| reason | name | refused or stopped when |
|---|---|---|
| 1 | not_allowed | a setup hold lasts and the connection is not its own, or the hold was taken in a window that COMMAND 3 ("Add another phone") opened (a re-aim stream stops so when a setup hold starts); or, with no hold, the connection is not a paired phone |
| 9 | hold_ended | the setup hold ended (committed, undone or expired) while a setup stream ran |
| 10 | mtu | the connection's ATT MTU is below 100 |
| 8 | no_state | the connection's own last STATE is 3 s old or older (the phone sends one every 900 ms during setup: the keepalive) |
| 3 | drive | any authenticated connection's STATE younger than 3 s has `drive_active` |
| 2 | moving | any such STATE has `speed_valid` with `speed_cms` 139 (5 km/h) or more |
| 4 | budget | 10 minutes of aiming were used since boot, the button's last double press or 10-s hold, or the last `ble pair` (a setup undone never gives time back) |
| 5 | busy | another connection streams (4.0 has no USB viewer) |
| 6 | camera | the camera is not delivering frames (in 4.0: no HELLO from the vision board yet, a stall, a camera error, a link version mismatch, or an overheat pause) |
| 7 | memory | the image buffer or the encoder could not be set up |
| 0 | ok | on; or stopped by COMMAND 10 `arg` 0 |

- A running stream rides out `no_state` and `camera` for 5 s (a late STATE, a stall or reset of the vision
  board): it stops with that reason only once the gate has failed for 5 s in a row, and a COMMAND 10 from its
  connection meanwhile is answered `on` 1. Every other gate stops it at once, also during those 5 s. A start
  or a query from a connection that is not streaming gets every gate at once.
- Every COMMAND 10 is answered with VIEW_STATE; `arg` 3 gets the same gates and the same answer as `arg` 1. `arg` 1 or 3
  on a stream already on for that connection answers `on` 1 again and sets the stream's mode (an image already being
  sent finishes as it began). A firmware without compact pictures ignores `arg` 3 (counted) and sends no VIEW_STATE: the
  phone asks again with `arg` 1 after 1.0 s without one. A stop for a gate sends VIEW_STATE(0, reason). A setup stream stops with
  VIEW_STATE(0, 9) when the setup commits (before its SETUP_RESULT), is cancelled (after its
  SETUP_RESULT) or runs out (before its SETUP_RESULT(9, R_EXPIRED)); the committed phone, now paired,
  may then start a re-aim stream. Any stream stops silently when its connection disconnects, loses its
  session, re-keys or is ended by the dashcam. Both kinds share the aiming budget.
- Pictures: a 128 x 128 grey JPEG, the centred square of the upright image at the picture's quarter-turn (a vision
  image without the aiming capability sends 192 x 144, or 144 x 192 a quarter-turn round), each pixel the
  mean of a 4 x 4 block of the VGA frame, encoded by the vision board's hardware JPEG encoder with its
  finer table, the coarser one if the finer one's coded data (the file without its header) is over 430 bytes; at most
  6144 bytes (docs/LINK_PROTOCOL.md).
  The dashcam takes a picture the vision board hands over when 28 ms have passed since the last one it took and the
  image in its one buffer is not being sent (its records still waiting for the radio: the picture is skipped). At most 4
  images are unacknowledged (an image takes its credit at its first record); a picture that finds no credit free waits in
  the buffer, and a newer picture replaces it under the same `frame` number, so the phone always gets the newest. The XIAO
  asks the vision board for 30 pictures a second (12, then 4, when an older vision image refuses the rate), so that sets
  the rate when the radio keeps up (the 28 ms gate sits below its 33 ms on purpose: a gate at or just above the picture
  period skips every other picture). An image counts as lost, and frees its credit, 1.5 s after its last
  record went out without COMMAND 11. COMMAND 11 for an image still being sent stops its remaining
  records. `frame` runs 1-255 per stream and wraps to 1.
- Records go out only after every TX frame waiting for that connection, while NimBLE keeps at least
  10 buffers free in the pool notifications come from, at most 6 per link-task round and the next round at once.
  A record held back for buffers is tried again within 2 ms. A refused notification is offered again, sealed
  with the next VIEW counter.
- While a stream is on, the dashcam asks its connection for a 15 ms interval (the shortest an iPhone grants) (latency 0, supervision 6 s),
  251-byte LL packets (data length extension) and the 2M PHY; the central decides. When the stream stops it asks
  for 15-30 ms again.
- Aiming frames: while the stream is on, a vision board with the aiming capability sends detector-only frames
  (no head angles) and a centred square picture. Their AIM is scored against that square (side = the shorter
  frame side, aspect 1), with the size ends scaled so a face at a given distance gets the size verdict it gets on
  the full frame; their yaw and pitch count as straight ahead and the AIM's `yaw` and `pitch` are 0. They never
  reach the engine.
- AIM goes to the streaming connection at most every 200 ms with the newest result, at once when the
  face comes or goes, and only for a result newer than the last one sent; only the newest waits.
- The aim score (`dms/aim.py`, `dms_aim.c`, `aim.*` settings, `docs/AIM_LIMITS.md`) is the lowest of
  five ramps: the room between the face's 478-landmark box and the picture's sides (0.55 IOD at the
  sides, 0.40 at the top, the chin up to 0.10 below the bottom, each falling to 0 at the edge or, for
  the chin, 0.20 below it), the face's size (an IOD of 0.090 frame widths, falling to 0 at 0.072), the
  head yaw (30 deg, 0 at 50) times its pitch (-20 to +20 deg, 0 at -35 and +30), its roll (35 deg, 0 at
  55) and the face's luma (30, 0 at 20). It is 0 with no face. `hint`: 0 good, 1 no face, 2 / 3 / 4 / 5
  the face near the image's left / right / top / bottom edge (as the dashcam sends the image: the
  landmarks come from the very frame it sends, flipped by the sensor or not), 6 too close, 7 too far, 8 / 9 the camera too far
  to the driver's right / left, 10 the camera too high, 11 too low, 12 tilted, 13 too dark. The score
  never feeds the engine (in 4.0 the engine pauses while the stream is on, STATUS 5); the engine's aim watch scores
  every face frame's placement itself (the same ramps without the light, `docs/AIM_LIMITS.md`).
- Nothing of the picture is stored: the image buffers (on both boards in 4.0) are zeroed at every stop, and pictures
  and scores never reach a log, the flash or any other connection. The status LED shows the stream (section 8).

## 4. Connection sequence (phone)

1. Connect: iOS pending connect by peripheral identifier; Android `connect(id, {autoconnect: true})`,
   re-issued after every disconnect, or a direct connect after a foreground scan.
2. Android `requestMTU(247)`; both platforms `retrieveServices` (no `AUTH`: Android refreshes its
   cache once; still missing, the attempt fails).
3. **Read INFO** (`Nc`); SESSION_REQ, SESSION_RESP, SESSION_FIN, RESULT (section 2.2), within 5 s. On
   R_UNKNOWN_PHONE, or INFO `proto` below 3, the phone shows it needs setting up again but keeps
   retrying (30 s, then every 60 s); on a wrong dashcam proof or another `mac` it disconnects and
   sends nothing. A non-zero ATT status on an AUTH write is a transport fault, never a verdict.
4. `startNotification(TX)`, then sealed **COMMAND 7 hello**.
5. On HELLO: TIME_PING x3 (100 ms apart); **RESUME after the 3 echoes or 500 ms**, whichever comes
   first; then STATE at least every second while the app is in the foreground, a drive is open, or
   the phone is sounding a DashPal alert (every 450 ms while it sounds a critical one); otherwise
   only when its flags change.
6. TIME_PING x3 again every 10 minutes.

Setup (a new phone, while the window is open; no system pairing dialog): read INFO (`proto`, window
open, not busy, `Nc`); PAIR_OPEN; read AUTH until it is not pending (every 100 ms, up to 3 s); check
`proof_d`; PAIR_FIN; read the RESULT; read INFO again (new `Nc`); the session on the same connection;
COMMAND 7; STATE every 0.9 s without `can_play`, with `speed_valid` only from a fresh location
sample; COMMAND 5, PAIRED; the setup's steps; then COMMAND 8, and the phone keeps the pairing on
SETUP_RESULT(8, R_OK). To cancel, COMMAND 9 instead: SETUP_RESULT(9, R_OK), and the connection ends
1 s later. Busy (flags bit 1 or R_BUSY): read INFO again every second for up to 16 s. R_NOT_NOW to a
PAIR_OPEN (its first verdict, or in place of the pending answer): read INFO again; when it is not
busy, and the window is open or the phone holds the claim (a request of its own was answered pending
or PAIR_RESP less than 15 s ago), wait 300 ms and send a new PAIR_OPEN (a new key pair and `Np`, the
same `id_p`, the new `Nc`). At most 2 such retries per setup connection; after them, or when INFO
does not allow one, the window closed means the phone asks for the button, anything else is a
failed setup. A retry never extends the claim. A connection lost during the hold: the phone
reconnects and runs a session under the new key within 60 s; when its COMMAND 8 went unanswered it
sends it again on that session (R_OK if the commit went through), and R_UNKNOWN_PHONE means the setup
was undone. Add another phone: the paired phone sends COMMAND 3; the new phone pairs in that window,
which admits one phone.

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
  once; no primary = unknown, except that while a setup hold lasts it is 0, a known stop. `local_min` = the last received value (from any authenticated link)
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
- **"Also beep on DashPal" off**: while a phone is present (an authorized link, not being ended, with a STATE
  younger than 10 s: the primary if it is one, else the one whose STATE arrived last) and that STATE lacks
  `buzzer_too`, the buzzer plays no engine alert at all: the continuous sound stays gated whatever the routing
  does (unrouted, fallen back, a phone that cannot play), and no engine one-shot is played (the engine's ready
  chime included). ALERT, ALERT_FALLBACK and ALERT_STOP go out exactly as described here, so the phone shows
  every alert; STATUS bit 5 stays clear. When no phone is present (none connected, or its STATE 10 s old) the
  rules above apply and the buzzer is the fallback. Never affected: the boot, pairing, paired, connected,
  identify, test (COMMAND 6), camera-view, power-off and refused sounds.
- No routing target: ALERT `route = 0` to every synced link; the buzzer plays at once (unless "also beep on
  DashPal" is off, above).
- Other synced links always get the same ALERT with `route = 0`.
- **One-shots** (advisories): with a routing target, outside a fallen-back episode, the sound is
  held back from the buzzer and sent as ALERT `mode = 0`, `route = 1`. ALERT_ACK(0), a missed
  deadline, the routing target changing or a disconnect before the confirm: the buzzer plays it at
  that moment and ALERT_FALLBACK is sent. After a confirm the dashcam still honours ALERT_ACK(0) for
  3 s (the phone could not finish it). Without a routing target, the buzzer plays it at once.
- The sound clears: ALERT_STOP(0). Monitoring pausing (overheat, the aiming stream in 4.0, standing by)
  and deep sleep go through the same path and send ALERT_STOP(0).
- Mute (the `mute` command or shadow mode): ALERT_STOP(2), and no ALERT while muted. Unmute while a
  sound is active starts a new alert (a new episode, normal routing).
- On a (re)connect while an alert is active: after HELLO and STATUS the link gets ALERT `route = 0`
  (visual only, never re-routed).

### Tracking (`track_gate.c`, `main.cpp`)

The dashcam watches the driver only while its tracking gate is on; standing by, the engine gets no frames (its
clock ticks, paused), nothing sounds, no EVENT or ALERT goes to the phone, nothing is calibrated, STATUS `state` is
5 and the LED stays dim solid. The rules, in order:

1. A pairing window opened on purpose (button, console, COMMAND 3) is open, or a phone is in its setup hold: stand by.
2. A connected, authorized phone has sent a STATE: `drive_active` in a STATE younger than 10 s tracks; a STATE
   without `drive_active` (any age) stands by. A phone whose last STATE had `drive_active` but is 10 s old, a
   disconnect, or no phone at all: no phone answer, rule 3.
3. No phone answer: the vision board's scene-motion level (HELLO capability bit 5, FRAME flag bits 13-15). The scene
   moves while at least half of the last 3 s of frames (at least 12 of them) have level 1 or more; tracking lasts
   30 s after the last such window. A vision board without the capability: always track.

When tracking resumes after a standby, the engine starts a new trip if the phone's drive started (an idle phone
before) or the standby lasted 5 minutes or more; after a pairing pause it recalibrates (unless an aiming stream's
end already did); otherwise it carries on. The console's `status` and `stats` carry
`"track":{"on","why","motion":{"cap","level","frac_x100"}}`, `why` one of `drive`, `moving`, `always` (on) or
`no_drive`, `pairing`, `still` (off). Settings: `track.motion_min_level` (1; 1-3), `track.motion_on_frac` (0.5;
0.05-1), `track.motion_window_s` (3; 1-10), `track.motion_hold_s` (30; 5-600), `track.new_trip_idle_s` (300;
30-3600), clamped to the ranges.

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

- Button (D1, or BOOT; `button_seq.c`): a double press (two or more presses, each released within 800 ms,
  at most 500 ms apart; acted on 500 ms after the last release) = open the pairing window (and undo a setup
  in progress). A single press (one press released within 800 ms; acted on 500 ms after its release) while the
  pairing window is open = the window's time ends now, as when it runs out: a phone in its setup hold keeps
  the window until its setup commits or is undone, a phone that only holds the setup claim keeps it to its
  fixed end, and the window does not reopen after an undo; the exit sound plays (a falling 3136-2794 Hz glide
  of 160 ms, 60 ms rest, 2349 Hz for 60 ms). A single press with the window closed does nothing. Holding 10 s =
  forget every phone, disconnect every phone, then open the pairing window (120 s with the pairing tick, then the
silent no-phone window until 10 minutes after; a single press ends either). At the 3-s mark of a hold the
  LED goes dark and the power-off sound plays (refused instead while any authenticated phone's STATE younger
  than 3 s has `speed_valid` with `speed_cms` 139 (5 km/h) or more: the refused sound, event 34, the LED
  unchanged, and its release does nothing); letting go before 10 s then turns off (event 33) with no second
  sound, unless the car started moving meanwhile (refused at the release, event 34, the LED back to normal).
  A press released between 800 ms and 3 s does nothing. A press down at boot counts for nothing until it is
  released. Any press while off wakes the dashcam (the XIAO boots; the vision board, paused while off, runs again).
- Pairing tick: while a pairing window opened by the button, `ble pair` / `ble unpair` or COMMAND 3 is open,
  the dashcam plays two 20-ms pips (3520 then 3951 Hz, 30 ms apart) every 3 s, the first 3 s after the
  opening. None for the window that opens at power-on with no phone paired, none while a setup hold lasts,
  and a tick that falls while the buzzer plays anything (an alert included) is skipped. The tick and the exit
  sound are heard also when muted and never go to a phone.
- Console: `ble` (status JSON: phones paired, the window and its time left, the advertised service
  `adv`, the setup claim, the setup hold `hold` (`live`, `link`, `src`, `left_s`), each link's auth
  state, the aiming picture `view` (`on`, `link`, `unacked`, `left_s`, `used_s` and its counters: starts,
  refusals, images, records, KB, lost, dropped, failed notifies, records held back for buffers `no_mbuf`, images sent
  `whole` and `compact`, the header bytes compact images left out `hdr_saved_kb`, pictures `replaced` while they waited,
  the link's last interval `itvl_x100` (ms x 100), PHY `phy` and LL data length `dl_tx` as the controller
  reported them, and `run`: the current stream, or the last one after its stop: `on`, `compact_mode` (started or switched
  with `arg` 3), `mtu`, `dur_s`, pictures `offered` by the vision board, of those `gated` (inside the 28 ms) and `busy`
  (the buffer's image still being sent: the radio), `taken`, `replaced`, `credit_waits` (images that waited for a
  credit), `sent` (last record taken by NimBLE), `acked`, `lost`, `whole`, `compact`, the mean data bytes of a whole and a
  compact picture `whole_mean_b` / `compact_mean_b`, records a picture x 10 `rec_x10`, `hdr_saved`, the mean time from an
  image's last record to its COMMAND 11 `ack_ms_mean`, records held back for buffers `no_mbuf` and refused notifies
  `notify_failed`, and acknowledged pictures a second x 10 over the last 5 s `fps5_x10` and over the stream `fps_x10`;
  never a picture or a score), the
  counters with `setup_busy`, `hold_commit`, `hold_undo`, `auth_ok`, `auth_fail`, `pair_ok`,
  `seal_fail`, `rx_replay`, `rekey_ok`, and `nimble_stack_free` (the NimBLE host task's stack
  high-water mark in bytes, -1 while it is not running)), `ble pair` (open the window, source
  console; beeps), `ble unpair` (forget every phone, then open the window for 120 s, followed by the silent
  no-phone window until 10 minutes after; beeps),
  `ble selftest` (the cryptography against published values and the shared vectors, a timed X25519
  and a timed pairing answer through the worker: `{"ok":true,"x25519_ms":N,"pair_resp_ms":M}`),
  `ble off` / `ble on` (sets `device.ble`; takes effect after `reboot`). The console is the board's
  USB-C power port, so `ble pair` and `ble unpair` beep.
- Status LED (D2, PWM; PROD_SPEC section 7): pairing window open = a dim-bright fade every 2 s; a pairing or
  a connection = four bright 80 ms blinks. While the aiming picture goes to a phone it blinks dash-dot (on 600 ms, off 150, on 100, off
  150, every second), before every other pattern, identify and pairing included. `stream on` and
  `stream preview` are refused while the aiming picture is on, and the picture is refused (busy) while
  either runs.
- Settings: `device.ble` (1 = Bluetooth on), `device.ble_ack_ms` (750; 300-1500); the aim score's limits
  are the `aim.*` settings; the tracking gate's are `track.*` (section 5, "Tracking").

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
| `STATE <state> <flags> [fps_x10] [temp_c]` | the dashcam's STATUS `state` and the device flags it reports (only bit 3 calibrated, bit 6 live and bit 7 re-aim are taken; the others are the link's own) |
| `MUTE 0\|1` | mute / unmute |
| `PAIRWIN 0\|1` | open (120 s, source console, as `ble pair`) / close the pairing window |
| `PAIRFAIL <n>` | the next `n` pairings (0-255; 0 cancels) fail as the dashcam's own internal error: the PAIR_OPEN is accepted and the claim taken, and the AUTH read gives R_NOT_NOW instead of PAIR_RESP |
| `WIPE` | every phone forgotten and every connection ended; the no-phone window opens until 10 minutes from now (`WINDOW 1`, `ADV`); answered `PHONES 0` |
| `PRESS5` | the button pressed 5 times: the pairing window for 120 s, source button (a setup in progress is undone) |
| `PRESS10` | the button pressed 10 times within 6 s: every phone forgotten and every connection ended, then the window for 120 s, source button, followed by the no-phone window (source boot) until 10 minutes from now |
| `FACE <ms>` | the engine tracked a face for `ms` more (a boot window with no setup closes once that adds up to 5 minutes) |
| `HOLDQ` | answered `HOLD <conn>\|- <source> <left_s>`: the setup hold's link (`-` while its phone is away), the window source it was taken in (`boot`, `button`, `console`, `command`) and the seconds left of its 10 minutes; `HOLD - none 0` with no hold |
| `PHONES` | answered `PHONES <n> <id hex>...` |
| `BLOCK <conn> 0\|1` | 1: notifies to that phone fail (as with ENOMEM) until `BLOCK <conn> 0` |
| `AIMF <score> <hint> <flags> <iod> <yaw> <pitch>` | the engine's aim result for the next frame (the AIM frame's fields, section 3.1; `seq` is the simulator's frame counter): sent to the streaming phone at once when the face came or went, else on the next `T` 200 ms after the last AIM |
| `VIEWF <len> [k]` | the vision board offers a picture (4-8192 bytes) made at `k` quarter turns (0-3; default unknown): when the stream takes one (section 3.5), the stand-in JPEG of `len` bytes (`ff d8`, then `(i*31 + frame*7) & 0xff` for `i = 2 .. len-3`, then `ff d9`, `frame` the number the image gets: a picture that replaces one waiting for a credit gets its number); it has no header (section 3.4), so it always goes whole; over 6144 bytes it is dropped; nothing when no picture is taken |
| `VIEWJ <len> <hdr_len> [hdr_seed] [k]` | as `VIEWF`, but the first `hdr_len` bytes (16-4096, at most `len` - 3) are a parseable header that depends only on `hdr_len` and `hdr_seed` (0-255, default 0): `ff d8`, `ff db` with the length `hdr_len - 14` followed by `(hdr_seed*13 + i*7 + 1) & 0xff` for `i = 0 .. hdr_len - 17`, then `ff da 00 08 01 01 00 00 3f 00`; the body bytes and `ff d9` as `VIEWF`'s. In a compact stream the same `hdr_len` and `hdr_seed` give the same header (compact pictures); a header over 1024 bytes goes whole |
| `CAM 0\|1` | the camera stops / starts delivering frames to the engine (gate camera) |
| `VIEWQ` | answered `VIEWS <on> <conn\|-> <unacked> <images> <left_s>`: the aiming stream on, its phone, images not yet acknowledged (at most 4), images sent, `left_s` as VIEW_STATE has it |
| `VIEWRUN` | answered `VIEWRUN mode=<1\|3> mtu=<n> offered=<n> gated=<n> busy=<n> taken=<n> replaced=<n> waits=<n> sent=<n> acked=<n> lost=<n> whole=<n> compact=<n> records=<n> hdr_saved=<n>`: the current (or last) stream's diagnostics as the `ble` console shows them in `view.run` (section 8; `waits` is `credit_waits`) |
| `VIEWBLOCK <conn> 0\|1` | 1: `VIEW` notifies to that phone fail (as with ENOMEM; TX unaffected) until `VIEWBLOCK <conn> 0`; a refused record is offered again with the next VIEW counter |
| `CTXQ` | print the engine context |
| `Q` | quit |

Output:

| Line | Meaning |
|---|---|
| `BOOT <boot_id hex>` | the first line |
| `TX <conn> <sealed hex> <frame hex>` | a frame notified to that phone, sealed (as on the air) and in clear |
| `VX <conn> <sealed hex> <record hex>` | a `VIEW` notification to that phone (section 3.4, `kind` 0x01 or 0x02), sealed in direction 3 and in clear; printed after the input line's `TX` lines, once no TX frame waits for that phone and the image has a credit |
| `VIEW <conn> on` / `VIEW <conn> on reaim` / `VIEW <conn> off <reason>` | a setup / a re-aim stream started (a re-aim also prints `PLAY once 8`) / a stream stopped (`reason` as VIEW_STATE's, section 3.5; also when its phone is gone), followed by `CMD recalibrate <conn>` as the device recalibrates |
| `LED aim 1\|0` | the status LED's aiming pattern (dash-dot) on / off, with the stream |
| `PLAY cont <code> <level>` | the buzzer audibly plays a continuous sound (code = ALERT sound code) |
| `PLAY once <code>` | the buzzer plays a one-shot (code = ALERT sound code; 6 = paired chime, 7 = identify, 8 = camera view); never a one-shot or the identify sound while the requested continuous sound is tier 3, gated or not |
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
| `CMD recalibrate <conn>` | COMMAND 2 reached the engine, or an aiming stream on `conn` stopped (the device recalibrates) |
| `CTX <speed_kmh\|nan> <local_min\|nan>` | the answer to `CTXQ` |
| `ERR <msg>` | a malformed input line |

`PLAY cont` / `STOP` describe what is audible: the requested sound combined with the gate. A gated
sound (routed to the phone, a critical one included) prints nothing until it falls back. While a phone is present
with "also beep on DashPal" off (a STATE younger than 10 s without `buzzer_too`), no `PLAY cont` or `PLAY once` of
an engine sound is printed at all, also after a fallback. A COMMAND 4 ends its link (`TERM <conn> forget`) and the
link takes no more commands.
