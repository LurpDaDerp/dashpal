# Review of track T3 (dp_link codec), correctness lens

Verdict: pass. No blocking or major issue was found. The codec matches ARCHITECTURE.md section 6, and every result in the T3 report was reproduced. Six minor issues follow. Everything ran on the host. Nothing ran on hardware, and every hardware figure in T3 is a calculation.

## What was checked

- I read all of ARCHITECTURE.md (sections 6 and 11 in detail) and the link parts of notes B, D and H. I then checked the C codec, the Python twin, the host test program, the Makefile, the pytest file and LINK_PROTOCOL.md against the contract, field by field.
- Field order, sizes and flag bits of FRAME (171 B), HEALTH (23 B), HELLO (36 B), VIEW, ACK and all 8 CONTROL ops match the contract. I added the offsets up by hand.
- CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) runs over ver..payload and is stored little-endian. The resync rule (restart at the byte after the failed A5 on a ver, len or CRC error) is implemented in both C and Python.
- The reassembler wipes on drop, on release and on reset, enforces the 6144-byte limit, and drops pictures that are unfinished or arrive out of order.
- I checked the FRAME fields against gaze-deploy `dms/system.py` `inputs()` (read-only). Lid and eye_ok are both ordered subject-right then left, which matches the contract.
- All work was done in copies under `/home/lurpd/dev/dashpal/build_review/T3/`, so the track's own files and build folder were not touched.

## Reproduced results (commands run in the scratch copy)

- `.venv/bin/python -m pytest tests/test_dp_link.py -q`: 18 passed, none skipped, 24.7 s.
- `make cross`: warning-free under -Werror plus the extra flags. Text size is 5004 B on Cortex-M55 (arm-none-eabi-gcc 13.2.1) and 4372 B on ESP32-S3 (xtensa 14.2). Both match the report.
- `dp_link_host fuzz 3 10`: every number in the report matches. 0 garbage accepts; 135 of 10M random-CRC candidates accepted; 0 accepts with 1 to 3 flipped bits; 9 of 200k with 4; 358,665 of 358,683 intact packets recovered; 1 false accept; 12 stale_ok; 0 bad pictures.
- `dp_link_host_asan fuzz 11 2`: no sanitizer report. 26 accepts and 2 stale_ok, as reported. `selftest`: ok.
- Extra checks:
  - `gcc -fanalyzer` is clean, and the header compiles as C++11.
  - The RAM figures (sizeof 1064 and 6164 bytes) and the link-load arithmetic (2,700 + 25,052 B/s out of 92,160) are correct.
- Independent golden packet: I built a SET_ORIENT packet by hand, with the CRC from `binascii.crc_hqx` over bytes 2 onward. The C `dump` command decoded it correctly, and the Python encoder produced the same bytes.
- Loss attribution: I added counters to a copy of the fuzzer. For seeds 1 to 5 and 11, every lost intact packet (18 for seed 3) directly follows a damaged packet that was accepted. 0 losses were unexplained.
- Mutation checks, each made in a scratch copy:
  - removing the wipe on drop;
  - letting a picture grow to 7144 bytes;
  - accepting SET_ORIENT k = 4.
  The C selftest caught all three.

## Minor issues

1. Wrong number in the report. T3.md open issue 3 says the last-byte case happened "12 times in about 12,000 truncated packets". An instrumented copy of the same run (`fuzz 3 10`) has 59,666 truncated packets, and 2,131 of them lost only their last byte. The 12 accepts are consistent with about 8 expected.
2. The stream-loss gate is weaker than the report says. The report says the fuzzer "fails if any intact packet is lost in a run with no such accept". In fact `dp_link_host.c` line 1162 checks totals over the whole call (100 rounds), and pytest's `stream_missing <= 3 * (false + stale_ok)` is also a total. Once any damaged packet is accepted anywhere, unrelated losses would pass. My attribution check above shows that no such loss happens today, so this is a test-strength issue only. The `flip4_accepts <= 1e-3` gate is also about 30 times looser than the measured rate.
3. No golden packet in the suite. The tests compare C with Python and check the CRC function on its own. No test checks a whole packet against bytes derived independently of both codecs. A mistake made the same way in both, such as the CRC range or byte order, would pass. The code is correct today (checked above).
4. The wire doc does not give the sign and axis rules for some fields. LINK_PROTOCOL.md does not say:
   - which way `head_pitch_deg` is positive (gaze-deploy `dms/drowsy.py` line 99: + = face up, in MediaPipe's y-up frame, while FRAME `gaze` uses y-down);
   - which frame `head_R` maps to which;
   - the order and signs of `head_ypr_deg`;
   - whether `face_box`, `eye_px`, `lm_box`, `img_w` and `img_h` are in raw sensor or orient_k-rotated coordinates.
   FRAME flag bit 3 says "right eye readable", not "subject's right". The contract leaves these open too, but the WE2 and XIAO tracks must agree on them, so they belong in LINK_PROTOCOL.md section 6.
5. Decoder API hazards are not documented for the firmware tracks:
   - `dp_rx_push` and `dp_rx_poll` share the buffer state, and a push can move the buffer, which invalidates `pkt.payload`. They must not be called from a UART ISR at the same time as the task.
   - `dp_rx_idle` drops a complete, valid packet if it is called before `dp_rx_poll`.
   - If the idle rule is driven by task delivery gaps instead of real line idle (FreeRTOS tick latency), it can break a valid packet mid-arrival.
6. The UART model in the boot-text test re-arms only on a falling edge. Many UARTs re-arm on a low level after a framing error, which turns long low runs into more 0x00 bytes. The conclusion (no 0xA5 can come from 115200 text read at 921600) still holds, because 0xA5 needs pulses one bit wide. T3 open issue 6 already covers this, so it is noted only.

## Scratch files

- `/home/lurpd/dev/dashpal/build_review/T3/tree/` (copy used for all runs)
- `/home/lurpd/dev/dashpal/build_review/T3/tree/firmware/host/dp_link/dp_link_host_attr.c` (fuzzer copy with loss-attribution and truncation counters)
- `/home/lurpd/dev/dashpal/build_review/T3/mut/t1..t3` (mutation copies)
- `/home/lurpd/dev/dashpal/build_review/T3/ctrl.bin` (hand-built golden packet)
