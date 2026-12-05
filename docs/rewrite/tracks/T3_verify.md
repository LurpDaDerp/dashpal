# T3 final check

Result: pass. The one major issue is fixed. Everything was run on the host only, and every hardware figure is an estimate.

## Issue checked

Major: the stream decoder kept aiming-picture bytes in `dp_rx_t.buf` (firmware/common/dp_link/dp_link.c). Fixed. `dp_rx_init` and `dp_rx_reset` now wipe the whole buffer through the new volatile `dp_wipe()`. The decoder also zeroes every byte as soon as it is done with it: a returned packet at the next call, a skipped byte at once, and the stale copies left after a buffer move. dp_link.h and docs/LINK_PROTOCOL.md section 4 say that the XIAO calls `dp_rx_reset` and `dp_view_rx_reset` at every view stop, and that the WE2 wipes its JPEG buffer and packet buffer with `dp_wipe` at VIEW_STOP.

## Commands and results

- Rebuilt the reviewer's probe `build_review/T3/persist.c` against the fixed code: "after a full 7-chunk picture then 100000 FRAME packets, 0 picture bytes still sit in dp_rx_t.buf" (it was 835).
- Rebuilt the reviewer's probe `build_review/T3/adv.c`: "after dp_rx_reset, 0 bytes of the aiming-picture chunk remain" (it was 1000). All its checks passed, and an idle call before poll now recovers 1 of 1 packets.
- `make -C firmware/host/dp_link -B all test`: both selftests ok (they include the new decoder-wipe selftest). ASan/UBSan fuzz: `stream_unexplained` 0, `hard_fail` 0.
- `make -C firmware/host/dp_link -B cross`: Cortex-M55 and ESP32-S3 builds are clean under `-Werror`.
- `firmware/host/dp_link/build/dp_link_host fuzz 3 10`: 358,683 intact packets, 18 missing, `stream_unexplained` 0, 9 of 200,000 four-bit-flip trials accepted, `hard_fail` 0. This matches the fixer's figures.
- `.venv/bin/python -m pytest tests/test_dp_link.py -q`: 21 passed (39.1 s).

## Small defect fixed during this check

docs/rewrite/tracks/T3.md said that a grep of the new files for `gaze-deploy` found nothing. After the review fixes, LINK_PROTOCOL.md section 6 names gaze-deploy as the source of the proposed FRAME axis rules (a name only, no paths). I corrected the sentence.

## Open notes (not blocking)

- The Python reference decoder (dms/dp_link.py) resets by swapping in a new bytearray instead of zeroing the old one. It runs on the host only, so this is outside the device wipe rule.
- The version-mismatch reset loop (T3 open issue 1) is still for the architecture owner to decide.
- The fixer kept mutation scratch copies in a temporary folder under /tmp, which is outside the repo.
