# Track T8a: final verification

Verdict: pass. All nine issues in this round are fixed or, for the UART ring, stated as a known limit. I rebuilt the firmware, re-ran the reviewers' probes and my own probes, and re-ran the host tests. I fixed two small defects (listed at the end). The device is not assembled, so nothing here is measured on hardware.

## Build

ESP-IDF, in `firmware/xiao_esp32s3_sense`, fresh build directory: `. ~/esp/esp-idf/export.sh`, then `idf.py -B build_t8a_verify -D SDKCONFIG=build_t8a_verify/sdkconfig set-target esp32s3 build`. Exit 0, 0 warnings (`build_review/T8a/verify/idf.log`). Application 0xb6710 bytes, the same size the fixer reported. The generated sdkconfig has `CONFIG_UART_ISR_IN_IRAM=y`. After my log-text edit, the incremental build also exits 0 with 0 warnings (0xb6750 bytes, 52 % free; `idf_incr.log`).

`partitions.csv` puts storage at 0x690000 with 0x170000 bytes, the same as in HEAD (firmware 3.x). The 18 files in `build_review/T8a/sha256_after.txt` (the frozen BLE files, `dms_aim.c/.h`, and `ble_gatt.c/.h`) still match.

The host CMake target now builds too. The fixer could not run it, because cmake is not on the plain PATH, so I used the cmake from the ESP-IDF tools: `cmake firmware/host && cmake --build . --target xiao_link_test` in `build_review/T8a/verify/cmake`, with -Werror. Exit 0, and all 33 cases pass.

## Tests

- The full suite, `tests/` under memcap.sh (`build_review/T8a/verify/full_tests.log`), gives 1222 passed, 42 skipped and 3 failed. None of the 3 failures is in T8a code. `test_models_qat.py::test_fake_quant_twin_matches_tflite_per_op` belongs to the model track (the test file changed at 06:43). The two `test_we2_pipeline.py` failures test the WE2 app; `dpv_config.h` changed at 06:56, while this run was going. T8a does not touch `firmware/we2/` or `tools/models/`.
- `test_xiao_link.py`, `test_fw_aim.py` and `test_fw_always_on.py` were re-run after my edit: 33 passed, 35 subtests passed.

## Issues

| # | Issue | Result | Evidence |
|---|---|---|---|
| 1, 6 | Reset pulses to a WE2 that is up and reports a camera error | Fixed | r0c P2: 0 resets in 30 s; rv P2: 0 in 60 s. My probe V2: no pulse while camera-error HEALTH arrives; pulses resume 3 s after the HEALTH stops (first pulse at 22 s, then back-off). This differs from ARCHITECTURE section 6 as written, so it is recorded as open issue 3 for the architect. |
| 2, 7 | The mismatch rule counted ver errors since boot | Fixed | r0c P3: mismatch 0, the silent WE2 is pulsed; rv P3b: mismatch 0, 3 resets. A real mismatch still latches. In probe V3, link-version-2 FRAMEs at 15 fps for 60 s give mismatch 1 and 0 resets. In V4, link-version-2 HELLO at 1 Hz gives mismatch for 97 % of the time and 0 resets. |
| 3 | The overheat latch showed STATUS 5 for ever on a silent WE2 | Fixed | `platform_state` now checks stall, camera error and mismatch before paused. r0c P6: stall 1, so STATUS 6. The probe still prints its old guess of 5, as the fixer noted. In V5, an overheat pause with HEALTH at 1 Hz for 60 s gives 0 resets and no stall. |
| 4 | A CONTROL with no ACK was never sent again | Fixed | r0c P4: VIEW_STOP is sent 29 times in 10 s while chunks keep coming; P5: PAUSE is sent 35 times in 20 s while FRAMEs keep coming. In V6, a WE2 that sends healthy HEALTH but no FRAMEs and no ACKs gets RUN again (45 sends in 30 s) and still gets reset pulses. |
| 5 | The stall cleared after each reset pulse | Fixed | r0c P1 and rv P1: the stall stays 1 with no flips. Test `liveness_dead_no_flicker`. |
| 8 | Picture bytes left in the link task's buffer and the UART ring | Fixed in part | `buf` is wiped after every read burst (`app_link.c`). The 8 KB driver ring cannot be wiped; this is stated in PROD_SPEC (aiming picture) and T8a open issue 13. |
| 9 | A stored orientation could blind the device | Fixed, the architect should confirm | Every aiming-stream start sends SET_ORIENT 255 and stores auto in NVS. On the WE2, `dpv_orient_set(255)` unlocks and keeps the current k, so a mount that did not change loses nothing; k locks again 2 s after a face is seen. Test `orient_auto_at_aim_start`. T8a open issue 14. |

Back-off check, probe V1: a dead WE2 gets pulses at 4.9, 14.9, 34.9, 74.9, 134.9, 194.9 and 254.9 s after its last FRAME (5, 10, 20, 40, then every 60 s), as T8a open issue 3 says.

All probes were compiled with AddressSanitizer and UBSan, and none reported an error. The probe sources and outputs are in `build_review/T8a/verify/` (`vprobe.c`).

## Small defects fixed here

1. `app_link.c` `cb_reset` logged "... for 5 s: pulsing the vision board's RESETN" at every pulse. With the back-off, the wait is 10 to 60 s after the first pulse. The log now reads "(5 s, then a doubling wait up to 60 s while none comes back)".
2. T8a.md said `xiao_link_test` has "34 cases (14 new)". `xiao_link_test list` gives 33, and the build before the fixes (`build_review/T8a/rv/xlt list`) gives 20. Corrected to 33 cases (13 new).

## Still open (not defects of this round)

The architect must confirm T8a open issues 3 (reset-pulse rules), 4 (mismatch rule), 14 (orientation back to auto at aim start) and 16 (mirrored as OR). The UART ring limit (open issue 13) and all link timings (open issue 7) need bring-up on hardware.
