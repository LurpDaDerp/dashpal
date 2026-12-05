# T6 review 0 (correctness)

## Verdict

Pass. No blocking issue. The build and all 34 host tests reproduce, the SDK API use matches the SDK's own apps in almost every place, DP_PRELU matches TFLM's reference kernel, and the memory map agrees with the linker script and the models' offline memory plans. One major code issue (the temperature sensor base address) and one major contract issue (the roll rule and the SET_ORIENT change) need action before the integration pass. The rest is minor.

## What was checked

- Read ARCHITECTURE.md, notes D, F, G and H, LINK_PROTOCOL.md, the dp_link codec, the mpgraph README, T5.md, T1.md, T2.md, the T6 report, the README and every file in `firmware/we2/app/dashpal_vision/`, the three scripts and the T6 tests.
- Compared the app with the SDK sources: tflm_fd_fm (sensor start and stop, datapath, NPU start-up), allon_jpeg_encode (`app_mem_to_jpg`), evt_uartcomm (UART1 DMA callback type), `hx_drv_scu_export.h` and `hx_drv_scu.h` (pin mux values and pull behaviour), `hx_drv_uart.h`, `hx_drv_watchdog.h`, `hx_drv_ts.h`, `WE2_device_addr.h`, `WE2_core.c` (cache helpers), `system_WE2_ARMCM55.c` (SysTick), the Ethos-U driver 24.11 and TFLM's `ethos_u/ethosu.cc` and `prelu_common.cc`.
- Parsed the `OfflineMemoryAllocation` metadata of the four Vela models (`build_review/T6/offline_plan.py`) to check where tensors sit in the shared arena.

## Re-run results (2026-11-29)

- `firmware/we2/tools/build.sh --no-image`: make exit 0, 0 errors, 7 warnings, all in SDK files, 0 in our code, 4.7 s. The ELF is byte-identical to the builder's ELF (sha256 f314ef22886fe845...). The SDK `git status` is the same before and after. Log: `build_review/T6/build_run.log`.
- `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_we2_{prelu,control,view,pipeline,build}.py`: 34 passed in 4.3 s. Log: `build_review/T6/pytest.log`.
- ITCM 235,012 B, DTCM 228,500 B and SRAM 1,950,528 of 1,970,176 B all match the report. `-fstack-usage` on the portable sources: largest frame 2,800 B (`mpg_mesh_fit`), well inside the 40 KiB stack.
- Offline plans: detector scratch 787,472 B (under the 1,083,392 B limit), landmark scratch 1,573,408 B, landmark input at arena offset 394,160 and outputs at about 1 KB, gaze scratch 94,448 and 132,352 B. So the landmark outputs are never under the camera frame when the next capture starts, and the gaze graphs fit under the frame.
- Ethos-U cache hooks: the driver only flushes and invalidates base address 1 (the arena), and TFLM's kernel notes that Vela addresses inputs and outputs through base address 1, so the hooks cover every tensor the CPU writes or reads. The models have no CPU ops, so no CPU writes happen inside the arena after the NPU job.
- C++ static constructors run: `_mainCRTStartup` calls `__libc_init_array`, and the init array holds the constructor of `dpv_tflm.o`.
- DP_PRELU: the parameter code matches `prelu_common.cc` in the SDK's TFLM tree. The SDK build does not define `TFLITE_SINGLE_ROUNDING`. The Helium rounding steps (`vqrdmulh`, the CMSIS-NN fix-up and `vrshl`) are equal to gemmlowp's by hand derivation; the Helium path cannot run on the host.
- The four modified SDK prebuilt libraries define the same global symbols as the pinned ones (`git show HEAD:` copies in `build_review/T6/pristine/`).

## Issues

1. Major. Wrong temperature sensor base address. `dpv_main.c:301` calls `hx_drv_ts_ctrl_init(BASE_ADDR_APB_TSCTRL_ALIAS)`. The SDK documents `hx_drv_ts_ctrl_init(TS_CTRL_BASEADDR)` (`hx_drv_ts.h:28`), and for a secure build `TS_CTRL_BASEADDR` is `BASE_ADDR_APB_TSCTRL_ALIAS + 0x40` (`WE2_device_addr.h:1247`). The enable write then lands in the analog block's registers and HEALTH `temp_c` is likely wrong, which feeds the XIAO's overheat pause. Fix: use `TS_CTRL_BASEADDR`.
2. Major (contract). T6 added a roll rule (a roll beyond 60 degrees for 1 s changes the quarter-turn) and changed SET_ORIENT so the search still runs after 3 s without a face. ARCHITECTURE.md says a track that finds a contract cannot work stops and reports; it does not invent a new one. The reasoning is sound and it is reported, but the code ships it on with no switch. With the search running under a stored k, a parked car with a passenger's face at another angle can move and re-lock k, and the XIAO then stores the new k. Fix: put both behind build flags and let the architecture owner decide the default and update section 3.
3. Minor. The JPEG output buffer is not cleaned or invalidated before WDMA2 writes it. `dp_wipe` leaves dirty lines in `g_jpeg`; one evicted during the encode overwrites JPEG bytes in SRAM (`dpv_cam.c:283-293`). Fix: invalidate `out` (or clean and invalidate) before `setup_tpgdp_jpegenc_wdma2`.
4. Minor. `now_us64` is called in the UART RX and datapath callbacks. SysTick runs at the lowest priority (`SysTick_Config`), so inside an interrupt a SysTick wrap is not yet counted and the time can jump back by 2^24 cycles (42 ms). In the RX stamp this makes the quiet-line test fire at once and can fail a packet that is still arriving. It is rare. Fix: in `now_us64`, add one wrap when `SCB->ICSR` shows SysTick pending (`PENDSTSET`) and the counter has reloaded.
5. Minor. UART1 RX re-arms a 1-byte DMA from inside its own completion callback. The SDK's only UART1 DMA user (evt_uartcomm) re-arms from the event loop, and the driver is binary, so re-entrancy is unknown. The builder lists this as untested. Fix: keep an interrupt-mode RX (`UART_CMD_SET_RXCB` and `UART_CMD_SET_RXINT`) ready as the fallback for bring-up.
6. Minor. Flash offsets. The brief asked for model addresses from the manifests. T6 uses `common_config.h` (landmarks at 0x280000, T1's manifest says 0x230000). The README explains this, but the `common_config.h` header comment still says flash.sh uses a manifest `flash_addr` when present, which is not what `gen_models_info.py` does. Fix: correct the comment and have T1's manifest carry the same offsets.
7. Minor. With no camera, the app restarts the camera 3 times and then lets the hardware watchdog reset the chip, so it reboots about every 5 to 6 s for ever, and the reset cause (bit 15) is never set. Fix: after the watchdog reset, stay up with bit 0 set and stop resetting; read the reset cause.
8. Minor. The landmark staging buffer and its 196,608 B memmove are not needed for T1's models: the landmark input sits at arena offset 394,160 to 590,768, below the frame. It is harmless; the boot check could use the input tensor's offset instead and skip the copy.
9. Minor. The build links four SDK prebuilt libraries that an earlier build modified (`git status` shows them as changed). Their global symbols equal the pinned ones, but a build from a clean pinned clone was not shown. Fix: run the build once on a fresh clone before bring-up.
10. Nit. T6.md says the sensor table sets AEC/AGC on with `0x3503 = 0x00`; the table does not write 0x3503, so it relies on the reset default.
