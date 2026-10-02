# Performance review — XIAO ESP32S3 Sense driver-monitor firmware

> **Superseded by firmware 3.0** ([`COMPACT_PIPELINE.md`](COMPACT_PIPELINE.md)): measured on the
> board, the 2.x pipeline ran 13.5 s per frame with a face in view (Face Mesh V2 2,961 ms + the
> float16 gaze transformer 9,192 ms); 3.0 runs 5 fps with compact models.  The estimates below
> are kept for the record.

Deployment note (2026-09-25): camera-only firmware 2.3 removes addon sensor tasks and external
alert/IR outputs. The inference optimizations and historical timing estimates in this review are
unchanged, and removing addons does not establish a new frame rate. Use the supplied Sense camera,
built-in LED and USB; see the [installation guide](../firmware/xiao_esp32s3_sense/README.md).
Firmware 2.4 (2026-09-27) adds the KY-012 buzzer: one GPIO toggled by the existing 100 Hz alerts
task on core 0, so the pipeline core and these timings are unaffected.

Reviewed 2026-09-12 against the tree as built in `firmware/xiao_esp32s3_sense/build`
(ESP-IDF v5.5, `xtensa-esp32s3-elf-gcc` 14.2.0, esp-tflite-micro 1.4.0, esp-nn 1.3.2,
esp32-camera 2.1.7).  No board was attached: every device time below is an ESTIMATE from
cycle counts read off the actual Xtensa disassembly of this build plus the published bandwidth
figures in `docs/research/xiao_esp32s3_platform.md`; the arithmetic is shown so it can be
re-done when the board prints its `ms` line.  Host measurements (x86, this machine) are
marked **[measured]**.  Nothing in the project tree was edited; the scratch experiments
(recompiled variants, pruned models, arena probes) live in the session scratchpad and are
described in the appendix so they can be repeated.

Terminology for "exact": **bit-exact** = the C output does not change by a single bit;
**same-approximation** = only float summation order or an equally accurate (≤ 2e-7 relative)
polynomial changes, to be re-gated by `tests/test_c_parity.py` (current gate: f16/bf16 path
0.019° worst frame against ONNX).  Everything in the ranked list is one of those two; the
int16 PIE path (§2.9) is the only item that is neither, and it is described with the proof it
would need rather than recommended.

---

## 0. Ranked list

| # | Optimization | Est. gain per frame (single core → after dual core) | Cost / risk | Exactness | Where |
|---|---|---|---|---|---|
| 1 | **Replace the `memcpy` bit-casts in the bf16 / f16 decoders with a union or `wfr`/`rfr` inline asm.** Xtensa GCC emits a real `memcpy` CALL per decoded element inside the attention and weight-row loops (proven in §2.1). | **−10 to −15 s** (gaze net ≈ 20 s → ≈ 7–10 s) | 30 lines; zero risk | bit-exact | `dms_math.h:39,46,85`; `gazenet.c:221–239` |
| 2 | **Attention as a K/V-token-outer, query-block-inner scan** (R = 16 query rows per K/V element). Halves the attention instruction count and makes K/V streaming from PSRAM sequential, so the workspace no longer needs internal SRAM it cannot get. | −3 to −5 s (of which ≈ 3 s is the PSRAM K/V penalty the current build pays) | 1–2 days; the scores buffer grows to R × 480 floats (30 KB) | bit-exact (same products, same order per row) | `gazenet.c:282–330` (`attention_row`), `run_blocks` 352–356 |
| 3 | **Split `run_blocks` over both cores** (token blocks 50/50, worker task on core 0, 2 barriers per layer). | ≈ −45 % of what is left of the gaze net (≈ −2.4 s at that point) | 1–2 days; needs #9 first so core 0 is free; per-core block scratch (~45–90 KB) | bit-exact | `gazenet.c:332–366`; new worker in `main/` |
| 4 | **PReLU int8 as a per-layer 256 × C lookup table** (esp-nn 1.3.2 has no PReLU; TFLM runs `BroadcastPrelu4DSlow` on 3.64 M elements per frame). | **−0.8 s** (mesh ≈ 2.1 s → ≈ 1.25 s) | 1 day: a custom TFLM kernel registered in place of `AddPrelu` | bit-exact by construction (LUT filled by the reference arithmetic) | `tflm_models.cc:37`; kernel `managed_components/…/kernels/prelu.cc:54` |
| 5 | **`dms_expf` / `dms_erff` rewrite**: hoist constants, interleave 4 exps, degree-5 minimax, division-free erf polynomial (the erf currently costs a `__divsf3` call per GELU element). | −0.6 s → −0.35 s | ½ day | same-approximation (≤ 2e-7) | `dms_math.h:72–100`; `gazenet.c:310,361` |
| 6 | **Per-stream token block** (face 32 / eye 16 sharing one 32 KB hidden scratch) — the `-DGAZENET_TOKEN_BLOCK=8` in `main/CMakeLists.txt:22` never reaches `gazenet.c` (it is compiled in the `dms_core` component at the default 16). Halves f16 row decodes (8.4 M → 4–6 M) and flash weight traffic (15.6 → 10–13 MB). | −0.5 s → −0.25 s | ½ day | bit-exact | `gazenet.c:157–170`, `run_blocks`; `main/CMakeLists.txt:22` |
| 7 | **2 × 2 register-blocked linear micro-kernel** (2 weight rows × 2 tokens: 8 instructions per 4 MACs instead of 14). | −0.6 s → −0.35 s | ½ day | same-approximation (accumulator split changes) or bit-exact if the 4-accumulator order is kept per output | `gazenet.c:157` (`linear_block`), `dms_math.h:115` |
| 8 | **Crop coordinates without per-pixel soft-double**: precompute `A32[u] = 32·(p1x + fu·dux)` and `B32[v] = 32·fv·dvx` (same evaluation order, so `lrint(A32[u] + B32[v])` is bit-identical) — the current loop makes 11 libgcc double calls per output pixel. | −0.2 s (0.25 s → 0.04 s for the two crops) | 1 hour | bit-exact | `mp_glue.c:105–140` |
| 9 | **Camera `fb_count 1` + `CAMERA_GRAB_WHEN_EMPTY`, return the buffer at the END of the iteration.** With `GRAB_LATEST` + 2 buffers the driver copies every camera frame into PSRAM for the whole 20-s iteration (≈ 9–15 MB/s on core 0, streaming through the shared 64 KB D-cache). | frees core 0 for #3; −5–10 % on every PSRAM/flash-bound stage; −614 KB PSRAM | 10 lines | n/a | `camera_xiao.c:33–35`; `main.cpp:105` |
| 10 | **Prune unreferenced tensors from the int8 flatbuffers** (the quantizer's `gc_buffers` empties the old float buffers but leaves 251 / 91 dangling tensor entries; TFLM plans them for the whole graph). Arenas 2,474,816 → 475,696 B and 2,509,232 → 890,976 B, outputs bit-identical **[measured]**. | 0 s; **−3.45 MB PSRAM**, −37 KB / −5 KB flash | 30 lines in `tools/quantize_tflite.py` + rebuild of the models partition | bit-exact **[measured]** | `tools/quantize_tflite.py:60` (`gc_buffers`), `app_config.h` arena constants |
| 11 | **Hot / cold workspace split**: block scratch (≈ 45–90 KB) in internal SRAM, `x` / K / V (≈ 245 KB) in PSRAM. Today the whole 304,672 B falls back to PSRAM (only ~218 KB of internal RAM exist after the static image). | −0.1 to −0.2 s once #2 exists; deterministic placement | ½ day API change (`gazenet_init` with two regions) | bit-exact | `gazenet.c:25–41`, `main.cpp:44–48` |
| 12 | int16 (w16a16) PIE matmul path for the linears and the attention products (`ee.vmulas.s16.accx.ld.ip`, 8 MACs / instruction). | further −1.2 to −1.5 s (gaze ≈ 2.0 s → ≈ 0.6–0.9 s dual core) | 2–3 weeks incl. the accuracy proof; NOT exact | must pass the protocol in §2.9 | new `gazenet_matmul_i16.S` |
| 13 | Minor, listed in §7–§8: cache `dms_hist2d_mass`, size the rings for the device rate, f16 mesh head (−1.45 MB flash, −50 ms), WDT config drift, frame timestamp, stack sizes, the ORT export. | ≤ 0.1 s each | small | — | see sections |

Expected frame period (§9): **current build ≈ 20–30 s per frame** (the README's "3–4 s" for the
gaze net does not survive the disassembly), **after #1–#3 ≈ 5–7 s**, after everything float
≈ 3–4 s, with the int16 path ≈ 2–2.5 s (mesh-bound).

---

## 1. Cost model used throughout

Xtensa LX7 @ 240 MHz (1 s = 240 M cycles), single-issue in-order, 16 float registers f0–f15,
`madd.s` (fused, issued 1/cycle, ~4-cycle latency), `lsi`/`ssi` 1/cycle, zero-overhead `loop`.
Facts read off this build's code:

* **No hardware divide or sqrt is used**: every `x / y` becomes a `callx8 <__divsf3>` (the
  linked ELF shows 11 sites in `run_blocks`, 21 in `gazenet_run`, 2 in `attention_row`, 2 in
  `token_features`); ≈ 50–70 cycles each.
* **No double FPU**: every `double` operation in `mp_glue.c` is a libgcc call (`__muldf3`,
  `__adddf3`, `__subdf3`, `__divdf3`, `__floatsidf`, `lrint`), ≈ 40–80 cycles each.
* `-O2 -std=gnu17` → fp-contraction is on (`madd.s` is used; 88 static sites in `gazenet.c`),
  zero-overhead loops are used for the f32 dot products (`dms_dot`: 14 instructions per 4
  MACs = **3.5 cycles/MAC**) but NOT for the bf16 loops (§2.1).
* Memory: internal SRAM is uncached and ~1 word/cycle; the shared 64 KB D-cache fronts both
  flash (QIO 80 MHz: 64-byte line fill ≈ 1.7–2.5 µs → **25–35 MB/s** effective streaming) and
  octal PSRAM (**50–57 MB/s** sequential, `PSRAM→IRAM 56.8 MB/s` in the research memo; strided
  access that touches every line is the same, random access is worse).
* Static image **[measured, `esp_idf_size` on the map]**: D/IRAM used 123,795 B, **217,965 B
  remain** for the heap; .data 22.8 KB, .bss 34.1 KB, IRAM .text 65.9 KB; flash .text 345 KB,
  .rodata 87 KB.  After the runtime's own allocations, the camera DMA buffer (30 KB,
  `MALLOC_CAP_DMA`), the pipeline (24 KB), camera (4 KB) and serial (3 KB) stacks and the TFLM
  objects, the largest free internal block at the moment `init_gazenet` runs is ≈ 100–150 KB.
  **The 304,672-byte gaze workspace therefore lands in PSRAM every time** (`main.cpp:44–48`
  prints "workspace in PSRAM (slower)").

Host baseline **[measured, `tests/test_c_parity.py -k timing`, single thread, -O2]**: f32
weights / f32 K/V 44.4 ms; f16 / f32 K/V 52.7 ms; f16 / bf16 K/V 60.2 ms; f16 / f16 K/V
115.4 ms.  x86 GCC inlines the 4-byte `memcpy`, so the host never shows the finding below.

---

## 2. The gaze network (`firmware/components/dms_core/src/gazenet.c`, 229.6 M MACs)

MAC split (from `gazenet_mac_count`): face stream 159.3 M (69 %), of which the 480 × 480
attention (QK + PV, 4 heads × 16 dims × 3 layers) is **88.5 M**; face linears 70.8 M; eye
stream 70 M (linears 60.7 M, attention 9.2 M); heads 0.3 M.  Per frame: 3.1 M `exp`
(softmax), 0.55 M GELU, 8.4 M float16 weight-row decodes at the default `GAZENET_TOKEN_BLOCK`
16, 97.7 M bf16 K/V decodes.

### 2.1 The `memcpy` bit-cast is a function call on Xtensa (rank 1)

`bf16_to_f32` (`gazenet.c:231`), `f32_to_bf16` (`:221`), `dms_f16_to_f32`
(`dms_math.h:39`), `dms_f32_to_f16` (`:46`) and `dms_expf` (`:85`) all use
`memcpy(&f, &bits, sizeof f)` for the int↔float reinterpretation.  In this build the Xtensa
compiler does **not** inline it in the hot loops.  The disassembly of `attention_row` in
`build/dms_xiao_esp32s3_sense.elf` shows, inside the 2-way unrolled `dot_bf16` loop, per
element:

```
l16ui  a9, a2, 0        ; k[i]
lsi    f1, a4, 0        ; q[i]
slli   a9, a9, 16       ; bf16 -> f32 bits
movi.n a12, 4           ; n = 4
or     a11, a6, a6      ; src
s32i   a9, a1, 0x1c4    ; spill bits to the stack
or     a10, a7, a7      ; dst
ssi    f0, a1, 0x1d8    ; spill accumulator
ssi    f1, a1, 0x1d4    ; spill q[i]
l32r   a8, <memcpy>
callx8 a8               ; memcpy(&f, &x, 4)
lsi    f1, a1, 0x1d4    ; reload q[i]
lsi    f0, a1, 0x1d0    ; reload accumulator
lsi    f2, a1, 0x1c0    ; the decoded key
madd.s f0, f1, f2
```

The linked ELF resolves 10 such `<memcpy>` literals in `attention_row`, 1 in `linear_block`
(the float16 weight-row decode), 3 in `gazenet_run`.  One 4-byte `memcpy` = window call +
newlib's alignment checks + return ≈ 20–30 cycles, plus the spills; the whole element costs
≈ 30–35 cycles instead of 5.

Arithmetic per frame: 97.7 M bf16 decodes × ~30 = 2.9 G cycles ≈ **12 s**; 8.4 M f16 weight
decodes × ~30 = 0.25 G ≈ 1 s; 3.1 M softmax exps × 30 (the `scale` cast) ≈ 0.4 s.  This is the
dominant cost of the current firmware and explains why the README's 3–4 s cannot be right.

Fix (bit-exact — the same 32-bit pattern is produced):

```c
static inline float bf16_to_f32(uint16_t h)
{
#if defined(__XTENSA__)
    float f; uint32_t u = (uint32_t)h << 16;
    __asm__("wfr %0, %1" : "=f"(f) : "a"(u));      /* 1 instruction */
    return f;
#else
    union { uint32_t u; float f; } v; v.u = (uint32_t)h << 16; return v.f;
#endif
}
```

and the mirror `rfr` for `f32_to_bf16` / `dms_f32_to_f16`, the same union/asm in
`dms_f16_to_f32` and for `scale` in `dms_expf`.  Verified on the same compiler with the
identical flag set (appendix A.2): with the union form the `memcpy` calls disappear from the
hot loops (the QK loop becomes `l16ui, slli, s32i, lsi, lsi, madd.s` — 6 instructions; GCC
routes the union through a stack slot, the `wfr` form removes the store/load pair → 5).  The
f32 K/V path (`GAZENET_KV_F32`, 427 KB) is not an alternative on this board: it does not fit
anywhere fast and the K/V PSRAM traffic doubles.

After #1 alone the gaze net is ≈ 2.4 G cycles ≈ 10 s (K/V in PSRAM) — still dominated by the
per-row K/V scan, which is the next item.

### 2.2 Per-row attention vs. a K/V-outer scan (rank 2)

`attention_row` scans all of K (61,440 B bf16) and V (61,440 B) once per query row per head.
Per layer that is 480 rows × 122 KB = 58.6 MB, **176 MB per frame** for the face stream.  With
the workspace in PSRAM (§1) and the K + V set larger than the 64 KB D-cache, every row refetches
both from PSRAM: 176 MB / 55 MB/s ≈ **3.2 s per frame** of pure line fills, on top of the
compute.  (If the workspace were in internal SRAM the traffic would be free, but 305 KB of
internal SRAM does not exist — §1.)

Restructure the two products so the K/V element is the outer loop and a block of R query rows
the inner one (R = 16 = the token block):

```
for each head h:
    for each token j (K row, sequential 128 B):       # decode k_j[0..15] once
        for r in 0..R-1: S[r][j] = q_r · k_j           # 16 lsi + 16 madd per row
    softmax per row r over S[r][0..479]               # unchanged
    for each token j (V row, sequential):             # decode v_j once
        for r in 0..R-1: O[r][0..15] += P[r][j] * v_j  # unchanged accumulation order
```

Each score is the same 16-term dot product in the same order, each output the same
j-ordered accumulation → **bit-exact** with the current code.  Costs: the decode of a K/V
element is amortised over R rows (QK ≈ 2.75 cycles/MAC, PV ≈ 3.4 cycles/MAC after #1, versus
5–7), and K/V are streamed once per row block: 480/16 = 30 blocks × 122 KB = 3.7 MB per layer,
11 MB per frame ≈ 0.2 s from PSRAM — the placement of K/V stops mattering.  Memory: a scores
block of R × 480 floats (30 KB, replaces the 1,920-byte `scores`) and R × 64 output
accumulators (4 KB, replaces `tmp[MAX_D]`) — both belong in the internal-SRAM half of #11.

Face attention after #1 + #2: 44.2 M × 2.75 + 44.2 M × 3.4 ≈ 272 M cycles ≈ 1.1 s (from ≈ 13 s
now); eye attention ≈ 0.1 s.  Fold the `scale` into q before the scan: for the face stream
hd = 16 so scale = 0.25 is a power of two and the fold is bit-exact; for the eye stream
(hd = 14) it is same-approximation only — leave the eye stream's scale where it is.

### 2.3 Dual core (rank 3)

`run_blocks` is embarrassingly parallel over token blocks in both phases (K/V projection;
attention + proj + MLP per row block — "rows only ever modify themselves").  Split each phase
50/50 between the pipeline task (core 1) and a worker task pinned to core 0, with a
task-notification barrier after each phase: 2 barriers × 7 layers + 1 for the token
projections = 15 barriers per frame at ~10–20 µs each — negligible.  Expected speed-up
1.85–1.9× on run_blocks (≈ 97 % of the gaze time).

Requirements and pitfalls:

* Per-core block scratch (`hblock`, `qblock`, `hidden`, `rowbuf`, the R × 480 scores block,
  the R × 64 accumulators): ≈ 45 KB per core at TB 16, ≈ 90 KB at the face-32 / eye-16 setting
  of #6.  Two copies must fit the internal-SRAM half of #11 — they do (≤ 180 KB) only if the
  camera DMA buffer is left at 32 KB and the pipeline stack is trimmed (§7).
* K, V and `x` are shared read/write in PSRAM.  The S3's D-cache is a single cache shared by
  both cores, so there is no coherence problem; the write-back lines of one core's rows are
  never touched by the other (disjoint token ranges).
* Core 0 must actually be free: today the camera task (`CONFIG_CAMERA_CORE0=y`) copies every
  camera frame into PSRAM during the whole iteration (§5) — do #9 first.  IDLE0 is watched by
  the task WDT (`CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU0=y`): either `esp_task_wdt_add()` the
  worker and reset it at every barrier, or run the worker at a priority that lets IDLE0 run
  between phases (it will not: phases are seconds long) — use the WDT API.
* Do not run the two TFLite interpreters concurrently with the worker or with each other:
  esp-nn's conv and depthwise kernels keep their scratch pointer in a **static global**
  (`esp_nn_depthwise_conv_s8_esp32s3.c:12 static int16_t *scratch_buffer`), so two ESP-NN
  invocations on two cores race.  The gaze worker does not touch ESP-NN, so gaze-on-both-cores
  is safe; "mesh of frame k+1 on core 0 while gaze of frame k runs on core 1" (pipelining) is
  the alternative design — it gives max(1.5 s, gaze) instead of gaze/1.85 + 1.5 s and loses
  once the gaze net is below ~3 s, and it shares the D-cache between a 3.7 MB int8 model and
  the 1.7 MB f16 blob.  Dual-core gaze is the better of the two.

### 2.4 `exp`, `erf`, GELU (rank 5)

`dms_expf` is inlined but, as compiled, reloads its seven polynomial constants through
`l32r`+`wfr` inside the loop (16 float registers are not enough for the constants plus the
working set), uses the `t ± 0.5` / `trunc.s` / `float.s` sequence for the rounding and the
`memcpy` cast for the power of two: ≈ 45–55 cycles per call, latency-bound by the Horner
chain (6 dependent `madd.s`).  3.1 M softmax exps ≈ 0.6 s.  `dms_erff` divides
(`1.0f / (1.0f + 0.3275911f * a)`, `dms_math.h:94`) — a `__divsf3` call per GELU element on
top of another exp: ≈ 140 cycles × 0.55 M ≈ 0.3 s.

Same-approximation fixes: (a) evaluate the softmax exp four scores at a time so the four
Horner chains interleave (hides the 4-cycle `madd.s` latency) and the constants stay resident
for the whole row; (b) a degree-5 minimax on |f| ≤ ln2/2 has the same 1.5e-7 class as the
degree-6 Taylor with one FMA fewer; (c) `nearbyintf`/`round.s` for n (one instruction —
check the codegen); (d) replace the A&S erf with a division-free odd polynomial /
piecewise-polynomial fit of the same 1.5e-7 accuracy on |x| ≤ 4 (saturate beyond), removing
both the divide and the inner exp.  Expected: exp ≈ 15–18 cycles, GELU ≈ 25–30 cycles → −0.6 s
single core.  The softmax `s[j] − m ≤ 0` range makes the `x > 88` clamp dead code there.

### 2.5 Token block and the ineffective `-D` (rank 6)

`main/CMakeLists.txt:22` adds `GAZENET_TOKEN_BLOCK=8` to the **main** component only;
`gazenet.c` is compiled in the `dms_core` component (verified in
`build/compile_commands.json`: the `gazenet.c` command line has no such define) and runs at
the header default 16, so the firmware asks for the 16-token workspace (304,672 B) and the
README's "8 halves the scratch" claim is not in effect.  Either drop the define or move it to
`firmware/components/dms_core/CMakeLists.txt` (`target_compile_definitions(${COMPONENT_LIB}
PUBLIC …)`) — and then raise it, not lower it.

Weight traffic per frame = Σ_layers (token blocks × matrix bytes).  At TB 16: face 30 blocks ×
96.6 KB × 3 layers = 8.7 MB, eye 7 blocks × 300 KB × 4 = 8.4 MB → 15.6 MB ≈ 0.5 s of flash
line fills plus 8.4 M f16 row decodes (≈ 12 cycles each after #1 ≈ 0.4 s).  The scratch that
bounds TB is the MLP hidden block (TB × 448 × 4 B for the eye stream, TB × 256 × 4 B for the
face stream).  Choose the block per stream so a single 32 KB `hidden` serves both: face TB 32
(15 blocks: 4.3 MB), eye TB 16 (8.4 MB); and per matrix — QKV/proj do not need `hidden` and
can use TB 64 with a 28 KB `qblock` (face 8 blocks, eye 2) → ≈ 10 MB and ≈ 5 M decodes per
frame: −0.5 s.  Bit-exact: every output element is the same dot product whatever the block.

Weights in flash vs. copies (bandwidth arithmetic, after #10 frees the PSRAM):

| where the weights live | bytes per frame at TB 32/16 | fetch | decode | total |
|---|---|---|---|---|
| f16 memory-mapped from flash (now) | 12.9 MB | 12.9 / 30 MB/s = 0.43 s | 6.4 M × 12 = 0.32 s | 0.75 s |
| f16 copied once to PSRAM (1.74 MB) | 12.9 MB | / 55 = 0.23 s | 0.32 s | 0.55 s |
| f32 copied once to PSRAM (3.47 MB) | 25.8 MB | / 55 = 0.47 s | 0 | 0.47 s |

So a PSRAM copy is worth ≈ 0.2–0.3 s and only after #10; the block size is the larger lever
and comes first.  At the current TB 16 an f32 copy would be *slower* than f16-from-flash
(31 MB / 55 MB/s = 0.56 s vs 0.5 + 0.4 → about equal); the numbers only favour f32 once TB is
raised.

### 2.6 Linear micro-kernel (rank 7)

`linear_block` decodes one weight row and runs `dms_dot` over each token of the block: 2 loads
+ 1 `madd.s` per MAC (3.5 cycles with the loop's `addi`s).  A 2 × 2 register block (two decoded
rows in `rowbuf`, two tokens) loads each operand once for two MACs: 4 loads + 4 `madd.s` per
4 MACs ≈ 2–2.25 cycles/MAC.  132 M linear MACs: 462 M → ≈ 300 M cycles, −0.6 s single core.
Keeping the exact 4-accumulator order of `dms_dot` per output needs 16 accumulators (too many
registers); a 2-accumulator order per output is same-approximation (rounding-order change,
≈ 1e-7 relative).

### 2.7 Repeated LayerNorm work — not worth touching

LN1 is computed twice per token per layer (K/V pass and row pass).  One LN(64) costs ≈ 1,100
cycles here (two single-accumulator reductions of 64 elements at 4-cycle `add.s` latency,
`__divsf3` ×2, `sqrtf`, the apply loop); 5,532 LNs per frame ≈ 6 M cycles ≈ 25 ms, of which
the duplicate LN1 ≈ 8 ms.  Storing LN1(x) for all tokens would cost 123 KB; recomputing is
right.  If anything, give `dms_layernorm` four accumulators (halves its cost, same-approximation).

### 2.8 Smaller exact items in the gaze path

* The bias/LN/QKV small-vector decodes (`vec`) run once per layer — negligible.
* `gazenet_run` computes `token_features` for the 98 eye tokens a second time (`feats98`);
  0.4 ms — ignore.
* `attention_row` zeroes `tmp` with `memset` per head; keep.
* Stack: `-fstack-usage` gave 3.1 KB worst case; with the R × 480 scores moved to the
  workspace this stays.  `APP_PIPELINE_STACK` 24 KB is 3× what is needed by the C core, but
  `MicroInterpreter::Invoke` runs on the same stack; measure with
  `uxTaskGetStackHighWaterMark` and expect to land at 12 KB (frees 12 KB of internal SRAM).

### 2.9 What an int8 / int16 PIE matmul path would need (rank 12, not exact)

The ESP32-S3 PIE has eight 128-bit `q` registers and `ee.vmulas.s8.accx.ld.ip` (16 int8
MACs + the next load per instruction) / `ee.vmulas.s16.accx.ld.ip` (8 int16 MACs) into a
40-bit accumulator.  esp-nn 1.3.2 exposes only an int8 fully-connected kernel
(`esp_nn_fully_connected_s8`), no int16 GEMM, so the kernel is hand-written inline assembly;
operands must be 16-byte aligned (rows padded to multiples of 8 int16: 64, 112, 256, 448 are
fine, 686 → 688).

Design that has a chance of staying within the shipped f16 error band:
* **w16a16**: per-output-channel symmetric int16 weights (built once from the f32 checkpoint,
  not from the f16 blob), per-token dynamic symmetric int16 activations for the LN1/LN2
  outputs and the GELU output (one abs-max scan of 64–448 values per token — ~2 % overhead),
  int32/int64 accumulation, float rescale of each output (the residual stream, softmax and
  GELU stay float).  int16 resolution (2^-15 of the row max) is finer than the f16 weights
  (2^-11 relative), so the expectation is < 0.01° added error.  Attention: K, V in int16 per
  head, probabilities as Q15 — 2 instructions per 16-dim dot.
* Cost: linears 132 M MACs / 8 per instruction + loads ≈ 25–40 M cycles (0.1–0.17 s), attention
  ≈ 15–20 M cycles + the float softmax → gaze ≈ 0.6–0.9 s dual core, i.e. −1.2 to −1.5 s over the
  all-float endpoint; **w8a8** would be ≈ 2× faster again but at 2^-7 resolution it will not be
  invisible (expect 0.1–0.5°) and would need quantization-aware retraining the promoted model
  cannot have.
* **Proof protocol** (all tools exist): (1) implement as a new `gazenet_matmul_mode` next to
  `kv_mode`, keeping the float path as the reference; (2) `tests/test_c_parity.py`
  `test_full_pipeline_matches_onnx` on the 200-frame LBW fixture: gate max ≤ 0.05°, mean ≤
  0.01° (the f16/bf16 path is 0.019° / 0.007°); (3) `tools/mcu_pipeline_validate.py gaze
  --frames 2000` driving the C network through ctypes: LBW MAE within ±0.02° of the float C
  path (6.821° image / 7.456° tracking), paired per-frame deviation p95 < 0.1°, max < 0.5°;
  (4) Columbia held-out through the same C function (the promoted model's own protocol) within
  ±0.02°; (5) the label-valid head-tilt table (`scripts/evaluate_by_head_pose.py`) within
  0.05° per bin.  Only if all five hold does the path count as "the promoted model".

### 2.10 Configuration facts that affect the gaze stage

* `sdkconfig.defaults:28` says `CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU1=n`, the generated
  `sdkconfig:1369` has `=y` (the defaults line was added after the sdkconfig existed).  IDLE1
  is watched in this build; with the 30-s timeout and 20-s frames it is one slow frame away
  from "Task watchdog got triggered" (a warning, `CONFIG_ESP_TASK_WDT_PANIC` is off).
  Fix the drift, and make the pipeline task a WDT subscriber that resets between stages.

---

## 3. The mesh (`face_landmarks_detector_int8.tflite`, 112.9 M MACs at 256 × 256)

Per-frame op volumes **[measured from the flatbuffer]**: CONV_2D int8 69 ops / 3.64 M output
elements / 102 M MACs; DEPTHWISE 34 / 1.12 M / 10.1 M MACs; **PRELU int8 69 ops / 3.64 M
elements**; ADD int8 34 / 2.25 M; PAD 3 / 229 k; MAX_POOL 6 / 125 k; the float tail: DEQUANTIZE
512 values, three float 2 × 2 convs on a 2 × 2 × 128 input (1, 1 and 1434 outputs; 734,208
weights in the last one), LOGISTIC.

### 3.1 PReLU runs the reference broadcast kernel (rank 4)

esp-nn 1.3.2's tree contains no PReLU at all (grep over `managed_components/espressif__esp-nn`:
nothing), and esp-tflite-micro's accelerated set is `add, conv, depthwise_conv,
fully_connected, mul, pooling, softmax`.  `kernels/prelu.cc:54` sends int8 to
`reference_ops::BroadcastPrelu4DSlow`: per element a 4-D subscript → index computation for
the input and the alpha, a compare, and `MultiplyByQuantizedMultiplier` (32 × 32 → 64 high
multiply + rounding shift) on **both** branches, clamp, store — ≈ 50–70 cycles.  3.64 M
elements × 60 ≈ 218 M cycles ≈ **0.9 s per frame**, more than all the int8 convolutions
(112 M MACs on ESP-NN at ≈ 1.5 cycles/MAC ≈ 0.7 s).

The shipped alphas are per-channel values `(1, 1, C)` with **one** quantization scale
(`n_scales 1`, C ∈ {8, 16, 32, 64, 128}) **[measured]**, so PReLU(x) for a given channel is a
pure function of the 256 possible int8 inputs.  Custom kernel (register it with `AddCustom` or
replace the builtin registration before `AddPrelu`): at Prepare compute the two requant
multipliers exactly as `prelu_common.cc` does; at Eval build a 256 × C int8 LUT into a scratch
buffer (C ≤ 128 → ≤ 32 KB) with the reference arithmetic, then stream `out[i] =
lut[c][in[i] + 128]` — 3–4 cycles per element ≈ 15 M cycles ≈ 0.06 s.  For the 8 × 8 layers
(64 pixels per channel) the LUT costs more than it saves: fall through to the direct
requant there (or use a 128-entry negative-branch LUT).  Bit-exact by construction; verify with
`tools/tflm_host_check.py` (outputs must stay at max diff 0.0 against LiteRT reference).

### 3.2 The arenas are 4–5× too large and it is a flatbuffer artifact (rank 10)

`RecordingMicroInterpreter` on the host build **[measured]**: detector arena 2,474,816 B =
head (non-persistent) 2,439,296 + tail 35,520; mesh 2,509,232 B = head 2,398,672 + tail
110,560.  The true live-tensor peak is 344,064 B (detector, op 7) and 786,432 B (mesh, op 6,
the 128 × 128 × 16 stage) **[measured from first/last use]**.  The difference is 91 / 251
non-constant tensors that no operator references — the pre-quantization float32 activations
in the detector (e.g. `[1,64,64,28] FLOAT32` 458,752 B) and, in the mesh, the original float16
head weight tensor `[1434,2,2,128] FLOAT16` (1,468,416 B) whose *buffer* `gc_buffers`
(`tools/quantize_tflite.py:60`) emptied but whose tensor entry stayed.  TFLM's planner gives a
never-used tensor a whole-graph lifetime, so they all coexist with the real activations.

Pruning them (keep only tensors referenced by an operator or the subgraph I/O, remap the
indices) gives arenas of **475,696 B and 890,976 B**, files 217,360 / 3,675,336 B, and the TFLM
outputs on the same random int8 input are **bit-identical** (`cmp` of the concatenated float
outputs, appendix A.4).  That is 3.45 MB of PSRAM back; set `APP_DETECTOR_ARENA_BYTES` to
512 KB and `APP_MESH_ARENA_BYTES` to 960 KB afterwards.  Also right-size the check in
`tflm_host_check.py` so this cannot regress (assert arena_used < 1.1 × the live peak).

*Superseded (firmware 2.5):* the host planner runs the reference kernels and does not see the
scratch buffers ESP-NN's optimized kernels request in the arena; on the ESP32-S3 the detector
uses 602,784 B (> 576 KB, so the fixed arena halted the boot) and the mesh 1,007,512 B.  The
firmware now measures the arenas at boot (`tflm_models.cc`: a probe arena, then the bytes used
+ 4 KB) and the two constants are gone.

### 3.3 The float32 regression head — bandwidth, placement, precision

The head is one 2 × 2 × 128 → 1434 convolution = 734 k MACs and 2.94 MB of float32 weights
read from flash once per frame: 2.94 MB / 30 MB/s ≈ 0.1 s of line fills + 734 k MACs through
`reference_ops::Conv` float (≈ 15 cycles/MAC) ≈ 0.05 s.  Running it "from PSRAM" would save
the difference between 30 and 55 MB/s — ≈ 45 ms — for 2.9 MB of PSRAM: not worth it even after
#10.  A float16 weight copy is the better trade (1.45 MB less flash, half the fetch: −50 ms)
but needs a custom op because TFLM's DEQUANTIZE has no float16 input; validate it with the
existing `mcu_pipeline_validate.py gaze` run (expect ≪ 0.01° — the gaze net's own f16 blob costs
0.007°).  Low priority.

### 3.4 Crop + quantize, and the crop's double arithmetic (rank 8)

The crop already writes `pixel − 128` straight into the interpreter's int8 input tensor —
fused.  What it also does, per output pixel, is `sx = p1x + fu*dux + fv*dvx` and `lrint(sx *
32)` in `double` (`mp_glue.c:115–120`): the linked function calls `__muldf3` (6 sites),
`__floatsidf` (5), `__subdf3` (4), `__adddf3` (4), `__divdf3` (3) and `lrint` (2) — about 11
libgcc double calls per pixel ≈ 600–700 cycles.  65,536 mesh pixels + 16,384 detector pixels
≈ 55 M cycles ≈ **0.23 s per frame** (the README's estimate was 20–40 ms).  The integer
bilinear part is ≈ 100 cycles/pixel ≈ 0.03 s.

Bit-exact fix: `sx*32` is the double `((p1x + fu*dux) + fv*dvx) * 32`; scaling by 32 is
exact, so precompute `A32[u] = (p1x + fu*dux) * 32` (256 doubles, the same left-to-right
evaluation), `B32[v] = fv*dvx * 32` per row, and per pixel do `lrint(A32[u] + B32[v])` — one
`__adddf3` + one `lrint` (same for y): ≈ 120 cycles → the two crops ≈ 0.04 s.  Second step,
same-approximation only: int64 Q40 fixed point (differs from the double only when the true
value is within 2^-39 of a half-tick).  Also add an interior fast path in `fetch_pixel`
(`mp_glue.c:89`): when `x0 ≥ 0 && x0 + 1 < W && y0 ≥ 0 && y0 + 1 < H` skip the four bounds
checks (99 % of pixels).

### 3.5 PSRAM-resident activations

The 786 KB live peak cannot go to internal SRAM, so the int8 activations stream through the
D-cache from PSRAM: roughly read + write + residual re-read ≈ 3 × 7.4 M elements ≈ 22 MB per
frame ≈ 0.3–0.4 s of line fills that the in-order core mostly cannot hide.  No cheap fix;
it is why the mesh floor is ≈ 1.2 s, not 0.7 s.

---

## 4. The detector

Cost per frame: 25.6 M int8 MACs on ESP-NN ≈ 40 M cycles + 338 k PAD elements (reference)
+ 1.4 M float head MACs ≈ 21 M + decode/NMS ≈ 1 M ≈ 65 M cycles ≈ **0.25 s**, plus its crop
(≈ 0.05 s now, ≈ 0.01 s after #8).  That is 1–2 % of the current frame and ≈ 5 % of the
frame after the top-3.  The measured accuracy cost of not re-detecting (6.82° → 7.43/7.46°) is
the int8 mesh's sensitivity to landmark-derived ROI framing, not a re-detection cascade, so a
lower detector duty buys ~0.25 s per skipped frame and pays 0.6° on every tracked frame: keep
`APP_REDETECT_EVERY_N_FRAMES 1`.  There is no cheaper detector configuration on the table
(the input is a fixed 128 × 128 letterbox, so frame size does not change its cost); the only
saving in this stage is the crop (#8).

Letterbox: 640 × 480 → 128 × 128 samples every fifth source pixel bilinearly (as MediaPipe
does — aliasing is "exact" here).  16 k output pixels — cheap once #8 is in.

---

## 5. Camera

**VGA vs QVGA.**  The crop cost is per *output* pixel, so QVGA saves nothing in the crops or
the models; it saves 460 KB of PSRAM per frame buffer and ¾ of the camera DMA/copy traffic.
Against that: at 60–80 cm the face spans 150–200 px at VGA (`app_config.h`), i.e. ≈ 30–40 px
eye widths, at the low edge of the range the research measured as flat (70 → 33 px); at
QVGA the eyes are 15–20 px and the 1.5× ROI (110–150 px) is *upsampled* 2× into the 256 × 256
mesh crop.  Keep VGA.  (The OV2640 windowing mode — a VGA window from the UXGA array at native
pixel pitch — would give 2.5× the eye pixels without changing `fx/W`, but the research says
the iris cue is already flat above 33 px, so it is not a priority.)

**RGB565 conversion** already happens inside the bilinear fetch (`fetch_pixel`, no
intermediate RGB888 frame) — correct; the one improvement is the interior fast path in #8.

**Frame buffers and grab mode (rank 9).**  `camera_xiao.c:33–35` sets `fb_count 2` +
`CAMERA_GRAB_LATEST`.  In esp32-camera's S3 driver the DMA lands in a 30 KB internal buffer
and the camera task `memcpy`s each completed chunk into the PSRAM frame buffer whenever a
frame buffer is free (`cam_hal.c:220 cam_get_next_frame`); with GRAB_LATEST one buffer is
always kept free, so the copy runs for **every camera frame for the whole iteration**:
614 KB × 10–20 fps ≈ 6–12 MB/s of PSRAM writes from core 0 (≈ 20–40 % of core 0 at
32 MB/s IRAM→PSRAM), all of it streaming through the shared 64 KB D-cache that the gaze net's
weight rows and K/V live in.  With `fb_count 1` + `CAMERA_GRAB_WHEN_EMPTY` the driver drops
frames while the application holds the buffer (no copy, only the DMA interrupt), captures one
frame after `esp_camera_fb_return`, and hands it over at the next `esp_camera_fb_get`.  Move
the `fb_return` in `main.cpp:105` to the end of the iteration: the captured frame is then
≤ 2 camera periods (≈ 70–130 ms) old instead of one pipeline period, there is no background
copy at all, and 614 KB of PSRAM is freed.  Use the driver's `fb->timestamp` (or take
`esp_timer` right after `fb_get`) as the frame time — `main.cpp:96` already does the latter.

---

## 6. Scheduling

* **Pipelining capture with inference** costs nothing more once #9 is in: the capture of the
  next frame overlaps the tail of the current iteration only if `fb_return` is issued ≈ 100 ms
  before the end; simplest is to return it at the end and pay ≈ 0.1 s — 2 % of a 5-s frame.
* **Gaze on the other core while the next mesh runs** — see §2.3: the dual-core gaze split
  beats stage pipelining once the gaze net is below ≈ 3 s, and the ESP-NN static scratch makes
  "two TFLM Invokes at once" unsafe anyway.
* **`skip_gaze` duty cycling and the rules.**  `APP_GAZE_EVERY_N_FRAMES N` makes the periods
  alternate (landmark-only ≈ 1.5 s, gaze frames ≈ 1.5 s + gaze).  The monitor's dt clip is
  "frame-period-proof" only for a *regular* cadence: `dt_typical` is an EMA that **rejects a
  period longer than max(1 s, 3 × dt_typical) as an outlier** (`dms_monitor.c:283`,
  `dms/monitor.py:304`), and every accumulator clips `dt` to `max(0.5, 2.5 × dt_typical)`
  (`:289`).  With the current build (N = 1, ≈ 20 s periods) all frames are alike and time
  accumulates correctly; with N = 4 and a 7-s gaze frame between 1.5-s frames the gaze frames
  are rejected from the EMA and clipped to 3.75 s — 45 % of real time lost on exactly the
  frames that carry the gaze.  Rule: keep the long/short period ratio ≤ 3 (after the top-3 the
  ratio at N = 2 is ≈ 3.3 — borderline), or let the other fork make the clip
  `max(0.5, 2.5 × p90 of recent periods)`.  Rule quality vs. period (all rules are time-based):
  LONG_GLANCE 3 s / OFF_ROAD 1 s / ESCALATION 2 s need a gaze sample every ≤ 1–1.5 s to fire
  within their nominal latency; PERCLOS (60-s window, `perclos_min_usable_s` 30) is fine at
  ≥ 0.5 Hz; yawns (1.5–12 s) and prolonged closures (≥ 0.5 s, `closure_min_frames_low_rate` 3)
  need ≤ 1-s landmark frames; blinks (60–500 ms) are unobservable at any MCU period.  So the
  landmark-only period is what to protect: with the top-3 done it is ≈ 1.5 s at N = 1 (gaze
  every frame, 5–7 s per gaze) or 1.5 s / 4.5 s at N = 2.
* **`vTaskDelay(1)`** between the stages is 1 ms at `CONFIG_FREERTOS_HZ 1000` — fine; the
  1-kHz tick itself costs < 1 %.

---

## 7. Memory

**PSRAM (8 MB) today:** frame buffers 1,228,800 + arenas 5,308,416 (2,621,440 + 2,686,976
allocated) + gaze workspace 304,672 (the PSRAM fallback) + monitor 595,968 ≈ **7.44 MB**,
≈ 0.9 MB free — no room for any weight copy.  **After #9 + #10 + #11:** 614,400 + 1,507,328
(512 KB + 960 KB) + ≈ 250,000 (cold half) + 595,968 ≈ 2.97 MB → ≈ 5 MB free: room for an f32
(3.47 MB) or f16 (1.74 MB) copy of the gaze blob (§2.5) and for the mesh head in PSRAM if ever
wanted.

**Internal SRAM:** 217,965 B after the static image (§1).  Fixed consumers: camera DMA buffer
30,720 (`CONFIG_CAMERA_DMA_BUFFER_SIZE_MAX 32768`, `MALLOC_CAP_DMA`), stacks (pipeline 24,576
— trim to 12 KB after measuring; camera 4,096; serial 3,072; the main task's 16 KB is freed when
`app_main` returns), USB-serial ring buffers 4,352, esp_timer/event/IPC tasks ≈ 10 KB, the two
`MicroInterpreter` objects + resolver ≈ 5 KB, `gazenet_t` ≈ 1.5 KB.  Budget for the gaze hot
half: ≈ 100–140 KB — enough for one core's block scratch at TB 32/16 (≈ 90 KB) but not for two
(#3) unless the pipeline stack is trimmed and the DMA buffer reduced to 16 KB
(`CONFIG_CAMERA_DMA_BUFFER_SIZE_MAX 16384`: 6 lines per half at VGA, twice the interrupts,
still ≪ 1 % of core 0).  Note `CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL 16384`: every `malloc`
under 16 KB is served from internal RAM first — keep the pipeline's own small allocations
static (they already are).

**Rule-engine state (595,968 B, PSRAM):** three 140 × 100 float histograms (56 KB each) + the
2 × 16,384-float mode scratch (128 KB) + rings sized for 60 fps (`DMS_RING_FPS`,
`dms_util.h:20`: the PRC ring alone is 6 × 3,608 floats + 3,608 doubles ≈ 115 KB).  Per
frame: `dms_hist2d_add` is O(1) with a lazy scale (`hist2d_advance` renormalises all 14 k bins
only when the scale drifts); the mode search (`update_modes`, every `MODE_INTERVAL_S` 0.5 s
→ every frame on the MCU) is two robust modes + one head mode = three separable blurs over
14 k bins (21-tap and 9-tap kernels) ≈ 1.2 M MACs plus ≈ 400 KB of PSRAM traffic ≈ 15–25 ms;
`dms_hist2d_mass` sums 14 k bins each call and is called ≈ 8× per frame ≈ 8 ms — cache the
total in the struct (updated in add/advance/copy; same-approximation).  Cache behaviour is
benign: the histograms are scanned sequentially and never coexist with the gaze net's hot
data.  With `DMS_RING_FPS` 10 the rings shrink 6× (≈ −150 KB) — only worth doing if PSRAM
becomes tight again; the 2° bin option (`DMS_CALIBRATION_BIN_DEG`) is not recommended
(breaks parity).

---

## 8. Python side

`dms/gaze_model.py` **[measured, ORT 1.28.0, this machine, single pass]**: `intra_op 2`
(shipped) 2.51 ms; 1 thread 4.02 ms; 4 threads 1.78 ms; TTA batch-2 4.74 ms; 2 threads with
`session.intra_op.allow_spinning = 0` 4.37 ms.  The shipped settings are the right latency
choice; switch spinning off only if the demo laptop's idle core matters more than 1.9 ms.
Where the 2.5 ms goes (ORT profiler, per run): MatMul 27 %, LayerNormalization 15 % (17 fused
nodes), Softmax + Transpose 15 %, BiasGelu 6 %, and **≈ 21 % in shape plumbing** — the export
has a symbolic `batch` dimension, so the optimized graph still carries 20 Shape, 42 Gather, 47
Unsqueeze, 26 Concat, 25 Slice and 24 Squeeze nodes (517 nodes total) that execute every
call.  Two cheap wins: re-export with a static batch (1, and a second file at 2 for TTA) and
run `onnxsim` — removes ~200 nodes, ≈ −0.5 to −0.8 ms; then try
`onnxruntime.transformers.optimizer` for the attention fusion (removes the 28 Transposes and
7 Softmaxes if the pattern matches; measure, it may not).  IO binding / pre-allocated inputs
are worth ≈ 50 µs — skip.

`tools/lbw_replay_eval.py` **[measured]**: 3 sessions in 4.9 s wall, 768 MB RSS, of which the
1.28 GB `lbw_dense` npz load ≈ 1 s, `session_features` 2.5 s (≈ 0.5 ms per frame), the
Python monitor replay ≈ 0.3 ms per frame.  The full table (75 sessions, 121,805 frames) is
therefore ≈ 1.5–2 min and `--sweep` (≈ 25 arms) ≈ 15–20 min, with the features computed once
and reused across arms (already done in `main`).  If it is run often: cache the features next
to the archive (`artifacts/lbw_features_<sha8>.npz`, −60 s per invocation) and evaluate the
sessions of a sweep arm in a `multiprocessing.Pool` (75 sessions over 8 cores ≈ 6×).  The
predictions are already cached (`tests/data/lbw_single_pass_fixture.npz`).

---

## 9. Expected end-to-end frame period on the ESP32-S3

All figures single-threaded on core 1 unless stated; ranges reflect ±40 % on the cycle-per-
instruction assumptions and ±30 % on the memory bandwidths.

**Current build** (`APP_GAZE_EVERY_N_FRAMES 1`, `APP_REDETECT_EVERY_N_FRAMES 1`, VGA,
workspace in PSRAM):

| stage | cycles (M) | seconds |
|---|---|---|
| capture (a ready GRAB_LATEST frame) | — | 0.001 (+ core-0 background copies, §5) |
| detector crop (double math) | 11 | 0.05 |
| detector (ESP-NN int8 + float heads + NMS) | 65 | 0.27 |
| mesh crop (double math) | 46 | 0.19 |
| mesh: conv 168 + PReLU-reference 218 + head 35 + PSRAM activations 72 + misc 10 | 503 | 2.1 |
| gaze: bf16 decode calls 2,900 + f16 decode calls 250 + linears 462 + exp 140 (+ 95 for its cast) + GELU 77 + flash rows 125 + PSRAM K/V 845 + misc 20 | ≈ 4,900 | **≈ 20** |
| rules (mode search every frame) | 7 | 0.03 |
| **frame** | | **≈ 23 s (range 15–32 s)** |

**After the top three** (#1 bit-casts, #2 K/V-outer attention, #3 dual core; nothing else):

| stage | seconds |
|---|---|
| crops + detector + mesh (unchanged) | 2.6 |
| gaze: attention 300 + linears 462 + exp 140 + GELU 77 + f16 decode 101 + flash 125 + PSRAM K/V 50 + misc 20 = 1,275 M cycles single core → ÷ 1.85 | 2.9 |
| **frame** | **≈ 5.5 s (range 4–7.5 s)** |

**After everything float in the table** (#4–#11): mesh 1.25 s, crops 0.04 s, detector 0.27 s,
gaze ≈ 900 M cycles single core → ≈ 2.0 s dual core: **≈ 3.6 s per frame (range 2.8–4.8 s)**;
landmark-only frames (skip_gaze) ≈ 1.6 s.  **With the int16 PIE path** (#12): gaze ≈ 0.6–0.9 s
→ ≈ 2.2–2.5 s per frame, mesh-bound.

The first number the board prints should be compared against this table: if `gaze` comes out
near 20 s, the memcpy calls are confirmed; if it comes out near 7–10 s, the compiler inlined
them in the flashed build and item #1 is already paid.

---

## Appendix A — how the numbers were obtained (repeatable)

A.1 Sizes and disassembly: `. ~/esp/esp-idf/export.sh; python -m esp_idf_size --format text
build/dms_xiao_esp32s3_sense.map`; `xtensa-esp32s3-elf-objdump -d
build/esp-idf/dms_core/CMakeFiles/__idf_dms_core.dir/src/gazenet.c.obj` (instruction mix:
`madd.s` 82, `lsi` 198, `wfr` 190, `l16ui` 22, `loop` 25, `callx8` 131 static sites) and
`objdump -d build/dms_xiao_esp32s3_sense.elf`, function ranges `<attention_row>`,
`<linear_block>`, `<run_blocks>`, `<mp_crop_rotated_rect>`, reading the `l32r … (<symbol>)`
annotations for the call targets.

A.2 The bit-cast variant: `gazenet.c` + `dms_math.h` copied to the scratchpad, the five
`memcpy` casts replaced by unions, compiled with the exact command line from
`build/compile_commands.json` (only the include path and `-o` changed): `callx8` 131 → 126
static sites, the `attention_row` bf16 loop no longer contains a call (text 13,159 → 12,941 B).

A.3 Arena breakdown: a 25-line `RecordingMicroInterpreter` probe linked against
`firmware/host_tflm/build/libtflm.a` with the firmware's resolver
(`interp.GetMicroAllocator().PrintAllocations()`).

A.4 Pruned models: `tools.quantize_tflite.load_model`, keep tensors referenced by any
operator input/output or the subgraph I/O, remap indices, `save_model`; arena re-measured
with A.3; `firmware/host_tflm/build/tflm_check <model> <arena> in.i8 out.f32` on the same
random int8 input for the original and the pruned model, `cmp` of the outputs (60,928 and
5,744 bytes identical).

A.5 Op volumes, PReLU alpha shapes and live-tensor peak: walked the flatbuffer operators
with `ai_edge_litert.schema_py_generated` (output element counts per op type, first/last use
per tensor, peak over ops).

A.6 Host timings: `.venv/bin/python -m unittest tests.test_c_parity -k timing`; ORT: a
scratch script around `dms.gaze_model.GazeModel` (300 iterations after 20 warm-ups) and
`SessionOptions.enable_profiling`; replay: `/usr/bin/time -v python tools/lbw_replay_eval.py
--max-sessions 3`.

## Appendix B — assumptions that most affect the estimates

* 20–30 cycles per 4-byte `memcpy` call (window call, newlib's size/alignment checks, return)
  — the single biggest lever in the "current build" number; the disassembly is the fact, the
  cycle count is the estimate.
* 50–70 cycles per `__divsf3`, 40–80 per libgcc double op.
* ESP-NN int8 convolution ≈ 1.5 cycles/MAC (from person_detection: ≈ 8 M MACs in 54 ms);
  reference `BroadcastPrelu4DSlow` ≈ 60 cycles/element.
* Flash 25–35 MB/s, PSRAM 50–57 MB/s, both through 64-byte lines; internal SRAM 1 word/cycle.
* Dual-core speed-up 1.85× on `run_blocks` (barriers and shared-cache contention take the rest).
