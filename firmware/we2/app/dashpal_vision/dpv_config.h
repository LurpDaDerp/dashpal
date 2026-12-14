/*
 * dashpal_vision: build-time configuration and the SRAM budget.
 *
 * Every time constant below is the contract's (docs/rewrite/ARCHITECTURE.md, docs/LINK_PROTOCOL.md) or a design choice
 * documented in docs/rewrite/tracks/T6.md. Every size is checked against the linker region at compile time
 * (DPV_SRAM_TOTAL_BYTES <= DPV_SRAM_REGION_BYTES), so a too-large arena fails the build, not the boot.
 */
#ifndef DPV_CONFIG_H
#define DPV_CONFIG_H

/* ---- firmware identity (HELLO) ---- */
#define DPV_FW_MAJOR 4
#define DPV_FW_MINOR 0
#define DPV_FW_PATCH 0

/* ---- camera: OV5647 through INP (no subsample) -> HW5x5 demosaic -> WDMA3, planar I420 ----
 * Frame buffer layout (one block, written by WDMA3, cisdp_cfg.h "YUV420: Y = W*H, U = (W*H)>>2, V = (W*H)>>2"):
 *   Y plane  offset 0        640 x 480, stride 640 bytes
 *   U plane  offset 307200   320 x 240, stride 320 bytes
 *   V plane  offset 384000   320 x 240, stride 320 bytes
 * mpgraph sampler: MPG_FMT_YUV420, p0 = base, stride0 = 640, u = base + 307200, v = base + 384000, stride_uv = 320,
 * uv_step = 1, yuv_matrix = DPV_YUV_MATRIX, yuv_fast = 1. */
#define DPV_CAM_W 640
#define DPV_CAM_H 480
#define DPV_FRAME_Y_BYTES (DPV_CAM_W * DPV_CAM_H)
#define DPV_FRAME_UV_STRIDE (DPV_CAM_W / 2)
#define DPV_FRAME_U_OFFSET DPV_FRAME_Y_BYTES
#define DPV_FRAME_V_OFFSET (DPV_FRAME_Y_BYTES + DPV_FRAME_Y_BYTES / 4)
#define DPV_FRAME_BYTES (DPV_FRAME_Y_BYTES * 3 / 2)   /* 460800 */
/* HW5x5 output range is not documented (T5 open issue 2): full range assumed until checked with a colour chart. */
#ifndef DPV_YUV_MATRIX
#define DPV_YUV_MATRIX 0   /* MPG_YUV_BT601_FULL */
#endif
/* Sensor mirror: set by the register table (OV5647_mipi_2lane_640x480.i writes 0x3820 = 0x41 and 0x3821 = 0x07; 0x3821
 * bit 1 is r_mirror_snr, bit 2 r_mirror_isp). The picture is true (not mirrored), so FRAME bit 11 = 0: the sensor has a
 * built-in mirror that bit 1 cancels (Linux ov5647.c sets bit 1 for HFLIP off: "There's an in-built hflip in the sensor"),
 * and bit 2 does not change the geometry. Measured on the board with the camera twin (`cam reg 3821 <v>` + `snap y` of a
 * static scene, correlation with the 0x07 picture, as it is / mirrored): 0x03 +0.999 / -0.502, 0x01 -0.501 / +0.999,
 * 0x05 -0.501 / +0.999. (CIS_MIRROR_SETTING in cisdp_cfg.h only picks the demosaic Bayer pattern; it does not set the
 * sensor.) */
#define DPV_IMAGE_MIRRORED 0

/* ---- aiming picture (VIEW) and aim mode (dpv_pipe.h dpv_pipe_aim_frame) ---- */
#ifndef DPV_AIM_SIDE
#define DPV_AIM_SIDE 128            /* square picture, side a multiple of 16 (hardware JPEG limit): the centred square of the
                                     * virtual upright image (480 x 480 source pixels from 640 x 480) at every quarter-turn;
                                     * -DDPV_AIM_SIDE=192 builds the earlier 192 x 192 picture (3 x 3 means) */
#endif
#if DPV_AIM_SIDE == 128
#define DPV_AIM_BOX 4               /* source box per output pixel: 4 x 4 covers the 3.75-pixel spacing (no aliasing) */
#elif DPV_AIM_SIDE == 192
#define DPV_AIM_BOX 3               /* 3 x 3 at the 2.5-pixel spacing */
#else
#error "DPV_AIM_SIDE is 128 or 192"
#endif
#define DPV_AIM_SRC_BYTES (DPV_AIM_SIDE * DPV_AIM_SIDE)   /* grey; the SRAM buffer is 1.5 x (neutral chroma planes for the TPG) */
#define DPV_JPEG_BUF_BYTES (((DPV_AIM_SIDE / 8) * (DPV_AIM_SIDE / 8) * 35 / 2 + 1023) / 1024 * 1024)
                                    /* >= the SDK's worst case for RAW8 with the 4X table, 17.5 B per 8 x 8 block (measured
                                     * 7560 B for the 432 blocks of 192 x 144): 4480 B at 128 (buffer 5120), 10080 B at 192
                                     * (buffer 10240); 10X: 7.5 B per block (1920 B at 128, 4320 B at 192) */
#define DPV_AIM_BODY_TARGET 430u    /* 4X picture whose entropy-coded body (bytes after the SOS segment) is above this: encoded
                                     * again with the coarser 10X table. 430 = two 216-byte Bluetooth records (the XIAO drops
                                     * the constant header); estimate for typical cabin pictures at 128 x 128: 4X body
                                     * about 0.55 KB, 10X about 0.3 KB, so 4X is kept only for flat (night, dark) pictures */
#define DPV_VIEW_MAX_RATE 30        /* pictures a second at most (the XIAO asks for 30, we2_link.h) */
#define DPV_AIM_IOD_SCALE 1.43f     /* aim frames: iod_px = detector eye keypoint distance x this. The aim score's size ramp
                                     * is defined for the outer-eye-corner distance (landmarks 33-263); 1.43 estimates outer
                                     * corner distance over pupil distance (the detector's eye keypoints are near the pupils) */
#define DPV_AIM_ROLL_DEG 55.0f      /* aim mode: an eye-line roll beyond this (no flapping near 45 degrees) ... */
#define DPV_AIM_ROLL_MS 200u        /* ... held this long moves k to the nearest quarter-turn (design choice: the owner's 0.2 s) */
#define DPV_AIM_ROLL_GAP_MS 200u    /* a roll run survives detector misses shorter than this */
#define DPV_AIM_SEARCH_MS 200u      /* aim mode: no face at k for this long starts the search of the other quarter-turns */
/* Aim-mode probe (dpv_pipe.h): BlazeFace finds a face at every roll but reads its eye line wrongly past about 95 degrees (an
 * upside-down face comes out "upright" at score ~0.77, 149 of 202 DrivFace images; a sideways one reads >= 55 degrees in only
 * 108 of 189), so neither the roll rule nor "no face" turns such a picture. The upright view of a face has the highest
 * detector score of the four quarter-turns (host float, DrivFace 202 images: logit margin over the half-turn >= 0.24, over
 * either quarter-turn >= 0.46; build_orch/scratch/rotate/), so while a face is seen at k some frames run the detector at
 * another quarter-turn instead and compare the scores. */
#define DPV_AIM_PROBE_BURST 3u      /* after the view starts or k changes: the first 3 probes on every second frame ... */
#define DPV_AIM_PROBE_EVERY 8u      /* ... then one frame in 8 (design choice: each other quarter-turn checked about once a
                                     * second at 24 fps, for a camera turned while the picture runs; costs 1 picture in 8) */
#define DPV_AIM_PROBE_ROLL_DEG 35.0f   /* a probe counts only when the face at the other quarter-turn reads within 35 degrees
                                        * of upright (= 90 - DPV_AIM_ROLL_DEG: the roll rule's angle hysteresis) */
#define DPV_AIM_PROBE_FAST 2.117f   /* detector odds s/(1-s) at least this times k's (logit margin 0.75): switch at once
                                     * (host float DrivFace: 589 of 606 wrong views fixed, 21 of 1078 wrong-to-wrong) */
#define DPV_AIM_PROBE_MARGIN 1.419f /* logit margin 0.35 (no wrong switch away from the upright view in 606 pairs, whose own
                                     * margin is >= 0.24 more; 605 of 606 wrong views fixed): the best
                                     * such quarter-turn of a probe round of 3 wins at the round's end */
#define DPV_AIM_LOCK_FACE_MS 1000u  /* aim mode: face time at the current k (since VIEW_START or the last k change) that
                                     * locks k when the view stops */
#define DPV_AIM_FACE_DT_MAX_MS 200u /* one frame adds at most this much face time (a stall is not face time) */
#ifndef DPV_AIM_LEAN
#define DPV_AIM_LEAN 0              /* 1: while the aiming picture runs, skip the gaze stage (the aim score and the picture
                                     * need the detector, landmarks, head pose and face luma only; monitoring is paused) */
#endif

/* ---- link buffers ---- */
#define DPV_TXQ_SLOTS 16            /* packet slots (each holds one packet of up to 1033 bytes) */
#define DPV_TXQ_SLOT_BYTES 1036
#define DPV_RX_RING_BYTES 4096      /* power of two; holds a whole XIAO boot-text burst (up to about 1.8 KB seen in the tests) while the main loop runs a model */

/* ---- TFLM memory and the camera frame: two plans, picked at build time by the landmark model variant ----
 * dpv_build_cfg.h (written by tools/we2/gen_models_info.py from models_manifest.json, DPV_LMK_VARIANT=a16w8|qat8) says which
 * landmark model the build carries. One non-persistent arena is shared by the detector, the landmark model and the gaze
 * graphs (they run one after the other; each model's inputs are written just before its Invoke and its outputs are read
 * right after). Each interpreter has its own persistent arena (MicroAllocator::Create with two arenas).
 *
 * a16w8 (track T1's int16-activation landmark model, Vela arena estimate 1573407 B): the camera frame (460800 B) lives at
 * the TOP of the arena, the landmark-crop staging buffer just below it:
 *   [ detector / gaze activations ... | ... | staging 196608 B | camera frame 460800 B ]   (DPV_ARENA_BYTES)
 *   While the frame is alive only the detector runs; the gaze graphs run while the next frame is captured. Both must stay
 *   below DPV_ARENA_SHARED_LIMIT (checked at boot, DPV_ERR_ARENA otherwise). The landmark model runs after the frame is
 *   dead and may use the whole arena, so the next capture starts only after the landmark Invoke (capture serialised).
 *   A separate frame buffer would leave at most about 1.45 MiB for the arena, too little for this landmark model.
 * qat8 (int8-activation landmark model, if track T9 adds it; T1 estimate 768 KiB): the frame has its own buffer, so the
 *   next capture starts right after the crop and overlaps the landmark Invoke, the measurements and the gaze stage. The
 *   arena must then hold the largest model on its own: the detector (Vela estimate 787487 B) is larger than the qat8
 *   landmark estimate, so the arena is 848 KiB (largest estimate + about 10 %, in 16 KiB steps).
 * Persistent arenas: sized from the TFLM allocation of each Vela-compiled model measured on the host with the SDK's own
 * TFLM sources (tools/we2/tflm_plan, 64-bit pointers, so an upper bound for the 32-bit WE2) plus margin; the gaze graphs
 * hold the CMSIS-NN BATCH_MATMUL transposed-v copies (gaze_manifest.json: 20992 B for A, 32768 B for B). */
#include "dpv_build_cfg.h"
/* DPV_FRAME_SPLIT (track L item 5, a16w8 only): WDMA3 writes the Y plane into SRAM2 (0x36000000, 307200 of its 393216 B)
 * and U, V into their own buffer here (153600 B); the frame is outside the arena, so the pipeline releases it after the crop
 * and the next capture runs during the landmark Invoke (release_before_lmk). The arena shrinks to what is left of SRAM0/1
 * (the a16w8 landmark model's Vela estimate is 1573407 B). */
/* DPV_CONSOLE (track L items 6 and 7, dpv_console.h): UART0 command console with the flash clock experiment and the injected
 * face. The face's Y plane (307200 B) and the console's receive ring (64 KiB) live in SRAM2, so it excludes the L0 probe,
 * which uses SRAM2 too. With DPV_FRAME_SPLIT (F3) the camera's Y plane takes SRAM2's first 307200 B: the injected face is
 * then stored at half resolution (320 x 240, 76800 B, DPV_CON_HALF) after it, the receive ring shrinks to 8 KiB, and each
 * injected frame is the half-resolution face upsampled 2 x 2 (nearest) over the camera's Y plane after the capture (the
 * upsample time is reported by 'x' as up=<mean>/<max> us; timing runs only, not the board-vs-twin gate). */
#ifndef DPV_CONSOLE
#define DPV_CONSOLE 0
#endif
/* DPV_TWIN_CAM: the console twin's camera commands (dpv_console.h "Camera twin": snap, cam lock, cam mode, cam reg, lrun); F4
 * console twin builds only, never production */
#ifndef DPV_TWIN_CAM
#define DPV_TWIN_CAM 0
#endif
#if DPV_TWIN_CAM && !DPV_CONSOLE
#error "DPV_TWIN_CAM needs DPV_CONSOLE"
#endif
#ifndef DPV_STAGE_DBG
#define DPV_STAGE_DBG DPV_CONSOLE   /* per-stage CRCs of a frame (dpv_stagedbg.h): console builds and the host library only */
#endif
#ifndef DPV_FRAME_SPLIT
#define DPV_FRAME_SPLIT 0
#endif
/* DPV_FRAME_Y_MAIN (F3 placement option, DPV_FRAME_SPLIT builds only): 0 = the camera's Y plane in SRAM2 (0x36000000,
 * 307200 B); 1 = Y, U and V back to back in one buffer in main SRAM (.dpv_sram, 460800 B), outside the arena, which leaves
 * SRAM2 free (for a model part or the console's full-resolution face). The arena then defaults to 1624 KiB - 300 KiB =
 * 1324 KiB, so this placement needs a landmark model whose arena fits there: the 256 a16w8 model of configuration C
 * (Vela estimate 1573407 B) does not, and gen_models_info.py fails the build for it. */
#ifndef DPV_FRAME_Y_MAIN
#define DPV_FRAME_Y_MAIN 0
#endif
#if DPV_FRAME_Y_MAIN && !DPV_FRAME_SPLIT
#error "DPV_FRAME_Y_MAIN is a placement of the split frame: build it with DPV_FRAME_SPLIT=1"
#endif
/* DPV_F4 (run-through 3 track F4): the two-stage landmark stage (dpv_f4.h) beside configuration C, switched at run time
 * with the console's 'x lm 192|256' (boot: 256 = C unchanged), or with DPV_F4_BOOT=1 (no console needed) booted in 192 mode,
 * falling back to C when a part fails its hash, copy or load. The camera frame stays where C has it
 * (Y, U, V back to back at the top of the arena, the same address and DMA layout). In 192 mode R192's parts a, b, h, the
 * eye network, the detector and the gaze graphs use only the arena below DPV_F4_ARENA_LIMIT, so the frame lies outside
 * every model that runs after the crop: it is released before the landmark Invoke ('x fs 1', the default in 192 mode) and
 * the next capture overlaps the landmark stage, the measurements and the gaze stage. Arena in 192 mode (offsets):
 *   [ models 0 .. DPV_F4_ARENA_LIMIT | eye band (DPV_F4_BAND_BYTES) | E64m copy (DPV_F4_EYE_COPY_BYTES) | camera frame ]
 * The E64m Vela file (compiled for weights in SRAM) is copied from flash to its place on every switch to 192 (the 256
 * model's activations overwrite it in C mode). Part b (compiled for weights in SRAM) is copied once at boot to SRAM2
 * (0x36000000, at most DPV_F4_B_MAX bytes), followed by the console's half-resolution injected face (320 x 240, up to the
 * end of SRAM2); the console's receive ring moves to main SRAM. Part a and the head h run from flash (XIP). The F4 parts'
 * flash places and hashes come from dpv_f4_parts.h (tools/we2/f4_plan.py). No camera data goes to SRAM2. */
#ifndef DPV_F4
#define DPV_F4 0
#endif
#ifndef DPV_F4_BOOT
#define DPV_F4_BOOT 0   /* 1: boot in the F4 stage (192, frame released before the landmark Invoke); C if the parts fail */
#endif
#if DPV_F4 && (DPV_FRAME_SPLIT || DPV_LMK_VARIANT_QAT8)
#error "DPV_F4 needs the a16w8 build and the frame in the arena (no DPV_FRAME_SPLIT)"
#endif
#if DPV_F4_BOOT && !DPV_F4
#error "DPV_F4_BOOT needs DPV_F4"
#endif
/* DPV_F4_EAR_SRC: the landmarks behind the F4 stage's eye fields (lid[2], r_drowsy, eye_ok, eye visibility / width / lid
 * separation); the gaze heads always read the eye-network-merged landmarks, and configuration C (256) is unaffected.
 *   0: the merged landmarks (mpg_measure on p->lm)
 *   1: R192's own points (mpg_measure_eyes on p->lm_mesh): the whole eye block
 *   2: as 1, but EAR per eye = 0.5 (EAR on the merged points + EAR on the mesh's own), lid[2] and r_drowsy from that */
#ifndef DPV_F4_EAR_SRC
#if defined(DPV_GAZE_HEAD_BOOT) && DPV_GAZE_HEAD_BOOT == 3
#define DPV_F4_EAR_SRC 2   /* E1 builds (gaze head 3 at boot): the mean EAR */
#else
#define DPV_F4_EAR_SRC 0
#endif
#endif
#if DPV_F4_EAR_SRC < 0 || DPV_F4_EAR_SRC > 2
#error "DPV_F4_EAR_SRC is 0, 1 or 2"
#endif
#if DPV_F4
#define DPV_F4_ARENA_LIMIT (904u * 1024u)        /* R192 part a: Vela arena 885280 B, plus margin */
#define DPV_F4_EYE_COPY_BYTES (112u * 1024u)     /* E64m a16w8 Vela file (WE2_Sram_Only): 106384 B */
#define DPV_F4_B_MAX 0x4D400u                    /* R192 part b Vela file (WE2_Sram_Only): 315936 B */
#define DPV_F4_PERSIST_BYTES (4u * 1024u)        /* per part / eye network (the landmark model measures 1039 B) */
#endif
#if DPV_F4 && DPV_CONSOLE
#define DPV_CON_HALF 1
#define DPV_CON_Y_ADDR (0x36000000u + DPV_F4_B_MAX)   /* 0x3604D400 */
#define DPV_CON_Y_BYTES (320u * 240u)                 /* ends at 0x36060000, the end of SRAM2 */
#define DPV_CON_RING_IN_SRAM 1
#define DPV_CON_RING_BYTES 0x2000u
#elif DPV_CONSOLE && DPV_FRAME_SPLIT && !DPV_FRAME_Y_MAIN
#define DPV_CON_HALF 1
#define DPV_CON_Y_ADDR 0x3604B000u         /* after the camera's Y plane (0x36000000 + 307200) */
#define DPV_CON_Y_BYTES (320u * 240u)      /* half-resolution injected face, ends at 0x3605DC00 */
#define DPV_CON_RING_ADDR 0x3605E000u
#define DPV_CON_RING_BYTES 0x2000u         /* ends at 0x36060000, the end of SRAM2 */
#else
#define DPV_CON_HALF 0
#define DPV_CON_Y_ADDR 0x36000000u
#define DPV_CON_Y_BYTES (640u * 480u)
#define DPV_CON_RING_ADDR 0x3604B000u      /* after the Y plane */
#define DPV_CON_RING_BYTES 0x10000u        /* ends at 0x3605B000, inside SRAM2's 0x60000 */
#endif
#ifndef DPV_CON_RING_IN_SRAM
#define DPV_CON_RING_IN_SRAM 0             /* 1: the console's receive ring is a main-SRAM buffer (DPV_F4), else at DPV_CON_RING_ADDR */
#endif
#ifndef DPV_RELEASE_EARLY_BOOT
#define DPV_RELEASE_EARLY_BOOT 1           /* frame outside the arena (qat8, split): release it before the landmark Invoke at boot
                                            * (next capture overlaps the landmark model); 0 = after it, as the a16w8 plan
                                            * (console 'x fs 0|1' switches it at run time in those builds) */
#endif
#define DPV_FRAME_Y_SRAM2 0x36000000u
#define DPV_FRAME_UV_BYTES (DPV_FRAME_Y_BYTES / 2)
#if DPV_FRAME_SPLIT && DPV_LMK_VARIANT_QAT8
#error "DPV_FRAME_SPLIT is for the a16w8 build (qat8 has its own frame buffer already)"
#endif
#if DPV_FRAME_SPLIT
#define DPV_FRAME_IN_ARENA 0
#define DPV_ARENA_BYTES_DEFAULT (1624u * 1024u)
#define DPV_LMK_STAGE_BYTES 0u
#elif DPV_LMK_VARIANT_QAT8
#define DPV_FRAME_IN_ARENA 0
#define DPV_ARENA_BYTES_DEFAULT (848u * 1024u)
#define DPV_LMK_STAGE_BYTES 0u
#else
#define DPV_FRAME_IN_ARENA 1
#define DPV_ARENA_BYTES_DEFAULT (1700u * 1024u)
#define DPV_LMK_STAGE_BYTES (256u * 256u * 3u)
#endif
#ifndef DPV_ARENA_BYTES
#if DPV_FRAME_Y_MAIN
#define DPV_ARENA_BYTES (DPV_ARENA_BYTES_DEFAULT - DPV_ALIGN32(DPV_FRAME_Y_BYTES))   /* the Y plane moves out of SRAM2 */
#else
#define DPV_ARENA_BYTES DPV_ARENA_BYTES_DEFAULT
#endif
#endif
#if DPV_FRAME_IN_ARENA
#define DPV_ARENA_SHARED_LIMIT (DPV_ARENA_BYTES - DPV_ALIGN32(DPV_FRAME_BYTES) - DPV_ALIGN32(DPV_LMK_STAGE_BYTES))
#define DPV_FRAME_BUF_BYTES 0u
#elif DPV_FRAME_SPLIT
#define DPV_ARENA_SHARED_LIMIT DPV_ARENA_BYTES
#define DPV_FRAME_BUF_BYTES DPV_ALIGN32(DPV_FRAME_UV_BYTES + DPV_FRAME_Y_MAIN * DPV_FRAME_Y_BYTES)   /* U, V (and Y) */
#else
#define DPV_ARENA_SHARED_LIMIT DPV_ARENA_BYTES
#define DPV_FRAME_BUF_BYTES DPV_ALIGN32(DPV_FRAME_BYTES)
#endif
/* measured with build_we2app/tflm_plan (host, 64-bit, upper bound): detector 1039 B, landmarks 1039 B, gaze A 23290 B
 * (20992 B transposed v + TFLM structures), gaze B 35175 B (32768 B + structures); tests/test_we2_gaze.py re-measures and
 * fails if a reserve here is too small */
#define DPV_PERSIST_DET_BYTES (4u * 1024u)
#define DPV_PERSIST_LMK_BYTES (4u * 1024u)
#define DPV_PERSIST_GAZE_A_BYTES (28u * 1024u)
#define DPV_PERSIST_GAZE_B_BYTES (40u * 1024u)

/* ---- SRAM budget against the linker script region CM55M_S_SRAM (dashpal_vision.ld: BOOT2NDLOADER_BASE = 0x3401F000 to
 * 0x34200000, 0x1E1000 bytes). The buffers are static arrays in the NOLOAD output section .dpv_sram (dpv_main.c), so the
 * linker places them and fails the link if they do not fit; this sum is the same check at compile time. ---- */
#define DPV_SRAM_REGION_BYTES 0x1E1000u
#define DPV_ALIGN32(x) (((x) + 31u) & ~31u)
#define DPV_TXQ_BYTES (DPV_TXQ_SLOTS * (DPV_TXQ_SLOT_BYTES + 4u))
#define DPV_SRAM_TOTAL_BYTES                                                                                           \
    (DPV_ALIGN32(DPV_ARENA_BYTES) + DPV_FRAME_BUF_BYTES + DPV_ALIGN32(DPV_PERSIST_DET_BYTES) +                          \
     DPV_ALIGN32(DPV_PERSIST_LMK_BYTES) + DPV_ALIGN32(DPV_PERSIST_GAZE_A_BYTES) + DPV_ALIGN32(DPV_PERSIST_GAZE_B_BYTES) + \
     DPV_ALIGN32(DPV_AIM_SRC_BYTES * 3u / 2u) + DPV_ALIGN32(DPV_JPEG_BUF_BYTES) + DPV_ALIGN32(DPV_TXQ_BYTES) +           \
     DPV_ALIGN32(DPV_RX_RING_BYTES) + 64u + DPV_F4_SRAM_BYTES)
#if DPV_F4
/* four more persistent arenas (parts a, b, h, eye network) and the console ring */
#if DPV_CONSOLE
#define DPV_F4_SRAM_BYTES (4u * DPV_ALIGN32(DPV_F4_PERSIST_BYTES) + DPV_ALIGN32(DPV_CON_RING_BYTES))
#else
#define DPV_F4_SRAM_BYTES (4u * DPV_ALIGN32(DPV_F4_PERSIST_BYTES))
#endif
#define DPV_F4_FRAME_OFF (DPV_ARENA_BYTES - DPV_ALIGN32(DPV_FRAME_BYTES))   /* the camera frame, as C */
#define DPV_F4_EYE_COPY_OFF (DPV_F4_FRAME_OFF - DPV_F4_EYE_COPY_BYTES)
#define DPV_F4_BAND_OFF DPV_F4_ARENA_LIMIT
#define DPV_F4_BAND_BYTES (DPV_F4_EYE_COPY_OFF - DPV_F4_BAND_OFF)   /* 239616 B with the 1700 KiB arena */
#if DPV_F4_EYE_COPY_OFF <= DPV_F4_ARENA_LIMIT + 128u * 1024u
#error "DPV_F4: no room for the eye band between the model arena and the E64m copy"
#endif
#else
#define DPV_F4_SRAM_BYTES 0u
#define DPV_F4_BAND_BYTES (239616u)   /* host twin: the WE2 F4 image's band capacity */
#endif
#if DPV_SRAM_TOTAL_BYTES > DPV_SRAM_REGION_BYTES
#error "dashpal_vision: the SRAM budget in dpv_config.h exceeds the linker region CM55M_S_SRAM"
#endif
#if DPV_FRAME_IN_ARENA && DPV_ARENA_BYTES < DPV_FRAME_BYTES + DPV_LMK_STAGE_BYTES + 256u * 1024u
#error "dashpal_vision: the arena must hold the camera frame, the staging buffer and the detector"
#endif

/* ---- timing (ms unless noted) ---- */
#define DPV_HELLO_PERIOD_MS 1000u      /* HELLO every 1 s until a CONTROL arrives */
#define DPV_HEALTH_PERIOD_MS 1000u     /* HEALTH at 1 Hz */
#define DPV_RX_IDLE_US 2000u           /* quiet-line rule (LINK_PROTOCOL.md section 4) */
#ifndef DPV_GAZE_RIDGE
#define DPV_GAZE_RIDGE 0               /* 1: the gaze stage runs the landmark ridge head in C float (dpv_gaze_ridge.c, weights
                                        * dpv_gaze_ridge_w.h from tools/we2/ridge_weights.py) instead of the int8 graphs A and
                                        * B; rules a and b, the rate and ray_to_cam stay; the graphs are neither needed nor run */
#endif
#ifndef DPV_GAZE_CHEAD
#define DPV_GAZE_CHEAD DPV_GAZE_RIDGE  /* 1: the C gaze head (dpv_gz_head, weights dpv_gaze_ridge_w.h) is compiled in beside the
                                        * graphs; gaze_runner_t.head picks one at run time (console 'x gz 0|1', F2) */
#endif
#ifndef DPV_GAZE_EYE
#define DPV_GAZE_EYE 0                 /* 1: Track G's per-eye binned head (dpv_gze.h features, dpv_gz_eye_fuse_bins, weights
                                        * dpv_gaze_eye_w.h from tools/we2/ridge_weights.py --eye) is compiled in as head 2
                                        * (console 'x gz 2'); its head frame is the rigid mesh fit (relief DPV_FIT_RELIEF, 0.9) */
#endif
#ifndef DPV_GAZE_HEAD_BOOT
#define DPV_GAZE_HEAD_BOOT DPV_GAZE_RIDGE   /* head at boot: 0 = graphs A and B, 1 = the C head (needs DPV_GAZE_CHEAD) */
#endif
#if DPV_GAZE_HEAD_BOOT == 1 && !DPV_GAZE_CHEAD
#error "DPV_GAZE_HEAD_BOOT 1 needs DPV_GAZE_CHEAD 1"
#endif
#if DPV_GAZE_HEAD_BOOT == 2 && !DPV_GAZE_EYE
#error "DPV_GAZE_HEAD_BOOT 2 needs DPV_GAZE_EYE 1"
#endif
#if DPV_GAZE_HEAD_BOOT == 3 && !(DPV_GAZE_CHEAD && DPV_GAZE_EYE)
#error "DPV_GAZE_HEAD_BOOT 3 (E1) needs DPV_GAZE_CHEAD 1 and DPV_GAZE_EYE 1"
#endif
#ifndef DPV_TRACK_ASSOC_IOU
#define DPV_TRACK_ASSOC_IOU 0.5f   /* MediaPipe's association (mpg_track_opts_t.assoc_iou): a detection overlapping the
                                   * landmark ROI by IoU > 0.5 keeps the landmarks' ROI, otherwise the detection's ROI is
                                   * taken; -DDPV_TRACK_ASSOC_IOU=0.0f = the detection always wins (H_hyb) */
#endif
#ifndef DPV_DET_EVERY_FRAME
#define DPV_DET_EVERY_FRAME 1          /* detector on every frame, its ROI whenever it finds a face, the tracking ROI only on a
                                        * miss (det_refresh_ms = 0): gaze-deploy's validated H_hyb front end, track T1's
                                        * recommendation (tracking ROIs change the eye features from the first tracked frame) */
#endif
#define DPV_DET_REFRESH_MS 1000u       /* det_refresh_ms, used only with DPV_DET_EVERY_FRAME=0 */
#ifndef DPV_GAZE_RATE_BOOT
#define DPV_GAZE_RATE_BOOT 0   /* gaze rate at boot: 0 = AUTO (the no-gain guard may try half rate), 1 = every face frame;
                                * console 'x gzr 0|1' */
#endif
#if !defined(DPV_FIT_RELIEF) && DPV_GAZE_EYE
#define DPV_FIT_RELIEF 0.9f   /* the eye head's head frame (Track G: the rigid fit at relief 0.9) */
#endif
#ifndef DPV_FIT_RELIEF
#define DPV_FIT_RELIEF 1.0f   /* rigid mesh fit's relief scale (mpg_mesh_fit_relief; Track G: 0.9); console 'x relief <permille>' */
#endif
#ifndef DPV_TRACK_ONLY
#define DPV_TRACK_ONLY 0               /* 1: tracker-only mode at boot (F1, mpgraph.h mpg_track_opts_t.track_only): no detector
                                        * while the mesh tracks; console 'trk on|off' switches it at run time */
#endif
#ifndef DPV_TRACK_ROI_MODE
#define DPV_TRACK_ROI_MODE 0           /* tracking ROI: 0 = MediaPipe's landmark box, 1 = detector-equivalent (mpgraph.h) */
#endif
#ifndef DPV_TRACK_DEQ0
#define DPV_TRACK_DEQ0 1.0f            /* detector-equivalent box: width, height (x landmark box), centre dx, dy (x its size) */
#define DPV_TRACK_DEQ1 1.0f
#define DPV_TRACK_DEQ2 0.0f
#define DPV_TRACK_DEQ3 0.0f
#endif
#ifndef DPV_TRACK_REDETECT_MS
#define DPV_TRACK_REDETECT_MS 3000u    /* tracker-only mode: periodic detector check (0 = none) */
#endif
#define DPV_ORIENT_SEARCH_MS 3000u     /* orient_search_s */
#define DPV_ORIENT_LOCK_MS 2000u       /* face at the same quarter-turn for 2 s locks it */
#define DPV_ORIENT_GAP_MS 500u         /* face gaps shorter than this do not restart the lock timer */
#ifndef DPV_ORIENT_SEARCH_LOCKED
#define DPV_ORIENT_SEARCH_LOCKED 0     /* 1 = the search also runs while k is locked (not in the contract, dpv_orient.h) */
#endif
#ifndef DPV_ORIENT_ROLL_CORRECT
#define DPV_ORIENT_ROLL_CORRECT 1      /* roll correction, on by default (ARCHITECTURE section 3, dpv_orient.h) */
#endif
#define DPV_ORIENT_ROLL_DEG 60.0f      /* with DPV_ORIENT_ROLL_CORRECT: tracked face roll beyond this ... */
#define DPV_ORIENT_ROLL_MS 1000u       /* ... for this long moves k by the nearest quarter-turn (dpv_orient.h) */
#define DPV_ORIENT_ROLL_LOCKED_MS 30000u   /* ... or this long while k is locked */
#define DPV_STALL_MS 1000u             /* running and no camera frame for 1 s = camera stall */
#define DPV_STALL_RESTARTS 3u          /* camera restarts before the hardware watchdog is allowed to reset the chip */
#define DPV_WDT_PERIOD_MS 2000u        /* hardware watchdog (reset) period */
#define DPV_STALL_SLOW_RETRY_MS 10000u /* camera retry period after the one allowed watchdog reset has not helped */
#define DPV_WDT_REARM_MS 600000u       /* after a deliberate watchdog reset, frames for 10 min since boot allow one again */
#define DPV_NPU_FAULT_FRAMES 5u        /* this many frames in a row with a failed detector or landmark Invoke = NPU fault */
#define DPV_LOG_MIN_INTERVAL_MS 250u   /* LOG rate limit */
#define DPV_LOG_MAX_CHARS 160u
#define DPV_JPEG_TIMEOUT_MS 50u        /* hardware JPEG encode of one aiming picture */
#define DPV_TIMING_LOG_MS 10000u       /* per-stage timing LOG line every 10 s (dpv_core.c) */
#ifndef DPV_GAZE_FULL_RATE_US
#if defined(DPV_FAST_FRAME) && DPV_FAST_FRAME
#define DPV_GAZE_FULL_RATE_US 200000u  /* item 5: above any frame period the pipeline reaches, so gaze runs on every frame */
#else
#define DPV_GAZE_FULL_RATE_US 66667u   /* gaze model on every frame while the predicted frame time allows 15 fps (gaze_runner.h) */
#endif
#endif
#ifndef DPV_SENSOR_VTS
#define DPV_SENSOR_VTS 0     /* lines; 0 = the boot table's (1968). 984..1968: VTS (0x380E) and AEC maximum exposure (0x3A02 and
                              * 0x3A14, 60 / 50 Hz) DPV_SENSOR_AEC lines written after camera start, as the console's 'cam vts' and
                              * 'cam aec' (units of 1/16 line in the registers); the night-mode bit is not touched */
#endif
#ifndef DPV_SENSOR_AEC
#define DPV_SENSOR_AEC (DPV_SENSOR_VTS - 4)
#endif
#if DPV_SENSOR_VTS && (DPV_SENSOR_VTS < 984 || DPV_SENSOR_VTS > 1968 || DPV_SENSOR_AEC < 4 || DPV_SENSOR_AEC + 4 > DPV_SENSOR_VTS)
#error "DPV_SENSOR_VTS 984..1968, DPV_SENSOR_AEC 4..VTS-4"
#endif
#ifndef DPV_SENSOR_NIGHT
#define DPV_SENSOR_NIGHT (-1)   /* with DPV_SENSOR_VTS: -1 = 0x3A00 bit 2 (AEC night-mode frame extension) left as the boot table
                                 * sets it (what production does today: nothing writes 0x3A00), 0 = off, 1 = on (as 'cam night') */
#endif
#if DPV_SENSOR_NIGHT >= 0 && !DPV_SENSOR_VTS
#error "DPV_SENSOR_NIGHT needs DPV_SENSOR_VTS"
#endif
#ifndef DPV_SENSOR_32FPS
#define DPV_SENSOR_32FPS 0   /* 1: VTS 0x03D8 (31.2 ms frames), AEC maximum exposure VTS - 4 lines, night-mode extension off */
#endif
#ifndef DPV_TIM_AGE
#define DPV_TIM_AGE 0        /* 1: the tim line adds age= (frame age at send, mean/max ms), sk= (frames the gaze rate skipped)
                              * and vp= (aiming pictures: sent/mean JPEG bytes/not sent/mean capture us) */
#endif
#define DPV_GAZE_GAIN_SAMPLES 8u       /* no-gain guard: periods measured after gaze and after skipped frames before judging */
#define DPV_GAZE_HOLD_FRAMES 300u      /* no-gain guard: frames at every-frame gaze before half rate is tried again */
#define DPV_GAZE_HOLD_SETTLE 16u       /* no-gain guard: hold frames before the early re-probe may act (running means settle) */
#ifndef DPV_GAZE_SKIP_MAX_US
/* Longest frame period at which the gaze may be skipped on every second frame. The XIAO engine reuses the last gaze only
 * while it is at most 0.25 s old (docs/ENGINE.md, "gaze hold"); a skipped frame's held gaze is one period old. 225 ms leaves
 * 10 % for period jitter. Above it the gaze runs on every frame (gaze_runner.h). */
#define DPV_GAZE_SKIP_MAX_US 225000u
#endif

/* ---- infrared scene heuristic: mean |U-128| + |V-128| over the frame below this = near-monochrome (IR) image ---- */
#define DPV_IR_CHROMA_MAX 4.0f

/* ---- scene-motion level (FRAME bits 13-15, dpv_motion.h): values tuned on in-car video, tools/we2/motion_eval.py ---- */
#ifndef DPV_MOT_DISABLE
#if defined(DPV_CONSOLE) && DPV_CONSOLE && defined(__arm__)
#define DPV_MOT_DISABLE 1           /* console builds on the WE2 (the F4 console twin has under 1 KB of ITCM left, the measure
                                     * needs about 3.6 KB): no measure unless built with -DDPV_MOT_DISABLE=0 */
#else
#define DPV_MOT_DISABLE 0           /* 1: reference build without the measure (scene luma as before, no level, no capability) */
#endif
#endif
#define DPV_MOT_THR_MUL_Q4 104     /* sample changed: residual above 6.5 x the frame's lower-quartile residual (about 2 sigma
                                     * of the frame difference: the quartile of |N(0, s)| is 0.32 s) ... */
#define DPV_MOT_THR_ADD 0           /* ... plus this ... */
#define DPV_MOT_THR_MIN 6           /* ... and never below 6 DN (quantisation, JPEG-like texture flicker in daylight) ... */
#define DPV_MOT_THR_MAX 48          /* ... nor above 48 DN (a frame where most samples changed must still show cells) */
#define DPV_MOT_ACT_PCT 15          /* cell active: at least 15 % of its samples changed */
#define DPV_MOT_L1 2                /* active unmasked cells for level 1 ... */
#define DPV_MOT_L2 4                /* ... 2 ... */
#define DPV_MOT_L3 8                /* ... 3 */
#define DPV_MOT_MIN_CELLS 8         /* fewer unmasked cells than this: no valid level */
#define DPV_MOT_ROW_MIN 8           /* unmasked samples a sensor row needs for its own common change */
#define DPV_MOT_CELL_MIN 30         /* unmasked samples (of 100) a cell needs to count */
#define DPV_MOT_CLIP_LO 6           /* the noise quartile uses samples from 6 ...  */
#define DPV_MOT_CLIP_HI 249         /* ... to 249 only (clipped black and saturated samples carry no noise) */
#define DPV_MOT_MAX_GAP_MS 250u     /* stored samples older than this (a stall, frames dropped while paused): no valid level */
#define DPV_MOT_MASK_HOLD_MS 3000u  /* driver mask kept this long after the last tracker ROI */
#define DPV_MOT_NEED_BOX 1          /* no valid level while the driver is not located (no ROI yet, hold ran out) */
#define DPV_MOT_HEAD_HW 1.5f        /* head part: +-1.5 ROI half-extents (+-0.75 ROI width) ... */
#define DPV_MOT_HEAD_TOP 1.2f       /* ... from 1.2 half-extents above the ROI centre to its bottom edge */
#define DPV_MOT_BODY_HW 2.5f        /* body part: +-2.5 half-extents (+-1.25 ROI width) from the ROI's bottom edge down to the bottom */

/* Face clipping gate (dpv_clip.h; docs/CLIP_BENCH.md, "Thresholds"). Overhang = the share of the face's landmark box past
 * the frame edge, in box widths (left / right) or heights (top / bottom). Past an output's cut-off on any side that output is
 * not produced on the frame: gaze (no eye network, no gaze stage, eyes not readable), lids (no lid / r_drowsy), head pose
 * (no head_R / head pitch, only with DPV_CLIP_HEAD_GATE). The cut-offs are the benchmark's last overhang bins whose p90 error
 * stays within the pipeline's own noise + 2 deg (gaze, head) or + 0.02 EAR (lids), on the host twin (tracking, IOD 60). */
#ifndef DPV_CLIP_GATE
#if defined(DPV_CONSOLE) && DPV_CONSOLE && defined(__arm__)
#define DPV_CLIP_GATE 0                 /* console builds on the WE2: compiled out (the F4 console twin overflowed ITCM by
                                         * 2136 bytes with it); -DDPV_CLIP_GATE=1 puts it back where ITCM allows */
#else
#define DPV_CLIP_GATE 1                 /* 0: no gate, compiled out (every output on every face frame) */
#endif
#endif
#define DPV_CLIP_GAZE_LR 0.06f          /* gaze: left / right ... */
#define DPV_CLIP_GAZE_TOP 0.25f         /* ... top (forehead first: only the brows end it) ... */
#define DPV_CLIP_GAZE_BOTTOM 0.35f      /* ... bottom (chin and mouth carry little gaze) */
#define DPV_CLIP_HEAD_LR 0.125f         /* head pose: left / right, top, bottom */
#define DPV_CLIP_HEAD_TOP 0.25f
#define DPV_CLIP_HEAD_BOTTOM 0.30f
#define DPV_CLIP_LID_LR 0.06f           /* lids: left / right, top, bottom */
#define DPV_CLIP_LID_TOP 0.25f
#define DPV_CLIP_LID_BOTTOM 0.50f
#define DPV_CLIP_HYST 0.02f             /* a gated output comes back when every side is 0.02 below its cut-off (frame jitter
                                         * of the overhang: p90 0.014) */
#define DPV_CLIP_SHRINK 0.85f           /* mesh collapse: sqrt(w h) below 0.85 x the held size gates gaze (81 % of collapse
                                         * frames caught, 0.6 % of unclipped frames; unclipped ratio p1 0.885) ... */
#define DPV_CLIP_SHRINK_EXIT 0.87f      /* ... until it is back at 0.87 */
#define DPV_CLIP_SHRINK_EDGE 0.10f      /* the shrink check runs only with the box within 0.10 box sizes of an edge */
#define DPV_CLIP_HOLD_OVH 0.02f         /* held size: frames with every side <= 0.02 (the "none" band of the re-aim severity) */
#define DPV_CLIP_HOLD_EW 0.125f         /* exponential mean, weight 1/8 per frame (about 0.6 s at 13.6 fps) */
#define DPV_CLIP_HOLD_MIN 3             /* clean frames of the track before the shrink check is armed */
#ifndef DPV_CLIP_HEAD_GATE
#define DPV_CLIP_HEAD_GATE 0            /* 1: clear head_R / head pitch past the head cut-off. Off: the XIAO engine reads a
                                         * face frame without gaze and head_R as a lost face (runtime level 'lost'), which
                                         * stops the aim watch from observing the clipped face it should report
                                         * (console 'x cgh 0|1') */
#endif

#endif /* DPV_CONFIG_H */
