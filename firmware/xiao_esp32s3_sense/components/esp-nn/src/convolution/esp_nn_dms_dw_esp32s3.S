// DMS patch: one output row of a 3 x 3 depthwise int8 convolution for ESP32-S3 (channel multiplier 1,
// 16 n channels, stride s), from three padded input rows prepared by the C driver (esp_nn_dms_esp32s3.c).
//
// For each group of 16 channels and each batch of up to 4 output positions:
//   1. the 9 taps of each position: ee.vmulas.s8.qacc, 16 channels in the QACC lanes (int8 x int8 into
//      20-bit lanes: 9 products of at most 2^14 never overflow), and the QACC is stored (a 64-byte record:
//      lanes 0-7 in bytes 0-19, lanes 8-15 in bytes 32-51, 20 bits a lane);
//   2. channel by channel, the channel's constants in registers, the batch's positions:
//        v   = lane + corr                corr = bias + input_offset * sum(w): the same integer as esp-nn's
//                                         sum((x + input_offset) * w) + bias, padding included (it holds
//                                         -input_offset, as esp-nn's padded copy does)
//        r   = (v * M + 2^30) >> 31       2 hi + ((lo >> 30) + 1) >> 1
//        o   = (r + h' + (r < 0 ? emask : 0)) >> e   h' = 2^(e-1) [e > 0] + out_offset 2^e, emask = -1 [e > 0]
//        out = clamps(o, 7)               (act_min -128, act_max 127: the driver checks)
//      esp-nn's requantization (esp_nn_multiply_by_quantized_mult_ver1, TFLite's) bit for bit for a shift <= 0.
//
// a2: const dms_dw_args_t *  {row0, row1, row2, w, qp, out, OW, C, stride, buf}
//   row*: the padded rows, at output x 0 / channel 0; w: 9 x C, tap-major, 16-byte aligned (a copy);
//   qp: per channel 8 words {corr, M, e, h', emask, -, -, -}; buf: 256 bytes, 16-byte aligned

    .set A_R0, 0
    .set A_R1, 4
    .set A_R2, 8
    .set A_W, 12
    .set A_QP, 16
    .set A_OUT, 20
    .set A_OW, 24
    .set A_C, 28
    .set A_S, 32
    .set A_BUF, 36

    // locals
    .set L_ARGS, 0
    .set L_G, 4            // the group's channel offset (16 g)
    .set L_XB, 8           // the batch's first output x
    .set L_N, 12           // the batch's positions (1-4)

    .text
    .literal_position

// phase 2, one channel (lane K of the group): a3 = the group's qp, a4 = buf, a5 = the batch's first
// output at the group's channel 0, a6 = n, a7 = C
.macro DW_LANE K
    l32i    a8, a3, 32 * \K + 0         // corr
    l32i    a9, a3, 32 * \K + 4         // M
    l32i    a10, a3, 32 * \K + 8        // e
    ssr     a10
    l32i    a10, a3, 32 * \K + 12       // h'
    l32i    a11, a3, 32 * \K + 16       // emask
    .if \K < 8
    addi    a12, a4, (5 * \K) / 2
    .else
    addi    a12, a4, 32 + (5 * (\K - 8)) / 2
    .endif
    addi    a13, a5, \K
    loopgtz a6, .Llane_end_\@
    l32i    a14, a12, 0                 // the lane's 20 bits (unaligned load)
    addi    a12, a12, 64
    .if (\K & 1)
    srai    a14, a14, 4
    .endif
    sext    a14, a14, 19
    add     a14, a14, a8
    mull    a15, a14, a9
    mulsh   a14, a14, a9
    extui   a15, a15, 30, 2
    addi    a15, a15, 1
    srli    a15, a15, 1
    addx2   a14, a14, a15
    srai    a15, a14, 31
    and     a15, a15, a11
    add     a14, a14, a15
    add     a14, a14, a10
    sra     a14, a14
    clamps  a14, a14, 7
    s8i     a14, a13, 0
    add     a13, a13, a7
.Llane_end_\@:
.endm

    .align  4
    .global esp_nn_dms_dw3x3_row_esp32s3
    .type   esp_nn_dms_dw3x3_row_esp32s3, @function
esp_nn_dms_dw3x3_row_esp32s3:
    entry   a1, 48
    s32i    a2, a1, L_ARGS
    movi    a3, 0
    s32i    a3, a1, L_G
.Lgroup:
    movi    a3, 0
    s32i    a3, a1, L_XB
.Lbatch:
    l32i    a2, a1, L_ARGS
    l32i    a3, a1, L_XB
    l32i    a4, a2, A_OW
    sub     a4, a4, a3                  // positions left
    movi    a5, 4
    min     a4, a4, a5
    s32i    a4, a1, L_N
    // phase 1: the batch's positions -> buf records
    l32i    a7, a2, A_C                 // tap step (one input position, one weight tap)
    l32i    a8, a2, A_S
    mull    a8, a8, a7                  // output position step in the input rows
    mull    a9, a3, a8                  // the batch's first position
    l32i    a10, a1, L_G
    add     a9, a9, a10
    l32i    a3, a2, A_R0
    add     a3, a3, a9
    l32i    a5, a2, A_R2
    add     a5, a5, a9
    l32i    a6, a2, A_W
    add     a6, a6, a10
    l32i    a15, a2, A_R1
    add     a15, a15, a9
    l32i    a9, a2, A_BUF
    loopgtz a4, .Lp1_end
    mov     a10, a3
    mov     a11, a15
    mov     a12, a5
    mov     a13, a6
    ee.zero.qacc
    ee.vld.128.xp   q0, a10, a7         // row 0, x + 0
    ee.vld.128.xp   q1, a13, a7         // tap 0
    ee.vld.128.xp   q2, a10, a7         // row 0, x + 1
    ee.vld.128.xp   q3, a13, a7         // tap 1
    ee.vmulas.s8.qacc.ld.xp q4, a10, a7, q0, q1     // tap 0; row 0, x + 2
    ee.vld.128.xp   q5, a13, a7         // tap 2
    ee.vmulas.s8.qacc.ld.xp q0, a11, a7, q2, q3     // tap 1; row 1, x + 0
    ee.vld.128.xp   q1, a13, a7         // tap 3
    ee.vmulas.s8.qacc.ld.xp q2, a11, a7, q4, q5     // tap 2; row 1, x + 1
    ee.vld.128.xp   q3, a13, a7         // tap 4
    ee.vmulas.s8.qacc.ld.xp q4, a11, a7, q0, q1     // tap 3; row 1, x + 2
    ee.vld.128.xp   q5, a13, a7         // tap 5
    ee.vmulas.s8.qacc.ld.xp q0, a12, a7, q2, q3     // tap 4; row 2, x + 0
    ee.vld.128.xp   q1, a13, a7         // tap 6
    ee.vmulas.s8.qacc.ld.xp q2, a12, a7, q4, q5     // tap 5; row 2, x + 1
    ee.vld.128.xp   q3, a13, a7         // tap 7
    ee.vmulas.s8.qacc.ld.xp q4, a12, a7, q0, q1     // tap 6; row 2, x + 2
    ee.vld.128.xp   q5, a13, a7         // tap 8
    ee.vmulas.s8.qacc       q2, q3      // tap 7
    ee.vmulas.s8.qacc       q4, q5      // tap 8
    add     a3, a3, a8
    add     a15, a15, a8
    add     a5, a5, a8
    ee.st.qacc_l.l.128.ip   a9, 16
    ee.st.qacc_l.h.32.ip    a9, 16
    ee.st.qacc_h.l.128.ip   a9, 16
    ee.st.qacc_h.h.32.ip    a9, 16
.Lp1_end:
    // phase 2: channel by channel
    l32i    a3, a2, A_QP
    l32i    a10, a1, L_G
    slli    a11, a10, 5                 // 32 bytes of constants a channel
    add     a3, a3, a11
    l32i    a4, a2, A_BUF
    l32i    a7, a2, A_C
    l32i    a5, a2, A_OUT
    l32i    a11, a1, L_XB
    mull    a11, a11, a7
    add     a5, a5, a11
    add     a5, a5, a10
    l32i    a6, a1, L_N
    DW_LANE 0
    DW_LANE 1
    DW_LANE 2
    DW_LANE 3
    DW_LANE 4
    DW_LANE 5
    DW_LANE 6
    DW_LANE 7
    DW_LANE 8
    DW_LANE 9
    DW_LANE 10
    DW_LANE 11
    DW_LANE 12
    DW_LANE 13
    DW_LANE 14
    DW_LANE 15
    // next batch
    l32i    a2, a1, L_ARGS
    l32i    a3, a1, L_XB
    l32i    a4, a1, L_N
    add     a3, a3, a4
    s32i    a3, a1, L_XB
    l32i    a4, a2, A_OW
    blt     a3, a4, .Lbatch
    // next group
    l32i    a3, a1, L_G
    addi    a3, a3, 16
    s32i    a3, a1, L_G
    l32i    a4, a2, A_C
    blt     a3, a4, .Lgroup
    retw.n
    .size   esp_nn_dms_dw3x3_row_esp32s3, . - esp_nn_dms_dw3x3_row_esp32s3
