/* UART0 debug console (DPV_CONSOLE builds only, track L items 6 and 7). Never in the default build.
 *
 * Lines end in '\n' ('\r' ignored), at most DPV_CON_LINE_MAX characters. Replies are single lines.
 *
 *   help
 *   run                      start the camera and the pipeline when no XIAO has sent RUN (bench without the XIAO)
 *   fclk                     QSPI clock now: "fclk src=<s> div=<d> qspi_hz=<hz> spi_hz=<hz> changed=<0|1>"
 *   fclk bench               20 landmark Invokes at the clock now: "fclk bench n=20 med_us= min_us= max_us="
 *   fclk arm                 arms "fclk set" for 10 s (the guard: a stray line never changes the clock)
 *   fclk set <src> <div> [spi_hz]
 *                            armed, and no injection running: bench at the clock now, set the QSPI source clock and divider
 *                            (SCU), reopen the SPI master (spi_hz 0 or absent: the library's maximum for that source) and
 *                            XIP, print the new rate, re-hash the landmark model over XIP (a wrong read shows here) and,
 *                            when it matches, bench 20 Invokes. A mismatch restores the boot clock at once. No flash write
 *                            or erase anywhere; a reset gives the boot clock back.
 *   fclk restore             the clock the board booted with
 *   fl <off> <hex> <crc32>   injected face: <hex> (2 to 2048 hex digits) stored at byte <off> of the Y buffer after its CRC-32
 *                            (zlib, 8 hex digits) checks: "fl ok <off>" or "fl err <off> <why>"
 *   fsum                     "fsum crc=<crc32 of the whole Y buffer>"
 *   fstill <feeds> <max> <fx> <fy> <cx> <cy> <k1> <k2>
 *                            one still, as the host device path does it (tools/gaze_eval/devpath.py): tracker reset,
 *                            orientation 0, the lens (six float32 as 8-digit hex bits), roll correction and locked search
 *                            off, gaze on every frame; the injected frame replaces the next camera frames, <feeds> of them,
 *                            up to <max> while no face is found; then the result lines (inj ...) and the settings back
 *   frun <seconds>           the injected frame replaces every camera frame for that long (0 stops): timing runs; at the end
 *                            "frun off", then the per-frame histograms (dpv_pipe.h dpv_run_hist_t): "fh <name> n=<frames>
 *                            p50=<us> p95=<us> max=<us> bin=<us> ovf=<frames at or above the ceiling> ceil=<us>" and "fh <name> b <bin>:<count>,..." (nonzero bins, 64 a
 *                            line) for per (the frame period) and each stage, then "fh end"
 *   fdump                    after an injected still: the landmark model's input tensor (the crop the Invoke read) and its raw
 *                            outputs, as "inj ti <off> <hex> <crc32>" lines of 1024 bytes after an "inj ti src=<tensor|stage|none>
 *                            bytes=<n> crc=<crc32> sd=<lmk_in stage crc>" header (src: the buffer whose CRC equals the stage CRC
 *                            the Invoke saw), then per output "inj to <k> bytes=<n> crc=<crc32>" and its chunks, then
 *                            "inj tdump end"; "fdump err busy" while a still or a run is on
 *   fdbg <0|1>               stage CRCs on injected frames: after each one an "inj sd" line, per stage <name>=<crc32>/<bytes>/
 *                            <calls> (dpv_stagedbg.h); the host twin computes the same (tools/hw/inject_face.py stages)
 *   cam                      sensor state: "cam vts= hts= aec60=<raw>/<lines> aec50= night= expo=<raw>/<lines>/<us> gain=<x16>
 *                            luma= frames= changed=" (OV5647: exposure and the AEC maxima in 1/16 line, the Linux ov5647
 *                            driver's unit; line time DPV_CAM_LINE_NS, measured; luma = the last frame's scene mean)
 *   cam vts <lines>          one change: frame length (984..1968; 984 = 32 fps, 1968 = the boot value, 16 fps)
 *   cam aec <lines>          one change: AEC maximum exposure, 60 and 50 Hz, in lines (4..vts-4; written x16)
 *   cam night <0|1>          one change: AEC night mode (0x3A00 bit 2, frame extension)
 *   cam restore              the values the board booted with
 *   Camera twin (DPV_TWIN_CAM builds only; tools/hw/twin_rec.py is the host side):
 *   snap y [x y w h]         the next camera frame is not processed: its Y plane (or that region, default the whole 640 x 480)
 *                            as "snap y mode=<m> x= y= w= h= frame=<id> t_ms=<ms>", then "inj sy <off> <hex> <crc32>" lines of
 *                            1024 bytes (raster order of the region), then "snap end bytes=<n> crc=<crc32 of all>"; then
 *                            the camera goes on. "snap err busy" while a still, a run or lrun is on
 *   snap raw [x y w h]       the same for the raw INP output (8 bits per pixel, no binning, Bayer as the sensor sends it):
 *                            the region (even x y w h, w * h <= 460800) of the mode's sensor output (Mode 1 640 x 480, Mode 2
 *                            1280 x 960; default 640 x 480 at the centre), tag "sr"; the datapath is set up for that one
 *                            frame and put back
 *   cam lock | cam unlock    0x3503 = 0x03 (exposure and gain manual: held at their values now) | 0x00 (AEC / AGC on)
 *   cam mode <1|2>           sensor mode: 1 = the product's 640 x 480 table; 2 = 1280 x 960 (2 x 2 binned) + INP 4-to-2
 *                            binning to the same 640 x 480 pipeline. Restarts the camera; 'cam restore' then means the new
 *                            mode's table values. frame_us / expo_us in the state line use Mode 1's line time
 *   cam reg <addr> [<value>] one sensor register, numbers in hex with or without 0x (address 0..ffff, value 0..ff): read it,
 *                            or write the value and read it back; either way one line "cam reg 0x<addr 4 digits> 0x<value read
 *                            2 digits>" (a read-only bit shows as a differing value, not an error). "cam err usage reg <addr>
 *                            [<value>]", "cam err write", "cam err read"; a write gives "cam err busy" while a still, a run or
 *                            lrun is on. No state line, no undo: 'cam restore' does not put it back ('cam mode' rewrites the
 *                            mode's table, a reset boots it)
 *   lrun <s> [k]             per processed camera frame one line, for <s> seconds (0 stops; k = landmarks on every k-th row,
 *                            default 1): "lr <row> <frame> <t_ms> <per_us> <flags> <why> <e1_eye_ok> g=<3> ypr=<3> iod=<1>
 *                            lid=<2> pres=<1> [lm=<base64 of 478 x 2 int16, pixels x 16>] c=<crc32 of the text before ' c='>"
 *                            (floats as 8-digit hex bits); "lrun on s= k= w=640 h=480 lm_scale=16 lens=<6>" first, "lrun off
 *                            rows=<n>" last
 *   x                        experiment switches, state line "x trk=<0|1> roi=<0|1> trk_ms=<ms> redet=<periodic>/<conf>/<size>/<pos>/
 *                            <drift>/<lost> tf=<tracked frames> dr=<detector runs> ..." (build-dependent keys after these)
 *   x <key> <int>            set one: trk 0|1 (tracker-only front end, F1: no detector while the mesh tracks), trk_ms <ms>
 *                            (its periodic detector check, 0 = none), roi 0|1 (tracking ROI: MediaPipe's landmark box or the
 *                            detector-equivalent box, build constants DPV_TRACK_DEQ0-3), gz 0|1 (gaze: graphs or the C head,
 *                            DPV_GAZE_CHEAD builds), fs 0|1 (frame released after / before the landmark Invoke; frame outside
 *                            the arena only), fit 0|1 (rigid mesh fit on every face frame, default 1; the state line's
 *                            fit=<on>:<mean>/<max>/<n> us is its time, reset by 'x fit'), hr 0|1 (C head's rotation from
 *                            the mesh fit's R_fit instead of head_R), relief <500..1500> (mesh fit's relief scale in
 *                            thousandths, 1000 = off), gzr 0|1 (gaze rate AUTO / every face frame), cg 0|1 (face clipping gate,
 *                            dpv_clip.h; builds with DPV_CLIP_GATE 1 only, off in WE2 console builds by default), cgh 0|1 (its head gate; default DPV_CLIP_HEAD_GATE); the
 *                            state line's cg= cgh= clip=<judged>/<gaze>/<lid>/<head past cut-off>/<shrink>/<iris> are the
 *                            gate's switches and frame counts since boot; nothing is kept: a reset boots the build's defaults
 *                            Every change reads the registers back and prints the state line; a readback that differs
 *                            restores the boot values at once. Nothing is kept: a reset boots the good configuration.
 */
#ifndef DPV_CONSOLE_H
#define DPV_CONSOLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DPV_CON_LINE_MAX 2200u
#define DPV_CON_ARM_MS 10000u
#define DPV_CAM_SETTLE_MS 3000u
#define DPV_CAM_LINE_NS 31749u   /* OV5647 line time at the boot HTS: 62482 us / 1968 lines = 31241 us / 984 (L0 probe) */

typedef struct {
    void *ctx;
    void (*print)(void *ctx, const char *line);
    uint32_t (*now_ms)(void *ctx);
    uint8_t *buf;          /* injected Y plane (640 x 480) */
    uint32_t buf_bytes;
    /* hardware (NULL: the command answers "unavailable") */
    int (*fclk_get)(void *ctx, uint32_t *src, uint32_t *div, uint32_t *qspi_hz, uint32_t *spi_hz);
    int (*fclk_set)(void *ctx, uint32_t src, uint32_t div, uint32_t spi_hz);   /* 0 on success */
    int (*fclk_restore)(void *ctx);
    int (*model_ok)(void *ctx);   /* 1: the landmark model's SHA-256 over XIP matches the build's */
    int (*bench)(void *ctx, int n, uint32_t *med_us, uint32_t *min_us, uint32_t *max_us);   /* 0 on success */
    int (*run)(void *ctx);
    /* injection */
    void (*still_begin)(void *ctx, const float lens[6]);
    void (*still_end)(void *ctx, int frames, int face_at);   /* prints the result and restores the settings */
    /* camera sensor (NULL: "cam unavailable") */
    int (*cam_rd)(void *ctx, uint16_t reg, uint8_t *v);   /* 0 on success */
    int (*cam_wr)(void *ctx, uint16_t reg, uint8_t v);
    void (*cam_stats)(void *ctx, uint32_t *luma, uint32_t *frames);
    void (*sd_on)(void *ctx, int on);   /* stage CRCs (NULL: "fdbg unavailable") */
    void (*tdump)(void *ctx);           /* fdump: the last landmark input and raw outputs (NULL: "fdump unavailable") */
    void (*run_hist)(void *ctx, int on); /* frun: 1 at the start (histograms cleared and on), 0 at the end (printed); NULL: none */
    /* run-time experiment switches (x): key NULL = state line only; returns 0 when the key and value were taken. The state
     * line ("x trk=<0|1> trk_ms=<ms> ...") is written to out either way. NULL: "x unavailable" */
    int (*xset)(void *ctx, const char *key, int32_t val, char *out, int cap);
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    /* camera twin (DPV_TWIN_CAM builds): queue one snap of the next camera frame (raw 0: its Y plane; 1: raw INP output);
     * switch the sensor mode (1 | 2); start / stop the per-frame output stream (landmarks on every k-th row). 0 = taken. */
    int (*snap)(void *ctx, int raw, int x, int y, int w, int h);
    int (*cam_mode)(void *ctx, int mode);
    void (*lrun)(void *ctx, int on, int k);
#endif
} dpv_console_env_t;

typedef struct {
    dpv_console_env_t env;
    char line[DPV_CON_LINE_MAX + 1];
    uint32_t len;
    uint8_t overflow;
    uint32_t armed_until_ms;
    uint8_t armed;
    uint8_t clock_changed;
    /* injection */
    uint8_t still_on, run_on;
    int still_feeds, still_max, still_n, still_face_at;
    uint32_t run_until_ms;
    uint32_t loads_ok, loads_bad;
    /* camera switches */
    uint8_t cam_saved, cam_changed;   /* changed: bit 0 vts, 1 aec, 2 night */
    uint8_t cam_boot[7];              /* 0x380E/F, 0x3A02/03, 0x3A14/15, 0x3A00 as booted */
    uint8_t cam_report;               /* a "cam settled" line is due at cam_report_ms (frames under the new setting) */
    uint32_t cam_report_ms;
#if defined(DPV_TWIN_CAM) && DPV_TWIN_CAM
    uint8_t cam_mode;                 /* 1 (boot) or 2 */
    uint8_t lrun_on;
    uint32_t lrun_until_ms;
#endif
} dpv_console_t;

void dpv_console_init(dpv_console_t *c, const dpv_console_env_t *env);
/* feed received bytes (main loop, from the receive ring); complete lines run at once */
void dpv_console_feed(dpv_console_t *c, const uint8_t *p, uint32_t n);
void dpv_console_line(dpv_console_t *c, const char *line);
/* main loop: prints the "cam settled" state line DPV_CAM_SETTLE_MS after boot and after every camera switch */
void dpv_console_poll(dpv_console_t *c);
/* 1 when the next camera frame must be replaced by the injected one */
int dpv_console_inject(dpv_console_t *c);
/* after a frame that was injected: face = the frame had DP_FF_FACE */
void dpv_console_after_frame(dpv_console_t *c, int face);

uint32_t dpv_crc32(uint32_t crc, const uint8_t *p, uint32_t n);   /* zlib CRC-32 (crc 0 to start) */

#ifdef __cplusplus
}
#endif
#endif /* DPV_CONSOLE_H */
