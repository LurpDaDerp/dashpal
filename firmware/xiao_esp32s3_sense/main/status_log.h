/* Human-readable diagnostics on the USB console.
 *
 * - Every ESP_LOG line is also kept in RAM: the first APP_LOG_BOOT_BYTES of the boot and the most
 *   recent APP_LOG_RING_BYTES after it.  The console command "log" replays them, so what the board
 *   printed before a terminal was opened (the whole boot, over USB) is not lost.
 * - The boot is logged as numbered steps; a step that fails halts the firmware with the LED in its
 *   error pattern and the reason repeated every APP_HALT_REPEAT_S (the console keeps working).
 * - The pipeline names the stage it is in; a watchdog task on core 0 reports a boot step or a
 *   pipeline stage that is still running after APP_STALL_REPORT_S, and again every period after.
 *
 * The periodic status line and the state-change lines are printed by the pipeline loop (main.cpp). */
#ifndef STATUS_LOG_H
#define STATUS_LOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* First thing in app_main: installs the log hook and starts the watchdog task. */
void status_log_init(void);

/* "boot n/total: what ..." now, "boot n/total: ok (X ms)" at the next step or at boot_done. */
void status_log_boot_step(int n, int total, const char *what);
void status_log_boot_done(void);
/* Boot failed: LED error pattern, the reason logged now and every APP_HALT_REPEAT_S.  Never returns
 * (the calling task parks in the repeat loop; the console task keeps serving commands). */
void status_log_halt(const char *reason) __attribute__((noreturn));
/* Called every 100 ms while halted (main.cpp: the button, so a halted dashcam can still be turned off). */
void status_log_set_halt_poll(void (*poll)(void));

/* The pipeline stage now running (a static string; NULL = between frames). */
void status_log_stage(const char *stage);
/* A frame finished (the watchdog's "last frame" reference). */
void status_log_frame_done(uint32_t frame_index);

/* "log" command: print the retained log between {"log_begin":…} and {"log_end":…} lines. */
void status_log_dump(void);

#ifdef __cplusplus
}
#endif
#endif
