/* USB-Serial-JTAG console: JSON status lines out, text commands in. */
#ifndef SERIAL_IO_H
#define SERIAL_IO_H
#include "dms_monitor.h"
#include "pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { CMD_NONE = 0, CMD_RESET, CMD_CALIB, CMD_ACK, CMD_STATS, CMD_SPEED } serial_cmd_t;
int serial_io_init(void);
/* Non-blocking: the next pending command (CMD_NONE when there is none); *value = the speed for CMD_SPEED. */
serial_cmd_t serial_io_poll(float *value);
/* One compact JSON line per frame. */
void serial_io_print_frame(const dms_output_t *out, const pipeline_result_t *pipe, float gaze_ms, float rules_ms, int gaze_ran);
void serial_io_print_event(const dms_event_t *e);
void serial_io_print_stats(void);
#ifdef __cplusplus
}
#endif
#endif
