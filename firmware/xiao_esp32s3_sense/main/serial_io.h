/* USB-Serial-JTAG console of the XIAO (bench use: in the car the 5 V adapter feeds the vision board). Text commands in, one
 * JSON line per event and per answer out:
 *   engine / device: "status", "stats", "reset", "calib", "tag", "mute" / "unmute", "test", "sleep", "beep", "reboot", "log" (replay
 *   the retained ESP_LOG lines since power-up, status_log.h);
 *   the file / settings commands of console_fs.h (ls, get, put, rm, config, set, unset, defaults);
 *   "ble [pair|unpair|on|off|selftest]" (the Bluetooth link: status, pairing window, forget every phone, device.ble, the
 *   cryptography self-test);
 *   "we2 [health|reset|orient <0-3|auto>|view test [on|off]]" (the vision board link: its HELLO, HEALTH and link counters,
 *   a RESETN pulse, the stored mount orientation, an aiming-picture test that counts pictures and never sends or keeps them).
 * The console task serves everything except the engine commands, so it works while the engine task is busy. */
#ifndef SERIAL_IO_H
#define SERIAL_IO_H

#include <stdbool.h>
#include <stddef.h>

#include "dms_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CMD_NONE = 0,
    CMD_RESET,      /* "reset": a new trip (everything cleared: a fresh calibration) */
    CMD_CALIB,      /* "calib": recalibrate (= app COMMAND 2) */
    CMD_TAG,        /* "tag": the last alert was wrong (= button short press) */
    CMD_STATS,      /* "stats": memory, flash storage, buzzer, temperatures, Bluetooth */
    CMD_MUTE,       /* "mute" / "unmute": shadow mode (alerts computed and logged; buzzer silent) */
    CMD_UNMUTE,
    CMD_SLEEP,      /* "sleep [seconds]": end the trip, vision board paused, deep-sleep now (the buttons wake it; with
                     * seconds, 1..SERIAL_SLEEP_MAX_S, a timer also wakes it after that long: serial_io_take_sleep_s) */
    CMD_STATUS,     /* "status": the STATUS the phone gets, the engine and the link in one line */
    CMD_TEST,       /* "test": test mode on, as the button's five presses (until the dashcam is turned off) */
} serial_cmd_t;

#define SERIAL_SLEEP_MAX_S 3600

int serial_io_init(void);
/* The timer wake asked by the last "sleep <seconds>" (0 for a bare "sleep"); cleared by the call. */
uint32_t serial_io_take_sleep_s(void);
/* the boot line: {"ready":1,"storage":1,"trip":7,"commands":[...]} */
void serial_io_print_ready(int storage_ok, int trip);
/* Non-blocking: the next pending engine command (CMD_NONE when none). */
serial_cmd_t serial_io_poll(void);
/* Queue an engine command as if typed on the console (the Bluetooth link's COMMAND 2 recalibrate): served by the engine
 * task in order with the console's. Non-blocking; 0, or -1 when the queue is full. */
int serial_io_inject(serial_cmd_t cmd);
void serial_io_print_event(const dms_event_t *e);

/* Per-frame debug output ("dbg frames on|off|every <N>", off at every boot): 0 = off, else one line every N FRAMEs, at most
 * one line per SERIAL_FDBG_MIN_MS. The engine task asks serial_io_frame_dbg_due() per FRAME and writes its line with
 * serial_io_write_raw: never blocking (a full USB buffer or no host: the line is dropped and counted). */
#define SERIAL_FDBG_MIN_MS 50
bool serial_io_frame_dbg_due(void);
void serial_io_write_raw(const char *buf, size_t n);

#ifdef __cplusplus
}
#endif
#endif
