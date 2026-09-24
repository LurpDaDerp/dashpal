/* The USB console's file and settings commands - the replacement for taking the microSD card out:
 * list / download / upload / delete files on the on-board flash file system and edit config.json by
 * setting name.  One JSON line per reply, so they interleave safely with the per-frame lines
 * (tools/dms_device.py drives them from a PC):
 *
 *   ls [dir]                          {"ls":"dms","entries":[{"name":"trip_0003","dir":1},{"name":"profile_0.bin","size":16400}],"total":..,"used":..}
 *   get <path> <offset> <length>      {"get":"dms/trip_0003/events.jsonl","off":0,"n":812,"size":812,"crc":"1c291ca3","b64":"..."}  (length <= 3072)
 *   put <path> <size> <crc32 hex>     {"put":"config.json","ready":1,"chunk":3072}      then
 *   pd <offset> <base64>              {"pd":0,"n":1234}                                  ... and
 *   pend                              {"put":"config.json","ok":1,"bytes":1234}         (checked, then written atomically)
 *   rm <path>                         {"rm":"dms/trip_0002","ok":1}
 *   config                            {"config":{...}}   (the file as stored; {} when there is none)
 *   set <key> <value>                 {"set":"vehicle.driver_side","value":"RHD","reboot":1}
 *   unset <key>                       {"unset":"vehicle.driver_side","removed":1,"reboot":1}
 *   defaults                          {"defaults":1,"reboot":1}   (config.json deleted)
 *   errors                            {"error":"...","cmd":"get"}
 *
 * Paths are relative to the storage root ([A-Za-z0-9._-] segments).  Portable C99 + POSIX + cJSON:
 * the device runs the file work on the storage writer task (env->run); the host test runs it
 * directly against a temporary directory. */
#ifndef CONSOLE_FS_H
#define CONSOLE_FS_H
#include <stddef.h>
#include <stdint.h>

#include "cJSON.h"
#include "config_edit.h"
#ifdef __cplusplus
extern "C" {
#endif

#define CONSOLE_FS_CHUNK 3072          /* the largest get / pd payload (4096 base64 characters) */
#define CONSOLE_FS_PUT_MAX (64 * 1024) /* the largest upload */
#define CONSOLE_FS_LINE_MAX 4352       /* the reader's line buffer must hold "pd <offset> <4096 characters>" */

typedef struct {
    const char *root;                                   /* absolute mount point, no trailing '/' */
    void *user;
    void (*out)(void *user, const char *line);          /* one reply line (no '\n') */
    /* run fn(arg) where the file system may be touched; 0 = it ran */
    int (*run)(void *user, void (*fn)(void *arg), void *arg);
    /* validate one setting: its canonical name -> canon, a reason -> err; 0 = accepted */
    int (*check)(void *user, const char *key, const cJSON *value, char *canon, size_t canon_cap, char *err, size_t err_cap);
    config_canon_fn canon;                              /* file key -> canonical name (unset / edits) */
    int (*space)(void *user, uint64_t *total, uint64_t *used);   /* 0 = ok */
    /* 1 when rel (relative to root) may not be removed (the current trip directory and its files) */
    int (*busy)(void *user, const char *rel);
    void *(*alloc)(size_t n);
    void (*release)(void *p);
} console_env_t;

/* Handle one input line (modified in place).  Returns 1 when it was a file / settings command
 * (a reply has been written), 0 when the line belongs to someone else. */
int console_fs_handle(const console_env_t *env, char *line);
/* The command names above as a JSON array body ("\"ls [dir]\",\"get ...\"") for help texts. */
const char *console_fs_commands_json(void);

#ifdef __cplusplus
}
#endif
#endif
