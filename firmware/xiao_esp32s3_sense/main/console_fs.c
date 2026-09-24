/* USB console file and settings commands (see console_fs.h). */
#include "console_fs.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fs_proto.h"

#define PATH_CAP 192
#define LS_CAP (12 * 1024)
#define CONFIG_CAP (32 * 1024)
#define CONFIG_NAME "config.json"

/* ---- small helpers ------------------------------------------------------------------------- */

static void reply(const console_env_t *env, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void reply(const console_env_t *env, const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    env->out(env->user, buf);
}

/* a user-supplied token made safe inside a JSON string (quotes, backslashes, control characters) */
static const char *clean(const char *s, char *buf, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; s && s[i] && j + 1 < cap && i < 80; ++i) {
        char c = s[i];
        buf[j++] = (c == '"' || c == '\\' || (unsigned char)c < 32) ? '?' : c;
    }
    buf[j] = 0;
    return buf;
}

static void fail(const console_env_t *env, const char *cmd, const char *why)
{
    char c[96];
    reply(env, "{\"error\":\"%s\",\"cmd\":\"%s\"}", why, clean(cmd, c, sizeof c));
}

static const char *rel_of(const char *p) { return *p == '/' ? p + 1 : p; }

static int abs_path(const console_env_t *env, const char *rel, char *out, size_t cap)
{
    rel = rel_of(rel);
    int n = *rel ? snprintf(out, cap, "%s/%s", env->root, rel) : snprintf(out, cap, "%s", env->root);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int write_all(int fd, const uint8_t *p, size_t n)
{
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

/* mkdir -p of the directories above abs (which starts with env->root) */
static void make_parents(const console_env_t *env, const char *abs)
{
    char tmp[PATH_CAP];
    snprintf(tmp, sizeof tmp, "%s", abs);
    for (char *p = tmp + strlen(env->root) + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0775);
        *p = '/';
    }
}

/* write tmp, fsync, rename over the target (atomic on LittleFS and POSIX) */
static int write_atomic(const console_env_t *env, const char *abs, const void *data, size_t n)
{
    char tmp[PATH_CAP + 4];
    snprintf(tmp, sizeof tmp, "%s.tmp", abs);
    make_parents(env, abs);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0664);
    int ok = fd >= 0 && write_all(fd, (const uint8_t *)data, n) == 0 && fsync(fd) == 0;
    if (fd >= 0) close(fd);
    if (ok) ok = rename(tmp, abs) == 0;
    if (!ok) unlink(tmp);
    return ok ? 0 : -1;
}

/* ---- ls ------------------------------------------------------------------------------------ */

typedef struct {
    const console_env_t *env;
    char abs[PATH_CAP];
    char *buf;
    size_t n;
    int rc;          /* 0 ok, -1 not a directory */
    int truncated;
    uint64_t total, used;
    int have_space;
} ls_job_t;

static void ls_job(void *arg)
{
    ls_job_t *j = (ls_job_t *)arg;
    DIR *d = opendir(j->abs);
    if (!d) { j->rc = -1; return; }
    struct dirent *e;
    int first = 1;
    char child[PATH_CAP + 64];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char name[80];
        clean(e->d_name, name, sizeof name);
        if (snprintf(child, sizeof child, "%s/%s", j->abs, e->d_name) >= (int)sizeof child) continue;
        struct stat st;
        int is_dir = e->d_type == DT_DIR;
        long long size = 0;
        if (stat(child, &st) == 0) { is_dir = S_ISDIR(st.st_mode); size = (long long)st.st_size; }
        char item[160];
        int w = is_dir ? snprintf(item, sizeof item, "%s{\"name\":\"%s\",\"dir\":1}", first ? "" : ",", name)
                       : snprintf(item, sizeof item, "%s{\"name\":\"%s\",\"size\":%lld}", first ? "" : ",", name, size);
        if (w < 0 || j->n + (size_t)w + 256 >= LS_CAP) { j->truncated = 1; break; }
        memcpy(j->buf + j->n, item, (size_t)w);
        j->n += (size_t)w;
        first = 0;
    }
    closedir(d);
    j->have_space = j->env->space && j->env->space(j->env->user, &j->total, &j->used) == 0;
    j->rc = 0;
}

static void cmd_ls(const console_env_t *env, const char *rel)
{
    char c[128];
    if (!fsp_path_ok(rel)) { fail(env, "ls", "bad path"); return; }
    ls_job_t *j = (ls_job_t *)env->alloc(sizeof(ls_job_t) + LS_CAP);
    if (!j) { fail(env, "ls", "out of memory"); return; }
    memset(j, 0, sizeof *j);
    j->env = env;
    j->buf = (char *)(j + 1);
    j->n = (size_t)snprintf(j->buf, LS_CAP, "{\"ls\":\"%s\",\"entries\":[", clean(rel_of(rel), c, sizeof c));
    if (abs_path(env, rel, j->abs, sizeof j->abs) != 0 || env->run(env->user, ls_job, j) != 0) fail(env, "ls", "storage busy or not mounted");
    else if (j->rc != 0) fail(env, "ls", "no such directory");
    else {
        j->n += (size_t)snprintf(j->buf + j->n, LS_CAP - j->n, "]%s", j->truncated ? ",\"truncated\":1" : "");
        if (j->have_space)
            j->n += (size_t)snprintf(j->buf + j->n, LS_CAP - j->n, ",\"total\":%llu,\"used\":%llu", (unsigned long long)j->total,
                                     (unsigned long long)j->used);
        snprintf(j->buf + j->n, LS_CAP - j->n, "}");
        env->out(env->user, j->buf);
    }
    env->release(j);
}

/* ---- get ----------------------------------------------------------------------------------- */

typedef struct {
    char abs[PATH_CAP];
    long off;
    size_t want, got;
    long long size;
    int rc;          /* 0 ok, -1 missing, -2 a directory, -3 read error */
    uint8_t data[CONSOLE_FS_CHUNK];
} get_job_t;

static void get_job(void *arg)
{
    get_job_t *j = (get_job_t *)arg;
    int fd = open(j->abs, O_RDONLY);
    if (fd < 0) { j->rc = -1; return; }
    struct stat st;
    if (fstat(fd, &st) != 0 || S_ISDIR(st.st_mode)) { close(fd); j->rc = -2; return; }
    j->size = (long long)st.st_size;
    j->got = 0;
    if (j->off < j->size && lseek(fd, j->off, SEEK_SET) == j->off) {
        while (j->got < j->want) {
            ssize_t r = read(fd, j->data + j->got, j->want - j->got);
            if (r < 0) { close(fd); j->rc = -3; return; }
            if (r == 0) break;
            j->got += (size_t)r;
        }
    }
    close(fd);
    j->rc = 0;
}

static void cmd_get(const console_env_t *env, const char *rel, const char *off_s, const char *len_s)
{
    if (!fsp_path_ok(rel) || !*rel_of(rel)) { fail(env, "get", "bad path"); return; }
    long off = off_s ? strtol(off_s, NULL, 10) : 0, len = len_s ? strtol(len_s, NULL, 10) : CONSOLE_FS_CHUNK;
    if (off < 0 || len < 0) { fail(env, "get", "bad offset or length"); return; }
    if (len > CONSOLE_FS_CHUNK) len = CONSOLE_FS_CHUNK;
    size_t line_cap = 4 * ((CONSOLE_FS_CHUNK + 2) / 3) + 256;
    get_job_t *j = (get_job_t *)env->alloc(sizeof(get_job_t) + line_cap);
    if (!j) { fail(env, "get", "out of memory"); return; }
    memset(j, 0, sizeof *j);
    char *line = (char *)(j + 1);
    j->off = off;
    j->want = (size_t)len;
    if (abs_path(env, rel, j->abs, sizeof j->abs) != 0 || env->run(env->user, get_job, j) != 0) fail(env, "get", "storage busy or not mounted");
    else if (j->rc == -1) fail(env, "get", "no such file");
    else if (j->rc == -2) fail(env, "get", "is a directory");
    else if (j->rc != 0) fail(env, "get", "read error");
    else {
        char c[128];
        int n = snprintf(line, line_cap, "{\"get\":\"%s\",\"off\":%ld,\"n\":%u,\"size\":%lld,\"crc\":\"%08x\",\"b64\":\"",
                         clean(rel_of(rel), c, sizeof c), off, (unsigned)j->got, j->size, (unsigned)fsp_crc32(0, j->data, j->got));
        n += (int)fsp_b64_encode(j->data, j->got, line + n);
        snprintf(line + n, line_cap - (size_t)n, "\"}");
        env->out(env->user, line);
    }
    env->release(j);
}

/* ---- put ----------------------------------------------------------------------------------- */

static struct {
    uint8_t *buf;
    size_t size, got;
    uint32_t crc;
    char rel[PATH_CAP];
    const console_env_t *env;
} s_put;

typedef struct { const console_env_t *env; char abs[PATH_CAP]; const uint8_t *data; size_t n; int rc; } put_job_t;

static void put_job(void *arg)
{
    put_job_t *j = (put_job_t *)arg;
    j->rc = write_atomic(j->env, j->abs, j->data, j->n);
}

static void put_reset(void)
{
    if (s_put.buf && s_put.env) s_put.env->release(s_put.buf);
    memset(&s_put, 0, sizeof s_put);
}

static void cmd_put(const console_env_t *env, const char *rel, const char *size_s, const char *crc_s)
{
    put_reset();
    long size = size_s ? strtol(size_s, NULL, 10) : -1;
    if (!fsp_path_ok(rel) || !*rel_of(rel)) { fail(env, "put", "bad path"); return; }
    if (size < 0 || size > CONSOLE_FS_PUT_MAX || !crc_s) { fail(env, "put", "usage: put <path> <size <= 65536> <crc32 hex>"); return; }
    if (env->busy && env->busy(env->user, rel)) { fail(env, "put", "in use (the current trip)"); return; }
    s_put.buf = (uint8_t *)env->alloc(size ? (size_t)size : 1);
    if (!s_put.buf) { fail(env, "put", "out of memory"); return; }
    s_put.env = env;
    s_put.size = (size_t)size;
    s_put.crc = (uint32_t)strtoul(crc_s, NULL, 16);
    snprintf(s_put.rel, sizeof s_put.rel, "%s", rel_of(rel));
    char c[128];
    reply(env, "{\"put\":\"%s\",\"ready\":1,\"chunk\":%d}", clean(s_put.rel, c, sizeof c), CONSOLE_FS_CHUNK);
}

static void cmd_pd(const console_env_t *env, const char *off_s, const char *b64)
{
    if (!s_put.buf) { fail(env, "pd", "no upload in progress"); return; }
    long off = off_s ? strtol(off_s, NULL, 10) : -1;
    if (off != (long)s_put.got || !b64) { fail(env, "pd", "unexpected offset"); return; }
    int n = fsp_b64_decode(b64, strlen(b64), s_put.buf + s_put.got, s_put.size - s_put.got);
    if (n < 0) { fail(env, "pd", "bad base64 or too much data"); return; }
    s_put.got += (size_t)n;
    reply(env, "{\"pd\":%ld,\"n\":%d}", off, n);
}

static void cmd_pend(const console_env_t *env)
{
    if (!s_put.env) { fail(env, "pend", "no upload in progress"); return; }
    char c[128];
    clean(s_put.rel, c, sizeof c);
    if (s_put.got != s_put.size) { fail(env, "pend", "incomplete upload"); put_reset(); return; }
    if (fsp_crc32(0, s_put.buf, s_put.size) != s_put.crc) { fail(env, "pend", "crc mismatch"); put_reset(); return; }
    put_job_t j = {env, "", s_put.buf, s_put.size, -1};
    if (abs_path(env, s_put.rel, j.abs, sizeof j.abs) != 0 || env->run(env->user, put_job, &j) != 0 || j.rc != 0) fail(env, "pend", "write failed");
    else reply(env, "{\"put\":\"%s\",\"ok\":1,\"bytes\":%u}", c, (unsigned)s_put.size);
    put_reset();
}

/* ---- rm ------------------------------------------------------------------------------------ */

typedef struct { char abs[PATH_CAP]; int rc; } rm_job_t;

static int remove_tree(const char *path, int depth)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    if (depth > 4) return -1;
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *e;
    char child[PATH_CAP + 64];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (snprintf(child, sizeof child, "%s/%s", path, e->d_name) >= (int)sizeof child) continue;
        remove_tree(child, depth + 1);
    }
    closedir(d);
    return rmdir(path);
}

static void rm_job(void *arg)
{
    rm_job_t *j = (rm_job_t *)arg;
    j->rc = remove_tree(j->abs, 0);
}

static void cmd_rm(const console_env_t *env, const char *rel)
{
    char c[128];
    if (!fsp_path_ok(rel) || !*rel_of(rel)) { fail(env, "rm", "bad path"); return; }
    rel = rel_of(rel);
    if (!strcmp(rel, "dms") || (env->busy && env->busy(env->user, rel))) { fail(env, "rm", "in use (the current trip)"); return; }
    rm_job_t j = {"", -1};
    if (abs_path(env, rel, j.abs, sizeof j.abs) != 0 || env->run(env->user, rm_job, &j) != 0) fail(env, "rm", "storage busy or not mounted");
    else if (j.rc != 0) fail(env, "rm", "no such file or not removable");
    else reply(env, "{\"rm\":\"%s\",\"ok\":1}", clean(rel, c, sizeof c));
}

/* ---- config.json --------------------------------------------------------------------------- */

typedef struct {
    const console_env_t *env;
    int op;                 /* 0 read, 1 set, 2 unset, 3 delete */
    char canon[128];
    cJSON *value;           /* set: owned by the job */
    int rc;                 /* 0 ok, -1 parse error in the stored file, -2 write error, -3 memory */
    int removed;
    char *text;             /* read: the compact JSON (env->alloc) */
} cfg_job_t;

static cJSON *read_config(const console_env_t *env, int *rc)
{
    char abs[PATH_CAP];
    abs_path(env, CONFIG_NAME, abs, sizeof abs);
    *rc = 0;
    FILE *f = fopen(abs, "rb");
    if (!f) return cJSON_CreateObject();
    char *buf = (char *)env->alloc(CONFIG_CAP + 1);
    if (!buf) { fclose(f); *rc = -3; return NULL; }
    size_t n = fread(buf, 1, CONFIG_CAP, f);
    fclose(f);
    buf[n] = 0;
    cJSON *root = cJSON_ParseWithLength(buf, n);
    env->release(buf);
    if (!root || !cJSON_IsObject(root)) { cJSON_Delete(root); *rc = -1; return NULL; }
    return root;
}

static void cfg_job(void *arg)
{
    cfg_job_t *j = (cfg_job_t *)arg;
    const console_env_t *env = j->env;
    char abs[PATH_CAP];
    abs_path(env, CONFIG_NAME, abs, sizeof abs);
    if (j->op == 3) {
        j->rc = (unlink(abs) == 0 || errno == ENOENT) ? 0 : -2;
        return;
    }
    cJSON *root = read_config(env, &j->rc);
    if (!root) { cJSON_Delete(j->value); j->value = NULL; return; }
    if (j->op == 0) {
        j->text = cJSON_PrintUnformatted(root);
        if (!j->text) j->rc = -3;
        cJSON_Delete(root);
        return;
    }
    if (j->op == 1) {
        cJSON *v = j->value;
        j->value = NULL;
        if (config_edit_set(root, j->canon, v, env->canon) != 0) { j->rc = -4; cJSON_Delete(root); return; }
    } else {
        j->removed = config_edit_unset(root, j->canon, env->canon);
    }
    char *text = cJSON_Print(root);   /* formatted: the file stays readable when downloaded */
    cJSON_Delete(root);
    if (!text) { j->rc = -3; return; }
    j->rc = write_atomic(env, abs, text, strlen(text)) == 0 ? 0 : -2;
    cJSON_free(text);
}

static const char *cfg_error(int rc)
{
    switch (rc) {
    case -1: return "stored config.json does not parse: fix it with push-config or reset it with defaults";
    case -2: return "write failed";
    case -3: return "out of memory";
    case -4: return "cannot place this key in the stored file";
    default: return "storage busy or not mounted";
    }
}

static void cmd_config(const console_env_t *env)
{
    cfg_job_t j;
    memset(&j, 0, sizeof j);
    j.env = env;
    j.op = 0;
    if (env->run(env->user, cfg_job, &j) != 0 || j.rc != 0) { fail(env, "config", cfg_error(j.rc)); cJSON_free(j.text); return; }
    size_t n = strlen(j.text) + 16;
    char *line = (char *)env->alloc(n);
    if (line) {
        snprintf(line, n, "{\"config\":%s}", j.text);
        env->out(env->user, line);
        env->release(line);
    } else {
        fail(env, "config", "out of memory");
    }
    cJSON_free(j.text);
}

static cJSON *parse_value(const char *text)
{
    const char *end = NULL;
    cJSON *v = cJSON_ParseWithOpts(text, &end, 1);
    if (v) return v;
    /* a bare word is a string: set driver_side RHD */
    return cJSON_CreateString(text);
}

static void cmd_set(const console_env_t *env, const char *key, const char *value_text)
{
    char c[128], err[160] = "";
    if (!key || !value_text || !*value_text) { fail(env, "set", "usage: set <key> <value>"); return; }
    cJSON *v = parse_value(value_text);
    if (!v) { fail(env, "set", "out of memory"); return; }
    if (cJSON_IsObject(v) || cJSON_IsArray(v) || cJSON_IsNull(v)) { cJSON_Delete(v); fail(env, "set", "one value per key (upload a whole file with put)"); return; }
    cfg_job_t j;
    memset(&j, 0, sizeof j);
    j.env = env;
    j.op = 1;
    if (env->check && env->check(env->user, key, v, j.canon, sizeof j.canon, err, sizeof err) != 0) {
        cJSON_Delete(v);
        char msg[240];
        snprintf(msg, sizeof msg, "%s: %s", clean(key, c, sizeof c), err[0] ? clean(err, err, sizeof err) : "rejected");
        fail(env, "set", msg);
        return;
    }
    if (!env->check) snprintf(j.canon, sizeof j.canon, "%s", env->canon ? env->canon(key) : key);
    char *shown = cJSON_PrintUnformatted(v);
    j.value = v;
    if (env->run(env->user, cfg_job, &j) != 0) { cJSON_Delete(j.value); fail(env, "set", "storage busy or not mounted"); }
    else if (j.rc != 0) fail(env, "set", cfg_error(j.rc));
    else reply(env, "{\"set\":\"%s\",\"value\":%s,\"reboot\":1}", clean(j.canon, c, sizeof c), shown ? shown : "null");
    cJSON_free(shown);
}

static void cmd_unset(const console_env_t *env, const char *key)
{
    char c[128];
    if (!key) { fail(env, "unset", "usage: unset <key>"); return; }
    cfg_job_t j;
    memset(&j, 0, sizeof j);
    j.env = env;
    j.op = 2;
    snprintf(j.canon, sizeof j.canon, "%s", env->canon ? env->canon(key) : key);
    if (env->run(env->user, cfg_job, &j) != 0) fail(env, "unset", "storage busy or not mounted");
    else if (j.rc != 0) fail(env, "unset", cfg_error(j.rc));
    else reply(env, "{\"unset\":\"%s\",\"removed\":%d,\"reboot\":1}", clean(j.canon, c, sizeof c), j.removed);
}

static void cmd_defaults(const console_env_t *env)
{
    cfg_job_t j;
    memset(&j, 0, sizeof j);
    j.env = env;
    j.op = 3;
    if (env->run(env->user, cfg_job, &j) != 0 || j.rc != 0) fail(env, "defaults", cfg_error(j.rc));
    else reply(env, "{\"defaults\":1,\"reboot\":1}");
}

/* ---- dispatch ------------------------------------------------------------------------------ */

const char *console_fs_commands_json(void)
{
    return "\"ls [dir]\",\"get <path> <offset> <length>\",\"put <path> <size> <crc32>\",\"rm <path>\","
           "\"config\",\"set <key> <value>\",\"unset <key>\",\"defaults\"";
}

/* next space-separated token (NULL at the end); *rest = what follows it */
static char *token(char **cursor)
{
    char *p = *cursor;
    while (*p == ' ') p++;
    if (!*p) { *cursor = p; return NULL; }
    char *start = p;
    while (*p && *p != ' ') p++;
    if (*p) *p++ = 0;
    *cursor = p;
    return start;
}

int console_fs_handle(const console_env_t *env, char *line)
{
    char *cur = line;
    char *cmd = token(&cur);
    if (!cmd) return 0;
    if (!strcmp(cmd, "ls")) { char *p = token(&cur); cmd_ls(env, p ? p : ""); return 1; }
    if (!strcmp(cmd, "get")) { char *p = token(&cur), *o = token(&cur), *n = token(&cur); cmd_get(env, p ? p : "", o, n); return 1; }
    if (!strcmp(cmd, "put")) { char *p = token(&cur), *s = token(&cur), *c = token(&cur); cmd_put(env, p ? p : "", s, c); return 1; }
    if (!strcmp(cmd, "pd")) { char *o = token(&cur), *b = token(&cur); cmd_pd(env, o, b); return 1; }
    if (!strcmp(cmd, "pend")) { cmd_pend(env); return 1; }
    if (!strcmp(cmd, "rm")) { char *p = token(&cur); cmd_rm(env, p ? p : ""); return 1; }
    if (!strcmp(cmd, "config")) { cmd_config(env); return 1; }
    if (!strcmp(cmd, "set")) {
        char *k = token(&cur);
        while (*cur == ' ') cur++;
        size_t n = strlen(cur);
        while (n && cur[n - 1] == ' ') cur[--n] = 0;
        cmd_set(env, k, cur);
        return 1;
    }
    if (!strcmp(cmd, "unset")) { char *k = token(&cur); cmd_unset(env, k); return 1; }
    if (!strcmp(cmd, "defaults")) { cmd_defaults(env); return 1; }
    return 0;
}
