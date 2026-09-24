#include "retention.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PATH_CAP 192

static int parse_trip(const char *name)
{
    unsigned v;
    char tail;
    if (strncmp(name, "trip_", 5) != 0 || sscanf(name + 5, "%u%c", &v, &tail) != 1) return -1;
    return (int)v;
}

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

int retention_list_trips(const char *root, int *out, int cap)
{
    char dir[PATH_CAP];
    snprintf(dir, sizeof dir, "%s/dms", root);
    int n = 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL && n < cap) {
        int t = parse_trip(e->d_name);
        if (t >= 0) out[n++] = t;
    }
    closedir(d);
    qsort(out, (size_t)n, sizeof(int), cmp_int);
    return n;
}

int retention_remove_tree(const char *path, int depth)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *e;
    char child[PATH_CAP + 64];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (snprintf(child, sizeof child, "%s/%s", path, e->d_name) >= (int)sizeof child) continue;
        if (depth < 3) retention_remove_tree(child, depth + 1);
        else unlink(child);
    }
    closedir(d);
    return rmdir(path);
}

/* delete the alphabetically first file of the trip whose name starts with prefix (a clip: its
 * .mjpg and .json together).  finished_only: only clips whose .json sidecar exists - clips.c
 * writes it after closing the .mjpg, so the clip still being recorded is never chosen.  1 when
 * something was deleted */
static int delete_first(const char *root, int trip, const char *prefix, int finished_only, char *what, size_t what_cap)
{
    char dir[PATH_CAP], best[64] = "", path[PATH_CAP + 80];
    snprintf(dir, sizeof dir, "%s/dms/trip_%04d", root, trip);
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    size_t pl = strlen(prefix);
    while ((e = readdir(d)) != NULL) {
        size_t n = strlen(e->d_name);
        if (strncmp(e->d_name, prefix, pl) != 0 || n >= sizeof best) continue;
        if (finished_only) {
            if (n < 5 || strcmp(e->d_name + n - 5, ".json") != 0) continue;   /* pick clips by their sidecar */
        }
        if (!best[0] || strcmp(e->d_name, best) < 0) snprintf(best, sizeof best, "%s", e->d_name);
    }
    closedir(d);
    if (!best[0]) return 0;
    int deleted = 0;
    if (!strcmp(prefix, "clip_")) {
        char *dot = strrchr(best, '.');
        if (dot) *dot = 0;
        const char *ext[2] = {".mjpg", ".json"};
        for (int i = 0; i < 2; ++i) {
            snprintf(path, sizeof path, "%s/%s%s", dir, best, ext[i]);
            if (unlink(path) == 0) deleted = 1;
        }
    } else {
        snprintf(path, sizeof path, "%s/%s", dir, best);
        deleted = unlink(path) == 0;
    }
    if (deleted) snprintf(what, what_cap, "trip_%04d/%s%s", trip, best, strcmp(prefix, "clip_") ? "" : ".*");
    return deleted;
}

int retention_delete_oldest(const char *root, int current_trip, char *what, size_t what_cap)
{
    int trips[RETENTION_MAX_TRIPS];
    int n = retention_list_trips(root, trips, RETENTION_MAX_TRIPS);
    for (int i = 0; i < n; ++i)
        if (trips[i] != current_trip && delete_first(root, trips[i], "features.csv", 0, what, what_cap)) return 1;
    for (int i = 0; i < n; ++i)
        if (trips[i] != current_trip && delete_first(root, trips[i], "clip_", 0, what, what_cap)) return 1;
    for (int i = 0; i < n; ++i) {
        if (trips[i] == current_trip) continue;
        char path[PATH_CAP];
        snprintf(path, sizeof path, "%s/dms/trip_%04d", root, trips[i]);
        retention_remove_tree(path, 0);
        snprintf(what, what_cap, "trip_%04d", trips[i]);
        return 1;
    }
    /* the current trip: its oldest FINISHED clip (the one being recorded has no sidecar yet) */
    return current_trip >= 0 && delete_first(root, current_trip, "clip_", 1, what, what_cap);
}
