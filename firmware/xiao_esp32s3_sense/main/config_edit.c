#include "config_edit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEY_CAP 128

/* depth-first over the leaves of node with their flattened keys; removes the matching ones */
static int remove_matching(cJSON *node, char *key, size_t len, const char *target, config_canon_fn canon)
{
    int removed = 0, index = 0;
    cJSON *c = node->child;
    while (c) {
        cJSON *next = c->next;
        int wrote = cJSON_IsArray(node) ? snprintf(key + len, KEY_CAP - len, "%s%d", len ? "." : "", index)
                                        : snprintf(key + len, KEY_CAP - len, "%s%s", len ? "." : "", c->string ? c->string : "");
        index++;
        if (wrote < 0 || (size_t)wrote >= KEY_CAP - len) { key[len] = 0; c = next; continue; }
        size_t nl = len + (size_t)wrote;
        if (cJSON_IsObject(c) || cJSON_IsArray(c)) {
            int r = remove_matching(c, key, nl, target, canon);
            removed += r;
            /* prune an object this removal emptied (arrays keep their indices) */
            if (r && cJSON_IsObject(c) && !c->child && !cJSON_IsArray(node)) { cJSON_DetachItemViaPointer(node, c); cJSON_Delete(c); }
        } else {
            const char *k = canon ? canon(key) : key;
            if (k && strcmp(k, target) == 0) {
                if (cJSON_IsArray(node)) {
                    /* an array element cannot vanish without shifting its neighbours: null it */
                    cJSON_ReplaceItemViaPointer(node, c, cJSON_CreateNull());
                } else {
                    cJSON_DetachItemViaPointer(node, c);
                    cJSON_Delete(c);
                }
                removed++;
            }
        }
        key[len] = 0;
        c = next;
    }
    return removed;
}

int config_edit_unset(cJSON *root, const char *canonical_key, config_canon_fn canon)
{
    if (!root || !canonical_key) return 0;
    char key[KEY_CAP] = "";
    return remove_matching(root, key, 0, canonical_key, canon);
}

static int is_index(const char *s, size_t n)
{
    if (!n || n > 6) return 0;
    for (size_t i = 0; i < n; ++i)
        if (s[i] < '0' || s[i] > '9') return 0;
    return 1;
}

int config_edit_set(cJSON *root, const char *canonical_key, cJSON *value, config_canon_fn canon)
{
    if (!root || !canonical_key || !value || !cJSON_IsObject(root) || !*canonical_key || strlen(canonical_key) >= KEY_CAP) {
        cJSON_Delete(value);
        return -1;
    }
    config_edit_unset(root, canonical_key, canon);
    cJSON *node = root;
    const char *seg = canonical_key;
    for (;;) {
        const char *dot = strchr(seg, '.');
        size_t n = dot ? (size_t)(dot - seg) : strlen(seg);
        char name[KEY_CAP];
        if (n == 0) { cJSON_Delete(value); return -1; }
        memcpy(name, seg, n);
        name[n] = 0;
        if (cJSON_IsArray(node)) {
            if (!is_index(name, n)) { cJSON_Delete(value); return -1; }
            int idx = atoi(name), size = cJSON_GetArraySize(node);
            if (idx > size) { cJSON_Delete(value); return -1; }
            if (!dot) {
                if (idx == size) cJSON_AddItemToArray(node, value);
                else cJSON_ReplaceItemInArray(node, idx, value);
                return 0;
            }
            cJSON *child = idx < size ? cJSON_GetArrayItem(node, idx) : NULL;
            if (!child || !(cJSON_IsObject(child) || cJSON_IsArray(child))) {
                const char *nd = strchr(dot + 1, '.');
                cJSON *fresh = is_index(dot + 1, nd ? (size_t)(nd - dot - 1) : strlen(dot + 1)) ? cJSON_CreateArray() : cJSON_CreateObject();
                if (!fresh) { cJSON_Delete(value); return -1; }
                if (idx == size) cJSON_AddItemToArray(node, fresh);
                else cJSON_ReplaceItemInArray(node, idx, fresh);
                child = fresh;
            }
            node = child;
        } else {
            if (!dot) {
                if (cJSON_GetObjectItemCaseSensitive(node, name)) cJSON_ReplaceItemInObjectCaseSensitive(node, name, value);
                else cJSON_AddItemToObject(node, name, value);
                return 0;
            }
            cJSON *child = cJSON_GetObjectItemCaseSensitive(node, name);
            if (!child || !(cJSON_IsObject(child) || cJSON_IsArray(child))) {
                const char *nd = strchr(dot + 1, '.');
                cJSON *fresh = is_index(dot + 1, nd ? (size_t)(nd - dot - 1) : strlen(dot + 1)) ? cJSON_CreateArray() : cJSON_CreateObject();
                if (!fresh) { cJSON_Delete(value); return -1; }
                if (child) cJSON_ReplaceItemInObjectCaseSensitive(node, name, fresh);
                else cJSON_AddItemToObject(node, name, fresh);
                child = fresh;
            }
            node = child;
        }
        seg = dot + 1;
    }
}

typedef struct { config_num_fn num; config_str_fn str; void *user; int count; } walk_t;

static void walk(const cJSON *node, char *key, size_t len, size_t cap, walk_t *w)
{
    int index = 0;
    for (const cJSON *c = node->child; c; c = c->next, index++) {
        size_t n = len;
        int wrote = cJSON_IsArray(node) ? snprintf(key + n, cap - n, "%s%d", n ? "." : "", index)
                                        : snprintf(key + n, cap - n, "%s%s", n ? "." : "", c->string ? c->string : "");
        if (wrote < 0 || (size_t)wrote >= cap - n) { key[n] = 0; continue; }   /* key too long: skipped */
        size_t nl = n + (size_t)wrote;
        if (cJSON_IsObject(c) || cJSON_IsArray(c)) {
            walk(c, key, nl, cap, w);
        } else if (cJSON_IsNumber(c)) {
            if (w->num) w->num(w->user, key, c->valuedouble);
            w->count++;
        } else if (cJSON_IsBool(c)) {
            if (w->num) w->num(w->user, key, cJSON_IsTrue(c) ? 1.0 : 0.0);
            w->count++;
        } else if (cJSON_IsString(c)) {
            if (w->str) w->str(w->user, key, c->valuestring);
            w->count++;
        }
        key[n] = 0;
    }
}

int config_walk(const cJSON *root, config_num_fn num_cb, config_str_fn str_cb, void *user)
{
    if (!root) return 0;
    char key[96] = "";
    walk_t w = {num_cb, str_cb, user, 0};
    walk(root, key, 0, sizeof key, &w);
    return w.count;
}
