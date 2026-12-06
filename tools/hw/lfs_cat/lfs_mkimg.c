/* Test helper for lfs_cat: makes a LittleFS image with the firmware's geometry (block 4096, read / prog 128, cache 512,
 * lookahead 128, name 255 as on the board) holding the given files, written in order; a file named twice keeps its last content
 * (older copies stay in the image's blocks, as on the board).  lfs_mkimg <out.bin> <blocks> <name> <src file> [...] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lfs.h"

static unsigned char *img;
static int rd(const struct lfs_config *c, lfs_block_t b, lfs_off_t o, void *buf, lfs_size_t n) { memcpy(buf, img + b * c->block_size + o, n); return 0; }
static int pr(const struct lfs_config *c, lfs_block_t b, lfs_off_t o, const void *buf, lfs_size_t n) { memcpy(img + b * c->block_size + o, buf, n); return 0; }
static int er(const struct lfs_config *c, lfs_block_t b) { memset(img + b * c->block_size, 0xff, c->block_size); return 0; }
static int sy(const struct lfs_config *c) { (void)c; return 0; }

int main(int argc, char **argv)
{
    if (argc < 3 || (argc - 3) % 2) { fprintf(stderr, "usage: lfs_mkimg <out.bin> <blocks> [<name> <src>]...\n"); return 2; }
    unsigned blocks = (unsigned)atoi(argv[2]);
    img = malloc((size_t)blocks * 4096); memset(img, 0xff, (size_t)blocks * 4096);
    struct lfs_config cfg = { .read = rd, .prog = pr, .erase = er, .sync = sy, .read_size = 128, .prog_size = 128,
        .block_size = 4096, .block_count = blocks, .cache_size = 512, .lookahead_size = 128, .block_cycles = 512, .name_max = 0 };
    lfs_t lfs;
    if (lfs_format(&lfs, &cfg) || lfs_mount(&lfs, &cfg)) { fprintf(stderr, "format failed\n"); return 1; }
    for (int i = 3; i < argc; i += 2) {
        FILE *s = fopen(argv[i + 1], "rb"); if (!s) { perror(argv[i + 1]); return 1; }
        lfs_file_t f; char buf[1024]; size_t n;
        if (lfs_file_open(&lfs, &f, argv[i], LFS_O_WRONLY | LFS_O_CREAT | LFS_O_TRUNC)) return 1;
        while ((n = fread(buf, 1, sizeof buf, s)) > 0) lfs_file_write(&lfs, &f, buf, (lfs_size_t)n);
        lfs_file_close(&lfs, &f); fclose(s);
    }
    lfs_unmount(&lfs);
    FILE *o = fopen(argv[1], "wb"); fwrite(img, 1, (size_t)blocks * 4096, o); fclose(o);
    return 0;
}
