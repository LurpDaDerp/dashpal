/* Read-only LittleFS reader for a XIAO storage-partition dump (tools/hw/xiao_read_config.py).
 * Built on the host from the same littlefs source the firmware links (managed_components/joltwallet__littlefs,
 * src/littlefs/lfs.c), with the firmware's geometry (sdkconfig: block 4096, read / prog 128, cache 512, lookahead 128,
 * name 255 as the board's superblock records it). The block device is the dump in memory; prog and erase refuse, so nothing can change the dump.
 *   lfs_cat <dump.bin> ls            list the root directory
 *   lfs_cat <dump.bin> cat <path>    print one file
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lfs.h"

static unsigned char *img; static long img_len;
static int bd_read(const struct lfs_config *c, lfs_block_t b, lfs_off_t off, void *buf, lfs_size_t n)
{
    long at = (long)b * c->block_size + off;
    if (at < 0 || at + (long)n > img_len) return LFS_ERR_IO;
    memcpy(buf, img + at, n); return 0;
}
static int bd_prog(const struct lfs_config *c, lfs_block_t b, lfs_off_t o, const void *buf, lfs_size_t n) { (void)c; (void)b; (void)o; (void)buf; (void)n; return LFS_ERR_IO; }
static int bd_erase(const struct lfs_config *c, lfs_block_t b) { (void)c; (void)b; return LFS_ERR_IO; }
static int bd_sync(const struct lfs_config *c) { (void)c; return 0; }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: lfs_cat <dump.bin> ls | cat <path>\n"); return 2; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END); img_len = ftell(f); fseek(f, 0, SEEK_SET);
    img = malloc(img_len); if (fread(img, 1, img_len, f) != (size_t)img_len) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    if (img_len % 4096) { fprintf(stderr, "dump size %ld is not a whole number of 4096 B blocks\n", img_len); return 2; }
    struct lfs_config cfg = {
        .read = bd_read, .prog = bd_prog, .erase = bd_erase, .sync = bd_sync,
        .read_size = 128, .prog_size = 128, .block_size = 4096, .block_count = (lfs_size_t)(img_len / 4096),
        .cache_size = 512, .lookahead_size = 128, .block_cycles = 512, .name_max = 0,   /* 0 = LFS_NAME_MAX 255: the board's superblock records 255 */
    };
    lfs_t lfs;
    int err = lfs_mount(&lfs, &cfg);
    if (err) { fprintf(stderr, "mount failed (%d): not a LittleFS image with the firmware's geometry\n", err); return 1; }
    if (!strcmp(argv[2], "ls")) {
        lfs_dir_t d; struct lfs_info in;
        if (lfs_dir_open(&lfs, &d, "/")) { fprintf(stderr, "cannot open /\n"); return 1; }
        while (lfs_dir_read(&lfs, &d, &in) > 0)
            printf("%s %8u %s\n", in.type == LFS_TYPE_DIR ? "d" : "f", (unsigned)in.size, in.name);
        lfs_dir_close(&lfs, &d);
    } else if (!strcmp(argv[2], "cat") && argc > 3) {
        lfs_file_t fl; char buf[512]; lfs_ssize_t n;
        if ((err = lfs_file_open(&lfs, &fl, argv[3], LFS_O_RDONLY))) { fprintf(stderr, "no file %s (%d)\n", argv[3], err); return 1; }
        while ((n = lfs_file_read(&lfs, &fl, buf, sizeof buf)) > 0) fwrite(buf, 1, (size_t)n, stdout);
        lfs_file_close(&lfs, &fl);
        if (n < 0) { fprintf(stderr, "read error %d\n", (int)n); return 1; }
    } else { fprintf(stderr, "unknown command\n"); return 2; }
    lfs_unmount(&lfs);
    return 0;
}
