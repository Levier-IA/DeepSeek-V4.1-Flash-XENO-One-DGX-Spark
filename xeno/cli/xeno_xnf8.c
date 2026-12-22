/*
 * xeno_xnf8.c — CLI for packing, verifying, and benchmarking XNF8 Engram shards.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../core/xeno_fp8.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s pack   IN.bin OUT.xnf8 [--group-rows N] [--threads T] [--verify]\n"
        "  %s merge  R0.xnf8 R1.xnf8 OUT.xnf8 [--threads N] [--verify]\n"
        "  %s verify IN.bin OUT.xnf8\n"
        "  %s info   FILE.xnf8\n",
        prog, prog, prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(argv[0]); return 2; }

    if (strcmp(argv[1], "pack") == 0 && argc >= 4) {
        const char *in_p = argv[2];
        const char *out_p = argv[3];
        uint32_t group_rows = XNF8_DEFAULT_GROUP;
        int threads = 0;
        int verify = 0;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--group-rows") == 0 && i + 1 < argc) {
                group_rows = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
                threads = (int)strtol(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--verify") == 0) {
                verify = 1;
            } else {
                usage(argv[0]);
                return 2;
            }
        }
        uint64_t raw_b = 0, out_b = 0;
        double t0 = now_sec();
        int rc = xnf8_pack_engram_bin(in_p, out_p, group_rows, threads, verify, &raw_b, &out_b);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 pack failed: rc=%d\n", rc);
            return 1;
        }
        double pct = raw_b ? (100.0 * (double)out_b / (double)raw_b) : 0.0;
        double gbs = (dt > 0.0) ? ((double)raw_b / 1e9 / dt) : 0.0;
        printf("PACK OK: %s -> %s | raw=%llu B | xnf8=%llu B (%.2f%%, saved %.2f GB) | %.2fs (%.2f GB/s) | verify=%s\n",
               in_p, out_p,
               (unsigned long long)raw_b, (unsigned long long)out_b,
               pct, (double)(raw_b > out_b ? raw_b - out_b : 0) / 1e9,
               dt, gbs, verify ? "bit-exact" : "off");
        return 0;
    }

    if (strcmp(argv[1], "merge") == 0 && argc >= 5) {
        const char *r0_p = argv[2];
        const char *r1_p = argv[3];
        const char *out_p = argv[4];
        int threads = 0;
        int verify = 0;
        for (int i = 5; i < argc; ++i) {
            if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
                threads = (int)strtol(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--verify") == 0) {
                verify = 1;
            } else {
                usage(argv[0]);
                return 2;
            }
        }
        uint64_t total_rows = 0, out_b = 0;
        double t0 = now_sec();
        int rc = xnf8_merge_shards(r0_p, r1_p, out_p, threads, verify, &total_rows, &out_b);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 merge failed: rc=%d\n", rc);
            return 1;
        }
        double raw_b = (double)XNF8_HEADER_BYTES + (double)total_rows * (double)XNF8_ROW_BYTES;
        double gbs = (dt > 0.0) ? ((double)out_b / 1e9 / dt) : 0.0;
        printf("MERGE OK: %s + %s -> %s | rows=%llu | xnf8=%llu B (%.2f%%) | %.2fs (%.2f GB/s out) | verify=%s\n",
               r0_p, r1_p, out_p,
               (unsigned long long)total_rows,
               (unsigned long long)out_b,
               raw_b > 0.0 ? (100.0 * (double)out_b / raw_b) : 0.0,
               dt, gbs, verify ? "spot-check OK" : "off");
        return 0;
    }

    if (strcmp(argv[1], "verify") == 0 && argc == 4) {
        uint64_t checked = 0, bad = 0;
        double t0 = now_sec();
        int rc = xnf8_verify_engram_pair(argv[2], argv[3], &checked, &bad);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK || bad != 0) {
            fprintf(stderr, "VERIFY FAIL: rc=%d checked=%llu bad=%llu\n",
                    rc, (unsigned long long)checked, (unsigned long long)bad);
            return 1;
        }
        printf("VERIFY OK: %llu rows bit-exact (memcmp==0) in %.2fs\n",
               (unsigned long long)checked, dt);
        return 0;
    }

    if (strcmp(argv[1], "info") == 0 && argc == 3) {
        xnf8_file_t xf;
        int rc = xnf8_open(argv[2], &xf);
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 info failed: rc=%d\n", rc);
            return 1;
        }
        uint64_t raw_b = XNF8_HEADER_BYTES + xf.hdr.raw_payload_bytes;
        printf("XNF8 layer=%llu lo=%llu hi=%llu total=%llu group_rows=%u num_groups=%llu "
               "raw=%llu xnf8=%llu (%.2f%%) sector_align=%llu\n",
               (unsigned long long)xf.hdr.layer,
               (unsigned long long)xf.hdr.lo,
               (unsigned long long)xf.hdr.hi,
               (unsigned long long)xf.hdr.total_rows,
               xf.hdr.group_rows,
               (unsigned long long)xf.hdr.num_groups,
               (unsigned long long)raw_b,
               (unsigned long long)xf.file_size,
               raw_b ? (100.0 * (double)xf.file_size / (double)raw_b) : 0.0,
               (unsigned long long)xf.hdr.sector_align);
        xnf8_close(&xf);
        return 0;
    }

    usage(argv[0]);
    return 2;
}
