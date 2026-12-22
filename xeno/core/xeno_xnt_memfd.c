/*
 * xeno_xnt_memfd.c — Zero-disk .safetensors.xnt -> cached memfd_create(.safetensors)
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dynamically loads libxeno_xnt_cuda_v3.so (Blackwell sm_121 GPU XNT1 decoder),
 * reconstructs a deterministic, canonical sorted-key .safetensors byte stream
 * inside an anonymous unlinked NVMe file (O_TMPFILE or mkstemp+unlink, 0 B
 * directory entries, 0 B Shmem after fdatasync+DONTNEED) with memfd fallback,
 * keyed by (dev, ino, size, mtime) so Bound.referenced() sees identical
 * inode/key across repeated opens. Calls xeno_xnt_cuda_v3_cleanup() immediately
 * after every decode and in xeno_purge_xnt_memfd_cache().
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994UL
#endif

typedef struct {
    int32_t  status;
    uint32_t n_tensors;
    uint32_t n_bf16_tensors;
    uint32_t n_launches;
    uint64_t n_blocks;
    uint64_t raw_bytes;
    uint64_t comp_bytes;
    double   parse_ms;
    double   h2d_ms;
    double   kernel_ms;
    double   d2h_ms;
    double   total_ms;
    int32_t  used_zero_copy;
} XenoXntShardStats;

typedef int (*xeno_tensor_cb_t)(
    void *ctx, const char *name, const char *dtype,
    const int64_t *shape, int ndim,
    const void *data_ptr, size_t nbytes, const char *sha_hex
);

typedef int (*stream_fn_t)(const char *path, int use_zc, xeno_tensor_cb_t cb, void *ctx, XenoXntShardStats *st);
typedef void (*cleanup_fn_t)(void);

#define XNT_CACHE_CAP 4

typedef struct {
    int valid;
    dev_t dev;
    ino_t ino;
    off_t size;
    struct timespec mtim;
    int memfd;
} xnt_cache_entry_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static xnt_cache_entry_t g_cache[XNT_CACHE_CAP];
static void *g_lib = NULL;
static stream_fn_t g_stream_fn = NULL;
static cleanup_fn_t g_cleanup_fn = NULL;

static int ensure_lib_loaded(void) {
    if (g_stream_fn) return 0;
    const char *env = getenv("XENO_XNT_CUDA_LIB");
    const char *cands[3] = {
        env && env[0] ? env : NULL,
        "/opt/tensorfold/lib/libxeno_xnt_cuda_v3.so",
        "libxeno_xnt_cuda_v3.so"
    };
    for (int i = 0; i < 3; ++i) {
        if (!cands[i]) continue;
        void *h = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        stream_fn_t sf = (stream_fn_t)dlsym(h, "xeno_xnt_stream_shard_file");
        if (!sf) { dlclose(h); continue; }
        g_lib = h;
        g_stream_fn = sf;
        g_cleanup_fn = (cleanup_fn_t)dlsym(h, "xeno_xnt_cuda_v3_cleanup");
        return 0;
    }
    fprintf(stderr, "xeno_xnt_memfd: failed to load libxeno_xnt_cuda_v3.so: %s\n", dlerror());
    return -1;
}

static const char *map_dtype(const char *xnt_dt) {
    if (strcmp(xnt_dt, "bfloat16") == 0) return "BF16";
    if (strcmp(xnt_dt, "float16") == 0) return "F16";
    if (strcmp(xnt_dt, "float32") == 0) return "F32";
    if (strcmp(xnt_dt, "float64") == 0) return "F64";
    if (strcmp(xnt_dt, "int8") == 0) return "I8";
    if (strcmp(xnt_dt, "int16") == 0) return "I16";
    if (strcmp(xnt_dt, "int32") == 0) return "I32";
    if (strcmp(xnt_dt, "int64") == 0) return "I64";
    if (strcmp(xnt_dt, "uint8") == 0) return "U8";
    if (strcmp(xnt_dt, "uint16") == 0) return "U16";
    if (strcmp(xnt_dt, "uint32") == 0) return "U32";
    if (strcmp(xnt_dt, "uint64") == 0) return "U64";
    if (strcmp(xnt_dt, "bool") == 0) return "BOOL";
    if (strcmp(xnt_dt, "float8_e4m3fn") == 0) return "F8_E4M3";
    if (strcmp(xnt_dt, "float8_e5m2") == 0) return "F8_E5M2";
    return xnt_dt;
}

typedef struct {
    char *name;
    char *dtype;
    int64_t *shape;
    int ndim;
    uint64_t raw_len;
    uint64_t off_lo;
    uint64_t off_hi;
} hdr_ent_t;

static int cmp_hdr_ent(const void *a, const void *b) {
    const hdr_ent_t *ea = (const hdr_ent_t *)a;
    const hdr_ent_t *eb = (const hdr_ent_t *)b;
    return strcmp(ea->name, eb->name);
}

/* Minimal JSON helpers tailored to XNT1 writer header format */
static const char *skip_ws(const char *p, const char *e) {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    return p;
}

static char *parse_json_str(const char **pp, const char *e) {
    const char *p = skip_ws(*pp, e);
    if (p >= e || *p != '"') return NULL;
    p++;
    size_t cap = 64, len = 0;
    char *s = (char *)malloc(cap);
    if (!s) return NULL;
    while (p < e && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < e) {
            c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            else if (c == 'r') c = '\r';
        }
        if (len + 2 > cap) { cap *= 2; s = (char *)realloc(s, cap); if (!s) return NULL; }
        s[len++] = c;
    }
    if (p >= e) { free(s); return NULL; }
    s[len] = '\0';
    *pp = p + 1;
    return s;
}

static int parse_u64(const char **pp, const char *e, uint64_t *out) {
    const char *p = skip_ws(*pp, e);
    if (p >= e || *p < '0' || *p > '9') return -1;
    uint64_t v = 0;
    while (p < e && *p >= '0' && *p <= '9') { v = v * 10u + (uint64_t)(*p - '0'); p++; }
    *out = v; *pp = p; return 0;
}

static int skip_json_val(const char **pp, const char *e) {
    const char *p = skip_ws(*pp, e);
    if (p >= e) return -1;
    if (*p == '"') { char *s = parse_json_str(&p, e); if (!s) return -1; free(s); *pp = p; return 0; }
    if (*p == '[' || *p == '{') {
        int depth = 0;
        while (p < e) {
            if (*p == '"') { char *s = parse_json_str(&p, e); if (!s) return -1; free(s); continue; }
            if (*p == '[' || *p == '{') depth++;
            else if (*p == ']' || *p == '}') { depth--; if (depth == 0) { *pp = p + 1; return 0; } }
            p++;
        }
        return -1;
    }
    while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ') p++;
    *pp = p;
    return 0;
}

static int parse_xnt_entries(const char *path, hdr_ent_t **out_ents, size_t *out_n) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    uint8_t mh[8];
    if (pread(fd, mh, 8, 0) != 8 || memcmp(mh, "XNT1", 4) != 0) { close(fd); return -1; }
    uint32_t hlen = (uint32_t)mh[4] | ((uint32_t)mh[5] << 8) | ((uint32_t)mh[6] << 16) | ((uint32_t)mh[7] << 24);
    if (hlen == 0 || hlen > (64u << 20)) { close(fd); return -1; }
    char *json = (char *)malloc(hlen + 1);
    if (!json) { close(fd); return -1; }
    size_t got = 0;
    while (got < hlen) {
        ssize_t r = pread(fd, json + got, hlen - got, (off_t)(8 + got));
        if (r <= 0) { free(json); close(fd); return -1; }
        got += (size_t)r;
    }
    json[hlen] = '\0';
    close(fd);

    const char *ent_pos = strstr(json, "\"entries\"");
    if (!ent_pos) { free(json); return -1; }
    const char *p = ent_pos + 9;
    const char *e = json + hlen;
    p = skip_ws(p, e); if (p >= e || *p != ':') { free(json); return -1; } p++;
    p = skip_ws(p, e); if (p >= e || *p != '[') { free(json); return -1; } p++;

    size_t cap = 256, n = 0;
    hdr_ent_t *ents = (hdr_ent_t *)calloc(cap, sizeof(hdr_ent_t));
    if (!ents) { free(json); return -1; }

    for (;;) {
        p = skip_ws(p, e);
        if (p >= e) break;
        if (*p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { goto fail; }
        p++;
        hdr_ent_t cur;
        memset(&cur, 0, sizeof(cur));
        for (;;) {
            p = skip_ws(p, e);
            if (p >= e) goto fail;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            char *k = parse_json_str(&p, e);
            if (!k) goto fail;
            p = skip_ws(p, e); if (p >= e || *p != ':') { free(k); goto fail; } p++;
            if (strcmp(k, "name") == 0) {
                cur.name = parse_json_str(&p, e);
            } else if (strcmp(k, "dtype") == 0) {
                cur.dtype = parse_json_str(&p, e);
            } else if (strcmp(k, "raw_len") == 0) {
                if (parse_u64(&p, e, &cur.raw_len) != 0) { free(k); goto fail; }
            } else if (strcmp(k, "shape") == 0) {
                p = skip_ws(p, e); if (p >= e || *p != '[') { free(k); goto fail; } p++;
                int sc = 8, sn = 0;
                cur.shape = (int64_t *)malloc((size_t)sc * sizeof(int64_t));
                for (;;) {
                    p = skip_ws(p, e);
                    if (p >= e) { free(k); goto fail; }
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; continue; }
                    uint64_t dv = 0;
                    if (parse_u64(&p, e, &dv) != 0) { free(k); goto fail; }
                    if (sn >= sc) { sc *= 2; cur.shape = (int64_t *)realloc(cur.shape, (size_t)sc * sizeof(int64_t)); }
                    cur.shape[sn++] = (int64_t)dv;
                }
                cur.ndim = sn;
            } else {
                if (skip_json_val(&p, e) != 0) { free(k); goto fail; }
            }
            free(k);
        }
        if (!cur.name || !cur.dtype) goto fail;
        if (n >= cap) { cap *= 2; ents = (hdr_ent_t *)realloc(ents, cap * sizeof(hdr_ent_t)); if (!ents) goto fail; }
        ents[n++] = cur;
    }

    free(json);
    qsort(ents, n, sizeof(hdr_ent_t), cmp_hdr_ent);
    *out_ents = ents;
    *out_n = n;
    return 0;

fail:
    free(json);
    for (size_t i = 0; i < n; ++i) { free(ents[i].name); free(ents[i].dtype); free(ents[i].shape); }
    free(ents);
    return -1;
}

typedef struct {
    int memfd;
    uint64_t data_base;
    hdr_ent_t *ents;
    size_t n_ents;
    int err;
} write_ctx_t;

static int pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        done += (size_t)w;
    }
    return 0;
}

static int tensor_write_cb(
    void *ctx, const char *name, const char *dtype,
    const int64_t *shape, int ndim,
    const void *data_ptr, size_t nbytes, const char *sha_hex
) {
    (void)dtype; (void)shape; (void)ndim; (void)sha_hex;
    write_ctx_t *wc = (write_ctx_t *)ctx;
    hdr_ent_t key;
    key.name = (char *)name;
    hdr_ent_t *found = (hdr_ent_t *)bsearch(&key, wc->ents, wc->n_ents, sizeof(hdr_ent_t), cmp_hdr_ent);
    if (!found || (uint64_t)nbytes != found->raw_len) {
        fprintf(stderr, "xeno_xnt_memfd: tensor mismatch %s got=%zu expect=%llu\n",
                name, nbytes, found ? (unsigned long long)found->raw_len : 0ULL);
        wc->err = -1;
        return -1;
    }
    if (nbytes > 0 && pwrite_all(wc->memfd, data_ptr, nbytes, wc->data_base + found->off_lo) != 0) {
        wc->err = -2;
        return -1;
    }
    return 0;
}

static void free_entries(hdr_ent_t *ents, size_t n) {
    if (!ents) return;
    for (size_t i = 0; i < n; ++i) {
        free(ents[i].name);
        free(ents[i].dtype);
        free(ents[i].shape);
    }
    free(ents);
}

static int create_anon_backing_fd(int *out_is_nvme, const char **out_dir) {
    const char *env_dir = getenv("XENO_XNT_TMPDIR");
    const char *cands[3] = {
        env_dir && env_dir[0] ? env_dir : NULL,
        "/cache",
        "/var/tmp"
    };
    for (int i = 0; i < 3; ++i) {
        if (!cands[i]) continue;
        struct statfs sfs;
        if (statfs(cands[i], &sfs) != 0) continue;
        if ((unsigned long)sfs.f_type == TMPFS_MAGIC) continue;

        int fd = open(cands[i], O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        if (fd >= 0) {
            if (out_is_nvme) *out_is_nvme = 1;
            if (out_dir) *out_dir = cands[i];
            return fd;
        }
        char tmpl[4096];
        int n = snprintf(tmpl, sizeof(tmpl), "%s/.xeno_xnt_XXXXXX", cands[i]);
        if (n > 0 && (size_t)n < sizeof(tmpl)) {
            fd = mkstemp(tmpl);
            if (fd >= 0) {
                unlink(tmpl);
                (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
                if (out_is_nvme) *out_is_nvme = 1;
                if (out_dir) *out_dir = cands[i];
                return fd;
            }
        }
    }
    int fd = memfd_create("xeno_xnt_st", MFD_CLOEXEC);
    if (out_is_nvme) *out_is_nvme = 0;
    if (out_dir) *out_dir = "memfd";
    return fd;
}

static int build_memfd_from_xnt(const char *xnt_path) {
    if (ensure_lib_loaded() != 0) return -1;

    hdr_ent_t *ents = NULL;
    size_t n_ents = 0;
    if (parse_xnt_entries(xnt_path, &ents, &n_ents) != 0) {
        fprintf(stderr, "xeno_xnt_memfd: header parse failed for %s\n", xnt_path);
        return -1;
    }

    uint64_t data_off = 0;
    for (size_t i = 0; i < n_ents; ++i) {
        ents[i].off_lo = data_off;
        ents[i].off_hi = data_off + ents[i].raw_len;
        data_off += ents[i].raw_len;
    }

    /* Emit deterministic sorted-key safetensors JSON header */
    size_t jcap = 4096 + n_ents * 128;
    size_t jlen = 0;
    char *jbuf = (char *)malloc(jcap);
    if (!jbuf) { free_entries(ents, n_ents); return -1; }
    jbuf[jlen++] = '{';
    for (size_t i = 0; i < n_ents; ++i) {
        size_t need = strlen(ents[i].name) + 192 + (size_t)ents[i].ndim * 24;
        if (jlen + need + 16 > jcap) {
            jcap = (jcap + need + 65536) * 2;
            jbuf = (char *)realloc(jbuf, jcap);
            if (!jbuf) { free_entries(ents, n_ents); return -1; }
        }
        if (i > 0) jbuf[jlen++] = ',';
        jlen += (size_t)snprintf(jbuf + jlen, jcap - jlen, "\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                 ents[i].name, map_dtype(ents[i].dtype));
        for (int d = 0; d < ents[i].ndim; ++d) {
            if (d > 0) jbuf[jlen++] = ',';
            jlen += (size_t)snprintf(jbuf + jlen, jcap - jlen, "%lld", (long long)ents[i].shape[d]);
        }
        jlen += (size_t)snprintf(jbuf + jlen, jcap - jlen, "],\"data_offsets\":[%llu,%llu]}",
                                 (unsigned long long)ents[i].off_lo,
                                 (unsigned long long)ents[i].off_hi);
    }
    jbuf[jlen++] = '}';
    while ((jlen & 7u) != 0) jbuf[jlen++] = ' ';

    int is_nvme = 0;
    const char *backing_dir = NULL;
    int mfd = create_anon_backing_fd(&is_nvme, &backing_dir);
    if (mfd < 0) { free(jbuf); free_entries(ents, n_ents); return -1; }

    uint64_t total_size = 8u + jlen + data_off;
    if (ftruncate(mfd, (off_t)total_size) != 0) {
        close(mfd); free(jbuf); free_entries(ents, n_ents); return -1;
    }

    uint8_t le8[8];
    for (int k = 0; k < 8; ++k) le8[k] = (uint8_t)((jlen >> (8 * k)) & 0xFFu);
    if (pwrite_all(mfd, le8, 8, 0) != 0 || pwrite_all(mfd, jbuf, jlen, 8) != 0) {
        close(mfd); free(jbuf); free_entries(ents, n_ents); return -1;
    }
    free(jbuf);

    write_ctx_t wc = { .memfd = mfd, .data_base = 8u + jlen, .ents = ents, .n_ents = n_ents, .err = 0 };
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));
    int rc = g_stream_fn(xnt_path, 0, tensor_write_cb, &wc, &st);
    if (g_cleanup_fn) g_cleanup_fn();
    free_entries(ents, n_ents);
    if (rc != 0 || wc.err != 0) {
        fprintf(stderr, "xeno_xnt_memfd: stream failed rc=%d err=%d for %s\n", rc, wc.err, xnt_path);
        close(mfd);
        return -1;
    }
    if (is_nvme) {
        if (fdatasync(mfd) != 0) {}
        (void)posix_fadvise(mfd, 0, 0, POSIX_FADV_DONTNEED);
    }
    lseek(mfd, 0, SEEK_SET);
    fprintf(stderr, "xeno_xnt_memfd: decoded %s [%s:%s] (%u tensors, %.2f GiB) in %.1f ms (GPU kernel %.1f ms)\n",
            xnt_path, is_nvme ? "nvme-anon" : "memfd", backing_dir ? backing_dir : "-",
            st.n_tensors, (double)total_size / (double)(1ULL << 30), st.total_ms, st.kernel_ms);
    return mfd;
}

int xeno_open_xnt_as_safetensors_memfd(const char *xnt_path) {
    if (!xnt_path) return -1;
    struct stat st;
    if (stat(xnt_path, &st) != 0) return -1;

    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < XNT_CACHE_CAP; ++i) {
        if (g_cache[i].valid &&
            g_cache[i].dev == st.st_dev &&
            g_cache[i].ino == st.st_ino &&
            g_cache[i].size == st.st_size &&
            g_cache[i].mtim.tv_sec == st.st_mtim.tv_sec &&
            g_cache[i].mtim.tv_nsec == st.st_mtim.tv_nsec) {
            int dupfd = fcntl(g_cache[i].memfd, F_DUPFD_CLOEXEC, 0);
            if (dupfd >= 0) lseek(dupfd, 0, SEEK_SET);
            pthread_mutex_unlock(&g_mu);
            return dupfd;
        }
    }

    int slot = -1;
    for (int i = 0; i < XNT_CACHE_CAP; ++i) {
        if (!g_cache[i].valid) { slot = i; break; }
    }
    if (slot < 0) {
        slot = 0;
        if (ftruncate(g_cache[slot].memfd, 0) != 0) {}
        close(g_cache[slot].memfd);
        g_cache[slot].valid = 0;
        g_cache[slot].memfd = -1;
    }

    int mfd = build_memfd_from_xnt(xnt_path);
    if (mfd < 0) {
        pthread_mutex_unlock(&g_mu);
        return -1;
    }
    g_cache[slot].valid = 1;
    g_cache[slot].dev = st.st_dev;
    g_cache[slot].ino = st.st_ino;
    g_cache[slot].size = st.st_size;
    g_cache[slot].mtim = st.st_mtim;
    g_cache[slot].memfd = mfd;
    int dupfd = fcntl(mfd, F_DUPFD_CLOEXEC, 0);
    if (dupfd >= 0) lseek(dupfd, 0, SEEK_SET);
    pthread_mutex_unlock(&g_mu);
    return dupfd;
}

void xeno_purge_xnt_memfd_cache(void) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < XNT_CACHE_CAP; ++i) {
        if (g_cache[i].valid) {
            if (ftruncate(g_cache[i].memfd, 0) != 0) {}
            close(g_cache[i].memfd);
            g_cache[i].valid = 0;
            g_cache[i].memfd = -1;
        }
    }
    if (g_cleanup_fn) g_cleanup_fn();
    pthread_mutex_unlock(&g_mu);
}
