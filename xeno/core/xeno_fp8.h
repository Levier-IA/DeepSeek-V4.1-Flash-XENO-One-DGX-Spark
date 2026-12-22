/*
 * xeno_fp8.h — XNF8 (XENO-FP8): Bit-Exact Lossless FP8 E4M3 + UE8M0 Codec
 *              & Sector-Aligned Random-Access Container for Engram / MoE Tables
 *
 * SPDX-License-Identifier: MIT
 *
 * Exploits the skewed exponent entropy of block-scaled FP8 E4M3 + UE8M0 tensors
 * (e.g. DeepSeek-V4.1-Flash 196.6B Engram tables: exp4 ~2.59/4 bits, UE8M0 ~0.85/8 bits)
 * while guaranteeing strict bit-exactness (memcmp == 0) and non-expansion
 * (raw fallback when compressed >= raw).
 *
 * Row geometry (default Engram layout):
 *   row_bytes = 256 (FP8 E4M3 values) + 8 (UE8M0 scales, 1 per 32 values) = 264 B
 *
 * XNF8 Container Layout (512B O_DIRECT & 4096B page aligned):
 *   [0 .. 4095]                    4096 B header ("XNF8EN01", little-endian)
 *   [4096 .. 4096+(G+1)*4 - 1]     uint32_t sector_off[num_groups + 1]
 *   [data_off .. EOF]              512B-padded compressed group packets
 *
 *   Group g byte offset = data_off + (uint64_t)sector_off[g] * sector_align
 *   Group g read length = (uint64_t)(sector_off[g + 1] - sector_off[g]) * sector_align
 */

#ifndef XENO_FP8_H
#define XENO_FP8_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XNF8_MAGIC            0x31304E4538464E58ULL /* "XNF8EN01" LE */
#define XNF8_VERSION          1u
#define XNF8_HEADER_BYTES     4096u
#define XNF8_SECTOR_ALIGN     512u
#define XNF8_ROW_VALUES       256u
#define XNF8_ROW_SCALES       8u
#define XNF8_ROW_BYTES        264u
#define XNF8_DEFAULT_GROUP    64u
#define XNF8_MAX_GROUP        256u
#define XNF8_PACKET_HDR_BYTES 16u

/* Mode flags */
#define XNF8_MODE_RAW         0u
#define XNF8_MODE_SPLIT_RANS  1u

#define XNF8_EXP_RAW          0u
#define XNF8_EXP_RANS16_4S    1u

#define XNF8_SC_RAW           0u
#define XNF8_SC_PALETTE       1u
#define XNF8_SC_RLE_PALETTE   2u

#define XNF8_FLAG_CRC32C      (1u << 0)

/* Status codes */
#define XNF8_OK               0
#define XNF8_ERR_ARG         -1
#define XNF8_ERR_FMT         -2
#define XNF8_ERR_IO          -3
#define XNF8_ERR_NOMEM       -4
#define XNF8_ERR_BOUNDS      -5
#define XNF8_ERR_CRC         -6

typedef struct xnf8_header {
    uint64_t magic;
    uint32_t version;
    uint32_t group_rows;
    uint64_t layer;
    uint64_t lo;
    uint64_t hi;
    uint64_t total_rows;
    uint64_t row_bytes;
    uint64_t sector_align;
    uint64_t num_groups;
    uint64_t index_off;
    uint64_t data_off;
    uint64_t raw_payload_bytes;
    uint64_t flags;
} xnf8_header_t;

/*
 * Fast IEEE/Castagnoli CRC32C (portable software implementation).
 */
uint32_t xnf8_crc32c(const uint8_t *data, size_t len);

/*
 * Maximum buffer size needed by xnf8_compress_group for `rows` rows.
 */
size_t xnf8_max_compressed_size(uint32_t rows);

/*
 * Compress `rows` (1..XNF8_MAX_GROUP) of 264-byte Engram records (raw_len = rows * 264).
 * Always succeeds if dst_cap >= xnf8_max_compressed_size(rows) (or raw_len + 16),
 * falling back to XNF8_MODE_RAW whenever split compression does not strictly shrink.
 * Returns number of bytes written to dst, or negative XNF8_ERR_*.
 */
int xnf8_compress_group(
    const uint8_t *src,
    uint32_t rows,
    uint8_t *dst,
    size_t dst_cap,
    uint32_t flags
);

/*
 * Decompress a single XNF8 packet (from `src` of length `src_len`, which may be
 * 512B-sector padded) into `dst` (rows * 264 bytes).
 * Returns XNF8_OK on success, or negative XNF8_ERR_*.
 */
int xnf8_decompress_group(
    const uint8_t *src,
    size_t src_len,
    uint32_t rows,
    uint8_t *dst,
    size_t dst_cap
);

/*
 * Parse & validate a 4096-byte XNF8 header against the file's total byte size.
 */
int xnf8_parse_header(const uint8_t *buf4096, uint64_t file_size, xnf8_header_t *out);

/*
 * Serialize an xnf8_header_t into a zero-filled 4096-byte buffer.
 */
void xnf8_write_header(const xnf8_header_t *h, uint8_t *buf4096);

/*
 * Pack a TensorFold DSV41EN1 Engram `.bin` shard (4096 B header + rows * 264 B)
 * into a 512B-sector-aligned `.xnf8` file using `threads` worker threads (0 = auto).
 * If `verify_roundtrip` != 0, every compressed group is immediately decompressed
 * and checked with memcmp() against the input buffer during packing.
 */
int xnf8_pack_engram_bin(
    const char *in_bin_path,
    const char *out_xnf8_path,
    uint32_t group_rows,
    int threads,
    int verify_roundtrip,
    uint64_t *out_raw_bytes,
    uint64_t *out_xnf8_bytes
);

/*
 * Streaming full-shard lossless verification:
 * Decodes every group in `xnf8_path` and checks memcmp() == 0 against `in_bin_path`.
 */
int xnf8_verify_engram_pair(
    const char *in_bin_path,
    const char *xnf8_path,
    uint64_t *out_rows_checked,
    uint64_t *out_bad_rows
);

/*
 * Lightweight random-access reader handle for `.xnf8` shards (C/Python bindings).
 */
/* Open-mode flags for xnf8_open_ex */
#define XNF8_OPEN_BUFFERED      0u
#define XNF8_OPEN_DIRECT        (1u << 0) /* O_DIRECT / F_NOCACHE with buffered fallback */
#define XNF8_OPEN_DIRECT_STRICT (1u << 1) /* Fail with XNF8_ERR_IO if direct I/O unavailable */
#define XNF8_OPEN_DONTNEED      (1u << 2) /* POSIX_FADV_DONTNEED after buffered reads */

typedef struct xnf8_file {
    int fd;
    xnf8_header_t hdr;
    uint32_t *sector_off; /* length = hdr.num_groups + 1 */
    uint64_t file_size;
    uint32_t open_flags;
    int is_direct;
} xnf8_file_t;

int xnf8_open(const char *path, xnf8_file_t *xf);
int xnf8_open_ex(const char *path, uint32_t open_flags, xnf8_file_t *xf);
void xnf8_close(xnf8_file_t *xf);
int xnf8_read_group(const xnf8_file_t *xf, uint64_t group_idx, uint8_t *dst_rows, size_t dst_cap);
int xnf8_read_groups_batch(
    const xnf8_file_t *xf,
    const uint64_t *group_ids,
    size_t count,
    uint8_t *dst_rows_buf,
    size_t group_stride,
    size_t *out_unique_reads
);
int xnf8_read_rows(const xnf8_file_t *xf, uint64_t local_row_start, uint64_t count, uint8_t *dst_rows);

/*
 * Scatter-decode sorted global rows from pre-fetched multi-extent I/O buffers
 * into contiguous 264-byte output rows using a persistent pthread worker pool.
 *
 * For tiny batches (< 64 rows), executes inline on the calling thread with zero
 * mutex/condvar overhead. Pass num_threads = 0 for auto min(16, nprocs).
 */
typedef struct {
    uint64_t off;
    uint64_t len;
    size_t   at;
} xnf8_io_extent_t;

int xnf8_scatter_rows_mt(
    const uint8_t *io_buf,
    size_t io_buf_len,
    const xnf8_io_extent_t *exts,
    size_t n_exts,
    const uint32_t *sector_off,
    uint64_t data_off,
    uint64_t shard_lo,
    uint64_t shard_hi,
    uint32_t group_rows,
    const uint64_t *sorted_global_rows,
    size_t n_rows,
    uint8_t *dst_rows,
    int num_threads /* 0 = auto min(16, nprocs) */
);

/*
 * Merge two contiguous XNF8 shards [0, split) and [split, total_rows) into a
 * single TP=1 shard [0, total_rows).
 *
 * Fast-copies r0's aligned leading groups verbatim (zero decompression), then
 * re-slices r0's partial tail group (if split % group_rows != 0) together with
 * streamed chunks of r1 onto aligned group_rows boundaries. Uses
 * POSIX_FADV_DONTNEED (and sync_file_range on Linux) to keep page-cache bloat ~0.
 */
int xnf8_merge_shards(
    const char *r0_path,
    const char *r1_path,
    const char *out_path,
    int threads,
    int verify,
    uint64_t *out_total_rows,
    uint64_t *out_xnf8_bytes
);

#ifdef __cplusplus
}
#endif

#endif /* XENO_FP8_H */
