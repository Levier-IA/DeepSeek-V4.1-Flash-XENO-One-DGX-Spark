/*
 * xeno_xnf8_cuda.cu — Batched CUDA Decoder for XNF8 (FP8 E4M3 + UE8M0)
 *
 * SPDX-License-Identifier: MIT
 *
 * Designed for NVIDIA Blackwell sm_121 (DGX Spark GB10) and sm_75+:
 *   - 1 CUDA threadblock (128 threads) per XNF8 group packet
 *   - Shared-memory 1024-entry rANS16 slot2sym LUT
 *   - Bounded cudaMalloc staging buffers (NEVER cudaHostRegisterMapped on GB10)
 *   - Bit-exact output (memcmp == 0 vs xnf8_decompress_group on CPU)
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XNF8_ROW_VALUES       256u
#define XNF8_ROW_SCALES       8u
#define XNF8_ROW_BYTES        264u
#define XNF8_PACKET_HDR_BYTES 16u
#define XNF8_MODE_RAW         0u
#define XNF8_MODE_SPLIT_RANS  1u
#define XNF8_EXP_RAW          0u
#define XNF8_EXP_RANS16_4S    1u
#define XNF8_SC_RAW           0u
#define XNF8_SC_PALETTE       1u
#define XNF8_RANS_BITS        10u
#define XNF8_RANS_SCALE       1024u
#define XNF8_RANS_L           (1u << 23)

__device__ __forceinline__ uint16_t d_rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t d_rd_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

/*
 * Batched kernel: decodes `n_groups` packets addressed by `d_pkt_off[g]` & `d_pkt_len[g]`
 * into contiguous `d_out_rows + d_out_row_off[g] * 264`.
 */
__global__ void xnf8_decode_batch_kernel(
    const uint8_t * __restrict__ d_pkts,
    const uint64_t * __restrict__ d_pkt_off,
    const uint32_t * __restrict__ d_pkt_len,
    const uint32_t * __restrict__ d_rows,
    const uint64_t * __restrict__ d_out_off,
    uint8_t * __restrict__ d_out,
    int * __restrict__ d_err
) {
    const uint32_t g = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint8_t *src = d_pkts + d_pkt_off[g];
    const uint32_t src_len = d_pkt_len[g];
    const uint32_t rows = d_rows[g];
    const uint32_t raw_len = rows * XNF8_ROW_BYTES;
    uint8_t *dst = d_out + d_out_off[g];

    if (src_len < XNF8_PACKET_HDR_BYTES) {
        if (tid == 0) *d_err = -2;
        return;
    }

    const uint8_t mode = src[0];
    if (mode == XNF8_MODE_RAW) {
        const uint8_t *p = src + XNF8_PACKET_HDR_BYTES;
        for (uint32_t i = tid; i < raw_len; i += blockDim.x) dst[i] = p[i];
        return;
    }
    if (mode != XNF8_MODE_SPLIT_RANS) {
        if (tid == 0) *d_err = -2;
        return;
    }

    const uint8_t exp_mode = src[1];
    const uint8_t sc_mode = src[2];
    const uint32_t exp_len = d_rd_le32(src + 4);
    const uint32_t sc_len = d_rd_le32(src + 8);
    const uint32_t n_fp8 = rows * XNF8_ROW_VALUES;
    const uint32_t n_sm = n_fp8 >> 1;
    const uint32_t n_sc = rows * XNF8_ROW_SCALES;

    if (src_len < XNF8_PACKET_HDR_BYTES + n_sm + exp_len + sc_len) {
        if (tid == 0) *d_err = -5;
        return;
    }

    const uint8_t *sm4x2 = src + XNF8_PACKET_HDR_BYTES;
    const uint8_t *exp_src = sm4x2 + n_sm;
    const uint8_t *sc_src = exp_src + exp_len;

    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];
    __shared__ uint8_t  s_slot2sym[XNF8_RANS_SCALE];

    /* Decode exponents straight into the FP8 slots of dst (264-byte row stride) */
    if (exp_mode == XNF8_EXP_RANS16_4S) {
        if (tid == 0) {
            uint32_t sum = 0;
            for (int s = 0; s < 16; ++s) {
                uint16_t f = d_rd_le16(exp_src + s * 2);
                s_freq[s] = f;
                s_cum[s] = (uint16_t)sum;
                for (uint32_t j = 0; j < f && (sum + j) < XNF8_RANS_SCALE; ++j) {
                    s_slot2sym[sum + j] = (uint8_t)s;
                }
                sum += f;
            }
            if (sum != XNF8_RANS_SCALE) *d_err = -2;
        }
        __syncthreads();

        /* Thread 0 runs the 4-stream rANS decode (ILP across 4 uint32 states) and scatters nibbles */
        if (tid == 0) {
            uint32_t st[4];
            for (int k = 0; k < 4; ++k) st[k] = d_rd_le32(exp_src + 32 + k * 4);
            const uint8_t *ptr = exp_src + 48;
            const uint8_t *end = exp_src + exp_len;
            const uint32_t mask = XNF8_RANS_SCALE - 1u;
            for (uint32_t i = 0; i < n_fp8; i += 4) {
                uint32_t r = i >> 8;
                uint32_t c = i & 255u;
                uint8_t *row_dst = dst + r * XNF8_ROW_BYTES + c;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t x = st[k];
                    uint32_t slot = x & mask;
                    uint8_t s = s_slot2sym[slot];
                    uint8_t p = sm4x2[(i + k) >> 1];
                    uint8_t sm = ((k & 1) == 0) ? (p & 0x0Fu) : (uint8_t)(p >> 4);
                    row_dst[k] = (uint8_t)(((sm & 0x08u) << 4) | (s << 3) | (sm & 0x07u));
                    x = (uint32_t)s_freq[s] * (x >> XNF8_RANS_BITS) + (slot - s_cum[s]);
                    while (x < XNF8_RANS_L) {
                        if (ptr >= end) { *d_err = -5; return; }
                        x = (x << 8) | (uint32_t)(*ptr++);
                    }
                    st[k] = x;
                }
            }
        }
    } else if (exp_mode == XNF8_EXP_RAW) {
        for (uint32_t pair = tid; pair < n_sm; pair += blockDim.x) {
            uint32_t idx = pair << 1;
            uint32_t r = idx >> 8;
            uint32_t c = idx & 255u;
            uint8_t psm = sm4x2[pair];
            uint8_t pe  = exp_src[pair];
            uint8_t sm0 = psm & 0x0Fu, sm1 = (uint8_t)(psm >> 4);
            uint8_t e0  = pe & 0x0Fu,  e1  = (uint8_t)(pe >> 4);
            dst[r * XNF8_ROW_BYTES + c]     = (uint8_t)(((sm0 & 0x08u) << 4) | (e0 << 3) | (sm0 & 0x07u));
            dst[r * XNF8_ROW_BYTES + c + 1] = (uint8_t)(((sm1 & 0x08u) << 4) | (e1 << 3) | (sm1 & 0x07u));
        }
    } else {
        if (tid == 0) *d_err = -2;
        return;
    }

    /* Decode UE8M0 scales in parallel across threads */
    if (sc_mode == XNF8_SC_RAW) {
        for (uint32_t i = tid; i < n_sc; i += blockDim.x) {
            dst[(i >> 3) * XNF8_ROW_BYTES + XNF8_ROW_VALUES + (i & 7u)] = sc_src[i];
        }
    } else if (sc_mode == XNF8_SC_PALETTE) {
        uint8_t k = sc_src[0];
        if (k == 0 || k > 16) {
            if (tid == 0) *d_err = -2;
            return;
        }
        int bits = (k <= 1) ? 0 : (k <= 2) ? 1 : (k <= 4) ? 2 : 4;
        const uint8_t *pal = sc_src + 1;
        const uint8_t *p = sc_src + 1 + k;
        for (uint32_t i = tid; i < n_sc; i += blockDim.x) {
            uint8_t idx = 0;
            if (bits == 1) idx = (p[i >> 3] >> (i & 7u)) & 1u;
            else if (bits == 2) idx = (p[i >> 2] >> ((i & 3u) * 2u)) & 3u;
            else if (bits == 4) idx = (p[i >> 1] >> ((i & 1u) * 4u)) & 15u;
            dst[(i >> 3) * XNF8_ROW_BYTES + XNF8_ROW_VALUES + (i & 7u)] = pal[idx];
        }
    } else {
        if (tid == 0) *d_err = -2;
    }
}

extern "C" int xnf8_decode_batch_cuda(
    const uint8_t *h_pkts,
    size_t total_pkt_bytes,
    const uint64_t *h_pkt_off,
    const uint32_t *h_pkt_len,
    const uint32_t *h_rows,
    const uint64_t *h_out_off,
    uint32_t n_groups,
    uint8_t *h_out,
    size_t total_out_bytes,
    double *out_kernel_ms
) {
    if (n_groups == 0) return 0;

    uint8_t *d_pkts = nullptr, *d_out = nullptr;
    uint64_t *d_pkt_off = nullptr, *d_out_off = nullptr;
    uint32_t *d_pkt_len = nullptr, *d_rows = nullptr;
    int *d_err = nullptr;
    cudaEvent_t ev0, ev1;

    if (cudaMalloc(&d_pkts, total_pkt_bytes) != cudaSuccess) return -10;
    if (cudaMalloc(&d_out, total_out_bytes) != cudaSuccess) { cudaFree(d_pkts); return -10; }
    if (cudaMalloc(&d_pkt_off, n_groups * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_pkt_len, n_groups * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_rows, n_groups * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_out_off, n_groups * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_err, sizeof(int)) != cudaSuccess) {
        cudaFree(d_pkts); cudaFree(d_out); cudaFree(d_pkt_off); cudaFree(d_pkt_len);
        cudaFree(d_rows); cudaFree(d_out_off); cudaFree(d_err);
        return -10;
    }

    int zero = 0;
    cudaMemcpy(d_pkts, h_pkts, total_pkt_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pkt_off, h_pkt_off, n_groups * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pkt_len, h_pkt_len, n_groups * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rows, h_rows, n_groups * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_off, h_out_off, n_groups * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_err, &zero, sizeof(int), cudaMemcpyHostToDevice);

    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    xnf8_decode_batch_kernel<<<n_groups, 128>>>(d_pkts, d_pkt_off, d_pkt_len, d_rows, d_out_off, d_out, d_err);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_kernel_ms) *out_kernel_ms = (double)ms;

    int h_err = 0;
    cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_err == 0) cudaMemcpy(h_out, d_out, total_out_bytes, cudaMemcpyDeviceToHost);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_pkts); cudaFree(d_out); cudaFree(d_pkt_off); cudaFree(d_pkt_len);
    cudaFree(d_rows); cudaFree(d_out_off); cudaFree(d_err);
    return h_err;
}
