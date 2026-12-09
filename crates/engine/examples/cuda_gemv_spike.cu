// P4 cudarc spike kernels (ADR 0013): direct CUDA GEMV for Q4_K/Q5_K/Q6_K.
//
// Warp-per-row mapping: each warp computes one output element
// (blockIdx.x*8 + warp_id = row, blockIdx.y = token; block = 256 threads =
// 8 warps). Lane c handles 8 consecutive elements [8c, 8c+8) of every
// 256-element quant block: one u64 packed load (byte loads assembled for
// Q6_K, whose 210-byte stride is only 2-byte aligned), two float4
// activation loads, and an unrolled 8-element FMA loop. Block scales are
// decoded by lane 0 and broadcast with a shuffle; the partial sums are
// warp-shuffle reduced. No shared memory, no barriers.
//
// Packed layouts and scale unpacking mirror crates/engine/src/quant.rs
// exactly (dequant_q4_k / dequant_q5_k / dequant_q6_k + scale_min_k4);
// correctness is checked against the CPU dot_row reference by the host
// spike before any timing is trusted.
//
// Alignment: Q4_K (stride 144) and Q5_K (stride 176) block bases and the
// qs/qh offsets used here are 8-byte aligned by construction (row stride
// is nblocks*144 resp. *176, both multiples of 8); Q6_K uses u16 loads only.
//
// Compiled at runtime by NVRTC (cudarc `nvrtc` feature, libnvrtc 12.9 from
// the local pip venv) and JIT-loaded by the driver for sm_86. No nvcc, no
// CUDA headers: only device builtins are used, and f16 -> f32 conversion is
// done manually from bits.

__device__ __forceinline__ float f16_to_f32(unsigned int h) {
    unsigned int sign = (h >> 15) & 1u;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x3ffu;
    float out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = 0.0f;
        } else {
            float m = (float)mant * (1.0f / 1024.0f);
            int e = -14;
            while (m < 1.0f) {
                m *= 2.0f;
                e -= 1;
            }
            unsigned int bits = ((unsigned int)(e + 127) << 23);
            out = m * __int_as_float((int)bits);
        }
    } else if (exp == 31u) {
        unsigned int bits = (sign << 31) | (0xffu << 23) | (mant << 13);
        return __int_as_float((int)bits);
    } else {
        unsigned int bits =
            (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
        return __int_as_float((int)bits);
    }
    return sign ? -out : out;
}

__device__ __forceinline__ float block_scale(const unsigned char *blk,
                                             int offset) {
    unsigned int h = (unsigned int)blk[offset] |
                     ((unsigned int)blk[offset + 1] << 8);
    return f16_to_f32(h);
}

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char *q,
                                             int *sc, int *mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Broadcast a per-block float computed by lane 0 to the whole warp.
__device__ __forceinline__ float bcast0(float v, int lane) {
    return __shfl_sync(0xffffffffu, lane == 0 ? v : 0.0f, 0);
}

extern "C" __global__ void gemv_q4k(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y, int rows,
                                    int cols, int tokens) {
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    int token = (int)blockIdx.y;
    if (row >= rows || token >= tokens) {
        return;
    }
    int g = lane >> 3;             // 64-element group (8 lanes per group)
    int pos = (lane & 7) * 8;      // element offset within the group
    int high = pos >= 32 ? 1 : 0;
    int l0 = pos & 31;
    int j = 2 * g + high;

    const float *xrow = x + (size_t)token * (size_t)cols;
    int nblocks = cols >> 8;
    float acc = 0.0f;
#pragma unroll 4
    for (int qb = 0; qb < nblocks; ++qb) {
        const unsigned char *blk =
            w + ((size_t)row * (size_t)nblocks + (size_t)qb) * 144u;
        float d = bcast0(block_scale(blk, 0), lane);
        float dmin = bcast0(block_scale(blk, 2), lane);
        int sc, mn;
        scale_min_k4(j, blk + 4, &sc, &mn);
        float dsc = d * (float)sc;
        float mnv = dmin * (float)mn;

        unsigned long long pk =
            __ldcs((const unsigned long long *)(blk + 16 + g * 32 + l0));
        const float4 *x4 = (const float4 *)(xrow + qb * 256);
        float4 a0 = __ldg(x4 + 2 * lane);
        float4 a1 = __ldg(x4 + 2 * lane + 1);
        float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int shift = high * 4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = (int)((pk >> (8 * k + shift)) & 15ull);
            acc += (dsc * (float)q - mnv) * a[k];
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) {
        y[(size_t)token * (size_t)rows + (size_t)row] = acc;
    }
}

extern "C" __global__ void gemv_q5k(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y, int rows,
                                    int cols, int tokens) {
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    int token = (int)blockIdx.y;
    if (row >= rows || token >= tokens) {
        return;
    }
    int g = lane >> 3;
    int pos = (lane & 7) * 8;
    int high = pos >= 32 ? 1 : 0;
    int l0 = pos & 31;
    int j = 2 * g + high;
    int bitpos = 2 * g + high;

    const float *xrow = x + (size_t)token * (size_t)cols;
    int nblocks = cols >> 8;
    float acc = 0.0f;
#pragma unroll 4
    for (int qb = 0; qb < nblocks; ++qb) {
        const unsigned char *blk =
            w + ((size_t)row * (size_t)nblocks + (size_t)qb) * 176u;
        float d = bcast0(block_scale(blk, 0), lane);
        float dmin = bcast0(block_scale(blk, 2), lane);
        int sc, mn;
        scale_min_k4(j, blk + 4, &sc, &mn);
        float dsc = d * (float)sc;
        float mnv = dmin * (float)mn;

        unsigned long long pk =
            __ldcs((const unsigned long long *)(blk + 48 + g * 32 + l0));
        unsigned long long ph =
            __ldcs((const unsigned long long *)(blk + 16 + l0));
        const float4 *x4 = (const float4 *)(xrow + qb * 256);
        float4 a0 = __ldg(x4 + 2 * lane);
        float4 a1 = __ldg(x4 + 2 * lane + 1);
        float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int shift = high * 4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = (int)((pk >> (8 * k + shift)) & 15ull) +
                    (int)(((ph >> (8 * k + bitpos)) & 1ull) << 4);
            acc += (dsc * (float)q - mnv) * a[k];
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) {
        y[(size_t)token * (size_t)rows + (size_t)row] = acc;
    }
}

extern "C" __global__ void gemv_q6k(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y, int rows,
                                    int cols, int tokens) {
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    int token = (int)blockIdx.y;
    if (row >= rows || token >= tokens) {
        return;
    }
    int half = lane >> 4;          // lanes 0..15 first half, 16..31 second
    int pos = (lane & 15) * 8;     // element offset within the 128 half
    int seg = pos >> 5;            // four 32-element segments
    int l0 = pos & 31;
    int scidx = (l0 >> 4) + seg * 2;

    const float *xrow = x + (size_t)token * (size_t)cols;
    int nblocks = cols >> 8;
    float acc = 0.0f;
#pragma unroll 4
    for (int qb = 0; qb < nblocks; ++qb) {
        const unsigned char *blk =
            w + ((size_t)row * (size_t)nblocks + (size_t)qb) * 210u;
        float d = bcast0(block_scale(blk, 208), lane);
        const unsigned char *ql =
            blk + half * 64 + l0 + ((seg & 1) ? 32 : 0);
        const unsigned char *qh = blk + 128 + half * 32 + l0;
        const unsigned char *sc = blk + 192 + half * 8;
        float dsc = d * (float)(signed char)sc[scidx];

        // Assemble 8 packed bytes from u16 loads (210-byte stride is only
        // 2-byte aligned; all offsets here are even). A u32 fast path for
        // 4-aligned iterations was measured and discarded (no gain).
        const unsigned short *ql16 = (const unsigned short *)ql;
        const unsigned short *qh16 = (const unsigned short *)qh;
        unsigned long long pql =
            (unsigned long long)__ldcs(ql16 + 0) |
            ((unsigned long long)__ldcs(ql16 + 1) << 16) |
            ((unsigned long long)__ldcs(ql16 + 2) << 32) |
            ((unsigned long long)__ldcs(ql16 + 3) << 48);
        unsigned long long pqh =
            (unsigned long long)__ldcs(qh16 + 0) |
            ((unsigned long long)__ldcs(qh16 + 1) << 16) |
            ((unsigned long long)__ldcs(qh16 + 2) << 32) |
            ((unsigned long long)__ldcs(qh16 + 3) << 48);

        const float4 *x4 = (const float4 *)(xrow + qb * 256);
        float4 a0 = __ldg(x4 + 2 * lane);
        float4 a1 = __ldg(x4 + 2 * lane + 1);
        float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int nibshift = (seg >= 2) ? 4 : 0;
        int hbshift = seg * 2;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int nib = (int)((pql >> (8 * k + nibshift)) & 15ull);
            int hb = (int)(((pqh >> (8 * k + hbshift)) & 3ull) << 4);
            acc += dsc * (float)(nib + hb - 32) * a[k];
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) {
        y[(size_t)token * (size_t)rows + (size_t)row] = acc;
    }
}
