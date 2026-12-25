#include "mm-blackwell-lt.cuh"
#include "common-arch.cuh"
#include "common-float.cuh"
#include "dequantize.cuh"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

namespace {

static bool blackwell_lt_disabled() {
    static const bool disabled = []() {
        const char * env = std::getenv("GGML_CUDA_NO_MXFP8_PREFILL");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return disabled;
}

static int64_t blackwell_lt_min_n() {
    static const int64_t min_n = []() {
        const char * env = std::getenv("GGML_CUDA_MXFP8_MIN_N");
        if (env != nullptr) {
            const int v = std::atoi(env);
            if (v >= 16) {
                return int64_t(v);
            }
        }
        // Measured crossover on RTX 5070 Ti (sm_120) vs MMQ:
        // N=64..128: MMQ wins (bandwidth-bound weight dequant); N>=256: MXFP8 wins (+28% at N=512).
        return int64_t(256);
    }();
    return min_n;
}

static size_t blackwell_lt_panel_budget_bytes() {
    static const size_t budget = []() {
        const char * env = std::getenv("GGML_CUDA_MXFP8_PANEL_MB");
        if (env != nullptr) {
            const int mb = std::atoi(env);
            if (mb >= 8 && mb <= 256) {
                return size_t(mb) * 1024u * 1024u;
            }
        }
        // 34 MiB keeps dequantized E4M3 weight panels resident in the 48 MiB L2 cache:
        // fits (6656, 4096) & (4096, 6656) in 1 shot, and splits (6656, 19968) & (19968, 6656) into 4 equal chunks.
        return size_t(34u) * 1024u * 1024u;
    }();
    return budget;
}

static size_t blackwell_lt_ws_bytes() {
    static const size_t ws = []() {
        const char * env = std::getenv("GGML_CUDA_MXFP8_WS_MB");
        if (env != nullptr) {
            const int mb = std::atoi(env);
            if (mb >= 0 && mb <= 64) {
                return size_t(mb) * 1024u * 1024u;
            }
        }
        return size_t(16u) * 1024u * 1024u;
    }();
    return ws;
}

__host__ __device__ __forceinline__ size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

// cuBLASLt VEC32_UE8M0 128x4 swizzled scale factor tile layout (512 bytes per tile).
__device__ __forceinline__ size_t sf_swizzle_off(int r, int kb, int kb_pad) {
    const int rt      = r >> 7;
    const int rm      = r & 127;
    const int kt      = kb >> 2;
    const int rk      = kb & 3;
    const int outer_m = rm & 31;
    const int inner_m = rm >> 5;
    return (size_t(rt) * size_t(kb_pad >> 2) + size_t(kt)) * 512u +
           size_t(outer_m) * 16u + size_t(inner_m) * 4u + size_t(rk);
}

// Compute UE8M0 power-of-2 block scale S = 2^e >= amax / 448 and inv = 2^-e.
__device__ __forceinline__ void amax_to_ue8m0(float amax, uint8_t & ue8m0, float & inv) {
    if (amax > 0.0f && isfinite(amax)) {
        const float    req = amax * (1.0f / 448.0f);
        const uint32_t u   = __float_as_uint(req);
        int            e   = int((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) {
            ++e;
        }
        e     = max(-126, min(126, e));
        ue8m0 = uint8_t(e + 127);
        inv   = __uint_as_float(uint32_t(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv   = 0.0f;
    }
}

// Exact exponent split for Q8_0: d = m_d * 2^(ue8m0 - 127) with |m_d| in [1, 2), so |m_d * q8| < 256 <= 448.
__device__ __forceinline__ void split_scale_ue8m0(float scale, uint8_t & ue8m0, float & m_d) {
    const float    a     = fabsf(scale);
    const uint32_t u     = __float_as_uint(a);
    const uint32_t exp_b = (u >> 23) & 0xFFu;
    if (exp_b == 0u || exp_b == 255u) {
        ue8m0 = 1u;
        m_d   = 0.0f;
        return;
    }
    ue8m0 = uint8_t(exp_b);
    const uint32_t sign_bit = __float_as_uint(scale) & 0x80000000u;
    m_d = __uint_as_float(sign_bit | (u & 0x007FFFFFu) | 0x3F800000u);
}

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return __nv_fp8x2_e4m3(make_float2(a, b)).__x;
#endif
}

__device__ __forceinline__ uint2 pack8_f32_to_e4m3(const float (&v)[8], float inv) {
    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv, v[1] * inv);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv, v[3] * inv);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv, v[5] * inv);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv, v[7] * inv);
    return make_uint2(uint32_t(p0) | (uint32_t(p1) << 16),
                      uint32_t(p2) | (uint32_t(p3) << 16));
}

__device__ __forceinline__ uint2 pack8_f32_to_e4m3_unit(const float (&v)[8]) {
    const uint16_t p0 = cvt_e4m3x2_f32(v[0], v[1]);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2], v[3]);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4], v[5]);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6], v[7]);
    return make_uint2(uint32_t(p0) | (uint32_t(p1) << 16),
                      uint32_t(p2) | (uint32_t(p3) << 16));
}

__device__ __forceinline__ uint16_t ld_u16_u(const uint8_t * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t *>(p));
    }
    return uint16_t(__ldg(p)) | (uint16_t(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_u(const uint8_t * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t *>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t *>(p + 2));
        return uint32_t(lo) | (uint32_t(hi) << 16);
    }
    return uint32_t(__ldg(p)) |
           (uint32_t(__ldg(p + 1)) << 8) |
           (uint32_t(__ldg(p + 2)) << 16) |
           (uint32_t(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint2 ld_u64_fast(const uint8_t * p, bool aligned8) {
    if (aligned8) {
        return __ldg(reinterpret_cast<const uint2 *>(p));
    }
    return make_uint2(ld_u32_u(p), ld_u32_u(p + 4));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t * p) {
    return __half2float(__ushort_as_half(ld_u16_u(p)));
}

// Quantize F32 activations [N, K] row-major -> E4M3 [rows_fp8, K] + swizzled UE8M0 [rows_pad, kb_pad].
// 4 threads per 32-element block (8 floats -> STG.64), 256 threads = 2048 contiguous bytes/CTA.
__global__ void __launch_bounds__(256) k_quant_f32_to_mxfp8(
        const float * __restrict__ x_f32, int N, int rows_fp8, int rows_pad,
        int K, int nb, int kb_pad, bool aligned16,
        uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
    const int tid        = int(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub        = tid & 3;
    const int kb         = int(blockIdx.y) * 64 + blk_in_cta;
    const int r          = int(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) {
        return;
    }

    if (r >= N || kb >= nb) {
        if (r < rows_fp8 && kb < nb) {
            *reinterpret_cast<uint2 *>(out_fp8 + size_t(r) * size_t(K) + size_t(kb) * 32u + size_t(sub) * 8u) =
                make_uint2(0u, 0u);
        }
        if (sub == 0) {
            out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        }
        return;
    }

    const size_t base = size_t(r) * size_t(K) + size_t(kb) * 32u + size_t(sub) * 8u;
    float v[8];
    if (aligned16) {
        const float4 a = __ldg(reinterpret_cast<const float4 *>(x_f32 + base));
        const float4 b = __ldg(reinterpret_cast<const float4 *>(x_f32 + base + 4));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __ldg(x_f32 + base + i);
        }
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = isfinite(v[i]) ? v[i] : 0.0f;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float   inv   = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);

    *reinterpret_cast<uint2 *>(out_fp8 + base) = pack8_f32_to_e4m3(v, inv);
    if (sub == 0) {
        out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
    }
}

// Fused IQ3_XXS -> E4M3 + swizzled UE8M0 (4 threads per 32-elem sub-block, 2048 contiguous E4M3 bytes/CTA).
__global__ void __launch_bounds__(256) k_dequant_iq3_xxs_to_mxfp8(
        const uint8_t * __restrict__ w, size_t row_bytes, int rows, int rows_pad,
        int K, int nb, int kb_pad,
        uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
    const int tid        = int(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub        = tid & 3;
    const int kb         = int(blockIdx.y) * 64 + blk_in_cta;
    const int r          = int(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) {
        return;
    }

    if (r >= rows || kb >= nb) {
        if (sub == 0) {
            out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        }
        return;
    }

    const int       sb  = kb >> 3;
    const int       ib  = kb & 7;
    const uint8_t * blk = w + size_t(r) * row_bytes + size_t(sb) * sizeof(block_iq3_xxs);

    const float    d     = ld_f16_f32(blk);
    const uint16_t gi    = ld_u16_u(blk + 2u + ib * 8 + 2 * sub);
    const uint32_t g0    = iq3xxs_grid[gi & 0xFFu];
    const uint32_t g1    = iq3xxs_grid[gi >> 8];
    const uint32_t aux32 = ld_u32_u(blk + 66u + ib * 4);
    const float    sc    = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint8_t  signs = ksigns_iq2xs[(aux32 >> (7 * sub)) & 127u];

    const uint32_t gmax4 = __vmaxu4(g0, g1);
    uint32_t       mg    = max(max(gmax4 & 0xFFu, (gmax4 >> 8) & 0xFFu),
                               max((gmax4 >> 16) & 0xFFu, gmax4 >> 24));
    mg = max(mg, __shfl_xor_sync(0xffffffffu, mg, 1));
    mg = max(mg, __shfl_xor_sync(0xffffffffu, mg, 2));

    const float amax  = fabsf(sc) * float(mg);
    uint8_t     ue8m0 = 1u;
    float       inv   = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);
    const float eff_sc = (inv == 0.0f) ? 0.0f : (sc * inv);

    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m0 = eff_sc * float((g0 >> (8 * j)) & 0xFFu);
        const float m1 = eff_sc * float((g1 >> (8 * j)) & 0xFFu);
        v[j]     = ((signs >> j) & 1u)       ? -m0 : m0;
        v[j + 4] = ((signs >> (j + 4)) & 1u) ? -m1 : m1;
    }

    const size_t out_off = size_t(r) * size_t(K) + size_t(kb) * 32u + size_t(sub) * 8u;
    *reinterpret_cast<uint2 *>(out_fp8 + out_off) = pack8_f32_to_e4m3_unit(v);
    if (sub == 0) {
        out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
    }
}

// Fused Q8_0 -> E4M3 + swizzled UE8M0 (zero warp reduction via exact exponent split).
__global__ void __launch_bounds__(256) k_dequant_q8_0_to_mxfp8(
        const uint8_t * __restrict__ w, size_t row_bytes, int rows, int rows_pad,
        int K, int nb, int kb_pad,
        uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
    const int tid        = int(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub        = tid & 3;
    const int kb         = int(blockIdx.y) * 64 + blk_in_cta;
    const int r          = int(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) {
        return;
    }

    if (r >= rows || kb >= nb) {
        if (sub == 0) {
            out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        }
        return;
    }

    const uint8_t * blk   = w + size_t(r) * row_bytes + size_t(kb) * sizeof(block_q8_0);
    const float     d     = ld_f16_f32(blk);
    uint8_t         ue8m0 = 1u;
    float           m_d   = 0.0f;
    split_scale_ue8m0(d, ue8m0, m_d);

    const uint8_t * qp = blk + 2u + sub * 8;
    const uint32_t  q0 = ld_u32_u(qp);
    const uint32_t  q1 = ld_u32_u(qp + 4);
    const uint16_t  p0 = cvt_e4m3x2_f32(m_d * float(int8_t(q0 & 0xFFu)),
                                        m_d * float(int8_t((q0 >> 8) & 0xFFu)));
    const uint16_t  p1 = cvt_e4m3x2_f32(m_d * float(int8_t((q0 >> 16) & 0xFFu)),
                                        m_d * float(int8_t((q0 >> 24) & 0xFFu)));
    const uint16_t  p2 = cvt_e4m3x2_f32(m_d * float(int8_t(q1 & 0xFFu)),
                                        m_d * float(int8_t((q1 >> 8) & 0xFFu)));
    const uint16_t  p3 = cvt_e4m3x2_f32(m_d * float(int8_t((q1 >> 16) & 0xFFu)),
                                        m_d * float(int8_t((q1 >> 24) & 0xFFu)));

    const size_t out_off = size_t(r) * size_t(K) + size_t(kb) * 32u + size_t(sub) * 8u;
    *reinterpret_cast<uint2 *>(out_fp8 + out_off) =
        make_uint2(uint32_t(p0) | (uint32_t(p1) << 16),
                   uint32_t(p2) | (uint32_t(p3) << 16));
    if (sub == 0) {
        out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
    }
}

// Fused Q4_K -> E4M3 + swizzled UE8M0.
__global__ void __launch_bounds__(256) k_dequant_q4_k_to_mxfp8(
        const uint8_t * __restrict__ w, size_t row_bytes, int rows, int rows_pad,
        int K, int nb, int kb_pad, bool aligned8,
        uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
    const int tid        = int(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub        = tid & 3;
    const int kb         = int(blockIdx.y) * 64 + blk_in_cta;
    const int r          = int(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) {
        return;
    }

    if (r >= rows || kb >= nb) {
        if (sub == 0) {
            out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        }
        return;
    }

    const int       sb  = kb >> 3;
    const int       ib  = kb & 7;
    const uint8_t * blk = w + size_t(r) * row_bytes + size_t(sb) * sizeof(block_q4_K);

    const uint32_t dm   = ld_u32_u(blk);
    const float    d    = __half2float(__ushort_as_half(uint16_t(dm & 0xFFFFu)));
    const float    dmin = __half2float(__ushort_as_half(uint16_t(dm >> 16)));
    uint8_t        sc_u = 0, mn_u = 0;
    get_scale_min_k4(ib, blk + 4u, sc_u, mn_u);
    const float    dl   = d * float(sc_u);
    const float    ml   = dmin * float(mn_u);

    const int      pair = ib >> 1;
    const bool     hi   = (ib & 1) != 0;
    const uint2    q    = ld_u64_fast(blk + 16u + 32 * pair + sub * 8, aligned8);
    const uint32_t q0   = hi ? (q.x >> 4) : q.x;
    const uint32_t q1   = hi ? (q.y >> 4) : q.y;

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j]     = fmaf(dl, float((q0 >> (8 * j)) & 0x0Fu), -ml);
        v[j + 4] = fmaf(dl, float((q1 >> (8 * j)) & 0x0Fu), -ml);
        amax = fmaxf(amax, fmaxf(fabsf(v[j]), fabsf(v[j + 4])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float   inv   = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);

    const size_t out_off = size_t(r) * size_t(K) + size_t(kb) * 32u + size_t(sub) * 8u;
    *reinterpret_cast<uint2 *>(out_fp8 + out_off) = pack8_f32_to_e4m3(v, inv);
    if (sub == 0) {
        out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
    }
}

// Repack N_rem (1..15) rows of swizzled UE8M0 scale factors starting at r_off into a fresh 128-row SF block.
__global__ void __launch_bounds__(256) k_copy_sf_tail(
        const uint8_t * __restrict__ src_sf, uint8_t * __restrict__ dst_sf,
        int r_off, int n_rem, int kb_pad) {
    const int total  = 128 * kb_pad;
    const int stride = int(gridDim.x) * 256;
    for (int idx = int(blockIdx.x) * 256 + int(threadIdx.x); idx < total; idx += stride) {
        const int     r   = idx / kb_pad;
        const int     kb  = idx - r * kb_pad;
        const uint8_t val = (r < n_rem) ? src_sf[sf_swizzle_off(r_off + r, kb, kb_pad)] : uint8_t(0x7Fu);
        dst_sf[sf_swizzle_off(r, kb, kb_pad)] = val;
    }
}

// Scatter-copy N_rem (1..15) columns of tile_m outputs from contiguous tail_y[tile_m, 16] -> dst_tail[tile_m, N_rem] (ldc).
__global__ void __launch_bounds__(256) k_copy_tail_cols(
        const float * __restrict__ src, float * __restrict__ dst,
        int n_rem, int tile_m, int ldc) {
    const int row = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int col = int(blockIdx.y);
    if (col >= n_rem || row >= tile_m) {
        return;
    }
    dst[size_t(col) * size_t(ldc) + size_t(row)] =
        src[size_t(col) * size_t(tile_m) + size_t(row)];
}

// Vectorized L2-hot SwiGLU on a contiguous [tile_m, n_cols] staging pair -> strided dst_glu [M, n_cols] (ldc_glu).
// Requires tile_m % 4 == 0, ldc_glu % 4 == 0, and 16-byte aligned pointers (always true for MXFP8 tiles).
__global__ void __launch_bounds__(256) k_swiglu_chunk_f4(
        const float4 * __restrict__ gate_buf,
        const float4 * __restrict__ up_buf,
        float4 * __restrict__ dst_glu,
        int tile_m4, int n_cols, int ldc_glu4) {
    const int row4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int col  = int(blockIdx.y);
    if (col >= n_cols || row4 >= tile_m4) {
        return;
    }
    const size_t sidx = size_t(col) * size_t(tile_m4) + size_t(row4);
    const float4 g    = gate_buf[sidx];
    const float4 u    = up_buf[sidx];
    float4       o;
    o.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    o.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    o.z = (g.z / (1.0f + expf(-g.z))) * u.z;
    o.w = (g.w / (1.0f + expf(-g.w))) * u.w;
    dst_glu[size_t(col) * size_t(ldc_glu4) + size_t(row4)] = o;
}

// Per-shape cuBLASLt MXFP8 (VEC32_UE8M0) heuristic cache.
// Intentionally heap-allocated singleton to avoid Windows atexit CUDA teardown hazards.
struct MxFp8PlanCache {
    struct CachedPlan {
        cublasLtMatmulDesc_t   desc         = nullptr;
        cublasLtMatrixLayout_t lA           = nullptr;
        cublasLtMatrixLayout_t lB           = nullptr;
        cublasLtMatrixLayout_t lD           = nullptr;
        cublasLtMatmulAlgo_t   algo         = {};
        size_t                 req_ws_bytes = 0;
        bool                   ok           = false;
    };

    struct Key {
        int device = 0;
        int n_eff  = 0;
        int tile_m = 0;
        int K      = 0;
        int ldc    = 0;
        bool operator==(const Key & o) const noexcept {
            return device == o.device && n_eff == o.n_eff && tile_m == o.tile_m && K == o.K && ldc == o.ldc;
        }
    };

    struct KeyHash {
        size_t operator()(const Key & k) const noexcept {
            size_t h = size_t(k.device) * 11400714819323198485ull;
            h ^= size_t(k.n_eff)  * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= size_t(k.tile_m) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= size_t(k.K)      * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= size_t(k.ldc)    * 668265263u  + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };

    std::mutex                                   mu;
    std::unordered_map<Key, CachedPlan, KeyHash> plans;

    static MxFp8PlanCache & instance() {
        static MxFp8PlanCache * inst = new MxFp8PlanCache();
        return *inst;
    }

    void evict_all_locked() {
        for (auto & kv : plans) {
            if (kv.second.lD)   { cublasLtMatrixLayoutDestroy(kv.second.lD); }
            if (kv.second.lB)   { cublasLtMatrixLayoutDestroy(kv.second.lB); }
            if (kv.second.lA)   { cublasLtMatrixLayoutDestroy(kv.second.lA); }
            if (kv.second.desc) { cublasLtMatmulDescDestroy(kv.second.desc); }
        }
        plans.clear();
    }

    bool run_matmul(int device, cublasLtHandle_t lt, void * lt_ws, size_t lt_ws_bytes,
                    const uint8_t * w_fp8, const uint8_t * w_sf,
                    const uint8_t * a_fp8, const uint8_t * a_sf,
                    float * y_f32, int n_eff, int tile_m, int K, int ldc,
                    cudaStream_t stream) {
        if (!lt || !w_fp8 || !w_sf || !a_fp8 || !a_sf || !y_f32) {
            return false;
        }
        if (n_eff <= 0 || tile_m <= 0 || K <= 0 || ldc < tile_m) {
            return false;
        }
        if ((n_eff & 15) != 0 || (tile_m & 15) != 0 || (K & 31) != 0 || (ldc & 3) != 0) {
            return false;
        }

        const Key key{ device, n_eff, tile_m, K, ldc };
        std::lock_guard<std::mutex> lock(mu);

        auto it = plans.find(key);
        if (it == plans.end()) {
            if (plans.size() >= 512) {
                evict_all_locked();
            }

            CachedPlan plan{};
            const cublasOperation_t           opT = CUBLAS_OP_T;
            const cublasOperation_t           opN = CUBLAS_OP_N;
            const cublasLtMatmulMatrixScale_t sm  = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            const void *                      pSA = w_sf;
            const void *                      pSB = a_sf;

            cublasStatus_t st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pSA, sizeof(pSA));
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB));
            }

            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, tile_m, K);
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, K, n_eff, K);
            }
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatrixLayoutCreate(&plan.lD, CUDA_R_32F, tile_m, n_eff, ldc);
            }

            if (st == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
                    cublasLtMatmulHeuristicResult_t hrs[4]{};
                    int                             nres = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(
                            lt, plan.desc, plan.lA, plan.lB, plan.lD, plan.lD,
                            pref, 4, hrs, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (hrs[i].state == CUBLAS_STATUS_SUCCESS && hrs[i].workspaceSize <= lt_ws_bytes) {
                                plan.algo         = hrs[i].algo;
                                plan.req_ws_bytes = hrs[i].workspaceSize;
                                plan.ok           = true;
                                break;
                            }
                        }
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }

            if (!plan.ok) {
                if (plan.lD)   { cublasLtMatrixLayoutDestroy(plan.lD); plan.lD = nullptr; }
                if (plan.lB)   { cublasLtMatrixLayoutDestroy(plan.lB); plan.lB = nullptr; }
                if (plan.lA)   { cublasLtMatrixLayoutDestroy(plan.lA); plan.lA = nullptr; }
                if (plan.desc) { cublasLtMatmulDescDestroy(plan.desc); plan.desc = nullptr; }
            }
            it = plans.emplace(key, plan).first;
        }

        const CachedPlan & plan = it->second;
        if (!plan.ok || lt_ws_bytes < plan.req_ws_bytes) {
            return false;
        }

        const void * pSA = w_sf;
        const void * pSB = a_sf;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pSA, sizeof(pSA)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        return cublasLtMatmul(lt, plan.desc, &alpha, w_fp8, plan.lA, a_fp8, plan.lB, &beta,
                              y_f32, plan.lD, y_f32, plan.lD, &plan.algo, lt_ws, lt_ws_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    }
};

static bool dequant_tile_to_mxfp8(
        ggml_type type, const uint8_t * raw_w, size_t row_bytes, int m_off, int tile_m,
        int K, int nb, int kb_pad, uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t stream) {
    const uint8_t * src      = raw_w + size_t(m_off) * row_bytes;
    const int       rows_pad = (tile_m + 127) & ~127;
    const dim3      grid(unsigned(rows_pad), unsigned((kb_pad + 63) / 64));

    switch (type) {
        case GGML_TYPE_IQ3_XXS:
            k_dequant_iq3_xxs_to_mxfp8<<<grid, 256, 0, stream>>>(
                src, row_bytes, tile_m, rows_pad, K, nb, kb_pad, out_fp8, out_sf);
            return cudaGetLastError() == cudaSuccess;
        case GGML_TYPE_Q8_0:
            k_dequant_q8_0_to_mxfp8<<<grid, 256, 0, stream>>>(
                src, row_bytes, tile_m, rows_pad, K, nb, kb_pad, out_fp8, out_sf);
            return cudaGetLastError() == cudaSuccess;
        case GGML_TYPE_Q4_K: {
            const bool aligned8 = ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) && ((row_bytes & 7u) == 0u);
            k_dequant_q4_k_to_mxfp8<<<grid, 256, 0, stream>>>(
                src, row_bytes, tile_m, rows_pad, K, nb, kb_pad, aligned8, out_fp8, out_sf);
            return cudaGetLastError() == cudaSuccess;
        }
        default:
            return false;
    }
}

static int choose_m_chunk(int M, int K, int kb_pad, int n_rem, size_t panel_budget) {
    auto panel_bytes_for = [&](int rows) -> size_t {
        const size_t w_fp8_b = align256(size_t(rows) * size_t(K));
        const size_t w_sf_b  = align256(size_t((rows + 127) & ~127) * size_t(kb_pad));
        const size_t ty_b    = (n_rem > 0) ? align256(size_t(rows) * 16u * sizeof(float)) : 0u;
        return w_fp8_b + w_sf_b + ty_b;
    };

    if (panel_bytes_for(M) <= panel_budget) {
        return M;
    }

    const size_t per_row = size_t(K) + size_t(kb_pad) + (n_rem > 0 ? 16u * sizeof(float) : 0u);
    int m_chunk = int(panel_budget / per_row);
    if (m_chunk >= 128) {
        m_chunk &= ~127;
    } else {
        m_chunk &= ~15;
    }
    while (m_chunk > 16 && panel_bytes_for(m_chunk) > panel_budget) {
        m_chunk = (m_chunk > 128) ? ((m_chunk - 128) & ~127) : (m_chunk - 16);
    }
    if (m_chunk < 16) {
        m_chunk = std::min(M, 128);
    }
    const int n_chunks = (M + m_chunk - 1) / m_chunk;
    if (n_chunks > 1 && (M % n_chunks) == 0) {
        const int balanced = M / n_chunks;
        if ((balanced & 15) == 0 && panel_bytes_for(balanced) <= panel_budget) {
            m_chunk = balanced;
        }
    }
    return m_chunk;
}

} // namespace

bool ggml_cuda_should_use_blackwell_lt(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    if (cc < GGML_CUDA_CC_BLACKWELL || blackwell_lt_disabled()) {
        return false;
    }
    if (src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_IQ3_XXS && src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N < blackwell_lt_min_n() || K != src1->ne[0] || M != dst->ne[0] || N != dst->ne[1]) {
        return false;
    }
    if (M < 16 || (M & 15) != 0 || K < 256) {
        return false;
    }
    if ((src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_Q4_K) && (K & 255) != 0) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q8_0 && (K & 31) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous_1(dst)) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const int64_t ldc = int64_t(dst->nb[1] / sizeof(float));
    if (ldc < M || (ldc & 3) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(dst->data) & 15u) != 0u) {
        return false;
    }
    return true;
}

bool ggml_cuda_mul_mat_blackwell_lt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_use_blackwell_lt(src0, src1, dst, cc)) {
        return false;
    }

    const int K   = int(src0->ne[0]);
    const int M   = int(src0->ne[1]);
    const int N   = int(src1->ne[1]);
    const int ldc = int(dst->nb[1] / sizeof(float));

    const size_t row_bytes      = src0->nb[1];
    const int    nb             = K >> 5;
    const int    kb_pad         = (nb + 3) & ~3;
    const int    n_al           = N & ~15;
    const int    n_rem          = N - n_al;
    const int    n_fp8          = (N + 15) & ~15;
    const int    n_sf_rows      = (n_fp8 + 127) & ~127;
    const bool   need_sf_repack = (n_rem > 0) && ((n_al & 127) != 0);

    const int m_chunk = choose_m_chunk(M, K, kb_pad, n_rem, blackwell_lt_panel_budget_bytes());

    const size_t a_fp8_bytes = align256(size_t(n_fp8) * size_t(K));
    const size_t a_sf_bytes  = align256(size_t(n_sf_rows) * size_t(kb_pad));
    const size_t w_fp8_bytes = align256(size_t(m_chunk) * size_t(K));
    const size_t w_sf_bytes  = align256(size_t((m_chunk + 127) & ~127) * size_t(kb_pad));
    const size_t tail_sf_b   = need_sf_repack ? align256(128u * size_t(kb_pad)) : 0u;
    const size_t tail_y_b    = (n_rem > 0) ? align256(size_t(m_chunk) * 16u * sizeof(float)) : 0u;
    const size_t ws_bytes    = align256(blackwell_lt_ws_bytes());

    const size_t total_scratch = a_fp8_bytes + a_sf_bytes + w_fp8_bytes + w_sf_bytes + tail_sf_b + tail_y_b + ws_bytes;
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), total_scratch);
    uint8_t * base = scratch.get();

    uint8_t * a_fp8   = base;
    uint8_t * a_sf    = a_fp8 + a_fp8_bytes;
    uint8_t * w_fp8   = a_sf + a_sf_bytes;
    uint8_t * w_sf    = w_fp8 + w_fp8_bytes;
    uint8_t * tail_sf = need_sf_repack ? (w_sf + w_sf_bytes) : nullptr;
    float *   tail_y  = (n_rem > 0) ? reinterpret_cast<float *>(w_sf + w_sf_bytes + tail_sf_b) : nullptr;
    void *    lt_ws   = (ws_bytes > 0) ? static_cast<void *>(w_sf + w_sf_bytes + tail_sf_b + tail_y_b) : nullptr;

    cudaStream_t     stream = ctx.stream();
    cublasLtHandle_t lt     = ctx.cublaslt_handle();
    MxFp8PlanCache & cache  = MxFp8PlanCache::instance();

    const float * x_f32     = static_cast<const float *>(src1->data);
    const bool    aligned16 = (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u;
    const dim3    act_grid(unsigned(n_sf_rows), unsigned((kb_pad + 63) / 64));
    k_quant_f32_to_mxfp8<<<act_grid, 256, 0, stream>>>(
        x_f32, N, n_fp8, n_sf_rows, K, nb, kb_pad, aligned16, a_fp8, a_sf);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    const uint8_t * eff_tail_sf = nullptr;
    if (n_rem > 0) {
        if (need_sf_repack) {
            const int      sf_total = 128 * kb_pad;
            const unsigned sf_blks  = unsigned(std::min(32, (sf_total + 255) / 256));
            k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                a_sf, tail_sf, n_al, n_rem, kb_pad);
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
            eff_tail_sf = tail_sf;
        } else {
            eff_tail_sf = a_sf + size_t(n_al >> 7) * size_t(kb_pad >> 2) * 512u;
        }
    }

    const uint8_t * raw_w = static_cast<const uint8_t *>(src0->data);
    float *         y_f32 = static_cast<float *>(dst->data);

    for (int m_off = 0; m_off < M; m_off += m_chunk) {
        const int tile_m = std::min(m_chunk, M - m_off);

        if (!dequant_tile_to_mxfp8(src0->type, raw_w, row_bytes, m_off, tile_m, K, nb, kb_pad, w_fp8, w_sf, stream)) {
            return false;
        }

        if (n_al > 0) {
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8, a_sf,
                                  y_f32 + m_off, n_al, tile_m, K, ldc, stream)) {
                return false;
            }
        }

        if (n_rem > 0) {
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8 + size_t(n_al) * size_t(K), eff_tail_sf,
                                  tail_y, 16, tile_m, K, tile_m, stream)) {
                return false;
            }
            const dim3 tgrid(unsigned((tile_m + 255) / 256), unsigned(n_rem));
            k_copy_tail_cols<<<tgrid, 256, 0, stream>>>(
                tail_y, y_f32 + size_t(n_al) * size_t(ldc) + m_off, n_rem, tile_m, ldc);
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }
    }

    return true;
}

bool ggml_cuda_mul_mat_blackwell_lt_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (up == nullptr || gate == nullptr || glu == nullptr) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    if (src1 != gate->src[1] || w_up->type != w_gate->type ||
            !ggml_are_same_shape(w_up, w_gate) || !ggml_are_same_stride(w_up, w_gate)) {
        return false;
    }
    if (!ggml_cuda_should_use_blackwell_lt(w_up, src1, up, cc) ||
            !ggml_cuda_should_use_blackwell_lt(w_gate, src1, gate, cc)) {
        return false;
    }
    if (up->data == glu->data || gate->data == glu->data || up->data == gate->data) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(glu->data) & 15u) != 0u || (glu->nb[1] % (4u * sizeof(float))) != 0u) {
        return false;
    }

    const int K       = int(w_up->ne[0]);
    const int M       = int(w_up->ne[1]);
    const int N       = int(src1->ne[1]);
    const int ldc_glu = int(glu->nb[1] / sizeof(float));
    if (glu->ne[0] != M || glu->ne[1] != N || ldc_glu < M) {
        return false;
    }

    const size_t row_bytes      = w_up->nb[1];
    const int    nb             = K >> 5;
    const int    kb_pad         = (nb + 3) & ~3;
    const int    n_al           = N & ~15;
    const int    n_rem          = N - n_al;
    const int    n_fp8          = (N + 15) & ~15;
    const int    n_sf_rows      = (n_fp8 + 127) & ~127;
    const bool   need_sf_repack = (n_rem > 0) && ((n_al & 127) != 0);

    const int m_chunk = choose_m_chunk(M, K, kb_pad, 0, blackwell_lt_panel_budget_bytes());

    const size_t a_fp8_bytes = align256(size_t(n_fp8) * size_t(K));
    const size_t a_sf_bytes  = align256(size_t(n_sf_rows) * size_t(kb_pad));
    const size_t w_fp8_bytes = align256(size_t(m_chunk) * size_t(K));
    const size_t w_sf_bytes  = align256(size_t((m_chunk + 127) & ~127) * size_t(kb_pad));
    const size_t tail_sf_b   = need_sf_repack ? align256(128u * size_t(kb_pad)) : 0u;
    const size_t ws_bytes    = align256(blackwell_lt_ws_bytes());

    const size_t total_scratch = a_fp8_bytes + a_sf_bytes + w_fp8_bytes + w_sf_bytes + tail_sf_b + ws_bytes;
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), total_scratch);
    uint8_t * base = scratch.get();

    uint8_t * a_fp8   = base;
    uint8_t * a_sf    = a_fp8 + a_fp8_bytes;
    uint8_t * w_fp8   = a_sf + a_sf_bytes;
    uint8_t * w_sf    = w_fp8 + w_fp8_bytes;
    uint8_t * tail_sf = need_sf_repack ? (w_sf + w_sf_bytes) : nullptr;
    void *    lt_ws   = (ws_bytes > 0) ? static_cast<void *>(w_sf + w_sf_bytes + tail_sf_b) : nullptr;

    cudaStream_t     stream = ctx.stream();
    cublasLtHandle_t lt     = ctx.cublaslt_handle();
    MxFp8PlanCache & cache  = MxFp8PlanCache::instance();

    // 1. Quantize shared F32 activations ONCE for both gate and up projections.
    const float * x_f32     = static_cast<const float *>(src1->data);
    const bool    aligned16 = (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u;
    const dim3    act_grid(unsigned(n_sf_rows), unsigned((kb_pad + 63) / 64));
    k_quant_f32_to_mxfp8<<<act_grid, 256, 0, stream>>>(
        x_f32, N, n_fp8, n_sf_rows, K, nb, kb_pad, aligned16, a_fp8, a_sf);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    const uint8_t * eff_tail_sf = nullptr;
    if (n_rem > 0) {
        if (need_sf_repack) {
            const int      sf_total = 128 * kb_pad;
            const unsigned sf_blks  = unsigned(std::min(32, (sf_total + 255) / 256));
            k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                a_sf, tail_sf, n_al, n_rem, kb_pad);
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
            eff_tail_sf = tail_sf;
        } else {
            eff_tail_sf = a_sf + size_t(n_al >> 7) * size_t(kb_pad >> 2) * 512u;
        }
    }

    // Reuse gate->data and up->data as L2-hot contiguous [tile_m, n_al] staging buffers (zero extra VRAM).
    const uint8_t * raw_gate   = static_cast<const uint8_t *>(w_gate->data);
    const uint8_t * raw_up     = static_cast<const uint8_t *>(w_up->data);
    float *         gate_stage = static_cast<float *>(gate->data);
    float *         up_stage   = static_cast<float *>(up->data);
    float *         glu_dst    = static_cast<float *>(glu->data);

    // 2. For each M chunk: gate GEMM -> up GEMM -> L2-hot SwiGLU directly into glu->data + m_off.
    for (int m_off = 0; m_off < M; m_off += m_chunk) {
        const int tile_m  = std::min(m_chunk, M - m_off);
        const int tile_m4 = tile_m >> 2;

        if (!dequant_tile_to_mxfp8(w_gate->type, raw_gate, row_bytes, m_off, tile_m, K, nb, kb_pad, w_fp8, w_sf, stream)) {
            return false;
        }
        if (n_al > 0) {
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8, a_sf,
                                  gate_stage, n_al, tile_m, K, tile_m, stream)) {
                return false;
            }
        }

        if (!dequant_tile_to_mxfp8(w_up->type, raw_up, row_bytes, m_off, tile_m, K, nb, kb_pad, w_fp8, w_sf, stream)) {
            return false;
        }
        if (n_al > 0) {
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8, a_sf,
                                  up_stage, n_al, tile_m, K, tile_m, stream)) {
                return false;
            }
            const dim3 ggrid(unsigned((tile_m4 + 255) / 256), unsigned(n_al));
            k_swiglu_chunk_f4<<<ggrid, 256, 0, stream>>>(
                reinterpret_cast<const float4 *>(gate_stage),
                reinterpret_cast<const float4 *>(up_stage),
                reinterpret_cast<float4 *>(glu_dst + m_off),
                tile_m4, n_al, ldc_glu >> 2);
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }

        if (n_rem > 0) {
            // w_up is already dequantized in w_fp8/w_sf -> compute up tail first, then re-dequant gate for tail.
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8 + size_t(n_al) * size_t(K), eff_tail_sf,
                                  up_stage, 16, tile_m, K, tile_m, stream)) {
                return false;
            }
            if (!dequant_tile_to_mxfp8(w_gate->type, raw_gate, row_bytes, m_off, tile_m, K, nb, kb_pad, w_fp8, w_sf, stream)) {
                return false;
            }
            if (!cache.run_matmul(ctx.device, lt, lt_ws, ws_bytes,
                                  w_fp8, w_sf, a_fp8 + size_t(n_al) * size_t(K), eff_tail_sf,
                                  gate_stage, 16, tile_m, K, tile_m, stream)) {
                return false;
            }
            const dim3 tgrid(unsigned((tile_m4 + 255) / 256), unsigned(n_rem));
            k_swiglu_chunk_f4<<<tgrid, 256, 0, stream>>>(
                reinterpret_cast<const float4 *>(gate_stage),
                reinterpret_cast<const float4 *>(up_stage),
                reinterpret_cast<float4 *>(glu_dst + size_t(n_al) * size_t(ldc_glu) + m_off),
                tile_m4, n_rem, ldc_glu >> 2);
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }
    }

    return true;
}

#else

bool ggml_cuda_should_use_blackwell_lt(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
}

bool ggml_cuda_mul_mat_blackwell_lt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
}

bool ggml_cuda_mul_mat_blackwell_lt_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    GGML_UNUSED_VARS(ctx, up, gate, glu);
    return false;
}

#endif
