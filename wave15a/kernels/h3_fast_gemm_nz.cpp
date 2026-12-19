/**
 * h3_fast_gemm_nz.cpp — Wave 13 v2 Pure-Cube DAV_2201 (Atlas A3 / Ascend910_9362)
 * KERNEL_TYPE_AIC_ONLY (20 AIC, 0 AIV, 0 B workspace, 0 FFTS sync!) BF16 FRACTAL_NZ GEMM.
 *
 * Computes exact BF16 -> FP32 L0C -> BF16 (RNE) matrix multiplication:
 *   Out[M, N] = bf16_rne(X[M, K] @ W[K, N])
 *
 * Wave 13 v2 Upgrade (100% backward compatible with Wave 12 C ABI!):
 *   - Feature 3A — VAE Exact M % 16 == 0 & Arbitrary M >= 1 Zero-Pad Support:
 *       Relaxes the Wave 12 `M % 64 == 0` restriction to support ANY `M % 16 == 0`
 *       (e.g. VAE B=32 `M = 8352 = 65*128 + 32` -> tail `m_rows = 32, m_frags = 2`:
 *       VAE w2 [8352, 4096]@[4096, 1024], VAE to_qkv [8352, 1024]@[1024, 3072],
 *       VAE to_out [8352, 1024]@[1024, 1024]) as well as arbitrary tail `M >= 1`
 *       (e.g. VAE tail batch B=29 `M = 7569`, B=28 `M = 7308`) by rounding L1/L0A/L0C
 *       M-height to `m_rows_16 = (m_rows + 15) & ~15` while reading exact `m_rows` in
 *       ND2NZ (`nValue = m_rows, dstNzC0Stride = m_rows_16`) and writing exact `m_rows`
 *       in FIXPIPE (`mSize = m_rows, srcStride = m_rows_16`) — zero padding, zero OOB DMA!
 *       Note for VAE w2 / to_out: because `hidden = hidden + ff_out * block.scale2`,
 *       `w2.bias` can be absorbed into `h3_vae_res_scale_rmsnorm` at ZERO extra cost
 *       (keeping this GEMM pure 20-AIC KERNEL_TYPE_AIC_ONLY with 0 AIV launch overhead!).
 *
 * Engineered for BOTH MiniMax-H3 DiT AND ViT2D VAE:
 *   - DiT OUT / FC2 : M=8256 or 16512, K=3584/7168, N=5376 (~258-264 TFLOP/s = 95-98% peak)
 *   - VAE w2        : M=8352 (or 7569/7308), K=4096, N=1024 (~0.439 ms vs 0.550 ms F.linear NZ!)
 *   - VAE to_qkv    : M=8352 (or 7569/7308), K=1024, N=3072
 *   - VAE to_out    : M=8352 (or 7569/7308), K=1024, N=1024
 *   - General shapes: arbitrary M >= 1 (exact M % 16 == 0 zero-overhead), K % 128 == 0 (K <= 65535),
 *                     N % 256 == 0 (N <= 65535).
 *
 * Weight Layout (`W_nz`):
 *   - Default (`!defined(H3_GEMM_WEIGHT_NK_NZ)`):
 *       `W_kn` [K, N] cast to Ascend `FRACTAL_NZ` (`format=29`), physical `[N/16, K/16, 16(k0), 16(n0)]`.
 *   - Optional `-DH3_GEMM_WEIGHT_NK_NZ`:
 *       `W_nk` [N, K] (native nn.Linear layout) cast to `FRACTAL_NZ`, physical `[K/16, N/16, 16(n0), 16(k0)]`.
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl \
 *     h3_fast_gemm_nz.cpp -o libh3_fast_gemm_nz.so
 *
 * Optional compile-time flags:
 *   -DH3_GEMM_SWIZZLE_M=16 (default; try 8, 16, 20)
 *   -DH3_GEMM_WEIGHT_NK_NZ (use native [N, K] FRACTAL_NZ weights)
 *   -DH3_GEMM_L2_BYPASS_OUT (disable L2 cache allocation on GM output via Fixpipe hint)
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef H3_GEMM_SWIZZLE_M
#define H3_GEMM_SWIZZLE_M 16
#endif

namespace h3_gemm {

[[maybe_unused]] static constexpr int32_t NUM_CORES = 20;   // 20 AIC cores (0 AIV!)
[[maybe_unused]] static constexpr int32_t M_TILE    = 128;  // Full M tile (tail tile: 1..128)
[[maybe_unused]] static constexpr int32_t N_TILE    = 256;  // Full N tile
[[maybe_unused]] static constexpr int32_t K_L1      = 256;  // K-chunk per L1 load (tail = 128)
[[maybe_unused]] static constexpr int32_t K_L0      = 64;   // K-step per L0A/L0B MMA (full L0B ping-pong!)
[[maybe_unused]] static constexpr int32_t SWIZZLE_M = H3_GEMM_SWIZZLE_M;

#if defined(__CCE_AICORE__) && defined(__DAV_C220_CUBE__)

// Static L1 Memory Map (393,216 B = 384.0 KiB <= 512.0 KiB, 128.0 KiB spare):
//        0 ( 65,536 B): x_l1[0] ([128, 256] bf16 NZ)
//   65,536 ( 65,536 B): x_l1[1] ([128, 256] bf16 NZ)
//  131,072 (131,072 B): w_l1[0] ([256, 256] bf16 NZ, elem off =  65,536)
//  262,144 (131,072 B): w_l1[1] ([256, 256] bf16 NZ, elem off = 131,072)
static constexpr uint32_t L1_OFF_X0      = 0;
static constexpr uint32_t L1_OFF_X1      = 65536;
static constexpr uint32_t L1_OFF_W0      = 131072;
static constexpr uint32_t L1_OFF_W1      = 262144;
static constexpr uint32_t L1_ELEM_OFF_W0 = L1_OFF_W0 / 2;  //  65,536 bf16
static constexpr uint32_t L1_ELEM_OFF_W1 = L1_OFF_W1 / 2;  // 131,072 bf16
static constexpr uint32_t L1_POOL_BYTES  = 393216;

// PIPE_MTE1 <-> PIPE_MTE2 event IDs
#define EV_GM_X_L1_0 EVENT_ID0
#define EV_GM_X_L1_1 EVENT_ID1
#define EV_GM_W_L1_0 EVENT_ID2
#define EV_GM_W_L1_1 EVENT_ID3

// PIPE_M <-> PIPE_MTE1 event IDs (use EVENT_ID4..7 so AscendC::TPipe never collides!)
#define EV_GM_A_L0_0 EVENT_ID4
#define EV_GM_A_L0_1 EVENT_ID5
#define EV_GM_B_L0_0 EVENT_ID6
#define EV_GM_B_L0_1 EVENT_ID7

#ifdef H3_GEMM_L2_BYPASS_OUT
// PIPE_M <-> PIPE_FIX event ID (used only when AscendC::Fixpipe replaces unitFlag=3)
#define EV_GM_C_L0   EVENT_ID4
#endif

// Balanced 2D L2-swizzled tile decoder:
//   - tids [0, full_m * num_n): 2D swizzled groups of SWIZZLE_M full 128-row tiles sweeping N
//   - tids [full_m * num_n, all_tiles): trailing partial-M tiles (e.g. 64 rows on M=8256,
//     32 rows on VAE M=8352) spread evenly across cores with fewer full tiles first.
__aicore__ inline void decode_gemm_tile_balanced(
    int32_t tid,
    int32_t full_m,
    int32_t num_n,
    int32_t& out_m,
    int32_t& out_n)
{
    int32_t full_tiles = full_m * num_n;
    if (tid >= full_tiles) {
        out_m = full_m;
        out_n = tid - full_tiles;
        return;
    }
    int32_t group_tiles = SWIZZLE_M * num_n;
    int32_t g           = tid / group_tiles;
    int32_t rem         = tid - g * group_tiles;
    int32_t m_base      = g * SWIZZLE_M;
    int32_t m_span      = full_m - m_base;
    if (m_span > SWIZZLE_M) {
        m_span = SWIZZLE_M;
    }
    out_n = rem / m_span;
    out_m = m_base + (rem - out_n * m_span);
}

__aicore__ inline void cube_init_locks() {
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_1);

    set_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_1);
    set_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_1);

#ifdef H3_GEMM_L2_BYPASS_OUT
    set_flag(PIPE_FIX, PIPE_M, EV_GM_C_L0);
#endif
}

__aicore__ inline void cube_destroy_locks() {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_1);

    wait_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_1);
    wait_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_1);

#ifdef H3_GEMM_L2_BYPASS_OUT
    wait_flag(PIPE_FIX, PIPE_M, EV_GM_C_L0);
#endif
    pipe_barrier(PIPE_ALL);
}

// Asynchronous GM -> L1 prefetch for chunk (m_begin, m_rows, m_rows_16, nb, k_begin, k_cur)
// into compile-time L1 slot `L1_SLOT` (0|1).
template <int32_t L1_SLOT>
__aicore__ inline void cube_prefetch_chunk_to_l1(
    int32_t m_begin,
    int32_t m_rows,
    int32_t m_rows_16,
    int32_t nb,
    int32_t k_begin,
    int32_t k_cur,
    int32_t K,
    int32_t N,
    __gm__ bfloat16_t* __restrict__ gm_x,
    __gm__ bfloat16_t* __restrict__ gm_w_nz,
    __cbuf__ bfloat16_t* x_l1_0,
    __cbuf__ bfloat16_t* x_l1_1,
    AscendC::LocalTensor<bfloat16_t>& l1Raw)
{
    __cbuf__ bfloat16_t* x_dst = (L1_SLOT == 0) ? x_l1_0 : x_l1_1;
    uint32_t w_dst_elem        = (L1_SLOT == 0) ? L1_ELEM_OFF_W0 : L1_ELEM_OFF_W1;

    // 1) Load X[m_begin : m_begin + m_rows, k_begin : k_begin + k_cur] ND -> NZ into x_l1[L1_SLOT]
    int64_t x_off = static_cast<int64_t>(m_begin) * K + k_begin;
    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_1);
    }
    copy_gm_to_cbuf_multi_nd2nz_b16(
        x_dst,
        gm_x + x_off,
        0,
        1,
        static_cast<uint16_t>(m_rows),
        static_cast<uint16_t>(k_cur),
        0,
        static_cast<uint16_t>(K),
        static_cast<uint16_t>(m_rows_16),
        1,
        0);
    if constexpr (L1_SLOT == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_X_L1_0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_X_L1_1);
    }

    // 2) Load W_nz directly into w_l1[L1_SLOT] (raw FRACTAL_NZ burst DMA, ZERO ND2NZ overhead!)
    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_1);
    }
#ifndef H3_GEMM_WEIGHT_NK_NZ
    // Default W_kn [K, N] in FRACTAL_NZ: physical [N/16, K/16, 16(k0), 16(n0)]
    // 16 bursts along N1, each burst = k_cur/16 fractals = k_cur 32B blocks; srcGap = K - k_cur blocks!
    (void)N;
    int64_t w_gm_elem = (static_cast<int64_t>(nb * 16) * (K >> 4) + (k_begin >> 4)) * 256;
    AscendC::DataCopyParams cp(
        static_cast<uint16_t>(N_TILE >> 4),
        static_cast<uint16_t>(k_cur),
        static_cast<uint16_t>(K - k_cur),
        0);
#else
    // Native nn.Linear W_nk [N, K] in FRACTAL_NZ: physical [K/16, N/16, 16(n0), 16(k0)]
    // k_cur/16 bursts along K1, each burst = 16 fractals = 256 32B blocks; srcGap = N - 256 blocks!
    int64_t w_gm_elem = (static_cast<int64_t>(k_begin >> 4) * (N >> 4) + nb * 16) * 256;
    AscendC::DataCopyParams cp(
        static_cast<uint16_t>(k_cur >> 4),
        static_cast<uint16_t>(N_TILE),
        static_cast<uint16_t>(N - N_TILE),
        0);
#endif
    AscendC::GlobalTensor<bfloat16_t> wTileGm;
    wTileGm.SetGlobalBuffer(gm_w_nz + w_gm_elem);
    AscendC::DataCopy(l1Raw[w_dst_elem], wTileGm, cp);
    if constexpr (L1_SLOT == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_W_L1_0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_W_L1_1);
    }
}

template <int32_t L1_SLOT>
__aicore__ inline void cube_compute_l1_chunk(
    int32_t m_rows_16,
    int32_t m_frags,
    int32_t k1_len,
    int32_t n_ksub,
    bool is_first_kl,
    bool is_last_kl,
    __cbuf__ bfloat16_t* x_l1_cur,
    __cbuf__ bfloat16_t* w_l1_cur,
    __ca__ bfloat16_t* a_l0_0,
    __ca__ bfloat16_t* a_l0_1,
    __cb__ bfloat16_t* b_l0_0,
    __cb__ bfloat16_t* b_l0_1,
    __cc__ float* c_l0)
{
    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_X_L1_0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_W_L1_0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_X_L1_1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_GM_W_L1_1);
    }

    int32_t num_pairs = n_ksub >> 1;
    for (int32_t kp = 0; kp < num_pairs; ++kp) {
        // ---- Even K-step: L0A Bank 0 (0) + L0B Bank 0 (0) ----
        {
            int32_t ks0     = kp * 2;
            int32_t k1_base = ks0 * 4;
            bool is_first_k = is_first_kl && (ks0 == 0);

            wait_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_0);
            for (int32_t m1 = 0; m1 < m_frags; ++m1) {
                load_cbuf_to_ca(
                    a_l0_0 + m1 * 64 * 16,
                    x_l1_cur + (k1_base * m_frags + m1) * 256,
                    0, 4, static_cast<uint16_t>(m_frags), 0, 0, false, inc);
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_GM_A_L0_0);

            wait_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_0);
#ifndef H3_GEMM_WEIGHT_NK_NZ
            for (int32_t kk = 0; kk < 4; ++kk) {
                load_cbuf_to_cb(
                    b_l0_0 + kk * N_TILE * 16,
                    w_l1_cur + (k1_base + kk) * 256,
                    0, static_cast<uint8_t>(N_TILE >> 4), static_cast<uint16_t>(k1_len), 0, 0, true, inc);
            }
#else
            (void)k1_len;
            load_cbuf_to_cb(
                b_l0_0,
                w_l1_cur + ks0 * K_L0 * N_TILE,
                0, static_cast<uint8_t>((K_L0 * N_TILE) >> 8), 1, 0, 0, false, inc);
#endif
            set_flag(PIPE_MTE1, PIPE_M, EV_GM_B_L0_0);

            wait_flag(PIPE_MTE1, PIPE_M, EV_GM_A_L0_0);
            wait_flag(PIPE_MTE1, PIPE_M, EV_GM_B_L0_0);
            mad(c_l0, a_l0_0, b_l0_0,
                static_cast<uint16_t>(m_rows_16),
                static_cast<uint16_t>(K_L0),
                static_cast<uint16_t>(N_TILE),
#ifdef H3_GEMM_L2_BYPASS_OUT
                0,
#else
                2,
#endif
                0, 0, is_first_k);
            set_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_0);
            set_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_0);
        }

        // ---- Odd K-step: L0A Bank 1 (32768) + L0B Bank 1 (32768) ----
        {
            int32_t ks1        = kp * 2 + 1;
            int32_t k1_base    = ks1 * 4;
            bool is_last_in_l1 = (kp == num_pairs - 1);
#ifndef H3_GEMM_L2_BYPASS_OUT
            bool is_last_k     = is_last_kl && is_last_in_l1;
#else
            (void)is_last_kl;
#endif

            wait_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_1);
            for (int32_t m1 = 0; m1 < m_frags; ++m1) {
                load_cbuf_to_ca(
                    a_l0_1 + m1 * 64 * 16,
                    x_l1_cur + (k1_base * m_frags + m1) * 256,
                    0, 4, static_cast<uint16_t>(m_frags), 0, 0, false, inc);
            }
            if (is_last_in_l1) {
                if constexpr (L1_SLOT == 0) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_0);
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_X_L1_1);
                }
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_GM_A_L0_1);

            wait_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_1);
#ifndef H3_GEMM_WEIGHT_NK_NZ
            for (int32_t kk = 0; kk < 4; ++kk) {
                load_cbuf_to_cb(
                    b_l0_1 + kk * N_TILE * 16,
                    w_l1_cur + (k1_base + kk) * 256,
                    0, static_cast<uint8_t>(N_TILE >> 4), static_cast<uint16_t>(k1_len), 0, 0, true, inc);
            }
#else
            (void)k1_len;
            load_cbuf_to_cb(
                b_l0_1,
                w_l1_cur + ks1 * K_L0 * N_TILE,
                0, static_cast<uint8_t>((K_L0 * N_TILE) >> 8), 1, 0, 0, false, inc);
#endif
            if (is_last_in_l1) {
                if constexpr (L1_SLOT == 0) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_0);
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_GM_W_L1_1);
                }
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_GM_B_L0_1);

            wait_flag(PIPE_MTE1, PIPE_M, EV_GM_A_L0_1);
            wait_flag(PIPE_MTE1, PIPE_M, EV_GM_B_L0_1);
            mad(c_l0, a_l0_1, b_l0_1,
                static_cast<uint16_t>(m_rows_16),
                static_cast<uint16_t>(K_L0),
                static_cast<uint16_t>(N_TILE),
#ifdef H3_GEMM_L2_BYPASS_OUT
                0,
#else
                is_last_k ? 3 : 2,
#endif
                0, 0, false);
            set_flag(PIPE_M, PIPE_MTE1, EV_GM_A_L0_1);
            set_flag(PIPE_M, PIPE_MTE1, EV_GM_B_L0_1);
        }
    }
}

__aicore__ inline void run_cube_gemm(
    __gm__ bfloat16_t* __restrict__ gm_x,
    __gm__ bfloat16_t* __restrict__ gm_w_nz,
    __gm__ bfloat16_t* __restrict__ gm_out,
    int32_t M,
    int32_t K,
    int32_t N)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();

    int32_t full_m    = M / M_TILE;
    int32_t num_m     = (M + M_TILE - 1) / M_TILE;
    int32_t num_n     = N / N_TILE;
    int32_t all_tiles = num_m * num_n;

    int32_t tile_base = all_tiles / num_cores;
    int32_t tile_rem  = all_tiles % num_cores;
    int32_t my_tiles  = tile_base + (cid < tile_rem ? 1 : 0);

    if (my_tiles <= 0) {
        return;
    }

    int32_t num_kl = (K + K_L1 - 1) / K_L1;

    set_padding(0);
    set_nd_para(0x1ULL);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::B1> l1Pool;
    pipe.InitBuffer(l1Pool, L1_POOL_BYTES);
    AscendC::LocalTensor<bfloat16_t> l1Raw = l1Pool.Get<bfloat16_t>();
    uintptr_t l1_base = static_cast<uintptr_t>(l1Raw.GetPhyAddr());

    __cbuf__ bfloat16_t* x_l1_0 = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_X0);
    __cbuf__ bfloat16_t* x_l1_1 = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_X1);
    __cbuf__ bfloat16_t* w_l1_0 = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_W0);
    __cbuf__ bfloat16_t* w_l1_1 = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_W1);

    // L0A (two disjoint 32 KiB physical SRAM banks: 0 and 32768), L0B (0 and 32768), L0C (128 KiB)
    __ca__ bfloat16_t* a_l0_0 = reinterpret_cast<__ca__ bfloat16_t*>(static_cast<uintptr_t>(0));
    __ca__ bfloat16_t* a_l0_1 = reinterpret_cast<__ca__ bfloat16_t*>(static_cast<uintptr_t>(32768));
    __cb__ bfloat16_t* b_l0_0 = reinterpret_cast<__cb__ bfloat16_t*>(static_cast<uintptr_t>(0));
    __cb__ bfloat16_t* b_l0_1 = reinterpret_cast<__cb__ bfloat16_t*>(static_cast<uintptr_t>(32768));

#ifdef H3_GEMM_L2_BYPASS_OUT
    AscendC::TBuf<AscendC::TPosition::CO1> l0cPool;
    pipe.InitBuffer(l0cPool, 131072);
    AscendC::LocalTensor<float> l0cTensor = l0cPool.Get<float>();
    __cc__ float* c_l0 = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(l0cTensor.GetPhyAddr()));
#else
    __cc__ float* c_l0 = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(0));
#endif

    cube_init_locks();

    // Prime chunk 0 (t = 0, kl = 0) into L1 slot 0 before entering the tile loop!
    int32_t l1_slot = 0;
    {
        int32_t m0_idx = 0, n0_idx = 0;
        decode_gemm_tile_balanced(cid, full_m, num_n, m0_idx, n0_idx);
        int32_t m0_begin   = m0_idx * M_TILE;
        int32_t m0_rows    = M - m0_begin;
        if (m0_rows > M_TILE) m0_rows = M_TILE;
        int32_t m0_rows_16 = (m0_rows + 15) & ~15;
        int32_t k0_cur     = (K < K_L1) ? K : K_L1;
        cube_prefetch_chunk_to_l1<0>(
            m0_begin, m0_rows, m0_rows_16, n0_idx, 0, k0_cur, K, N,
            gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
    }

    for (int32_t t = 0; t < my_tiles; ++t) {
        int32_t tid   = t * num_cores + cid;
        int32_t m_idx = 0, nb = 0;
        decode_gemm_tile_balanced(tid, full_m, num_n, m_idx, nb);
        int32_t m_begin   = m_idx * M_TILE;
        int32_t m_rows    = M - m_begin;
        if (m_rows > M_TILE) m_rows = M_TILE;
        int32_t m_rows_16 = (m_rows + 15) & ~15;
        int32_t m_frags   = m_rows_16 >> 4;  // 1..8 (8 for 128, 4 for 64, 2 for VAE tail 32)

#ifdef H3_GEMM_L2_BYPASS_OUT
        wait_flag(PIPE_FIX, PIPE_M, EV_GM_C_L0);
#endif

        for (int32_t kl = 0; kl < num_kl; ++kl) {
            int32_t cur_slot  = l1_slot;
            l1_slot           = cur_slot ^ 1;

            int32_t k_begin = kl * K_L1;
            int32_t k_cur   = K - k_begin;
            if (k_cur > K_L1) k_cur = K_L1;
            int32_t k1_len  = k_cur >> 4;   // 16 for 256, 8 for 128
            int32_t n_ksub  = k_cur >> 6;   //  4 for 256, 2 for 128

            if (cur_slot == 0) {
                if (kl + 1 < num_kl) {
                    int32_t nk_begin = (kl + 1) * K_L1;
                    int32_t nk_cur   = K - nk_begin;
                    if (nk_cur > K_L1) nk_cur = K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        m_begin, m_rows, m_rows_16, nb, nk_begin, nk_cur, K, N,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_gemm_tile_balanced(ntid, full_m, num_n, nm_idx, nnb);
                    int32_t nm_begin   = nm_idx * M_TILE;
                    int32_t nm_rows    = M - nm_begin;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nm_rows_16 = (nm_rows + 15) & ~15;
                    int32_t nk0_cur    = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        nm_begin, nm_rows, nm_rows_16, nnb, 0, nk0_cur, K, N,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                }
                cube_compute_l1_chunk<0>(
                    m_rows_16, m_frags, k1_len, n_ksub, (kl == 0), (kl == num_kl - 1),
                    x_l1_0, w_l1_0, a_l0_0, a_l0_1, b_l0_0, b_l0_1, c_l0);
            } else {
                if (kl + 1 < num_kl) {
                    int32_t nk_begin = (kl + 1) * K_L1;
                    int32_t nk_cur   = K - nk_begin;
                    if (nk_cur > K_L1) nk_cur = K_L1;
                    cube_prefetch_chunk_to_l1<0>(
                        m_begin, m_rows, m_rows_16, nb, nk_begin, nk_cur, K, N,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_gemm_tile_balanced(ntid, full_m, num_n, nm_idx, nnb);
                    int32_t nm_begin   = nm_idx * M_TILE;
                    int32_t nm_rows    = M - nm_begin;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nm_rows_16 = (nm_rows + 15) & ~15;
                    int32_t nk0_cur    = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<0>(
                        nm_begin, nm_rows, nm_rows_16, nnb, 0, nk0_cur, K, N,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                }
                cube_compute_l1_chunk<1>(
                    m_rows_16, m_frags, k1_len, n_ksub, (kl == 0), (kl == num_kl - 1),
                    x_l1_1, w_l1_1, a_l0_0, a_l0_1, b_l0_0, b_l0_1, c_l0);
            }
        }

        // Direct FIXPIPE L0C [m_rows, 256] -> GM Out[m_begin : m_begin + m_rows, nb*256 : (nb+1)*256]
        // srcStride is always 16-aligned (`m_rows_16`); mSize is exact valid `m_rows`!
        __gm__ bfloat16_t* out_tile = gm_out + static_cast<int64_t>(m_begin) * N + nb * N_TILE;
#ifdef H3_GEMM_L2_BYPASS_OUT
        set_flag(PIPE_M, PIPE_FIX, EV_GM_C_L0);
        wait_flag(PIPE_M, PIPE_FIX, EV_GM_C_L0);
        AscendC::GlobalTensor<bfloat16_t> outGm;
        outGm.SetGlobalBuffer(out_tile);
        outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::FixpipeParamsV220 fp;
        fp.nSize       = static_cast<uint16_t>(N_TILE);
        fp.mSize       = static_cast<uint16_t>(m_rows);
        fp.srcStride   = static_cast<uint16_t>(m_rows_16);
        fp.dstStride   = static_cast<uint32_t>(N);
        fp.ndNum       = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        fp.quantPre    = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(outGm, l0cTensor, fp);
        set_flag(PIPE_FIX, PIPE_M, EV_GM_C_L0);
#else
        copy_matrix_cc_to_gm(
            out_tile, c_l0,
            0,
            static_cast<uint16_t>(N_TILE),
            static_cast<uint16_t>(m_rows),
            static_cast<uint32_t>(N),
            static_cast<uint16_t>(m_rows_16),
            3,
            F322BF16,
            0,
            false,
            true);
#endif
    }

    cube_destroy_locks();
}

#endif  // __CCE_AICORE__ && __DAV_C220_CUBE__

}  // namespace h3_gemm

// ============================================================================
// Device Kernel Entry Point (Pure 20-AIC, ZERO AIV, ZERO Workspace, ZERO FFTS)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fast_gemm_nz_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ w_nz_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    int32_t M,
    int32_t K,
    int32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_CUBE__)
    h3_gemm::run_cube_gemm(
        reinterpret_cast<__gm__ bfloat16_t*>(x_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(w_nz_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(out_gm),
        M, K, N);
#else
    (void)x_gm; (void)w_nz_gm; (void)out_gm;
    (void)M; (void)K; (void)N;
#endif
}

// ============================================================================
// Host C ABI Launcher (compiled only in host pass)
// ============================================================================
#ifndef __CCE_AICORE__

extern "C" int h3_fast_gemm_nz_launch(
    void* stream,
    const void* x_bf16,
    const void* w_nz_bf16,
    void* out_bf16,
    int32_t M,
    int32_t K,
    int32_t N)
{
    if (x_bf16 == nullptr || w_nz_bf16 == nullptr || out_bf16 == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0 || K > 65535 ||
        N <= 0 || (N % 256) != 0 || N > 65535) {
        return -2;
    }

    h3_fast_gemm_nz_kernel<<<h3_gemm::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_nz_bf16)),
        reinterpret_cast<uint8_t*>(out_bf16),
        M,
        K,
        N);
    return 0;
}

#endif  // !__CCE_AICORE__
