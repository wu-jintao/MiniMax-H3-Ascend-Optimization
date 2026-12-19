/**
 * h3_fused_qkv_rope_bnsd.cpp — Wave 13 v2 DAV_2201 (Atlas A3 / Ascend910_9362)
 * MIX_AIC_1_2 Fused BF16 FRACTAL_NZ QKV GEMM + QK-RMSNorm + Partial-96 NeoX RoPE +
 * Zero-Cycle q_scale Fold + FP16 V Cast + Contiguous BNSD Scatter + Tail Zero-Pad,
 * with N-Slice Zero-Double-Read Two-Phase SP Overlap, Optional Q L2-Bypass, AND
 * Batched DiT (B = 1..8) [B, H, s_pad, 128] BNSD Support.
 *
 * Computes in ONE fused Cube+Vector kernel (zero intermediate [M, 10752] QKV HBM traffic!):
 *   QKV_raw[M, 3*H*128] = X[M, K] @ W_qkv[K, 3*H*128]         (BF16 -> FP32 L0C accumulation)
 *   Q_out[b, h, r, 0..127] = bf16_rne(RoPE_96(RMSNorm(Q_raw, q_norm_w * q_scale)))
 *   K_out[b, h, r, 0..127] = bf16_rne(RoPE_96(RMSNorm(K_raw, k_norm_w)))  (0 if r >= kv_b)
 *   V_out[b, h, r, 0..127] = fp16(fp32(V_raw))                            (0 if r >= kv_b)
 *   Optional zero_tail_rows: zeros [item_rows, s_pad) across Q/K/V on the unique final-row AIV!
 *
 * Wave 13 v2 Upgrades (100% backward compatible with Wave 12 C ABI!):
 *   2A. N-Slice Zero-Double-Read Two-Phase Overlap (`h3_fused_qkv_rope_bnsd_region_launch`):
 *       Eliminates double cold weight reads (2 x 115.6 MiB) and 84 half-M (64-row) tiles
 *       from Wave 12 two-half SP overlap while 100% hiding AllGather (0.78 ms).
 *       Pass `zero_tail_rows = 1` in BOTH phase 1 AND phase 2 so rank 0 and rank 1 both
 *       zero [s_q, s_pad) exactly once per head!
 *   2B. Optional L2-Bypass on `Q` write (`-DH3_QKV_L2_BYPASS_Q`):
 *       Uses AscendC::GlobalTensor::SetL2CacheHint(CACHE_MODE_DISABLE) + AscendC::DataCopy on Q
 *       writes (118 MiB) so Q never evicts W_qkv (115 MiB) or K/V from the 192 MiB L2 cache!
 *   2C. Batched DiT Launcher (`h3_fused_qkv_rope_bnsd_batched_launch`):
 *       Supports B in [1, 8] (e.g. B=3 M=49536, B=5 M=82560) with per-item scalar `kv0..kv7`
 *       (zero scalar GM loads!), `item_rows % 64 == 0`, `row_offset % 64 == 0`, writing directly
 *       to contiguous [B, H, s_pad, 128] BNSD buffers. Pass `zero_tail_rows = 1` on BOTH halves
 *       in two-half mode so every item's [item_rows, s_pad) tail is zeroed exactly once!
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl -ldl \
 *     h3_fused_qkv_rope_bnsd.cpp -o libh3_fused_qkv_rope_bnsd.so
 *
 * Optional compile-time flags:
 *   -DH3_QKV_WS_BF16=1 (default: 2.50 MiB L2 ring, F322BF16) | =0 (5.00 MiB L2 ring, NoQuant FP32)
 *   -DH3_QKV_SWIZZLE_M=16 (default; try 8, 16, 20)
 *   -DH3_QKV_L2_BYPASS_Q (disable L2 cache allocation on Q BNSD writes)
 *   -DH3_QKV_WEIGHT_NK_NZ (use native [3*H*128, K] FRACTAL_NZ weights)
 *   -DH3_QKV_CUBE_ONLY (diagnostic probe: skip Vector DMA/ALU to measure raw Cube TFLOP/s)
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef H3_QKV_WS_BF16
#define H3_QKV_WS_BF16 1
#endif

#ifndef H3_QKV_SWIZZLE_M
#define H3_QKV_SWIZZLE_M 16
#endif

#ifndef __CCE_AICORE__
#include <cstdio>
#include <dlfcn.h>
#endif

namespace h3_fqkv {

// ============================================================================
// Global Architecture & Workspace Constants (Atlas A3 Ascend910_9362)
// ============================================================================
[[maybe_unused]] static constexpr int32_t NUM_CORES  = 20;   // 20 AIC cores (40 AIV sub-blocks)
[[maybe_unused]] static constexpr int32_t NUM_STAGES = 2;    // Double-buffered L2 Cube<->Vector ring
[[maybe_unused]] static constexpr int32_t M_TILE     = 128;  // Rows per output tile (trailing tile may be 64)
[[maybe_unused]] static constexpr int32_t N_TILE     = 256;  // Cols per output tile: exactly 2 complete 128-dim heads
[[maybe_unused]] static constexpr int32_t DIM        = 128;  // Head dimension
[[maybe_unused]] static constexpr int32_t ROPE_D     = 96;   // Partial-96 NeoX RoPE ([cos(48), sin(48)])
[[maybe_unused]] static constexpr int32_t HALF_R     = 48;   // Half RoPE dim
[[maybe_unused]] static constexpr int32_t K_L1       = 256;  // K-chunk per L1 load (tail chunk may be 128)
[[maybe_unused]] static constexpr int32_t K_L0       = 64;   // K-step per L0A/L0B MMA (full L0B double-buffering!)
[[maybe_unused]] static constexpr int32_t SWIZZLE_M  = H3_QKV_SWIZZLE_M;

static constexpr int64_t WS_STAGE_ELEMS = static_cast<int64_t>(M_TILE) * N_TILE;  // 32,768 elems
#if H3_QKV_WS_BF16
using WsElemT = bfloat16_t;
static constexpr int64_t WS_ELEM_BYTES = 2;
#else
using WsElemT = float;
static constexpr int64_t WS_ELEM_BYTES = 4;
#endif

// Total L2 ring workspace:
//   WS_BF16=1: 20 * 2 * 32,768 * 2 B = 2,621,440 B (2.50 MiB)
//   WS_BF16=0: 20 * 2 * 32,768 * 4 B = 5,242,880 B (5.00 MiB)
[[maybe_unused]] static constexpr int64_t WORKSPACE_BYTES =
    static_cast<int64_t>(NUM_CORES) * NUM_STAGES * WS_STAGE_ELEMS * WS_ELEM_BYTES;

// FFTS cross-core sync flag IDs (intra-group 1-AIC <-> 2-AIV, mode = 2)
#define H3_QKV_FLAG_C_READY 0U  // AIC FIX  -> 2 AIVs
#define H3_QKV_FLAG_V_FREE  1U  // 2 AIVs MTE3 -> AIC
#define H3_QKV_FLAG_V_DONE  2U  // 2 AIVs MTE3 -> AIC

// ============================================================================
// Device Helpers Shared by Cube & Vector (100% Register-Only, Zero GM Scalar Loads)
// ============================================================================
#ifdef __CCE_AICORE__

__aicore__ inline void ffts_signal_fix(uint32_t flag_id) {
    uint64_t cfg = 1ULL | (2ULL << 4) | (static_cast<uint64_t>(flag_id) << 8);
    ffts_cross_core_sync(PIPE_FIX, cfg);
}

__aicore__ inline void ffts_signal_mte3(uint32_t flag_id) {
    uint64_t cfg = 1ULL | (2ULL << 4) | (static_cast<uint64_t>(flag_id) << 8);
    ffts_cross_core_sync(PIPE_MTE3, cfg);
}

// 2D L2-swizzled output tile decoder (MUST be identical on Cube & Vector!).
__aicore__ inline void decode_gemm_tile(
    int32_t tid,
    int32_t num_m,
    int32_t num_n,
    int32_t& out_m,
    int32_t& out_n)
{
    int32_t group_tiles = SWIZZLE_M * num_n;
    int32_t g           = tid / group_tiles;
    int32_t rem         = tid - g * group_tiles;
    int32_t m_base      = g * SWIZZLE_M;
    int32_t m_span      = num_m - m_base;
    if (m_span > SWIZZLE_M) {
        m_span = SWIZZLE_M;
    }
    out_n = rem / m_span;
    out_m = m_base + (rem - out_n * m_span);
}

// Unified tile schedule covering:
//   phase == 0: standard / batched full or half launch [0, M) x [0, num_n) with caller row_offset
//   phase == 1: N-slice overlap phase 1 — local full 128-row M-tiles on x_sp for nb in [0, split_nb)
//   phase == 2: N-slice overlap phase 2 — Part A finishes nb in [0, split_nb) on remaining M-tiles
//               (100% L2 hit on W_qkv!), then Part B sweeps ALL num_m M-tiles for nb in [split_nb, num_n).
struct TileSchedule {
    int32_t p1_m_start;
    int32_t p1_m_count;
    int32_t p1_n_count;
    int32_t p1_tiles;
    int32_t p2_m_count;
    int32_t p2_n_start;
    int32_t p2_n_count;
    int32_t all_tiles;
    int32_t x_row_shift;
    int32_t m_limit;
};

__aicore__ inline TileSchedule make_tile_schedule(
    int32_t M,
    int32_t num_n,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    TileSchedule s;
    s.m_limit = M;
    if (phase == 0) {
        int32_t num_m = (M + M_TILE - 1) / M_TILE;
        s.p1_m_start  = 0;
        s.p1_m_count  = num_m;
        s.p1_n_count  = num_n;
        s.p1_tiles    = num_m * num_n;
        s.p2_m_count  = 0;
        s.p2_n_start  = 0;
        s.p2_n_count  = 0;
        s.all_tiles   = s.p1_tiles;
        s.x_row_shift = 0;
        return s;
    }

    int32_t m_sp         = M >> 1;
    int32_t num_m        = M / M_TILE;
    int32_t full_m_local = m_sp / M_TILE;

    if (phase == 1) {
        s.p1_m_start  = (my_rank == 0) ? 0 : (num_m - full_m_local);
        s.p1_m_count  = full_m_local;
        s.p1_n_count  = split_nb;
        s.p1_tiles    = full_m_local * split_nb;
        s.p2_m_count  = 0;
        s.p2_n_start  = 0;
        s.p2_n_count  = 0;
        s.all_tiles   = s.p1_tiles;
        s.x_row_shift = (my_rank == 0) ? 0 : m_sp;
        return s;
    }

    int32_t p2a_m_count = num_m - full_m_local;
    s.p1_m_start        = (my_rank == 0) ? full_m_local : 0;
    s.p1_m_count        = p2a_m_count;
    s.p1_n_count        = split_nb;
    s.p1_tiles          = p2a_m_count * split_nb;
    s.p2_m_count        = num_m;
    s.p2_n_start        = split_nb;
    s.p2_n_count        = num_n - split_nb;
    s.all_tiles         = s.p1_tiles + s.p2_m_count * s.p2_n_count;
    s.x_row_shift       = 0;
    return s;
}

__aicore__ inline void decode_schedule_tile(
    int32_t tid,
    const TileSchedule& s,
    int32_t& out_m,
    int32_t& out_n)
{
    if (tid < s.p1_tiles) {
        int32_t lm = 0, ln = 0;
        decode_gemm_tile(tid, s.p1_m_count, s.p1_n_count, lm, ln);
        out_m = s.p1_m_start + lm;
        out_n = ln;
    } else {
        int32_t lm = 0, ln = 0;
        decode_gemm_tile(tid - s.p1_tiles, s.p2_m_count, s.p2_n_count, lm, ln);
        out_m = lm;
        out_n = s.p2_n_start + ln;
    }
}

#endif  // __CCE_AICORE__

// ============================================================================
// CUBE (AIC) IMPLEMENTATION — __DAV_C220_CUBE__ (Identical 260 TFLOP/s Engine)
// ============================================================================
#ifdef __DAV_C220_CUBE__

// Static L1 Memory Map (393,216 B = 384.0 KiB <= 512.0 KiB, 128.0 KiB spare):
//        0 ( 65,536 B): x_l1[0] ([128, 256] bf16 NZ)
//   65,536 ( 65,536 B): x_l1[1] ([128, 256] bf16 NZ)
//  131,072 (131,072 B): w_l1[0] ([256, 256] bf16 NZ, elem off =  65,536)
//  262,144 (131,072 B): w_l1[1] ([256, 256] bf16 NZ, elem off = 131,072)
static constexpr uint32_t L1_OFF_X0      = 0;
static constexpr uint32_t L1_OFF_X1      = 65536;
static constexpr uint32_t L1_OFF_W0      = 131072;
static constexpr uint32_t L1_OFF_W1      = 262144;
static constexpr uint32_t L1_ELEM_OFF_W0 = L1_OFF_W0 / 2;
static constexpr uint32_t L1_ELEM_OFF_W1 = L1_OFF_W1 / 2;
static constexpr uint32_t L1_POOL_BYTES  = 393216;

#define EV_X_L1_0 EVENT_ID0
#define EV_X_L1_1 EVENT_ID1
#define EV_W_L1_0 EVENT_ID2
#define EV_W_L1_1 EVENT_ID3

// PIPE_M <-> PIPE_MTE1 event IDs (use EVENT_ID4..7 so AscendC::TPipe never collides!)
#define EV_A_L0_0 EVENT_ID4
#define EV_A_L0_1 EVENT_ID5
#define EV_B_L0_0 EVENT_ID6
#define EV_B_L0_1 EVENT_ID7

__aicore__ inline void cube_init_locks() {
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_1);

    set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
    set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
}

__aicore__ inline void cube_destroy_locks() {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_1);

    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
}

template <int32_t L1_SLOT>
__aicore__ inline void cube_prefetch_chunk_to_l1(
    int32_t x_m_begin,
    int32_t m_rows,
    int32_t nb,
    int32_t k_begin,
    int32_t k_cur,
    int32_t K,
    int32_t n_total,
    __gm__ bfloat16_t* __restrict__ gm_x,
    __gm__ bfloat16_t* __restrict__ gm_w_nz,
    __cbuf__ bfloat16_t* x_l1_0,
    __cbuf__ bfloat16_t* x_l1_1,
    AscendC::LocalTensor<bfloat16_t>& l1Raw)
{
    __cbuf__ bfloat16_t* x_dst = (L1_SLOT == 0) ? x_l1_0 : x_l1_1;
    uint32_t w_dst_elem        = (L1_SLOT == 0) ? L1_ELEM_OFF_W0 : L1_ELEM_OFF_W1;

    int64_t x_off = static_cast<int64_t>(x_m_begin) * K + k_begin;
    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_1);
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
        static_cast<uint16_t>(m_rows),
        1,
        0);
    if constexpr (L1_SLOT == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_1);
    }

    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_1);
    }
#ifndef H3_QKV_WEIGHT_NK_NZ
    // Default W_kn [K, 3*H*128] in FRACTAL_NZ: physical [3*H*128/16, K/16, 16(k0), 16(n0)]
    (void)n_total;
    int64_t w_gm_elem = (static_cast<int64_t>(nb * 16) * (K >> 4) + (k_begin >> 4)) * 256;
    AscendC::DataCopyParams cp(
        static_cast<uint16_t>(N_TILE >> 4),
        static_cast<uint16_t>(k_cur),
        static_cast<uint16_t>(K - k_cur),
        0);
#else
    // Native nn.Linear W_nk [3*H*128, K] in FRACTAL_NZ: physical [K/16, 3*H*128/16, 16(n0), 16(k0)]
    int64_t w_gm_elem = (static_cast<int64_t>(k_begin >> 4) * (n_total >> 4) + nb * 16) * 256;
    AscendC::DataCopyParams cp(
        static_cast<uint16_t>(k_cur >> 4),
        static_cast<uint16_t>(N_TILE),
        static_cast<uint16_t>(n_total - N_TILE),
        0);
#endif
    AscendC::GlobalTensor<bfloat16_t> wTileGm;
    wTileGm.SetGlobalBuffer(gm_w_nz + w_gm_elem);
    AscendC::DataCopy(l1Raw[w_dst_elem], wTileGm, cp);
    if constexpr (L1_SLOT == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_W_L1_0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_W_L1_1);
    }
}

// Execute 2-way unrolled K_L0=64 MMA steps from compile-time L1 slot `L1_SLOT` (0|1).
// Uses physical Ping/Pong L0A banks (0 and 32768) & L0B banks (0 and 32768) with 100%
// compile-time literal EVENT_IDs on every set_flag / wait_flag!
template <int32_t L1_SLOT>
__aicore__ inline void cube_compute_l1_chunk(
    int32_t m_rows,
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
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_W_L1_0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_W_L1_1);
    }

    int32_t num_pairs = n_ksub >> 1;  // 2 for k_cur=256, 1 for k_cur=128
    for (int32_t kp = 0; kp < num_pairs; ++kp) {
        // ---- Even K-step (ks0 = 2*kp): L0A Bank 0 (0) + L0B Bank 0 (0) ----
        {
            int32_t ks0      = kp * 2;
            int32_t k1_base  = ks0 * 4;
            bool is_first_k  = is_first_kl && (ks0 == 0);

            wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
            for (int32_t m1 = 0; m1 < m_frags; ++m1) {
                load_cbuf_to_ca(
                    a_l0_0 + m1 * 64 * 16,
                    x_l1_cur + (k1_base * m_frags + m1) * 256,
                    0, 4, static_cast<uint16_t>(m_frags), 0, 0, false, inc);
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);

            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
#ifndef H3_QKV_WEIGHT_NK_NZ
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
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);

            wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);
            wait_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);
            mad(c_l0, a_l0_0, b_l0_0,
                static_cast<uint16_t>(m_rows),
                static_cast<uint16_t>(K_L0),
                static_cast<uint16_t>(N_TILE),
                2, 0, 0, is_first_k);
            set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
            set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
        }

        // ---- Odd K-step (ks1 = 2*kp + 1): L0A Bank 1 (32768) + L0B Bank 1 (32768) ----
        {
            int32_t ks1          = kp * 2 + 1;
            int32_t k1_base      = ks1 * 4;
            bool is_last_in_l1   = (kp == num_pairs - 1);
            bool is_last_k       = is_last_kl && is_last_in_l1;

            wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
            for (int32_t m1 = 0; m1 < m_frags; ++m1) {
                load_cbuf_to_ca(
                    a_l0_1 + m1 * 64 * 16,
                    x_l1_cur + (k1_base * m_frags + m1) * 256,
                    0, 4, static_cast<uint16_t>(m_frags), 0, 0, false, inc);
            }
            if (is_last_in_l1) {
                if constexpr (L1_SLOT == 0) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_0);
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_X_L1_1);
                }
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);

            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
#ifndef H3_QKV_WEIGHT_NK_NZ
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
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_0);
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_1);
                }
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);

            wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
            wait_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);
            mad(c_l0, a_l0_1, b_l0_1,
                static_cast<uint16_t>(m_rows),
                static_cast<uint16_t>(K_L0),
                static_cast<uint16_t>(N_TILE),
                is_last_k ? 3 : 2, 0, 0, false);
            set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
            set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
        }
    }
}

__aicore__ inline void run_cube(
    __gm__ bfloat16_t* __restrict__ gm_x,
    __gm__ bfloat16_t* __restrict__ gm_w_nz,
    __gm__ WsElemT*    __restrict__ gm_ws,
    int32_t M,
    int32_t K,
    int32_t heads,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();

    int32_t num_n      = 3 * (heads >> 1);  // 2 heads per 256-col tile -> 42 for H=28
    TileSchedule sched = make_tile_schedule(M, num_n, phase, split_nb, my_rank);
    int32_t all_tiles  = sched.all_tiles;

    int32_t tile_base = all_tiles / num_cores;
    int32_t tile_rem  = all_tiles % num_cores;
    int32_t my_tiles  = tile_base + (cid < tile_rem ? 1 : 0);

    if (my_tiles <= 0) {
        return;
    }

    int32_t n_total = 3 * heads * DIM;
    int32_t num_kl  = (K + K_L1 - 1) / K_L1;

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
    __cc__ float*      c_l0   = reinterpret_cast<__cc__ float*>     (static_cast<uintptr_t>(0));

    __gm__ WsElemT* ws_core = gm_ws + static_cast<int64_t>(cid) * NUM_STAGES * WS_STAGE_ELEMS;

    cube_init_locks();

    int32_t l1_slot = 0;
    {
        int32_t m0_idx = 0, n0_idx = 0;
        decode_schedule_tile(cid, sched, m0_idx, n0_idx);
        int32_t m0_global = m0_idx * M_TILE;
        int32_t m0_rows   = sched.m_limit - m0_global;
        if (m0_rows > M_TILE) m0_rows = M_TILE;
        int32_t x0_begin = m0_global - sched.x_row_shift;
        int32_t k0_cur   = (K < K_L1) ? K : K_L1;
        cube_prefetch_chunk_to_l1<0>(
            x0_begin, m0_rows, n0_idx, 0, k0_cur, K, n_total,
            gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
    }

    for (int32_t t = 0; t < my_tiles; ++t) {
        int32_t tid   = t * num_cores + cid;
        int32_t m_idx = 0, nb = 0;
        decode_schedule_tile(tid, sched, m_idx, nb);
        int32_t m_global  = m_idx * M_TILE;
        int32_t m_rows    = sched.m_limit - m_global;
        if (m_rows > M_TILE) m_rows = M_TILE;
        int32_t m_frags   = m_rows >> 4;
        int32_t x_m_begin = m_global - sched.x_row_shift;

        for (int32_t kl = 0; kl < num_kl; ++kl) {
            int32_t cur_slot  = l1_slot;
            l1_slot           = cur_slot ^ 1;

            int32_t k_begin = kl * K_L1;
            int32_t k_cur   = K - k_begin;
            if (k_cur > K_L1) k_cur = K_L1;
            int32_t k1_len  = k_cur >> 4;
            int32_t n_ksub  = k_cur >> 6;

            if (cur_slot == 0) {
                if (kl + 1 < num_kl) {
                    int32_t nk_begin = (kl + 1) * K_L1;
                    int32_t nk_cur   = K - nk_begin;
                    if (nk_cur > K_L1) nk_cur = K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        x_m_begin, m_rows, nb, nk_begin, nk_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_schedule_tile(ntid, sched, nm_idx, nnb);
                    int32_t nm_global = nm_idx * M_TILE;
                    int32_t nm_rows   = sched.m_limit - nm_global;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nx_begin = nm_global - sched.x_row_shift;
                    int32_t nk0_cur  = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        nx_begin, nm_rows, nnb, 0, nk0_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                }
                cube_compute_l1_chunk<0>(
                    m_rows, m_frags, k1_len, n_ksub, (kl == 0), (kl == num_kl - 1),
                    x_l1_0, w_l1_0, a_l0_0, a_l0_1, b_l0_0, b_l0_1, c_l0);
            } else {
                if (kl + 1 < num_kl) {
                    int32_t nk_begin = (kl + 1) * K_L1;
                    int32_t nk_cur   = K - nk_begin;
                    if (nk_cur > K_L1) nk_cur = K_L1;
                    cube_prefetch_chunk_to_l1<0>(
                        x_m_begin, m_rows, nb, nk_begin, nk_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_schedule_tile(ntid, sched, nm_idx, nnb);
                    int32_t nm_global = nm_idx * M_TILE;
                    int32_t nm_rows   = sched.m_limit - nm_global;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nx_begin = nm_global - sched.x_row_shift;
                    int32_t nk0_cur  = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<0>(
                        nx_begin, nm_rows, nnb, 0, nk0_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                }
                cube_compute_l1_chunk<1>(
                    m_rows, m_frags, k1_len, n_ksub, (kl == 0), (kl == num_kl - 1),
                    x_l1_1, w_l1_1, a_l0_0, a_l0_1, b_l0_0, b_l0_1, c_l0);
            }
        }

        if (t >= NUM_STAGES) {
            wait_flag_dev(H3_QKV_FLAG_V_FREE);
        }

        __gm__ WsElemT* ws_slot = ws_core + static_cast<int64_t>(t & 1) * WS_STAGE_ELEMS;
#if H3_QKV_WS_BF16
        copy_matrix_cc_to_gm(
            ws_slot, c_l0,
            0,
            static_cast<uint16_t>(N_TILE),
            static_cast<uint16_t>(m_rows),
            static_cast<uint32_t>(N_TILE),
            static_cast<uint16_t>(m_rows),
            3,
            F322BF16,
            0,
            false,
            true);
#else
        copy_matrix_cc_to_gm(
            ws_slot, c_l0,
            0,
            static_cast<uint16_t>(N_TILE),
            static_cast<uint16_t>(m_rows),
            static_cast<uint32_t>(N_TILE),
            static_cast<uint16_t>(m_rows),
            3,
            NoQuant,
            0,
            false,
            true);
#endif
        ffts_signal_fix(H3_QKV_FLAG_C_READY);
    }

    int32_t drain_cnt = (my_tiles < NUM_STAGES) ? my_tiles : NUM_STAGES;
    for (int32_t d = 0; d < drain_cnt; ++d) {
        wait_flag_dev(H3_QKV_FLAG_V_FREE);
    }

    cube_destroy_locks();
    pipe_barrier(PIPE_ALL);
    wait_flag_dev(H3_QKV_FLAG_V_DONE);
}

#endif  // __DAV_C220_CUBE__

// ============================================================================
// VECTOR (AIV) IMPLEMENTATION — __DAV_C220_VEC__
// ============================================================================
#ifdef __DAV_C220_VEC__

// Static UB Memory Map (184,320 B = 180.00 KiB <= 192.00 KiB, 12.0 KiB spare, all >= 256B aligned):
//        0 (32,768 B): x_f32      ([64, 128] fp32 head working buffer)
//   32,768 (32,768 B): sq_f32     ([64, 128] fp32 sum-of-squares scratch)
//   65,536 (16,384 B): tmp0       ([64, 64] fp32 RoPE scratch; overlays rope_bf16[64, 96]=12,288 B on load!)
//   81,920 (16,384 B): tmp1       ([64, 64] fp32 RoPE scratch)
//   98,304 (24,576 B): rope_f32   ([64, 96] fp32 [cos(48), sin(48)] reused across both heads h0 & h1!)
//  122,880 (16,384 B): in_bf      ([64, 128] bf16 input when H3_QKV_WS_BF16=1)
//  139,264 (16,384 B): out_ub[0]  ([64, 128] bf16/fp16 output ping slot 0 for h0)
//  155,648 (16,384 B): out_ub[1]  ([64, 128] bf16/fp16 output pong slot 1 for h1)
//  172,032 ( 8,192 B): zero_buf   ([32, 128] 16-bit zeros for tail & kv_seqlen masking)
//  180,224 (   256 B): qw_bf      ([128] bf16)
//  180,480 (   256 B): kw_bf      ([128] bf16)
//  180,736 (   512 B): qw_f32     ([128] fp32 hoisted q_norm_w * q_scale)
//  181,248 (   512 B): kw_f32     ([128] fp32 hoisted k_norm_w)
//  181,760 (   256 B): rms_f32    ([64] fp32)
//  182,016 (   256 B): ones64     ([64] fp32)
//  182,272 ( 2,048 B): inv_brcb   ([64, 8] fp32)
//  TOTAL = 184,320 B (180.00 KiB)
[[maybe_unused]] static constexpr uint32_t V_UB_X_F32    = 0;
[[maybe_unused]] static constexpr uint32_t V_UB_SQ_F32   = 32768;
[[maybe_unused]] static constexpr uint32_t V_UB_TMP0     = 65536;  // also rope_bf16 on load
[[maybe_unused]] static constexpr uint32_t V_UB_TMP1     = 81920;
[[maybe_unused]] static constexpr uint32_t V_UB_ROPE_F32 = 98304;
[[maybe_unused]] static constexpr uint32_t V_UB_IN_BF    = 122880;
[[maybe_unused]] static constexpr uint32_t V_UB_OUT0     = 139264;
[[maybe_unused]] static constexpr uint32_t V_UB_OUT1     = 155648;
[[maybe_unused]] static constexpr uint32_t V_UB_ZERO     = 172032;
[[maybe_unused]] static constexpr uint32_t V_UB_QW_BF    = 180224;
[[maybe_unused]] static constexpr uint32_t V_UB_KW_BF    = 180480;
[[maybe_unused]] static constexpr uint32_t V_UB_QW_F32   = 180736;
[[maybe_unused]] static constexpr uint32_t V_UB_KW_F32   = 181248;
[[maybe_unused]] static constexpr uint32_t V_UB_RMS_F32  = 181760;
[[maybe_unused]] static constexpr uint32_t V_UB_ONES64   = 182016;
[[maybe_unused]] static constexpr uint32_t V_UB_INV_BRCB = 182272;
[[maybe_unused]] static constexpr uint32_t V_UB_POOL     = 184320;

#define EV_V_IN   EVENT_ID0
#define EV_V_ROPE EVENT_ID1
#define EV_V_OUT0 EVENT_ID0
#define EV_V_OUT1 EVENT_ID1

#ifndef H3_QKV_CUBE_ONLY

// Register-only per-item kv_seqlen selector (ZERO scalar GM loads!).
__aicore__ inline int32_t select_batch_kv(
    int32_t item_idx,
    int32_t kv0, int32_t kv1, int32_t kv2, int32_t kv3,
    int32_t kv4, int32_t kv5, int32_t kv6, int32_t kv7)
{
    switch (item_idx) {
        case 0: return kv0;
        case 1: return kv1;
        case 2: return kv2;
        case 3: return kv3;
        case 4: return kv4;
        case 5: return kv5;
        case 6: return kv6;
        default: return kv7;
    }
}

// Write zero rows [row_start, row_end) into BNSD head buffer `gm_head_base` in <= 32-row chunks.
__aicore__ inline void zero_bnsd_rows(
    __gm__ half* __restrict__ gm_head_base,
    __ubuf__ half* zero_buf,
    int32_t row_start,
    int32_t row_end)
{
    for (int32_t r = row_start; r < row_end; r += 32) {
        int32_t chunk = row_end - r;
        if (chunk > 32) chunk = 32;
        copy_ubuf_to_gm(
            gm_head_base + static_cast<int64_t>(r) * DIM,
            zero_buf,
            0,
            1,
            static_cast<uint16_t>(chunk * 8),
            0,
            0);
    }
}

#ifdef H3_QKV_L2_BYPASS_Q
__aicore__ inline void zero_bnsd_rows_bypass(
    __gm__ half* __restrict__ gm_head_base,
    AscendC::LocalTensor<uint8_t>& ubRaw,
    int32_t row_start,
    int32_t row_end)
{
    for (int32_t r = row_start; r < row_end; r += 32) {
        int32_t chunk = row_end - r;
        if (chunk > 32) chunk = 32;
        AscendC::GlobalTensor<bfloat16_t> zGm;
        zGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(gm_head_base + static_cast<int64_t>(r) * DIM));
        zGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::DataCopyParams cp_z(1, static_cast<uint16_t>(chunk * 8), 0, 0);
        AscendC::DataCopy(zGm, ubRaw[V_UB_ZERO].ReinterpretCast<bfloat16_t>(), cp_z);
    }
}
#endif

// Exact bit-for-bit Q/K RMSNorm + Partial-96 NeoX RoPE on 1 complete head (64 rows x 128 cols),
// matching h3_fast_qkv_bnsd.cpp (`0.000000` max_abs)!
template <int32_t OUT_SLOT>
__aicore__ inline void compute_qk_head_64(
    int32_t valid_rows,  // 1..64
    float eps,
    __gm__ WsElemT* __restrict__ ws_head_src,
    __ubuf__ half*  in_bf,
    __ubuf__ float* x_f32,
    __ubuf__ float* sq_f32,
    __ubuf__ float* tmp0,
    __ubuf__ float* tmp1,
    __ubuf__ float* rope_f32,
    __ubuf__ float* w_f32,
    __ubuf__ float* rms_f32,
    __ubuf__ float* ones64,
    __ubuf__ float* inv_brcb,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    float inv128 = 1.0f / 128.0f;
    float eps_f  = eps;
    float zero_f = 0.0f;

#if H3_QKV_WS_BF16
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    uint8_t valid_rep = static_cast<uint8_t>(valid_rows * 2);
#endif
    AscendC::UnaryRepeatParams rp_f2bf(1, 1, 4, 8);
    AscendC::UnaryRepeatParams rp_f2f(1, 1, 8, 8);
    AscendC::UnaryRepeatParams rp_a_bf2f(1, 1, 16, 8);
    AscendC::UnaryRepeatParams rp_rot_f2bf(1, 1, 8, 8);

    // 1) Load [valid_rows, 128] from 256-col L2 workspace into UB
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#if H3_QKV_WS_BF16
    copy_gm_to_ubuf(in_bf, reinterpret_cast<__gm__ half*>(ws_head_src),
                    0, static_cast<uint16_t>(valid_rows), 8, 8, 0);
#else
    (void)in_bf;
    copy_gm_to_ubuf(x_f32, ws_head_src,
                    0, static_cast<uint16_t>(valid_rows), 16, 16, 0);
#endif
    set_flag(PIPE_MTE2, PIPE_V, EV_V_IN);
    wait_flag(PIPE_MTE2, PIPE_V, EV_V_IN);

#if H3_QKV_WS_BF16
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_X_F32].ReinterpretCast<float>(),
        ubRaw[V_UB_IN_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        valid_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#endif
    if (valid_rows < 64) {
        uint8_t pad_rep = static_cast<uint8_t>((64 - valid_rows) * 2);
        vector_dup(x_f32 + valid_rows * DIM, zero_f, pad_rep, 1, 1, 8, 1);
    }
    pipe_barrier(PIPE_V);

    // 2) Exact FP32 sum of squares over all 64 rows
    vmul(sq_f32, x_f32, x_f32, 128, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(sq_f32, sq_f32, sq_f32 + 64, 64, 1, 1, 1, 16, 16, 16);
    pipe_barrier(PIPE_V);
    vcadd(rms_f32, sq_f32, 64, 1, 1, 16, false);
    pipe_barrier(PIPE_V);

    // 3) Exact IEEE-754 FP32 inv_rms = 1 / sqrt(mean_sq + eps)
    vmuls(rms_f32, rms_f32, inv128, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(rms_f32, rms_f32, eps_f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    AscendC::Sqrt<float, false>(
        ubRaw[V_UB_RMS_F32].ReinterpretCast<float>(),
        ubRaw[V_UB_RMS_F32].ReinterpretCast<float>(),
        static_cast<uint64_t>(64),
        1,
        rp_f2f);
    pipe_barrier(PIPE_V);
    vdiv(rms_f32, ones64, rms_f32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(inv_brcb),
          reinterpret_cast<__ubuf__ uint32_t*>(rms_f32),
          1, 8, 8);
    pipe_barrier(PIPE_V);

    // 4) x_f32 = (x_f32 * inv_rms) * w_f32
    vmul(x_f32,      x_f32,      inv_brcb, 64, 1, 1, 0, 16, 16, 1);
    vmul(x_f32 + 64, x_f32 + 64, inv_brcb, 64, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);
    vmul(x_f32,      x_f32,      w_f32,      64, 1, 1, 1, 16, 16, 0);
    vmul(x_f32 + 64, x_f32 + 64, w_f32 + 64, 64, 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);

    // 5) Round normalized Q/K to BF16 (RNE) into out_ub: cols 96..127 & padded rows [valid_rows..63] are FINAL!
    constexpr uint32_t out_byte_off = (OUT_SLOT == 0) ? V_UB_OUT0 : V_UB_OUT1;
    if constexpr (OUT_SLOT == 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    } else {
        wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    }
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[out_byte_off].ReinterpretCast<bfloat16_t>(),
        ubRaw[V_UB_X_F32].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        128,
        rp_f2bf);
    pipe_barrier(PIPE_V);

    // 6) Partial-96 NeoX RoPE in FP32 on rounded xn_bf16[0..valid_rows-1, 0..95]
    uint8_t vr = static_cast<uint8_t>(valid_rows);
    set_vector_mask(0ULL, (1ULL << HALF_R) - 1ULL);

    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_X_F32].ReinterpretCast<float>(),
        ubRaw[out_byte_off].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(HALF_R),
        vr,
        rp_a_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_X_F32 + 192].ReinterpretCast<float>(),
        ubRaw[out_byte_off + 96].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(HALF_R),
        vr,
        rp_a_bf2f);
    pipe_barrier(PIPE_V);

    // Pass A: r_a = a * cos - b * sin -> out cols 0..47
    vmul(tmp0, x_f32,          rope_f32,          vr, 1, 1, 1, 8, 16, 12);
    vmul(tmp1, x_f32 + HALF_R, rope_f32 + HALF_R, vr, 1, 1, 1, 8, 16, 12);
    pipe_barrier(PIPE_V);
    vsub(tmp0, tmp0, tmp1, vr, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[out_byte_off].ReinterpretCast<bfloat16_t>(),
        ubRaw[V_UB_TMP0].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(HALF_R),
        vr,
        rp_rot_f2bf);
    pipe_barrier(PIPE_V);

    // Pass B: r_b = b * cos + a * sin -> out cols 48..95 (48-lane mask preserves cols 96..127!)
    vmul(tmp0, x_f32 + HALF_R, rope_f32,          vr, 1, 1, 1, 8, 16, 12);
    vmul(tmp1, x_f32,          rope_f32 + HALF_R, vr, 1, 1, 1, 8, 16, 12);
    pipe_barrier(PIPE_V);
    vadd(tmp0, tmp0, tmp1, vr, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[out_byte_off + 96].ReinterpretCast<bfloat16_t>(),
        ubRaw[V_UB_TMP0].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(HALF_R),
        vr,
        rp_rot_f2bf);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
#if !H3_QKV_WS_BF16
    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#endif
    if constexpr (OUT_SLOT == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
    }
}

// Exact V cast (BF16 -> FP32 -> FP16, matching h3_fast_qkv_bnsd.cpp bit-for-bit) on 1 head (64 rows x 128 cols).
template <int32_t OUT_SLOT>
__aicore__ inline void compute_v_head_64(
    int32_t valid_rows,  // 1..64
    __gm__ WsElemT* __restrict__ ws_head_src,
    __ubuf__ half*  in_bf,
    __ubuf__ float* x_f32,
    __ubuf__ half*  out_f16,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    half zero_h = static_cast<half>(0.0f);
    uint8_t valid_rep = static_cast<uint8_t>(valid_rows * 2);

    wait_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#if H3_QKV_WS_BF16
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    copy_gm_to_ubuf(in_bf, reinterpret_cast<__gm__ half*>(ws_head_src),
                    0, static_cast<uint16_t>(valid_rows), 8, 8, 0);
#else
    (void)in_bf;
    (void)ubRaw;
    copy_gm_to_ubuf(x_f32, ws_head_src,
                    0, static_cast<uint16_t>(valid_rows), 16, 16, 0);
#endif
    set_flag(PIPE_MTE2, PIPE_V, EV_V_IN);
    wait_flag(PIPE_MTE2, PIPE_V, EV_V_IN);

#if H3_QKV_WS_BF16
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_X_F32].ReinterpretCast<float>(),
        ubRaw[V_UB_IN_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        valid_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
    pipe_barrier(PIPE_V);
#endif

    if constexpr (OUT_SLOT == 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    } else {
        wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    }
    vconv_f322f16(out_f16, x_f32, valid_rep, 1, 1, 4, 8);
    if (valid_rows < 64) {
        uint8_t pad_vecs = static_cast<uint8_t>(64 - valid_rows);
        vector_dup(out_f16 + valid_rows * DIM, zero_h, pad_vecs, 1, 1, 8, 1);
    }
#if !H3_QKV_WS_BF16
    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#endif
    if constexpr (OUT_SLOT == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
    }
}

#endif  // !H3_QKV_CUBE_ONLY

__aicore__ inline void run_vector(
    __gm__ WsElemT* __restrict__ gm_ws,
    __gm__ half*    __restrict__ gm_qw,
    __gm__ half*    __restrict__ gm_kw,
    __gm__ half*    __restrict__ gm_rope,
    __gm__ half*    __restrict__ gm_q_out,
    __gm__ half*    __restrict__ gm_k_out,
    __gm__ half*    __restrict__ gm_v_out,
    int32_t M,
    int32_t heads,
    int32_t batch_size,
    int32_t item_rows,
    int32_t row_offset,
    int32_t s_pad,
    int32_t kv0, int32_t kv1, int32_t kv2, int32_t kv3,
    int32_t kv4, int32_t kv5, int32_t kv6, int32_t kv7,
    float eps,
    float q_scale,
    int32_t zero_tail_rows,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    int32_t num_cores      = get_block_num();
    int32_t cid            = get_block_idx();
    int32_t vid            = get_subblockid();

    int32_t num_n_per_kind = heads >> 1;
    int32_t num_n          = 3 * num_n_per_kind;
    TileSchedule sched     = make_tile_schedule(M, num_n, phase, split_nb, my_rank);
    int32_t all_tiles      = sched.all_tiles;

    int32_t tile_base      = all_tiles / num_cores;
    int32_t tile_rem       = all_tiles % num_cores;
    int32_t my_tiles       = tile_base + (cid < tile_rem ? 1 : 0);

    if (my_tiles <= 0) {
        return;
    }

#ifdef H3_QKV_CUBE_ONLY
    (void)gm_ws; (void)gm_qw; (void)gm_kw; (void)gm_rope;
    (void)gm_q_out; (void)gm_k_out; (void)gm_v_out;
    (void)vid; (void)batch_size; (void)item_rows; (void)row_offset; (void)s_pad;
    (void)kv0; (void)kv1; (void)kv2; (void)kv3;
    (void)kv4; (void)kv5; (void)kv6; (void)kv7;
    (void)eps; (void)q_scale; (void)zero_tail_rows;
    for (int32_t t = 0; t < my_tiles; ++t) {
        wait_flag_dev(H3_QKV_FLAG_C_READY);
        ffts_signal_mte3(H3_QKV_FLAG_V_FREE);
    }
    ffts_signal_mte3(H3_QKV_FLAG_V_DONE);
    return;
#else
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, V_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_X_F32);
    __ubuf__ float* sq_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_SQ_F32);
    __ubuf__ float* tmp0      = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_TMP0);
    __ubuf__ half*  rope_bf16 = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_TMP0);
    __ubuf__ float* tmp1      = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_TMP1);
    __ubuf__ float* rope_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_ROPE_F32);
    __ubuf__ half*  in_bf     = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_IN_BF);
    __ubuf__ half*  out_ub0   = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_OUT0);
    __ubuf__ half*  out_ub1   = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_OUT1);
    __ubuf__ half*  zero_buf  = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_ZERO);
    __ubuf__ half*  qw_bf     = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_QW_BF);
    __ubuf__ half*  kw_bf     = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_KW_BF);
    __ubuf__ float* qw_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_QW_F32);
    __ubuf__ float* kw_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_KW_F32);
    __ubuf__ float* rms_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_RMS_F32);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_ONES64);
    __ubuf__ float* inv_brcb  = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_INV_BRCB);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    // Hoist zero_buf (32 rows x 128), ones64, qw_f32 (* q_scale), and kw_f32 ONCE at startup!
    half  zero_h = static_cast<half>(0.0f);
    float one_f  = 1.0f;
    vector_dup(zero_buf, zero_h, 32, 1, 1, 8, 1);
    vector_dup(ones64,   one_f,   1, 1, 1, 8, 1);

    copy_gm_to_ubuf(qw_bf, gm_qw, 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(kw_bf, gm_kw, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_V_ROPE);
    wait_flag(PIPE_MTE2, PIPE_V, EV_V_ROPE);

    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_QW_F32].ReinterpretCast<float>(),
        ubRaw[V_UB_QW_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        2,
        rp_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[V_UB_KW_F32].ReinterpretCast<float>(),
        ubRaw[V_UB_KW_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        2,
        rp_bf2f);
    if (q_scale != 1.0f) {
        float qs_f = q_scale;
        pipe_barrier(PIPE_V);
        vmuls(qw_f32, qw_f32, qs_f, 2, 1, 1, 8, 8);
    }
    // Ensure zero_buf vector_dup is visible to PIPE_MTE3 before any tail-zero store!
    set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_ROPE);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);

    __gm__ WsElemT* ws_core = gm_ws + static_cast<int64_t>(cid) * NUM_STAGES * WS_STAGE_ELEMS;

    for (int32_t t = 0; t < my_tiles; ++t) {
        int32_t tid   = t * num_cores + cid;
        int32_t m_idx = 0, nb = 0;
        decode_schedule_tile(tid, sched, m_idx, nb);
        int32_t local_row0 = m_idx * M_TILE + vid * 64;

        wait_flag_dev(H3_QKV_FLAG_C_READY);

        // Trailing 64-row half-M tile (e.g. legacy M = 8256, m_idx = 64): vid == 1 skips work, keeps exact FFTS!
        if (local_row0 >= sched.m_limit) {
            ffts_signal_mte3(H3_QKV_FLAG_V_FREE);
            continue;
        }

        // In region mode (phase 1 or 2), row_offset == 0 and m_idx is already global!
        // In batched mode (batch_size > 1), item_rows % 64 == 0 and row_offset % 64 == 0 so
        // [global_row0, global_row0 + 64) never crosses an item boundary!
        int32_t global_row0 = row_offset + local_row0;
        int32_t item_idx    = (batch_size > 1) ? (global_row0 / item_rows) : 0;
        int32_t item_row0   = (batch_size > 1) ? (global_row0 - item_idx * item_rows) : global_row0;
        int32_t kv_len_i    = (batch_size > 1)
                                  ? select_batch_kv(item_idx, kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7)
                                  : kv0;

        int32_t kind   = 0;
        int32_t h_base = 0;
        __gm__ half* gm_dst_base = gm_q_out;
        if (nb < num_n_per_kind) {
            kind        = 0;
            h_base      = nb * 2;
            gm_dst_base = gm_q_out;
        } else if (nb < 2 * num_n_per_kind) {
            kind        = 1;
            h_base      = (nb - num_n_per_kind) * 2;
            gm_dst_base = gm_k_out;
        } else {
            kind        = 2;
            h_base      = (nb - 2 * num_n_per_kind) * 2;
            gm_dst_base = gm_v_out;
        }

        // Item base head index in [B, H, s_pad, 128] BNSD layout:
        int64_t item_head_base = static_cast<int64_t>(item_idx) * heads;

        int32_t seq_limit  = (kind == 0) ? item_rows : kv_len_i;
        int32_t valid_rows = seq_limit - item_row0;
        if (valid_rows > 64) valid_rows = 64;
        if (valid_rows < 0)  valid_rows = 0;

        bool do_tail_zero = (zero_tail_rows != 0) &&
                            (item_row0 < item_rows) &&
                            (item_row0 + 64 >= item_rows) &&
                            (s_pad > item_rows);

        if (valid_rows == 0) {
            // All 64 rows are past kv_len_i (e.g., K/V on item_row0 = 16448 >= 16444): write pure zeros!
            for (int32_t hl = 0; hl < 2; ++hl) {
                __gm__ half* gm_h = gm_dst_base + (item_head_base + h_base + hl) * s_pad * DIM;
#ifdef H3_QKV_L2_BYPASS_Q
                if (kind == 0) {
                    zero_bnsd_rows_bypass(gm_h, ubRaw, item_row0, item_row0 + 64);
                    if (do_tail_zero) {
                        zero_bnsd_rows_bypass(gm_h, ubRaw, item_rows, s_pad);
                    }
                } else {
                    zero_bnsd_rows(gm_h, zero_buf, item_row0, item_row0 + 64);
                    if (do_tail_zero) {
                        zero_bnsd_rows(gm_h, zero_buf, item_rows, s_pad);
                    }
                }
#else
                zero_bnsd_rows(gm_h, zero_buf, item_row0, item_row0 + 64);
                if (do_tail_zero) {
                    zero_bnsd_rows(gm_h, zero_buf, item_rows, s_pad);
                }
#endif
            }
            ffts_signal_mte3(H3_QKV_FLAG_V_FREE);
            continue;
        }

        __gm__ WsElemT* ws_aiv = ws_core
            + static_cast<int64_t>(t & 1) * WS_STAGE_ELEMS
            + static_cast<int64_t>(vid * 64) * N_TILE;

        if (kind < 2) {
            // Q or K tile: load RoPE [global_row0..+valid_rows, 0..95] ONCE and reuse across h0 & h1!
            // (rope_packed has shape [B * item_rows, 96], indexed by global_row0!)
            wait_flag(PIPE_V, PIPE_MTE2, EV_V_ROPE);
            copy_gm_to_ubuf(
                rope_bf16,
                gm_rope + static_cast<int64_t>(global_row0) * ROPE_D,
                0,
                1,
                static_cast<uint16_t>(valid_rows * 6),
                0,
                0);
            set_flag(PIPE_MTE2, PIPE_V, EV_V_ROPE);
            wait_flag(PIPE_MTE2, PIPE_V, EV_V_ROPE);

            uint8_t rope_rep = static_cast<uint8_t>((valid_rows * ROPE_D + 63) / 64);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[V_UB_ROPE_F32].ReinterpretCast<float>(),
                ubRaw[V_UB_TMP0].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                rope_rep,
                rp_bf2f);
            pipe_barrier(PIPE_V);

            __ubuf__ float* w_use = (kind == 0) ? qw_f32 : kw_f32;

            // Head 0 -> OUT0 (EV_V_OUT0)
            {
                compute_qk_head_64<0>(
                    valid_rows, eps, ws_aiv,
                    in_bf, x_f32, sq_f32, tmp0, tmp1,
                    rope_f32, w_use, rms_f32, ones64, inv_brcb, ubRaw);

                wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
                __gm__ half* gm_h0 = gm_dst_base + (item_head_base + h_base) * s_pad * DIM;
#ifdef H3_QKV_L2_BYPASS_Q
                if (kind == 0) {
                    AscendC::GlobalTensor<bfloat16_t> qGm;
                    qGm.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(gm_h0 + static_cast<int64_t>(item_row0) * DIM));
                    qGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    AscendC::DataCopyParams cp_q(1, 512, 0, 0);
                    AscendC::DataCopy(qGm, ubRaw[V_UB_OUT0].ReinterpretCast<bfloat16_t>(), cp_q);
                } else {
                    copy_ubuf_to_gm(
                        gm_h0 + static_cast<int64_t>(item_row0) * DIM,
                        out_ub0,
                        0, 1, 512, 0, 0);
                }
#else
                copy_ubuf_to_gm(
                    gm_h0 + static_cast<int64_t>(item_row0) * DIM,
                    out_ub0,
                    0, 1, 512, 0, 0);
#endif
                set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
                if (do_tail_zero) {
#ifdef H3_QKV_L2_BYPASS_Q
                    if (kind == 0) {
                        zero_bnsd_rows_bypass(gm_h0, ubRaw, item_rows, s_pad);
                    } else {
                        zero_bnsd_rows(gm_h0, zero_buf, item_rows, s_pad);
                    }
#else
                    zero_bnsd_rows(gm_h0, zero_buf, item_rows, s_pad);
#endif
                }
            }
            // Head 1 -> OUT1 (EV_V_OUT1)
            {
                compute_qk_head_64<1>(
                    valid_rows, eps, ws_aiv + DIM,
                    in_bf, x_f32, sq_f32, tmp0, tmp1,
                    rope_f32, w_use, rms_f32, ones64, inv_brcb, ubRaw);

                wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
                __gm__ half* gm_h1 = gm_dst_base + (item_head_base + h_base + 1) * s_pad * DIM;
#ifdef H3_QKV_L2_BYPASS_Q
                if (kind == 0) {
                    AscendC::GlobalTensor<bfloat16_t> qGm;
                    qGm.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(gm_h1 + static_cast<int64_t>(item_row0) * DIM));
                    qGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    AscendC::DataCopyParams cp_q(1, 512, 0, 0);
                    AscendC::DataCopy(qGm, ubRaw[V_UB_OUT1].ReinterpretCast<bfloat16_t>(), cp_q);
                } else {
                    copy_ubuf_to_gm(
                        gm_h1 + static_cast<int64_t>(item_row0) * DIM,
                        out_ub1,
                        0, 1, 512, 0, 0);
                }
#else
                copy_ubuf_to_gm(
                    gm_h1 + static_cast<int64_t>(item_row0) * DIM,
                    out_ub1,
                    0, 1, 512, 0, 0);
#endif
                set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
                if (do_tail_zero) {
#ifdef H3_QKV_L2_BYPASS_Q
                    if (kind == 0) {
                        zero_bnsd_rows_bypass(gm_h1, ubRaw, item_rows, s_pad);
                    } else {
                        zero_bnsd_rows(gm_h1, zero_buf, item_rows, s_pad);
                    }
#else
                    zero_bnsd_rows(gm_h1, zero_buf, item_rows, s_pad);
#endif
                }
            }
            // Release tmp0/rope_bf16 alias after both heads finish RoPE!
            set_flag(PIPE_V, PIPE_MTE2, EV_V_ROPE);
        } else {
            // V tile: exact BF16 -> FP32 -> FP16 for both heads + 16 KiB contiguous BNSD write!
            {
                compute_v_head_64<0>(
                    valid_rows, ws_aiv,
                    in_bf, x_f32, out_ub0, ubRaw);

                wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
                __gm__ half* gm_h0 = gm_dst_base + (item_head_base + h_base) * s_pad * DIM;
                copy_ubuf_to_gm(
                    gm_h0 + static_cast<int64_t>(item_row0) * DIM,
                    out_ub0,
                    0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
                if (do_tail_zero) {
                    zero_bnsd_rows(gm_h0, zero_buf, item_rows, s_pad);
                }
            }
            {
                compute_v_head_64<1>(
                    valid_rows, ws_aiv + DIM,
                    in_bf, x_f32, out_ub1, ubRaw);

                wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
                __gm__ half* gm_h1 = gm_dst_base + (item_head_base + h_base + 1) * s_pad * DIM;
                copy_ubuf_to_gm(
                    gm_h1 + static_cast<int64_t>(item_row0) * DIM,
                    out_ub1,
                    0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
                if (do_tail_zero) {
                    zero_bnsd_rows(gm_h1, zero_buf, item_rows, s_pad);
                }
            }
        }

        ffts_signal_mte3(H3_QKV_FLAG_V_FREE);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_ROPE);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    ffts_signal_mte3(H3_QKV_FLAG_V_DONE);
#endif  // !H3_QKV_CUBE_ONLY
}

#endif  // __DAV_C220_VEC__

}  // namespace h3_fqkv

// ============================================================================
// Device Kernel Entry Point (MIX AIC 1 : 2 AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fused_qkv_rope_bnsd_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ w_qkv_nz_gm,
    __gm__ uint8_t* __restrict__ q_norm_w_gm,
    __gm__ uint8_t* __restrict__ k_norm_w_gm,
    __gm__ uint8_t* __restrict__ rope_table_gm,
    __gm__ uint8_t* __restrict__ q_out_gm,
    __gm__ uint8_t* __restrict__ k_out_gm,
    __gm__ uint8_t* __restrict__ v_out_gm,
    __gm__ uint8_t* __restrict__ ws_gm,
    int32_t M,
    int32_t K,
    int32_t heads,
    int32_t batch_size,
    int32_t item_rows,
    int32_t row_offset,
    int32_t s_pad,
    int32_t kv0, int32_t kv1, int32_t kv2, int32_t kv3,
    int32_t kv4, int32_t kv5, int32_t kv6, int32_t kv7,
    float eps,
    float q_scale,
    int32_t zero_tail_rows,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank,
    uint64_t ffts_addr)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __CCE_AICORE__
    if (ffts_addr != 0ULL) {
        AscendC::SetSyncBaseAddr(ffts_addr);
    }

#ifdef __DAV_C220_CUBE__
    (void)q_norm_w_gm; (void)k_norm_w_gm; (void)rope_table_gm;
    (void)q_out_gm; (void)k_out_gm; (void)v_out_gm;
    (void)batch_size; (void)item_rows; (void)row_offset; (void)s_pad;
    (void)kv0; (void)kv1; (void)kv2; (void)kv3;
    (void)kv4; (void)kv5; (void)kv6; (void)kv7;
    (void)eps; (void)q_scale; (void)zero_tail_rows;
    h3_fqkv::run_cube(
        reinterpret_cast<__gm__ bfloat16_t*>(x_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(w_qkv_nz_gm),
        reinterpret_cast<__gm__ h3_fqkv::WsElemT*>(ws_gm),
        M, K, heads, phase, split_nb, my_rank);
#elif defined(__DAV_C220_VEC__)
    (void)x_gm; (void)w_qkv_nz_gm; (void)K;
    h3_fqkv::run_vector(
        reinterpret_cast<__gm__ h3_fqkv::WsElemT*>(ws_gm),
        reinterpret_cast<__gm__ half*>(q_norm_w_gm),
        reinterpret_cast<__gm__ half*>(k_norm_w_gm),
        reinterpret_cast<__gm__ half*>(rope_table_gm),
        reinterpret_cast<__gm__ half*>(q_out_gm),
        reinterpret_cast<__gm__ half*>(k_out_gm),
        reinterpret_cast<__gm__ half*>(v_out_gm),
        M, heads, batch_size, item_rows, row_offset, s_pad,
        kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7,
        eps, q_scale, zero_tail_rows,
        phase, split_nb, my_rank);
#endif
#endif  // __CCE_AICORE__
}

// ============================================================================
// Host C ABI Launchers (compiled only in host pass)
// ============================================================================
#ifndef __CCE_AICORE__

namespace {

uint64_t resolve_ffts_sync_addr() {
    using AclGetHwSyncFn = int (*)(void**);
    using RtGetC2cFn     = int (*)(uint64_t*, uint32_t*);

    static bool initialized = false;
    static AclGetHwSyncFn acl_fn = nullptr;
    static RtGetC2cFn     rt_fn  = nullptr;

    if (!initialized) {
        acl_fn = reinterpret_cast<AclGetHwSyncFn>(dlsym(RTLD_DEFAULT, "aclrtGetHardwareSyncAddr"));
        rt_fn  = reinterpret_cast<RtGetC2cFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
        if (acl_fn == nullptr && rt_fn == nullptr) {
            void* rt_handle = dlopen("libruntime.so", RTLD_LAZY);
            if (rt_handle != nullptr) {
                rt_fn = reinterpret_cast<RtGetC2cFn>(dlsym(rt_handle, "rtGetC2cCtrlAddr"));
            }
        }
        initialized = true;
    }

    if (acl_fn != nullptr) {
        void* addr = nullptr;
        if (acl_fn(&addr) == 0 && addr != nullptr) {
            return reinterpret_cast<uint64_t>(addr);
        }
    }
    if (rt_fn != nullptr) {
        uint64_t addr = 0;
        uint32_t len  = 0;
        if (rt_fn(&addr, &len) == 0 && addr != 0ULL) {
            return addr;
        }
    }
    return 0ULL;
}

}  // namespace

extern "C" int64_t h3_fused_qkv_rope_bnsd_workspace_bytes(void) {
    return h3_fqkv::WORKSPACE_BYTES;
}

// Backward-compatible Wave 12 C ABI launcher (B = 1).
extern "C" int h3_fused_qkv_rope_bnsd_launch(
    void* stream,
    const void* x_bf16,
    const void* w_qkv_nz,
    const void* q_norm_w,
    const void* k_norm_w,
    const void* rope_table,
    void* q_out_bnsd,
    void* k_out_bnsd,
    void* v_out_bnsd,
    void* workspace,
    int32_t M,
    int32_t K,
    int32_t heads,
    int32_t row_offset,
    int32_t s_q,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps,
    float q_scale,
    int32_t zero_tail_rows)
{
    if (x_bf16 == nullptr || w_qkv_nz == nullptr || q_norm_w == nullptr || k_norm_w == nullptr ||
        rope_table == nullptr || q_out_bnsd == nullptr || k_out_bnsd == nullptr ||
        v_out_bnsd == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M <= 0 || (M % 64) != 0 || K <= 0 || (K % 128) != 0 || K > 65535 ||
        heads <= 0 || (heads % 2) != 0 || (3 * heads * 128) > 65535 ||
        row_offset < 0 || s_q <= 0 || kv_seqlen <= 0 || kv_seqlen > s_q ||
        s_pad < s_q || (row_offset + M) > s_pad) {
        return -2;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_qkv_rope_bnsd_kernel<<<h3_fqkv::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_qkv_nz)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(q_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(rope_table)),
        reinterpret_cast<uint8_t*>(q_out_bnsd),
        reinterpret_cast<uint8_t*>(k_out_bnsd),
        reinterpret_cast<uint8_t*>(v_out_bnsd),
        reinterpret_cast<uint8_t*>(workspace),
        M,
        K,
        heads,
        1,
        s_q,
        row_offset,
        s_pad,
        kv_seqlen, 1, 1, 1, 1, 1, 1, 1,
        eps,
        q_scale,
        zero_tail_rows,
        0,
        0,
        0,
        ffts_addr);
    return 0;
}

// Feature 2A: N-Slice Zero-Double-Read Two-Phase SP Overlap Launcher (B = 1).
//   phase == 1: x_bf16 is x_sp [M_total/2, K]; computes local full 128-row tiles for nb in [0, split_nb).
//               rope_table MUST be the full [s_q, 96] table (indexed by global row!).
//               Pass zero_tail_rows = 1 in BOTH phase 1 and phase 2 so rank 1's m_idx = 128
//               tiles in phase 1 (nb < split_nb) also zero [s_q, s_pad) exactly once!
//   phase == 2: x_bf16 is ag_x_full [M_total, K]; finishes remaining M-tiles for nb in [0, split_nb)
//               (100% L2 hit on W_qkv!) then sweeps ALL M-tiles for nb in [split_nb, 3*heads/2).
extern "C" int h3_fused_qkv_rope_bnsd_region_launch(
    void* stream,
    const void* x_bf16,
    const void* w_qkv_nz,
    const void* q_norm_w,
    const void* k_norm_w,
    const void* rope_table,
    void* q_out_bnsd,
    void* k_out_bnsd,
    void* v_out_bnsd,
    void* workspace,
    int32_t M_total,
    int32_t K,
    int32_t heads,
    int32_t s_q,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps,
    float q_scale,
    int32_t zero_tail_rows,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    if (x_bf16 == nullptr || w_qkv_nz == nullptr || q_norm_w == nullptr || k_norm_w == nullptr ||
        rope_table == nullptr || q_out_bnsd == nullptr || k_out_bnsd == nullptr ||
        v_out_bnsd == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M_total < 256 || (M_total % 128) != 0 ||
        K <= 0 || (K % 128) != 0 || K > 65535 ||
        heads <= 0 || (heads % 2) != 0 || (3 * heads * 128) > 65535 ||
        s_q <= 0 || kv_seqlen <= 0 || kv_seqlen > s_q ||
        s_pad < s_q || M_total > s_pad ||
        (phase != 1 && phase != 2) ||
        (my_rank != 0 && my_rank != 1)) {
        return -2;
    }
    int32_t num_n = 3 * (heads >> 1);
    if (split_nb < 0 || split_nb > num_n) {
        return -2;
    }
    if (phase == 1 && split_nb == 0) {
        return 0;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_qkv_rope_bnsd_kernel<<<h3_fqkv::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_qkv_nz)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(q_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(rope_table)),
        reinterpret_cast<uint8_t*>(q_out_bnsd),
        reinterpret_cast<uint8_t*>(k_out_bnsd),
        reinterpret_cast<uint8_t*>(v_out_bnsd),
        reinterpret_cast<uint8_t*>(workspace),
        M_total,
        K,
        heads,
        1,
        s_q,
        0,
        s_pad,
        kv_seqlen, 1, 1, 1, 1, 1, 1, 1,
        eps,
        q_scale,
        zero_tail_rows,
        phase,
        split_nb,
        my_rank,
        ffts_addr);
    return 0;
}

// Feature 2C: Batched DiT Launcher (batch_size in 1..8, item_rows % 64 == 0, row_offset % 64 == 0).
// Writes directly to [batch_size, heads, s_pad, 128] BNSD Q/K/V with per-item kv0..kv7 masking.
// Pass zero_tail_rows = 1 on BOTH halves in two-half SP mode!
extern "C" int h3_fused_qkv_rope_bnsd_batched_launch(
    void* stream,
    const void* x_bf16,
    const void* w_qkv_nz,
    const void* q_norm_w,
    const void* k_norm_w,
    const void* rope_packed,
    void* q_out_bnsd,
    void* k_out_bnsd,
    void* v_out_bnsd,
    void* workspace,
    int32_t M,
    int32_t K,
    int32_t heads,
    int32_t batch_size,
    int32_t item_rows,
    int32_t row_offset,
    int32_t s_pad,
    int32_t kv0, int32_t kv1, int32_t kv2, int32_t kv3,
    int32_t kv4, int32_t kv5, int32_t kv6, int32_t kv7,
    float eps,
    float q_scale,
    int32_t zero_tail_rows)
{
    if (x_bf16 == nullptr || w_qkv_nz == nullptr || q_norm_w == nullptr || k_norm_w == nullptr ||
        rope_packed == nullptr || q_out_bnsd == nullptr || k_out_bnsd == nullptr ||
        v_out_bnsd == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M <= 0 || (M % 64) != 0 || K <= 0 || (K % 128) != 0 || K > 65535 ||
        heads <= 0 || (heads % 2) != 0 || (3 * heads * 128) > 65535 ||
        batch_size < 1 || batch_size > 8 ||
        item_rows <= 0 || (item_rows % 64) != 0 ||
        row_offset < 0 || (row_offset % 64) != 0 ||
        s_pad < item_rows ||
        (static_cast<int64_t>(row_offset) + M) > (static_cast<int64_t>(batch_size) * item_rows)) {
        return -2;
    }
    int32_t kvs[8] = {kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7};
    for (int32_t b = 0; b < batch_size; ++b) {
        if (kvs[b] <= 0 || kvs[b] > item_rows) {
            return -2;
        }
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_qkv_rope_bnsd_kernel<<<h3_fqkv::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_qkv_nz)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(q_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k_norm_w)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(rope_packed)),
        reinterpret_cast<uint8_t*>(q_out_bnsd),
        reinterpret_cast<uint8_t*>(k_out_bnsd),
        reinterpret_cast<uint8_t*>(v_out_bnsd),
        reinterpret_cast<uint8_t*>(workspace),
        M,
        K,
        heads,
        batch_size,
        item_rows,
        row_offset,
        s_pad,
        kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7,
        eps,
        q_scale,
        zero_tail_rows,
        0,
        0,
        0,
        ffts_addr);
    return 0;
}

#endif  // !__CCE_AICORE__
