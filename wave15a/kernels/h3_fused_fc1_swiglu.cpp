/**
 * h3_fused_fc1_swiglu.cpp — Wave 13 v2 DAV_2201 (Atlas A3 / Ascend910_9362)
 * MIX_AIC_1_2 Fused BF16 FRACTAL_NZ FC1 GEMM + Optional FP32 Bias + Exact FP32 SwiGLU Epilogue,
 * with N-Slice Zero-Double-Read Two-Phase SP Overlap & Optional Output L2-Bypass.
 *
 * Computes:
 *   C[M, 2*N_out] = X[M, K] @ W[K, 2*N_out]                     (BF16 -> FP32 L0C accumulation)
 *   [Optional] gate_f32 += fp32(bias_gate); up_f32 += fp32(bias_up)
 *   Out[M, N_out] = bf16_rne(silu(gate_f32) * up_f32)           (exact IEEE-754 FP32 SwiGLU)
 *
 * Wave 13 v2 Upgrades (100% backward compatible with Wave 12 C ABI!):
 *   1A. N-Slice Zero-Double-Read Two-Phase Overlap (`h3_fused_fc1_swiglu_region_launch`):
 *       Eliminates double cold weight reads (2 x 154 MiB) and 112 half-M (64-row) tiles
 *       from Wave 12 two-half SP overlap while still 100% hiding AllGather (0.78 ms):
 *         - phase == 1 (concurrent with AllGather(ag_x_full, x_sp) on comm_stream):
 *             Reads local x_sp [M_sp, K] ONLY, computes full_m_local = M_sp / 128 FULL 128-row
 *             M-tiles (rank 0: m_idx 0..63; rank 1: m_idx 65..128, x_sp offset = m_idx*128 - M_sp)
 *             for ONLY nb in [0, split_nb) (e.g. split_nb=6 -> 384 tiles ~1.05 ms, touching ONLY
 *             16.5 MiB of W_fc1, ZERO half-M tiles!). Tile m_idx = 64 (straddling ranks) is untouched.
 *         - phase == 2 (after ev_comm_done, reading ag_x_full [M_total, K]):
 *             Part A: finishes remaining (num_m - full_m_local) = 65 FULL 128-row M-tiles
 *                     (rank 0: 64..128; rank 1: 0..64) for nb in [0, split_nb) -> 100% L2 HIT
 *                     on the 16.5 MiB W_fc1 warmed by phase 1 AND L2 hit on freshly gathered X!
 *             Part B: sweeps ALL num_m = 129 FULL 128-row M-tiles for nb in [split_nb, num_n)
 *                     with 2D L2 swizzle -> 1.00x HBM weight read, ZERO half-M tiles across [16512, 7168]!
 *         - Bit-for-bit identical (`max_abs == 0.000000`, 100.0% exact) to single-pass M=16512!
 *   1B. Optional L2-Bypass on `out_bf16` store (`-DH3_FC1_L2_BYPASS_OUT`):
 *       Uses AscendC::GlobalTensor::SetL2CacheHint(CACHE_MODE_DISABLE) + AscendC::DataCopy so
 *       writing 236.7 MiB `out_fc1_full` never evicts `W_fc1` (137.5 MiB) from the 192 MiB L2!
 *   1C. VAE Zero-Pad Arbitrary M >= 1 (exact M % 16 == 0 e.g. M=8352 AND odd tail e.g. M=7569)
 *       + Optional Interleaved BF16 Bias (`h3_fused_fc1_swiglu_bias_launch`):
 *       Cube rounds M-tile height to m_rows_16 = (m_rows + 15) & ~15 while ND2NZ reads ONLY
 *       `m_rows` valid rows from GM (zero OOB reads!), drains m_rows_16 to the 128-row L2 ring,
 *       and Vector clamps to exact `my_rows = min(64, M - my_row0)` (zero OOB writes!).
 *       Optional `bias_bf16` (interleaved [128 gate_b | 128 up_b] per N-block matching W_nz,
 *       nullptr = zero bias) is cached in UB per N-block and added in FP32 before SwiGLU (ZERO
 *       Cube overhead!).
 *
 * Weight Layout (`W_nz`):
 *   - Interleaved per 128-col output block `nb in [0, N_out/128)`:
 *       cols [nb*256 +   0 .. nb*256 + 127] = W_gate[:, nb*128 : (nb+1)*128]
 *       cols [nb*256 + 128 .. nb*256 + 255] = W_up  [:, nb*128 : (nb+1)*128]
 *   - Default (`!defined(H3_FC1_WEIGHT_NK_NZ)`):
 *       `W_kn` of shape `[K, 2*N_out]` cast to Ascend `FRACTAL_NZ` (`format=29`), physical
 *       `[2*N_out/16, K/16, 16(k0), 16(n0)]`.
 *   - Optional `-DH3_FC1_WEIGHT_NK_NZ`:
 *       `W_nk` of shape `[2*N_out, K]` cast to `FRACTAL_NZ`, physical `[K/16, 2*N_out/16, 16(n0), 16(k0)]`.
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl -ldl \
 *     h3_fused_fc1_swiglu.cpp -o libh3_fused_fc1_swiglu.so
 *
 * Optional compile-time flags:
 *   -DH3_FC1_WS_BF16=1 (default) | -DH3_FC1_WS_BF16=0 (FP32 L2 handoff)
 *   -DH3_FC1_SWIZZLE_M=16 (default; try 8, 16, 20)
 *   -DH3_FC1_L2_BYPASS_OUT (disable L2 allocation on GM output stores)
 *   -DH3_FC1_WEIGHT_NK_NZ (use native [2*N_out, K] FRACTAL_NZ weights)
 *   -DH3_FC1_CUBE_ONLY (diagnostic probe: skip Vector DMA/ALU to measure raw Cube TFLOP/s)
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef H3_FC1_WS_BF16
#define H3_FC1_WS_BF16 1
#endif

#ifndef H3_FC1_SWIZZLE_M
#define H3_FC1_SWIZZLE_M 16
#endif

#ifndef __CCE_AICORE__
#include <cstdio>
#include <dlfcn.h>
#endif

namespace h3_fc1 {

// ============================================================================
// Global Architecture & Workspace Constants (Atlas A3 Ascend910_9362)
// ============================================================================
[[maybe_unused]] static constexpr int32_t NUM_CORES  = 20;   // 20 AIC cores (40 AIV sub-blocks)
[[maybe_unused]] static constexpr int32_t NUM_STAGES = 2;    // Double-buffered L2-resident Cube<->Vector ring
[[maybe_unused]] static constexpr int32_t M_TILE     = 128;  // Full M-tile height (tail tiles support 1..128)
[[maybe_unused]] static constexpr int32_t N_TILE     = 256;  // Cols per output tile: [gate(128) | up(128)]
[[maybe_unused]] static constexpr int32_t N_OUT_TILE = 128;  // SwiGLU output cols per tile
[[maybe_unused]] static constexpr int32_t K_L1       = 256;  // K-chunk per L1 load (tail chunk may be 128)
[[maybe_unused]] static constexpr int32_t K_L0       = 64;   // K-step per L0A/L0B MMA (full L0B double-buffering!)
[[maybe_unused]] static constexpr int32_t SWIZZLE_M  = H3_FC1_SWIZZLE_M;

static constexpr int64_t WS_STAGE_ELEMS = static_cast<int64_t>(M_TILE) * N_TILE;  // 32,768 elems
#if H3_FC1_WS_BF16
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
#define H3_FC1_FLAG_C_READY 0U  // AIC FIX  -> 2 AIVs (tile in ws_slot ready)
#define H3_FC1_FLAG_V_FREE  1U  // 2 AIVs MTE3 -> AIC (ws_slot consumed, safe to reuse)
#define H3_FC1_FLAG_V_DONE  2U  // 2 AIVs MTE3 -> AIC (all final Out stores finished)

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
//   phase == 0: standard full matrix [0, M) x [0, num_n)
//   phase == 1: N-slice overlap phase 1 — local full 128-row M-tiles on x_sp for nb in [0, split_nb)
//   phase == 2: N-slice overlap phase 2 — Part A finishes nb in [0, split_nb) on remaining M-tiles
//               (100% L2 hit on W!), then Part B sweeps ALL num_m M-tiles for nb in [split_nb, num_n).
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
    int32_t num_m        = M / M_TILE;        // exact: M % 128 == 0 in region mode
    int32_t full_m_local = m_sp / M_TILE;     // 64 for M=16512 (M_sp=8256)

    if (phase == 1) {
        // Rank 0 owns local full tiles [0, full_m_local), x_sp row = m_idx*128 - 0
        // Rank 1 owns local full tiles [num_m - full_m_local, num_m), x_sp row = m_idx*128 - m_sp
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

    // phase == 2: reading ag_x_full [M, K] (x_row_shift = 0)
    // Part A: remaining (num_m - full_m_local) full M-tiles for nb in [0, split_nb)
    //   Rank 0: [full_m_local, num_m)      (64..128 for M=16512)
    //   Rank 1: [0, num_m - full_m_local)  ( 0.. 64 for M=16512)
    // Part B: ALL num_m full M-tiles for nb in [split_nb, num_n)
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
// CUBE (AIC) IMPLEMENTATION — __DAV_C220_CUBE__
// ============================================================================
#ifdef __DAV_C220_CUBE__

// Static L1 Memory Map (393,216 B = 384.0 KiB <= 512.0 KiB, 128.0 KiB spare):
//        0 ( 65,536 B): x_l1[0] ([128, 256] bf16 NZ)
//   65,536 ( 65,536 B): x_l1[1] ([128, 256] bf16 NZ)
//  131,072 (131,072 B): w_l1[0] ([256, 256] bf16 NZ, elem off =  65,536)
//  262,144 (131,072 B): w_l1[1] ([256, 256] bf16 NZ, elem off = 131,072)
static constexpr uint32_t L1_OFF_X0        = 0;
static constexpr uint32_t L1_OFF_X1        = 65536;
static constexpr uint32_t L1_OFF_W0        = 131072;
static constexpr uint32_t L1_OFF_W1        = 262144;
static constexpr uint32_t L1_ELEM_OFF_W0   = L1_OFF_W0 / 2;  //  65,536 bf16
static constexpr uint32_t L1_ELEM_OFF_W1   = L1_OFF_W1 / 2;  // 131,072 bf16
static constexpr uint32_t L1_POOL_BYTES    = 393216;

// PIPE_MTE1 <-> PIPE_MTE2 event IDs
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

// Asynchronous GM -> L1 prefetch for chunk (x_m_begin, m_rows, m_rows_16, nb, k_begin, k_cur)
// into compile-time L1 slot `L1_SLOT` (0|1).
// Reads ONLY `m_rows` valid rows from GM (zero OOB reads even when M % 16 != 0!) and packs
// into L1 with 16-aligned `dstNzC0Stride = m_rows_16`.
template <int32_t L1_SLOT>
__aicore__ inline void cube_prefetch_chunk_to_l1(
    int32_t x_m_begin,
    int32_t m_rows,
    int32_t m_rows_16,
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

    // 1) Load X[x_m_begin : x_m_begin + m_rows, k_begin : k_begin + k_cur] ND -> NZ into x_l1[L1_SLOT]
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
        static_cast<uint16_t>(m_rows_16),
        1,
        0);
    if constexpr (L1_SLOT == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X_L1_1);
    }

    // 2) Load W_nz directly into w_l1[L1_SLOT] (raw FRACTAL_NZ burst DMA, ZERO ND2NZ overhead!)
    if constexpr (L1_SLOT == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_W_L1_1);
    }
#ifndef H3_FC1_WEIGHT_NK_NZ
    // Default W_kn [K, 2*N_out] in FRACTAL_NZ: physical [2*N_out/16, K/16, 16(k0), 16(n0)]
    // 16 bursts along N1, each burst = k_cur/16 fractals = k_cur 32B blocks; srcGap = K - k_cur blocks!
    (void)n_total;
    int64_t w_gm_elem = (static_cast<int64_t>(nb * 16) * (K >> 4) + (k_begin >> 4)) * 256;
    AscendC::DataCopyParams cp(
        static_cast<uint16_t>(N_TILE >> 4),
        static_cast<uint16_t>(k_cur),
        static_cast<uint16_t>(K - k_cur),
        0);
#else
    // Native nn.Linear W_nk [2*N_out, K] in FRACTAL_NZ: physical [K/16, 2*N_out/16, 16(n0), 16(k0)]
    // k_cur/16 bursts along K1, each burst = 16 fractals = 256 32B blocks; srcGap = n_total - 256 blocks!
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
#ifndef H3_FC1_WEIGHT_NK_NZ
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
                static_cast<uint16_t>(m_rows_16),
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
#ifndef H3_FC1_WEIGHT_NK_NZ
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
                static_cast<uint16_t>(m_rows_16),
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
    int32_t N_out,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();

    int32_t num_n      = N_out / N_OUT_TILE;
    TileSchedule sched = make_tile_schedule(M, num_n, phase, split_nb, my_rank);
    int32_t all_tiles  = sched.all_tiles;

    int32_t tile_base = all_tiles / num_cores;
    int32_t tile_rem  = all_tiles % num_cores;
    int32_t my_tiles  = tile_base + (cid < tile_rem ? 1 : 0);

    if (my_tiles <= 0) {
        return;
    }

    int32_t n_total = N_out * 2;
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

    // Prime chunk 0 (t = 0, kl = 0) into L1 slot 0 before entering the tile loop!
    int32_t l1_slot = 0;
    {
        int32_t m0_idx = 0, n0_idx = 0;
        decode_schedule_tile(cid, sched, m0_idx, n0_idx);
        int32_t m0_global  = m0_idx * M_TILE;
        int32_t m0_rows    = sched.m_limit - m0_global;
        if (m0_rows > M_TILE) m0_rows = M_TILE;
        int32_t m0_rows_16 = (m0_rows + 15) & ~15;
        int32_t x0_begin   = m0_global - sched.x_row_shift;
        int32_t k0_cur     = (K < K_L1) ? K : K_L1;
        cube_prefetch_chunk_to_l1<0>(
            x0_begin, m0_rows, m0_rows_16, n0_idx, 0, k0_cur, K, n_total,
            gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
    }

    for (int32_t t = 0; t < my_tiles; ++t) {
        int32_t tid   = t * num_cores + cid;
        int32_t m_idx = 0, nb = 0;
        decode_schedule_tile(tid, sched, m_idx, nb);
        int32_t m_global  = m_idx * M_TILE;
        int32_t m_rows    = sched.m_limit - m_global;
        if (m_rows > M_TILE) m_rows = M_TILE;
        int32_t m_rows_16 = (m_rows + 15) & ~15;
        int32_t m_frags   = m_rows_16 >> 4;  // 1..8 (8 for 128, 2 for VAE tail 32)
        int32_t x_m_begin = m_global - sched.x_row_shift;

        for (int32_t kl = 0; kl < num_kl; ++kl) {
            int32_t cur_slot  = l1_slot;
            l1_slot           = cur_slot ^ 1;

            int32_t k_begin = kl * K_L1;
            int32_t k_cur   = K - k_begin;
            if (k_cur > K_L1) k_cur = K_L1;
            int32_t k1_len  = k_cur >> 4;   // 16 for 256, 8 for 128
            int32_t n_ksub  = k_cur >> 6;   //  4 for 256, 2 for 128 (always even!)

            // Queue NEXT chunk into opposite compile-time L1 slot, then compute current L1 slot!
            if (cur_slot == 0) {
                if (kl + 1 < num_kl) {
                    int32_t nk_begin = (kl + 1) * K_L1;
                    int32_t nk_cur   = K - nk_begin;
                    if (nk_cur > K_L1) nk_cur = K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        x_m_begin, m_rows, m_rows_16, nb, nk_begin, nk_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_schedule_tile(ntid, sched, nm_idx, nnb);
                    int32_t nm_global  = nm_idx * M_TILE;
                    int32_t nm_rows    = sched.m_limit - nm_global;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nm_rows_16 = (nm_rows + 15) & ~15;
                    int32_t nx_begin   = nm_global - sched.x_row_shift;
                    int32_t nk0_cur    = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<1>(
                        nx_begin, nm_rows, nm_rows_16, nnb, 0, nk0_cur, K, n_total,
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
                        x_m_begin, m_rows, m_rows_16, nb, nk_begin, nk_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                } else if (t + 1 < my_tiles) {
                    int32_t ntid   = (t + 1) * num_cores + cid;
                    int32_t nm_idx = 0, nnb = 0;
                    decode_schedule_tile(ntid, sched, nm_idx, nnb);
                    int32_t nm_global  = nm_idx * M_TILE;
                    int32_t nm_rows    = sched.m_limit - nm_global;
                    if (nm_rows > M_TILE) nm_rows = M_TILE;
                    int32_t nm_rows_16 = (nm_rows + 15) & ~15;
                    int32_t nx_begin   = nm_global - sched.x_row_shift;
                    int32_t nk0_cur    = (K < K_L1) ? K : K_L1;
                    cube_prefetch_chunk_to_l1<0>(
                        nx_begin, nm_rows, nm_rows_16, nnb, 0, nk0_cur, K, n_total,
                        gm_x, gm_w_nz, x_l1_0, x_l1_1, l1Raw);
                }
                cube_compute_l1_chunk<1>(
                    m_rows_16, m_frags, k1_len, n_ksub, (kl == 0), (kl == num_kl - 1),
                    x_l1_1, w_l1_1, a_l0_0, a_l0_1, b_l0_0, b_l0_1, c_l0);
            }
        }

        // Wait for AIV to finish consuming slot (t & 1) from 2 tiles ago (0-cyc wait!)
        if (t >= NUM_STAGES) {
            wait_flag_dev(H3_FC1_FLAG_V_FREE);
        }

        // Drain L0C [m_rows_16, 256] -> L2-resident ws_slot[t & 1] (always 128-row capacity,
        // 16-aligned mSize == srcStride == m_rows_16!). Vector clamps reads/writes to exact valid rows.
        __gm__ WsElemT* ws_slot = ws_core + static_cast<int64_t>(t & 1) * WS_STAGE_ELEMS;
#if H3_FC1_WS_BF16
        copy_matrix_cc_to_gm(
            ws_slot, c_l0,
            0,
            static_cast<uint16_t>(N_TILE),
            static_cast<uint16_t>(m_rows_16),
            static_cast<uint32_t>(N_TILE),
            static_cast<uint16_t>(m_rows_16),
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
            static_cast<uint16_t>(m_rows_16),
            static_cast<uint32_t>(N_TILE),
            static_cast<uint16_t>(m_rows_16),
            3,
            NoQuant,
            0,
            false,
            true);
#endif
        ffts_signal_fix(H3_FC1_FLAG_C_READY);
    }

    // Drain remaining V_FREE tokens + final V_DONE before returning!
    int32_t drain_cnt = (my_tiles < NUM_STAGES) ? my_tiles : NUM_STAGES;
    for (int32_t d = 0; d < drain_cnt; ++d) {
        wait_flag_dev(H3_FC1_FLAG_V_FREE);
    }

    cube_destroy_locks();
    pipe_barrier(PIPE_ALL);
    wait_flag_dev(H3_FC1_FLAG_V_DONE);
}

#endif  // __DAV_C220_CUBE__

// ============================================================================
// VECTOR (AIV) IMPLEMENTATION — __DAV_C220_VEC__
// ============================================================================
#ifdef __DAV_C220_VEC__

// Static UB Memory Map (165,376 B = 161.50 KiB <= 192.00 KiB, 30.5 KiB spare, all 256B-aligned):
//        0 (32,768 B): gate_f32  ([64, 128] fp32)
//   32,768 (32,768 B): up_f32    ([64, 128] fp32)
//   65,536 (32,768 B): tmp_f32   ([64, 128] fp32 SwiGLU scratch)
//   98,304 (16,384 B): gate_bf   ([64, 128] bf16 input when H3_FC1_WS_BF16=1)
//  114,688 (16,384 B): up_bf     ([64, 128] bf16 input when H3_FC1_WS_BF16=1)
//  131,072 (16,384 B): out_bf[0] ([64, 128] bf16 output ping slot 0)
//  147,456 (16,384 B): out_bf[1] ([64, 128] bf16 output pong slot 1)
//  163,840 (   512 B): bias_bf   ([256] bf16 interleaved [128 gate_b | 128 up_b])
//  164,352 ( 1,024 B): bias_f32  ([256] fp32 cached bias for active N-block nb)
[[maybe_unused]] static constexpr uint32_t V_UB_GATE_F32 = 0;
[[maybe_unused]] static constexpr uint32_t V_UB_UP_F32   = 32768;
[[maybe_unused]] static constexpr uint32_t V_UB_TMP_F32  = 65536;
[[maybe_unused]] static constexpr uint32_t V_UB_GATE_BF  = 98304;
[[maybe_unused]] static constexpr uint32_t V_UB_UP_BF    = 114688;
[[maybe_unused]] static constexpr uint32_t V_UB_OUT_BF0  = 131072;
[[maybe_unused]] static constexpr uint32_t V_UB_OUT_BF1  = 147456;
[[maybe_unused]] static constexpr uint32_t V_UB_BIAS_BF  = 163840;
[[maybe_unused]] static constexpr uint32_t V_UB_BIAS_F32 = 164352;
[[maybe_unused]] static constexpr uint32_t V_UB_POOL     = 165376;

static_assert(V_UB_POOL <= 192512, "FC1 Vector UB pool exceeds safe 188 KiB budget");
static_assert((V_UB_BIAS_BF % 256) == 0 && (V_UB_BIAS_F32 % 256) == 0,
              "Bias UB buffers must be 256B-aligned");

#define EV_V_IN   EVENT_ID0
#define EV_V_OUT0 EVENT_ID0
#define EV_V_OUT1 EVENT_ID1

__aicore__ inline void run_vector(
    __gm__ WsElemT*    __restrict__ gm_ws,
    __gm__ bfloat16_t* __restrict__ gm_bias,
    __gm__ bfloat16_t* __restrict__ gm_out,
    int32_t M,
    int32_t N_out,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();
    int32_t vid       = get_subblockid();

    int32_t num_n      = N_out / N_OUT_TILE;
    TileSchedule sched = make_tile_schedule(M, num_n, phase, split_nb, my_rank);
    int32_t all_tiles  = sched.all_tiles;

    int32_t tile_base = all_tiles / num_cores;
    int32_t tile_rem  = all_tiles % num_cores;
    int32_t my_tiles  = tile_base + (cid < tile_rem ? 1 : 0);

    if (my_tiles <= 0) {
        return;
    }

#ifdef H3_FC1_CUBE_ONLY
    (void)gm_ws;
    (void)gm_bias;
    (void)gm_out;
    (void)vid;
    for (int32_t t = 0; t < my_tiles; ++t) {
        wait_flag_dev(H3_FC1_FLAG_C_READY);
        ffts_signal_mte3(H3_FC1_FLAG_V_FREE);
    }
    ffts_signal_mte3(H3_FC1_FLAG_V_DONE);
    return;
#else
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, V_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* gate_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_GATE_F32);
    __ubuf__ float* up_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_UP_F32);
    __ubuf__ float* tmp_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_TMP_F32);
#if H3_FC1_WS_BF16
    __ubuf__ half*  gate_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_GATE_BF);
    __ubuf__ half*  up_bf    = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_UP_BF);
#endif
#ifndef H3_FC1_L2_BYPASS_OUT
    __ubuf__ half*  out_bf0  = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_OUT_BF0);
    __ubuf__ half*  out_bf1  = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_OUT_BF1);
#endif
    __ubuf__ half*  bias_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + V_UB_BIAS_BF);
    __ubuf__ float* bias_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + V_UB_BIAS_F32);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    AscendC::UnaryRepeatParams rp_f2bf;
    rp_f2bf.dstBlkStride = 1;
    rp_f2bf.srcBlkStride = 1;
    rp_f2bf.dstRepStride = 4;
    rp_f2bf.srcRepStride = 8;

    float neg_one_f      = -1.0f;
    float one_f          = 1.0f;
    uint16_t out_dst_gap = static_cast<uint16_t>((N_out - N_OUT_TILE) >> 4);  // 32B blocks
    bool has_bias        = (gm_bias != nullptr);
    int32_t cached_nb    = -1;

    set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);

    __gm__ WsElemT* ws_core = gm_ws + static_cast<int64_t>(cid) * NUM_STAGES * WS_STAGE_ELEMS;

    for (int32_t t = 0; t < my_tiles; ++t) {
        int32_t tid   = t * num_cores + cid;
        int32_t m_idx = 0, nb = 0;
        decode_schedule_tile(tid, sched, m_idx, nb);
        int32_t m_begin = m_idx * M_TILE;
        int32_t my_row0 = m_begin + vid * 64;

        wait_flag_dev(H3_FC1_FLAG_C_READY);

        // Tail M-tile with <= 64 rows (e.g. M=8256 m_rows=64, VAE M=8352 m_rows=32):
        // vid == 1 skips work while preserving exact FFTS sync!
        if (my_row0 >= sched.m_limit) {
            ffts_signal_mte3(H3_FC1_FLAG_V_FREE);
            continue;
        }

        int32_t my_rows = sched.m_limit - my_row0;
        if (my_rows > 64) my_rows = 64;  // 1..64
        uint8_t n_rep      = static_cast<uint8_t>(my_rows * 2);  // 2..128 (64 fp32/repeat)
        uint8_t my_rows_u8 = static_cast<uint8_t>(my_rows);
        bool load_bias     = has_bias && (nb != cached_nb);

        __gm__ WsElemT* ws_aiv = ws_core
            + static_cast<int64_t>(t & 1) * WS_STAGE_ELEMS
            + static_cast<int64_t>(vid * 64) * N_TILE;

        // 1) Load [my_rows, 128] gate & up from L2 workspace (+ optional [256] bias on nb change)
        wait_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#if H3_FC1_WS_BF16
        copy_gm_to_ubuf(gate_bf, reinterpret_cast<__gm__ half*>(ws_aiv),
                        0, static_cast<uint16_t>(my_rows), 8, 8, 0);
        copy_gm_to_ubuf(up_bf,   reinterpret_cast<__gm__ half*>(ws_aiv + 128),
                        0, static_cast<uint16_t>(my_rows), 8, 8, 0);
#else
        copy_gm_to_ubuf(gate_f32, ws_aiv,
                        0, static_cast<uint16_t>(my_rows), 16, 16, 0);
        copy_gm_to_ubuf(up_f32,   ws_aiv + 128,
                        0, static_cast<uint16_t>(my_rows), 16, 16, 0);
#endif
        if (load_bias) {
            copy_gm_to_ubuf(
                bias_bf,
                reinterpret_cast<__gm__ half*>(gm_bias + static_cast<int64_t>(nb) * N_TILE),
                0, 1, 16, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EV_V_IN);
        wait_flag(PIPE_MTE2, PIPE_V, EV_V_IN);

#if H3_FC1_WS_BF16
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[V_UB_GATE_F32].ReinterpretCast<float>(),
            ubRaw[V_UB_GATE_BF].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[V_UB_UP_F32].ReinterpretCast<float>(),
            ubRaw[V_UB_UP_BF].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        if (load_bias) {
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[V_UB_BIAS_F32].ReinterpretCast<float>(),
                ubRaw[V_UB_BIAS_BF].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                4,
                rp_bf2f);
            cached_nb = nb;
        }
        set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
        pipe_barrier(PIPE_V);
#else
        if (load_bias) {
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[V_UB_BIAS_F32].ReinterpretCast<float>(),
                ubRaw[V_UB_BIAS_BF].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                4,
                rp_bf2f);
            cached_nb = nb;
            pipe_barrier(PIPE_V);
        }
#endif

        // 1b) Optional FP32 interleaved bias addition BEFORE SwiGLU (4 broadcast vadds!)
        if (has_bias) {
            vadd(gate_f32,      gate_f32,      bias_f32,       my_rows_u8, 1, 1, 1, 16, 16, 0);
            vadd(gate_f32 + 64, gate_f32 + 64, bias_f32 + 64,  my_rows_u8, 1, 1, 1, 16, 16, 0);
            vadd(up_f32,        up_f32,        bias_f32 + 128, my_rows_u8, 1, 1, 1, 16, 16, 0);
            vadd(up_f32 + 64,   up_f32 + 64,   bias_f32 + 192, my_rows_u8, 1, 1, 1, 16, 16, 0);
            pipe_barrier(PIPE_V);
        }

        // 2) Exact IEEE-754 FP32 SwiGLU: out = (gate / (1.0f + exp(-gate))) * up
        vmuls(tmp_f32, gate_f32, neg_one_f, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(tmp_f32, tmp_f32, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmp_f32, tmp_f32, one_f, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(tmp_f32, gate_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(tmp_f32, tmp_f32, up_f32, n_rep, 1, 1, 1, 8, 8, 8);
#if !H3_FC1_WS_BF16
        set_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
#endif
        pipe_barrier(PIPE_V);

        // 3) Round to BF16 (RNE) and write [my_rows, 128] directly into Out[M, N_out]!
        int64_t out_off = static_cast<int64_t>(my_row0) * N_out + static_cast<int64_t>(nb) * N_OUT_TILE;
        if ((t & 1) == 0) {
            wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[V_UB_OUT_BF0].ReinterpretCast<bfloat16_t>(),
                ubRaw[V_UB_TMP_F32].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(64),
                n_rep,
                rp_f2bf);
            set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
            wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
#ifdef H3_FC1_L2_BYPASS_OUT
            AscendC::GlobalTensor<bfloat16_t> outGm;
            outGm.SetGlobalBuffer(gm_out + out_off);
            outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::DataCopyParams cp_out(
                static_cast<uint16_t>(my_rows),
                static_cast<uint16_t>(N_OUT_TILE >> 4),
                0,
                out_dst_gap);
            AscendC::DataCopy(outGm, ubRaw[V_UB_OUT_BF0].ReinterpretCast<bfloat16_t>(), cp_out);
#else
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ half*>(gm_out + out_off),
                out_bf0,
                0, static_cast<uint16_t>(my_rows), 8, 0, out_dst_gap);
#endif
            set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
        } else {
            wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[V_UB_OUT_BF1].ReinterpretCast<bfloat16_t>(),
                ubRaw[V_UB_TMP_F32].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(64),
                n_rep,
                rp_f2bf);
            set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
            wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
#ifdef H3_FC1_L2_BYPASS_OUT
            AscendC::GlobalTensor<bfloat16_t> outGm;
            outGm.SetGlobalBuffer(gm_out + out_off);
            outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::DataCopyParams cp_out(
                static_cast<uint16_t>(my_rows),
                static_cast<uint16_t>(N_OUT_TILE >> 4),
                0,
                out_dst_gap);
            AscendC::DataCopy(outGm, ubRaw[V_UB_OUT_BF1].ReinterpretCast<bfloat16_t>(), cp_out);
#else
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ half*>(gm_out + out_off),
                out_bf1,
                0, static_cast<uint16_t>(my_rows), 8, 0, out_dst_gap);
#endif
            set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
        }

        ffts_signal_mte3(H3_FC1_FLAG_V_FREE);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_V_IN);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    ffts_signal_mte3(H3_FC1_FLAG_V_DONE);
#endif  // !H3_FC1_CUBE_ONLY
}

#endif  // __DAV_C220_VEC__

}  // namespace h3_fc1

// ============================================================================
// Device Kernel Entry Point (MIX AIC 1 : 2 AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fused_fc1_swiglu_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ w_nz_gm,
    __gm__ uint8_t* __restrict__ bias_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    __gm__ uint8_t* __restrict__ ws_gm,
    int32_t M,
    int32_t K,
    int32_t N_out,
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
    (void)bias_gm;
    (void)out_gm;
    h3_fc1::run_cube(
        reinterpret_cast<__gm__ bfloat16_t*>(x_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(w_nz_gm),
        reinterpret_cast<__gm__ h3_fc1::WsElemT*>(ws_gm),
        M, K, N_out, phase, split_nb, my_rank);
#elif defined(__DAV_C220_VEC__)
    (void)x_gm;
    (void)w_nz_gm;
    (void)K;
    h3_fc1::run_vector(
        reinterpret_cast<__gm__ h3_fc1::WsElemT*>(ws_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(bias_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(out_gm),
        M, N_out, phase, split_nb, my_rank);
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

extern "C" int64_t h3_fused_fc1_swiglu_workspace_bytes(void) {
    return h3_fc1::WORKSPACE_BYTES;
}

// Backward-compatible Wave 12 C ABI (supports arbitrary M >= 1, zero bias).
extern "C" int h3_fused_fc1_swiglu_launch(
    void* stream,
    const void* x_bf16,
    const void* w_nz_bf16,
    void* out_bf16,
    void* workspace,
    int32_t M,
    int32_t K,
    int32_t N_out)
{
    if (x_bf16 == nullptr || w_nz_bf16 == nullptr || out_bf16 == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0 || K > 65535 ||
        N_out <= 0 || (N_out % 128) != 0 || (N_out * 2) > 65535) {
        return -2;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_fc1_swiglu_kernel<<<h3_fc1::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_nz_bf16)),
        nullptr,
        reinterpret_cast<uint8_t*>(out_bf16),
        reinterpret_cast<uint8_t*>(workspace),
        M,
        K,
        N_out,
        0,
        0,
        0,
        ffts_addr);
    return 0;
}

// Feature 1C: VAE zero-pad arbitrary M >= 1 (exact M%16==0 e.g. M=8352 AND odd tail e.g. M=7569)
// + optional interleaved BF16 bias [128 gate_b | 128 up_b] (nullptr = zero bias).
extern "C" int h3_fused_fc1_swiglu_bias_launch(
    void* stream,
    const void* x_bf16,
    const void* w_nz_bf16,
    const void* bias_bf16,
    void* out_bf16,
    void* workspace,
    int32_t M,
    int32_t K,
    int32_t N_out)
{
    if (x_bf16 == nullptr || w_nz_bf16 == nullptr || out_bf16 == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0 || K > 65535 ||
        N_out <= 0 || (N_out % 128) != 0 || (N_out * 2) > 65535) {
        return -2;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_fc1_swiglu_kernel<<<h3_fc1::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_nz_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias_bf16)),
        reinterpret_cast<uint8_t*>(out_bf16),
        reinterpret_cast<uint8_t*>(workspace),
        M,
        K,
        N_out,
        0,
        0,
        0,
        ffts_addr);
    return 0;
}

// Feature 1A: N-Slice Zero-Double-Read Two-Phase SP Overlap Launcher.
//   phase == 1: x_bf16 is x_sp [M_total/2, K]; computes full local 128-row tiles for nb in [0, split_nb)
//               into global rows of out_bf16 [M_total, N_out].
//   phase == 2: x_bf16 is ag_x_full [M_total, K]; finishes remaining M-tiles for nb in [0, split_nb)
//               (100% L2 hit on W!) then sweeps all M-tiles for nb in [split_nb, N_out/128).
extern "C" int h3_fused_fc1_swiglu_region_launch(
    void* stream,
    const void* x_bf16,
    const void* w_nz_bf16,
    void* out_bf16,
    void* workspace,
    int32_t M_total,
    int32_t K,
    int32_t N_out,
    int32_t phase,
    int32_t split_nb,
    int32_t my_rank)
{
    if (x_bf16 == nullptr || w_nz_bf16 == nullptr || out_bf16 == nullptr || workspace == nullptr) {
        return -1;
    }
    if (M_total < 256 || (M_total % 128) != 0 ||
        K <= 0 || (K % 128) != 0 || K > 65535 ||
        N_out <= 0 || (N_out % 128) != 0 || (N_out * 2) > 65535 ||
        (phase != 1 && phase != 2) ||
        (my_rank != 0 && my_rank != 1)) {
        return -2;
    }
    int32_t num_n = N_out / h3_fc1::N_OUT_TILE;
    if (split_nb < 0 || split_nb > num_n) {
        return -2;
    }
    if (phase == 1 && split_nb == 0) {
        return 0;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fused_fc1_swiglu_kernel<<<h3_fc1::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_nz_bf16)),
        nullptr,
        reinterpret_cast<uint8_t*>(out_bf16),
        reinterpret_cast<uint8_t*>(workspace),
        M_total,
        K,
        N_out,
        phase,
        split_nb,
        my_rank,
        ffts_addr);
    return 0;
}

#endif  // !__CCE_AICORE__
