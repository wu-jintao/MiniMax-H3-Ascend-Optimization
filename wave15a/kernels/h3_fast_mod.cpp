/**
 * h3_fast_mod_v2.cpp — Wave 14 Pure 40-AIV DAV_2201 (Atlas A3 / Ascend910_9362)
 * High-Throughput Fused Indexed Modulation / Gated-Residual / RMSNorm / AdaLN Kernels.
 *
 * 100% drop-in ABI replacement for libh3_fast_mod.so (exact same 5 C ABI launchers):
 *   1. h3_fast_gate_rms_norm_scale_shift_launch
 *   2. h3_fast_rms_norm_scale_shift_launch
 *   3. h3_fast_indexed_gate_launch
 *   4. h3_fast_add2_gate_rms_norm_scale_shift_launch
 *   5. h3_fast_add2_indexed_gate_launch
 *
 * Wave 14 Optimizations over V1 (targeting 0.396 ms -> ~0.18-0.22 ms on M=8256, D=5376):
 *   1. Chunked 32B-aligned UB DMA Index Prefetch (`IndexCache`, 512 rows/chunk, 4,352 B UB):
 *      - Eliminates ALL 207 uncoalesced scalar GM loads & DCCI stalls per AIV in the inner loop!
 *      - Covers M <= 20,480 (both M=8256 [207 rows/AIV] and M=16512 [413 rows/AIV]) in ONE DMA burst;
 *        transparently refills every 512 rows for arbitrary M >= 1 and idx_bytes in {4, 8}.
 *      - ZERO `__gm__` scalar dereferences anywhere -> 100% safe with
 *        `-mllvm -cce-aicore-dcci-insert-for-scalar=false`!
 *   2. Safe Long-Repeat `PIPE_V` Barrier Elision (`-DH3_MOD_ELIDE_BARRIER=0|1|2`, default 2)
 *      + Hoisted `red_buf` Zeroing + Early L2-Hot `branch` Prefetch Ordering:
 *      - Cuts Kernel 1 barriers from 23/row down to 8/row (zero barriers outside 1-rep scalar reduction/rsqrt!),
 *        always preserving barriers whenever proven repeat gap < threshold (32 reps for level 2, 64 for level 1)
 *        so all small/odd D (64..5376) remain 100% hazard-free under `--cce-auto-sync=off`.
 *      - Hoists `vector_dup(red_buf, 0, 2)` once before the row loop (`vcadd` preserves padded zero lanes).
 *      - Prefetches L2-hot `branch` before HBM-cold `res` so PIPE_V begins casting `branch` immediately.
 *   3. Optional Modality Weight*Scale Fusion (`-DH3_MOD_FUSE_W_SC1=0|1`, default 0):
 *      - `=0` (default): keeps `w_f32` and `sc1_f32 = 1 + scale[idx]` separate (0-ULP strict bit-exact).
 *      - `=1`: pre-multiplies `wsc1_f32 = w_f32 * (1 + scale[idx])` ONCE per modality transition,
 *        eliminating 84 FP32 `vmul` repeats/row AND freeing 21,504 B UB in Kernels 1 & 4 for a full-row
 *        5376-float `tmp_f32` (removing 42-rep chunk splits so every vector RAW gap is 84 cycles!).
 *   4. Optional L2 Cache Bypass on Cold Residual (`-DH3_MOD_L2_BYPASS_RES=0|1|2`, default 0):
 *      - `=0` (default): standard `copy_gm_to_ubuf` / `copy_ubuf_to_gm`.
 *      - `=1`: `SetL2CacheHint(CACHE_MODE_DISABLE)` on `gm_res_out` writes (84.7 MiB, unread for 35 ms)
 *        so `gm_mod_out` (84.7 MiB, immediately consumed by AllGather + A1/A2) stays hot in L2!
 *      - `=2`: `SetL2CacheHint(CACHE_MODE_DISABLE)` on BOTH `gm_res` reads and `gm_res_out` writes
 *        so only `br` (84.7 MiB) + `mod_out` (84.7 MiB) = 169.3 MiB < 192 MiB L2 occupy L2!
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -DH3_MOD_FUSE_W_SC1=0 -DH3_MOD_L2_BYPASS_RES=0 -DH3_MOD_ELIDE_BARRIER=2 \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/tikcpp/tikcfw \
 *     -I${ASCEND_HOME_PATH}/tikcpp/tikcfw/impl -I${ASCEND_HOME_PATH}/tikcpp/tikcfw/interface \
 *     -L${ASCEND_HOME_PATH}/lib64 -lascendcl \
 *     h3_fast_mod_v2.cpp -o libh3_fast_mod_v2.so
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef H3_MOD_FUSE_W_SC1
#define H3_MOD_FUSE_W_SC1 0
#endif

#ifndef H3_MOD_L2_BYPASS_RES
#define H3_MOD_L2_BYPASS_RES 0
#endif

#ifndef H3_MOD_ELIDE_BARRIER
#define H3_MOD_ELIDE_BARRIER 2
#endif

namespace h3_mod {

[[maybe_unused]] static constexpr int32_t  NUM_AIV        = 40;
[[maybe_unused]] static constexpr int32_t  MAX_D          = 5376;
[[maybe_unused]] static constexpr uint32_t MAX_SAFE_UB    = 192512;  // 188 KiB ceiling (< 192 KiB HW)
[[maybe_unused]] static constexpr int32_t  IDX_CHUNK_ROWS = 512;     // Covers M<=20,480 in 1 burst!
[[maybe_unused]] static constexpr uint32_t IDX_UB_BYTES   = 4352;    // 512*8 + <=64B pad -> 17*256B

#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)

#define EV_IDX_DMA EVENT_ID7  // Dedicated PIPE_MTE2 <-> PIPE_S event (unused by EVENT_ID0..6)

// Conditional PIPE_V barrier gated on mathematically proven repeat-cycle gap.
__aicore__ inline void maybe_bar_v(int32_t gap_reps)
{
#if H3_MOD_ELIDE_BARRIER == 0
    (void)gap_reps;
    pipe_barrier(PIPE_V);
#elif H3_MOD_ELIDE_BARRIER == 1
    if (gap_reps < 64) {
        pipe_barrier(PIPE_V);
    }
#else
    if (gap_reps < 32) {
        pipe_barrier(PIPE_V);
    }
#endif
}

// ============================================================================
// Chunked 32B-Aligned UB DMA Index Cache (ZERO __gm__ scalar reads!)
//
// Safe under `-mllvm -cce-aicore-dcci-insert-for-scalar=false` and arbitrary M >= 1,
// arbitrary row_start alignment, and idx_bytes in {4, 8}.
// ============================================================================
struct IndexCache {
    __gm__ const uint8_t* gm_indices;
    __ubuf__ uint8_t*     idx_ub;
    int32_t               idx_bytes;
    int32_t               row_end;
    int32_t               cur_base;
    int32_t               cur_end;
    int32_t               cur_head_pad;
    bool                  loaded;

    __aicore__ inline void load_chunk(int32_t chunk_row0, int32_t chunk_rows)
    {
        if (loaded) {
            set_flag(PIPE_S, PIPE_MTE2, EV_IDX_DMA);
            wait_flag(PIPE_S, PIPE_MTE2, EV_IDX_DMA);
        }
        int64_t byte_off         = static_cast<int64_t>(chunk_row0) * idx_bytes;
        int64_t aligned_byte_off = byte_off & ~static_cast<int64_t>(31);
        int32_t head_pad         = static_cast<int32_t>(byte_off - aligned_byte_off);
        int32_t raw_bytes        = head_pad + chunk_rows * idx_bytes;
        int32_t copy_bytes       = (raw_bytes + 31) & ~31;
        uint16_t copy_blks       = static_cast<uint16_t>(copy_bytes >> 5);  // 1..129 blocks <= 4128 B <= 4352 B

        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ half*>(idx_ub),
            reinterpret_cast<__gm__ half*>(const_cast<__gm__ uint8_t*>(gm_indices) + aligned_byte_off),
            0, 1, copy_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EV_IDX_DMA);
        wait_flag(PIPE_MTE2, PIPE_S, EV_IDX_DMA);

        cur_base     = chunk_row0;
        cur_end      = chunk_row0 + chunk_rows;
        cur_head_pad = head_pad;
        loaded       = true;
    }

    __aicore__ inline void init(
        __gm__ const uint8_t* gm_idx,
        __ubuf__ uint8_t*     ub_buf,
        int32_t               row_start,
        int32_t               row_count,
        int32_t               elem_bytes)
    {
        gm_indices   = gm_idx;
        idx_ub       = ub_buf;
        idx_bytes    = elem_bytes;
        row_end      = row_start + row_count;
        cur_base     = row_start;
        cur_end      = row_start;
        cur_head_pad = 0;
        loaded       = false;

        int32_t n = (row_count > IDX_CHUNK_ROWS) ? IDX_CHUNK_ROWS : row_count;
        load_chunk(row_start, n);
    }

    __aicore__ inline int64_t get(int32_t row)
    {
        if (row >= cur_end) {
            int32_t rem = row_end - row;
            int32_t n   = (rem > IDX_CHUNK_ROWS) ? IDX_CHUNK_ROWS : rem;
            load_chunk(row, n);
        }
        int32_t local_r = row - cur_base;
        const __ubuf__ uint8_t* ptr = idx_ub + cur_head_pad;
        if (idx_bytes == 4) {
            return static_cast<int64_t>(reinterpret_cast<const __ubuf__ int32_t*>(ptr)[local_r]);
        }
        return reinterpret_cast<const __ubuf__ int64_t*>(ptr)[local_r];
    }
};

// Optional L2-bypass helpers for cold residual read/write (Kernels 1 & 4)
__aicore__ inline void copy_res_in(
    uint32_t res_ub_off,
    __ubuf__ half* res_ub,
    __gm__ half* gm_res_ptr,
    uint16_t d_blks,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
#if H3_MOD_L2_BYPASS_RES >= 2
    (void)res_ub;
    AscendC::GlobalTensor<bfloat16_t> resGm;
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gm_res_ptr));
    resGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopyParams cp_in(1, d_blks, 0, 0);
    AscendC::DataCopy(ubRaw[res_ub_off].ReinterpretCast<bfloat16_t>(), resGm, cp_in);
#else
    (void)res_ub_off;
    (void)ubRaw;
    copy_gm_to_ubuf(res_ub, gm_res_ptr, 0, 1, d_blks, 0, 0);
#endif
}

__aicore__ inline void copy_res_out(
    __gm__ half* gm_res_out_ptr,
    uint32_t res_ub_off,
    __ubuf__ half* res_ub,
    uint16_t d_blks,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
#if H3_MOD_L2_BYPASS_RES >= 1
    (void)res_ub;
    AscendC::GlobalTensor<bfloat16_t> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gm_res_out_ptr));
    outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopyParams cp_out(1, d_blks, 0, 0);
    AscendC::DataCopy(outGm, ubRaw[res_ub_off].ReinterpretCast<bfloat16_t>(), cp_out);
#else
    (void)res_ub_off;
    (void)ubRaw;
    copy_ubuf_to_gm(gm_res_out_ptr, res_ub, 0, 1, d_blks, 0, 0);
#endif
}

// Helper: exact IEEE-754 FP32 inv_rms = 1 / sqrt(sum_sq / D + eps) in UB and broadcast
// into brcb_inv[0..7] (repeat=1 ops -> all 5 barriers required for strict RAW ordering).
__aicore__ inline void compute_inv_rms_brcb(
    float eps,
    uint32_t sum_byte_off,
    __ubuf__ float* sum_f32,
    __ubuf__ float* d_vec64,
    __ubuf__ float* ones64,
    __ubuf__ float* brcb_inv,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    float eps_f = eps;

    AscendC::UnaryRepeatParams rp_f2f;
    rp_f2f.dstBlkStride = 1;
    rp_f2f.srcBlkStride = 1;
    rp_f2f.dstRepStride = 8;
    rp_f2f.srcRepStride = 8;

    // sum_f32[0] = sq0 + sq1; lanes 1..63 stay strictly finite positive across all iterations.
    vdiv(sum_f32, sum_f32, d_vec64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(sum_f32, sum_f32, eps_f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    AscendC::Sqrt<float, false>(
        ubRaw[sum_byte_off].ReinterpretCast<float>(),
        ubRaw[sum_byte_off].ReinterpretCast<float>(),
        static_cast<uint64_t>(64),
        1,
        rp_f2f);
    pipe_barrier(PIPE_V);
    vdiv(sum_f32, ones64, sum_f32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcb_inv),
          reinterpret_cast<__ubuf__ uint32_t*>(sum_f32),
          1, 8, 1);
    pipe_barrier(PIPE_V);
}

// ============================================================================
// KERNEL 1 & 4 UB MAP (all 256B-aligned, strictly <= 192,512 B = 188 KiB)
//
// Mode H3_MOD_FUSE_W_SC1 == 0 (strict 0-ULP separate w_f32 and sc1_f32):
//   Total = 188,928 B (184.50 KiB <= 188 KiB, 3,584 B spare)
//
// Mode H3_MOD_FUSE_W_SC1 == 1 (pre-fused wsc1_f32 = w * (1 + scale), full-row tmp_f32):
//   Total = 178,176 B (174.00 KiB <= 188 KiB, 14,336 B spare)
// ============================================================================
#if H3_MOD_FUSE_W_SC1 == 0
static constexpr uint32_t G_UB_W_F32     = 0;       // 21,504 B ([5376] fp32)
static constexpr uint32_t G_UB_G_F32     = 21504;   // 21,504 B ([5376] fp32)
static constexpr uint32_t G_UB_SC1_F32   = 43008;   // 21,504 B ([5376] fp32 = 1 + scale)
static constexpr uint32_t G_UB_SH_F32    = 64512;   // 21,504 B ([5376] fp32 = shift)
static constexpr uint32_t G_UB_RES0      = 86016;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_RES1      = 96768;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_BR0       = 107520;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_BR1       = 118272;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_MOD0      = 129024;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_MOD1      = 139776;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_UPD_F32   = 150528;  // 21,504 B ([5376] fp32)
static constexpr uint32_t G_UB_TMP_F32   = 172032;  // 10,752 B ([2688] fp32; aliases param_bf[5376])
static constexpr uint32_t G_UB_RED_BUF   = 182784;  //    512 B ([128] fp32)
static constexpr uint32_t G_UB_SUM_F32   = 183296;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_SUM1_F32  = 183552;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_D_VEC64   = 183808;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_ONES64    = 184064;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_BRCB_INV  = 184320;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_IDX       = 184576;  //  4,352 B (IndexCache 512 rows)
static constexpr uint32_t G_UB_POOL      = 188928;
#else
static constexpr uint32_t G_UB_G_F32     = 0;       // 21,504 B ([5376] fp32)
static constexpr uint32_t G_UB_SC1_F32   = 21504;   // 21,504 B ([5376] fp32 = w * (1 + scale))
static constexpr uint32_t G_UB_SH_F32    = 43008;   // 21,504 B ([5376] fp32 = shift)
static constexpr uint32_t G_UB_RES0      = 64512;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_RES1      = 75264;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_BR0       = 86016;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_BR1       = 96768;   // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_MOD0      = 107520;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_MOD1      = 118272;  // 10,752 B ([5376] bf16)
static constexpr uint32_t G_UB_UPD_F32   = 129024;  // 21,504 B ([5376] fp32; temp w_f32 on reload)
static constexpr uint32_t G_UB_TMP_F32   = 150528;  // 21,504 B (FULL [5376] fp32; aliases param_bf)
static constexpr uint32_t G_UB_RED_BUF   = 172032;  //    512 B ([128] fp32)
static constexpr uint32_t G_UB_SUM_F32   = 172544;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_SUM1_F32  = 172800;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_D_VEC64   = 173056;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_ONES64    = 173312;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_BRCB_INV  = 173568;  //    256 B ([64] fp32)
static constexpr uint32_t G_UB_IDX       = 173824;  //  4,352 B (IndexCache 512 rows)
static constexpr uint32_t G_UB_POOL      = 178176;
#endif

static_assert((G_UB_RES0 % 256) == 0 && (G_UB_TMP_F32 % 256) == 0 &&
              (G_UB_RED_BUF % 256) == 0 && (G_UB_IDX % 256) == 0 &&
              (G_UB_POOL % 256) == 0 && G_UB_POOL <= MAX_SAFE_UB,
              "Kernel 1/4 UB layout violation");

#define EV_G_RES_REUSE0 EVENT_ID0  // PIPE_MTE3 -> PIPE_MTE2
#define EV_G_RES_REUSE1 EVENT_ID1  // PIPE_MTE3 -> PIPE_MTE2
#define EV_G_RES_IN0    EVENT_ID0  // PIPE_MTE2 -> PIPE_V
#define EV_G_RES_IN1    EVENT_ID1  // PIPE_MTE2 -> PIPE_V
#define EV_G_BR_IN0     EVENT_ID2  // PIPE_V <-> PIPE_MTE2
#define EV_G_BR_IN1     EVENT_ID3  // PIPE_V <-> PIPE_MTE2
#define EV_G_RES_OUT0   EVENT_ID0  // PIPE_V -> PIPE_MTE3
#define EV_G_RES_OUT1   EVENT_ID1  // PIPE_V -> PIPE_MTE3
#define EV_G_MOD_OUT0   EVENT_ID2  // PIPE_V <-> PIPE_MTE3
#define EV_G_MOD_OUT1   EVENT_ID3  // PIPE_V <-> PIPE_MTE3
#define EV_G_PARAM      EVENT_ID6  // PIPE_V <-> PIPE_MTE2 (modality reload)

__aicore__ inline void load_gate_mod_params(
    int64_t idx,
    int32_t D,
    uint16_t d_blks,
    uint8_t n_rep,
    __gm__ half* __restrict__ gm_w,
    __gm__ half* __restrict__ gm_gate,
    __gm__ half* __restrict__ gm_scale,
    __gm__ half* __restrict__ gm_shift,
    __ubuf__ half*  param_bf16,
    __ubuf__ float* sc1_f32,
    __ubuf__ float* upd_scratch_f32,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    int64_t off = idx * static_cast<int64_t>(D);
    float one_f = 1.0f;

    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    // Drain any prior PIPE_V use of tmp_f32 (param_bf16) / upd_f32 / g_f32 / sc1_f32 / sh_f32
    set_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);

    // 1) gate[idx] -> g_f32
    copy_gm_to_ubuf(param_bf16, gm_gate + off, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_G_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);

    // 2) scale[idx] -> sc1_f32 = 1.0f + scale[idx]
    copy_gm_to_ubuf(param_bf16, gm_scale + off, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_SC1_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    pipe_barrier(PIPE_V);
    vadds(sc1_f32, sc1_f32, one_f, n_rep, 1, 1, 8, 8);

#if H3_MOD_FUSE_W_SC1 == 1
    // 2b) Pre-multiply w_f32 * (1.0f + scale[idx]) into sc1_f32 using idle upd_f32 as scratch!
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    copy_gm_to_ubuf(param_bf16, gm_w, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    pipe_barrier(PIPE_V);
    vmul(sc1_f32, upd_scratch_f32, sc1_f32, n_rep, 1, 1, 1, 8, 8, 8);
#else
    (void)gm_w;
    (void)upd_scratch_f32;
#endif

    // 3) shift[idx] -> sh_f32 (overlapped with sc1_f32 vadds / vmul above!)
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_PARAM);
    copy_gm_to_ubuf(param_bf16, gm_shift + off, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_SH_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

// ============================================================================
// KERNEL 1: Gate + Residual + RMSNorm + Indexed Scale/Shift
// ============================================================================
__aicore__ inline void run_gate_rms_norm_scale_shift(
    __gm__ half*          __restrict__ gm_res,
    __gm__ half*          __restrict__ gm_br,
    __gm__ half*          __restrict__ gm_w,
    __gm__ half*          __restrict__ gm_gate,
    __gm__ half*          __restrict__ gm_shift,
    __gm__ half*          __restrict__ gm_scale,
    __gm__ const uint8_t* __restrict__ gm_indices,
    __gm__ half*          __restrict__ gm_res_out,
    __gm__ half*          __restrict__ gm_mod_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = M / num_aiv;
    int32_t rem_rows  = M % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    uint16_t d_blks = static_cast<uint16_t>((D * 2) / 32);  // D/16 blocks (336 for D=5376)
    uint8_t  n_rep  = static_cast<uint8_t>(D / 64);         // 1..84 repeats
    int32_t  n_rep_i = static_cast<int32_t>(n_rep);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, G_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

#if H3_MOD_FUSE_W_SC1 == 0
    __ubuf__ float* w_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_W_F32);
#endif
    __ubuf__ float* g_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_G_F32);
    __ubuf__ float* sc1_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SC1_F32);
    __ubuf__ float* sh_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SH_F32);
    __ubuf__ half*  buf_res0  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_RES0);
    __ubuf__ half*  buf_res1  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_RES1);
    __ubuf__ half*  buf_br0   = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_BR0);
    __ubuf__ half*  buf_br1   = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_BR1);
    __ubuf__ half*  buf_mod0  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_MOD0);
    __ubuf__ half*  buf_mod1  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_MOD1);
    __ubuf__ float* upd_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_UPD_F32);
    __ubuf__ float* tmp_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_TMP_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_TMP_F32);
    __ubuf__ float* red_buf   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_RED_BUF);
    __ubuf__ float* sum_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SUM_F32);
    __ubuf__ float* sum1_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SUM1_F32);
    __ubuf__ float* d_vec64   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_D_VEC64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_ONES64);
    __ubuf__ float* brcb_inv  = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_BRCB_INV);
    __ubuf__ uint8_t* idx_ub  = reinterpret_cast<__ubuf__ uint8_t*>(ub_base + G_UB_IDX);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    // Hoist ALL constant/zero-padded UB vectors ONCE per AIV (never re-zero inside row loop!)
    float zero_f = 0.0f;
    float one_f  = 1.0f;
    float d_f    = static_cast<float>(D);
    vector_dup(ones64,   one_f,  1, 1, 1, 8, 1);
    vector_dup(d_vec64,  d_f,    1, 1, 1, 8, 1);
    vector_dup(red_buf,  zero_f, 2, 1, 1, 8, 1);
    vector_dup(sum_f32,  zero_f, 1, 1, 1, 8, 1);
    vector_dup(sum1_f32, zero_f, 1, 1, 1, 8, 1);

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

    // DMA first chunk of modality indices into UB ONCE (zero scalar GM loads in loop!)
    IndexCache idx_cache;
    idx_cache.init(gm_indices, idx_ub, row_start, row_count, idx_bytes);

#if H3_MOD_FUSE_W_SC1 == 0
    // Hoist weight ONCE per AIV!
    copy_gm_to_ubuf(param_bf, gm_w, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_W_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
#endif

    int64_t cur_idx = idx_cache.get(row_start);
    load_gate_mod_params(cur_idx, D, d_blks, n_rep, gm_w, gm_gate, gm_scale, gm_shift,
                         param_bf, sc1_f32, upd_f32, ubRaw);

    // Init ping-pong locks
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_G_RES_REUSE0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_G_RES_REUSE1);
    set_flag(PIPE_V, PIPE_MTE2, EV_G_BR_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_G_BR_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_G_MOD_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_G_MOD_OUT1);

    // Prefetch row 0 into slot 0 (L2-hot `br` FIRST so PIPE_V starts while HBM-cold `res` streams in!)
    {
        int64_t r0_off = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_V, PIPE_MTE2, EV_G_BR_IN0);
        copy_gm_to_ubuf(buf_br0, gm_br + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_G_BR_IN0);

        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_G_RES_REUSE0);
        copy_res_in(G_UB_RES0, buf_res0, gm_res + r0_off, d_blks, ubRaw);
        set_flag(PIPE_MTE2, PIPE_V, EV_G_RES_IN0);
    }

    for (int32_t r = 0; r < row_count; ++r) {
        int32_t row  = row_start + r;
        int32_t side = r & 1;

        // O(1) UB scalar index read (0 GM loads, 0 DCCI!)
        int64_t idx = idx_cache.get(row);
        if (idx != cur_idx) {
            cur_idx = idx;
            load_gate_mod_params(cur_idx, D, d_blks, n_rep, gm_w, gm_gate, gm_scale, gm_shift,
                                 param_bf, sc1_f32, upd_f32, ubRaw);
        }

        // Prefetch row r + 1 into opposite slot (br FIRST, then res)
        if (r + 1 < row_count) {
            int32_t nside     = side ^ 1;
            int64_t rn_off    = static_cast<int64_t>(row + 1) * D;
            uint32_t nres_off = (nside == 0) ? G_UB_RES0 : G_UB_RES1;
            __ubuf__ half* nres = (nside == 0) ? buf_res0 : buf_res1;
            __ubuf__ half* nbr  = (nside == 0) ? buf_br0  : buf_br1;
            event_t ev_r_reuse  = (nside == 0) ? EV_G_RES_REUSE0 : EV_G_RES_REUSE1;
            event_t ev_r_in     = (nside == 0) ? EV_G_RES_IN0    : EV_G_RES_IN1;
            event_t ev_b_in     = (nside == 0) ? EV_G_BR_IN0     : EV_G_BR_IN1;

            wait_flag(PIPE_V, PIPE_MTE2, ev_b_in);
            copy_gm_to_ubuf(nbr, gm_br + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_b_in);

            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_r_reuse);
            copy_res_in(nres_off, nres, gm_res + rn_off, d_blks, ubRaw);
            set_flag(PIPE_MTE2, PIPE_V, ev_r_in);
        }

        uint32_t res_off = (side == 0) ? G_UB_RES0 : G_UB_RES1;
        uint32_t br_off  = (side == 0) ? G_UB_BR0  : G_UB_BR1;
        uint32_t mod_off = (side == 0) ? G_UB_MOD0 : G_UB_MOD1;
        __ubuf__ half* res_ub = (side == 0) ? buf_res0 : buf_res1;
        __ubuf__ half* mod_ub = (side == 0) ? buf_mod0 : buf_mod1;
        event_t ev_r_reuse    = (side == 0) ? EV_G_RES_REUSE0 : EV_G_RES_REUSE1;
        event_t ev_r_in       = (side == 0) ? EV_G_RES_IN0    : EV_G_RES_IN1;
        event_t ev_b_in       = (side == 0) ? EV_G_BR_IN0     : EV_G_BR_IN1;
        event_t ev_r_out      = (side == 0) ? EV_G_RES_OUT0   : EV_G_RES_OUT1;
        event_t ev_m_out      = (side == 0) ? EV_G_MOD_OUT0   : EV_G_MOD_OUT1;

        // --------------------------------------------------------------------
        // 1) Gated residual: upd_f32 = fp32(res) + g_f32 * fp32(branch)
        // --------------------------------------------------------------------
#if H3_MOD_FUSE_W_SC1 == 1
        // Full-row 5376-float tmp_f32: ZERO chunk splits, 84-cyc RAW gaps!
        wait_flag(PIPE_MTE2, PIPE_V, ev_b_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
            ubRaw[br_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_b_in);  // Release branch slot immediately!

        wait_flag(PIPE_MTE2, PIPE_V, ev_r_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        maybe_bar_v(n_rep_i);  // tmp_f32 gap = 2*n_rep
        vmul(tmp_f32, tmp_f32, g_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);  // tmp_f32 gap = n_rep, upd_f32 gap = 2*n_rep
        vadd(upd_f32, upd_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#else
        // Half-row tmp_f32 ([2688] fp32): cast br chunk0 -> cast FULL res -> vmul/vadd chunk0 [-> chunk1]
        int32_t cr0 = (n_rep_i > 42) ? 42 : n_rep_i;
        wait_flag(PIPE_MTE2, PIPE_V, ev_b_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
            ubRaw[br_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            static_cast<uint8_t>(cr0),
            rp_bf2f);
        if (n_rep_i <= 42) {
            set_flag(PIPE_V, PIPE_MTE2, ev_b_in);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev_r_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        maybe_bar_v(n_rep_i);  // tmp_f32 gap = cr0 + n_rep (>= 126 for D=5376!)
        vmul(tmp_f32, tmp_f32, g_f32, static_cast<uint8_t>(cr0), 1, 1, 1, 8, 8, 8);
        maybe_bar_v(cr0);
        vadd(upd_f32, upd_f32, tmp_f32, static_cast<uint8_t>(cr0), 1, 1, 1, 8, 8, 8);

        if (n_rep_i > 42) {
            int32_t cr1 = n_rep_i - 42;
            maybe_bar_v(cr0);  // Protect tmp_f32 WAR when ELIDE_BARRIER < 2
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
                ubRaw[br_off + 42 * 128].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr1),
                rp_bf2f);
            set_flag(PIPE_V, PIPE_MTE2, ev_b_in);
            maybe_bar_v(cr1);
            vmul(tmp_f32, tmp_f32, g_f32 + 2688, static_cast<uint8_t>(cr1), 1, 1, 1, 8, 8, 8);
            maybe_bar_v(cr1);
            vadd(upd_f32 + 2688, upd_f32 + 2688, tmp_f32, static_cast<uint8_t>(cr1), 1, 1, 1, 8, 8, 8);
            maybe_bar_v(cr1);
        } else {
            maybe_bar_v(cr0);
        }
#endif

        // --------------------------------------------------------------------
        // 2) Round residual to BF16 -> re-cast to upd_f32 -> async MTE3 store
        // --------------------------------------------------------------------
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        maybe_bar_v(n_rep_i);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        // res_ub is now finished on PIPE_V -> drain to gm_res_out overlapped with RMSNorm + AdaLN!
        set_flag(PIPE_V, PIPE_MTE3, ev_r_out);
        wait_flag(PIPE_V, PIPE_MTE3, ev_r_out);
        int64_t row_off = static_cast<int64_t>(row) * D;
        copy_res_out(gm_res_out + row_off, res_off, res_ub, d_blks, ubRaw);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev_r_reuse);

        // --------------------------------------------------------------------
        // 3) Sum of squares (exact Triton 2-chunk order; red_buf tail permanently 0.0f!)
        // --------------------------------------------------------------------
        maybe_bar_v(n_rep_i);
#if H3_MOD_FUSE_W_SC1 == 1
        vmul(tmp_f32, upd_f32, upd_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        if (n_rep_i <= 42) {
            vcadd(red_buf, tmp_f32, n_rep, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32, red_buf, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        } else {
            uint8_t r1 = static_cast<uint8_t>(n_rep_i - 42);
            vcadd(red_buf,      tmp_f32,        42, 1, 1, 8, false);
            vcadd(red_buf + 64, tmp_f32 + 2688, r1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32,  red_buf,      1, 1, 1, 8, false);
            vcadd(sum1_f32, red_buf + 64, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vadd(sum_f32, sum_f32, sum1_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
#else
        if (n_rep_i <= 42) {
            vmul(tmp_f32, upd_f32, upd_f32, n_rep, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(n_rep_i);
            vcadd(red_buf, tmp_f32, n_rep, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32, red_buf, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        } else {
            int32_t r1_i = n_rep_i - 42;
            uint8_t r1   = static_cast<uint8_t>(r1_i);
            vmul(tmp_f32, upd_f32, upd_f32, 42, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(42);
            vcadd(red_buf, tmp_f32, 42, 1, 1, 8, false);
            maybe_bar_v(42);

            vmul(tmp_f32, upd_f32 + 2688, upd_f32 + 2688, r1, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(r1_i);
            vcadd(red_buf + 64, tmp_f32, r1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);

            vcadd(sum_f32,  red_buf,      1, 1, 1, 8, false);
            vcadd(sum1_f32, red_buf + 64, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vadd(sum_f32, sum_f32, sum1_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
#endif

        // --------------------------------------------------------------------
        // 4) Exact IEEE-754 FP32 inv_rms + broadcast
        // --------------------------------------------------------------------
        compute_inv_rms_brcb(eps, G_UB_SUM_F32, sum_f32, d_vec64, ones64, brcb_inv, ubRaw);

        // --------------------------------------------------------------------
        // 5) RMSNorm + Indexed Scale/Shift -> BF16 RNE -> gm_mod_out
        // --------------------------------------------------------------------
        vmul(upd_f32, upd_f32, brcb_inv, n_rep, 1, 1, 0, 8, 8, 0);
        maybe_bar_v(n_rep_i);
#if H3_MOD_FUSE_W_SC1 == 0
        vmul(upd_f32, upd_f32, w_f32,    n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#endif
        vmul(upd_f32, upd_f32, sc1_f32,  n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        vadd(upd_f32, upd_f32, sh_f32,   n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);

        wait_flag(PIPE_MTE3, PIPE_V, ev_m_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[mod_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_m_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_m_out);
        copy_ubuf_to_gm(gm_mod_out + row_off, mod_ub, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_m_out);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_G_RES_REUSE0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_G_RES_REUSE1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_BR_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_G_BR_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_G_MOD_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_G_MOD_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 2: RMSNorm + Indexed Scale/Shift (Block 0 norm1 without prior gate)
//
// Static UB Map (156,672 B = 153.00 KiB <= 188 KiB, all 256B-aligned)
// ============================================================================
static constexpr uint32_t R_UB_W_F32     = 0;
static constexpr uint32_t R_UB_SC1_F32   = 21504;
static constexpr uint32_t R_UB_SH_F32    = 43008;
static constexpr uint32_t R_UB_X0        = 64512;
static constexpr uint32_t R_UB_X1        = 75264;
static constexpr uint32_t R_UB_MOD0      = 86016;
static constexpr uint32_t R_UB_MOD1      = 96768;
static constexpr uint32_t R_UB_X_F32     = 107520;
static constexpr uint32_t R_UB_SQ_F32    = 129024;
static constexpr uint32_t R_UB_RED_BUF   = 150528;
static constexpr uint32_t R_UB_SUM_F32   = 151040;
static constexpr uint32_t R_UB_SUM1_F32  = 151296;
static constexpr uint32_t R_UB_D_VEC64   = 151552;
static constexpr uint32_t R_UB_ONES64    = 151808;
static constexpr uint32_t R_UB_BRCB_INV  = 152064;
static constexpr uint32_t R_UB_IDX       = 152320;
static constexpr uint32_t R_UB_POOL      = 156672;

static_assert((R_UB_IDX % 256) == 0 && (R_UB_POOL % 256) == 0 && R_UB_POOL <= MAX_SAFE_UB,
              "Kernel 2 UB layout violation");

#define EV_R_IN0    EVENT_ID0
#define EV_R_IN1    EVENT_ID1
#define EV_R_OUT0   EVENT_ID0
#define EV_R_OUT1   EVENT_ID1
#define EV_R_PARAM  EVENT_ID6

__aicore__ inline void load_rms_mod_params(
    int64_t idx,
    int32_t D,
    uint16_t d_blks,
    uint8_t n_rep,
    __gm__ half* __restrict__ gm_scale,
    __gm__ half* __restrict__ gm_shift,
    __ubuf__ half*  param_bf16,
    __ubuf__ float* w_f32,
    __ubuf__ float* sc1_f32,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    int64_t off = idx * static_cast<int64_t>(D);
    float one_f = 1.0f;

    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    set_flag(PIPE_V, PIPE_MTE2, EV_R_PARAM);
    wait_flag(PIPE_V, PIPE_MTE2, EV_R_PARAM);

    copy_gm_to_ubuf(param_bf16, gm_scale + off, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[R_UB_SC1_F32].ReinterpretCast<float>(),
        ubRaw[R_UB_SQ_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    set_flag(PIPE_V, PIPE_MTE2, EV_R_PARAM);
    pipe_barrier(PIPE_V);
    vadds(sc1_f32, sc1_f32, one_f, n_rep, 1, 1, 8, 8);
#if H3_MOD_FUSE_W_SC1 == 1
    pipe_barrier(PIPE_V);
    vmul(sc1_f32, w_f32, sc1_f32, n_rep, 1, 1, 1, 8, 8, 8);
#else
    (void)w_f32;
#endif

    wait_flag(PIPE_V, PIPE_MTE2, EV_R_PARAM);
    copy_gm_to_ubuf(param_bf16, gm_shift + off, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[R_UB_SH_F32].ReinterpretCast<float>(),
        ubRaw[R_UB_SQ_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void run_rms_norm_scale_shift(
    __gm__ half*          __restrict__ gm_x,
    __gm__ half*          __restrict__ gm_w,
    __gm__ half*          __restrict__ gm_shift,
    __gm__ half*          __restrict__ gm_scale,
    __gm__ const uint8_t* __restrict__ gm_indices,
    __gm__ half*          __restrict__ gm_mod_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = M / num_aiv;
    int32_t rem_rows  = M % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    uint16_t d_blks  = static_cast<uint16_t>((D * 2) / 32);
    uint8_t  n_rep   = static_cast<uint8_t>(D / 64);
    int32_t  n_rep_i = static_cast<int32_t>(n_rep);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, R_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* w_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_W_F32);
    __ubuf__ float* sc1_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SC1_F32);
    __ubuf__ float* sh_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SH_F32);
    __ubuf__ half*  buf_x0    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_X0);
    __ubuf__ half*  buf_x1    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_X1);
    __ubuf__ half*  buf_mod0  = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_MOD0);
    __ubuf__ half*  buf_mod1  = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_MOD1);
    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_X_F32);
    __ubuf__ float* sq_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SQ_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_SQ_F32);
    __ubuf__ float* red_buf   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_RED_BUF);
    __ubuf__ float* sum_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SUM_F32);
    __ubuf__ float* sum1_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SUM1_F32);
    __ubuf__ float* d_vec64   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_D_VEC64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_ONES64);
    __ubuf__ float* brcb_inv  = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_BRCB_INV);
    __ubuf__ uint8_t* idx_ub  = reinterpret_cast<__ubuf__ uint8_t*>(ub_base + R_UB_IDX);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    float zero_f = 0.0f;
    float one_f  = 1.0f;
    float d_f    = static_cast<float>(D);
    vector_dup(ones64,   one_f,  1, 1, 1, 8, 1);
    vector_dup(d_vec64,  d_f,    1, 1, 1, 8, 1);
    vector_dup(red_buf,  zero_f, 2, 1, 1, 8, 1);
    vector_dup(sum_f32,  zero_f, 1, 1, 1, 8, 1);
    vector_dup(sum1_f32, zero_f, 1, 1, 1, 8, 1);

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

    IndexCache idx_cache;
    idx_cache.init(gm_indices, idx_ub, row_start, row_count, idx_bytes);

    // Hoist weight ONCE per AIV!
    copy_gm_to_ubuf(param_bf, gm_w, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_R_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[R_UB_W_F32].ReinterpretCast<float>(),
        ubRaw[R_UB_SQ_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);

    int64_t cur_idx = idx_cache.get(row_start);
    load_rms_mod_params(cur_idx, D, d_blks, n_rep, gm_scale, gm_shift,
                        param_bf, w_f32, sc1_f32, ubRaw);

    set_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_R_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_R_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_R_OUT1);

    // Prefetch row 0
    wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
    copy_gm_to_ubuf(buf_x0, gm_x + static_cast<int64_t>(row_start) * D, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_R_IN0);

    for (int32_t r = 0; r < row_count; ++r) {
        int32_t row  = row_start + r;
        int32_t side = r & 1;

        int64_t idx = idx_cache.get(row);
        if (idx != cur_idx) {
            cur_idx = idx;
            load_rms_mod_params(cur_idx, D, d_blks, n_rep, gm_scale, gm_shift,
                                param_bf, w_f32, sc1_f32, ubRaw);
        }

        if (r + 1 < row_count) {
            int32_t nside = side ^ 1;
            __ubuf__ half* nx = (nside == 0) ? buf_x0 : buf_x1;
            event_t ev_in_n   = (nside == 0) ? EV_R_IN0 : EV_R_IN1;
            wait_flag(PIPE_V, PIPE_MTE2, ev_in_n);
            copy_gm_to_ubuf(nx, gm_x + static_cast<int64_t>(row + 1) * D, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in_n);
        }

        uint32_t x_off   = (side == 0) ? R_UB_X0   : R_UB_X1;
        uint32_t mod_off = (side == 0) ? R_UB_MOD0 : R_UB_MOD1;
        __ubuf__ half* mod_ub = (side == 0) ? buf_mod0 : buf_mod1;
        event_t ev_in    = (side == 0) ? EV_R_IN0  : EV_R_IN1;
        event_t ev_out   = (side == 0) ? EV_R_OUT0 : EV_R_OUT1;

        wait_flag(PIPE_MTE2, PIPE_V, ev_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[R_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_in);
        maybe_bar_v(n_rep_i);

        vmul(sq_f32, x_f32, x_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        if (n_rep_i <= 42) {
            vcadd(red_buf, sq_f32, n_rep, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32, red_buf, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        } else {
            uint8_t r1 = static_cast<uint8_t>(n_rep_i - 42);
            vcadd(red_buf,      sq_f32,        42, 1, 1, 8, false);
            vcadd(red_buf + 64, sq_f32 + 2688, r1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32,  red_buf,      1, 1, 1, 8, false);
            vcadd(sum1_f32, red_buf + 64, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vadd(sum_f32, sum_f32, sum1_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        compute_inv_rms_brcb(eps, R_UB_SUM_F32, sum_f32, d_vec64, ones64, brcb_inv, ubRaw);

        vmul(x_f32, x_f32, brcb_inv, n_rep, 1, 1, 0, 8, 8, 0);
        maybe_bar_v(n_rep_i);
#if H3_MOD_FUSE_W_SC1 == 0
        vmul(x_f32, x_f32, w_f32,    n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#endif
        vmul(x_f32, x_f32, sc1_f32,  n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        vadd(x_f32, x_f32, sh_f32,   n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);

        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[mod_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[R_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        copy_ubuf_to_gm(gm_mod_out + static_cast<int64_t>(row) * D, mod_ub, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_R_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_R_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 3: Indexed Gate Residual (Block 49 final residual: x + gate[idx] * other)
//
// Static UB Map (133,376 B = 130.25 KiB <= 188 KiB, all 256B-aligned)
// ============================================================================
static constexpr uint32_t I_UB_G_F32     = 0;
static constexpr uint32_t I_UB_X0        = 21504;
static constexpr uint32_t I_UB_X1        = 32256;
static constexpr uint32_t I_UB_OTH0      = 43008;
static constexpr uint32_t I_UB_OTH1      = 53760;
static constexpr uint32_t I_UB_OUT0      = 64512;
static constexpr uint32_t I_UB_OUT1      = 75264;
static constexpr uint32_t I_UB_X_F32     = 86016;
static constexpr uint32_t I_UB_OTH_F32   = 107520;
static constexpr uint32_t I_UB_IDX       = 129024;
static constexpr uint32_t I_UB_POOL      = 133376;

static_assert((I_UB_IDX % 256) == 0 && (I_UB_POOL % 256) == 0 && I_UB_POOL <= MAX_SAFE_UB,
              "Kernel 3 UB layout violation");

#define EV_I_X0     EVENT_ID0
#define EV_I_X1     EVENT_ID1
#define EV_I_OTH0   EVENT_ID2
#define EV_I_OTH1   EVENT_ID3
#define EV_I_OUT0   EVENT_ID0
#define EV_I_OUT1   EVENT_ID1
#define EV_I_PARAM  EVENT_ID6

__aicore__ inline void load_gate_only_param(
    int64_t idx,
    int32_t D,
    uint16_t d_blks,
    uint8_t n_rep,
    __gm__ half* __restrict__ gm_gate,
    __ubuf__ half* param_bf16,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    set_flag(PIPE_V, PIPE_MTE2, EV_I_PARAM);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I_PARAM);

    copy_gm_to_ubuf(param_bf16, gm_gate + idx * static_cast<int64_t>(D), 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_I_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_I_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[I_UB_G_F32].ReinterpretCast<float>(),
        ubRaw[I_UB_OTH_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void run_indexed_gate(
    __gm__ half*          __restrict__ gm_x,
    __gm__ half*          __restrict__ gm_gate,
    __gm__ half*          __restrict__ gm_other,
    __gm__ const uint8_t* __restrict__ gm_indices,
    __gm__ half*          __restrict__ gm_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = M / num_aiv;
    int32_t rem_rows  = M % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    uint16_t d_blks  = static_cast<uint16_t>((D * 2) / 32);
    uint8_t  n_rep   = static_cast<uint8_t>(D / 64);
    int32_t  n_rep_i = static_cast<int32_t>(n_rep);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, I_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* g_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + I_UB_G_F32);
    __ubuf__ half*  buf_x0   = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_X0);
    __ubuf__ half*  buf_x1   = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_X1);
    __ubuf__ half*  buf_oth0 = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_OTH0);
    __ubuf__ half*  buf_oth1 = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_OTH1);
    __ubuf__ half*  buf_out0 = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_OUT0);
    __ubuf__ half*  buf_out1 = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_OUT1);
    __ubuf__ float* x_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + I_UB_X_F32);
    __ubuf__ float* oth_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + I_UB_OTH_F32);
    __ubuf__ half*  param_bf = reinterpret_cast<__ubuf__ half*> (ub_base + I_UB_OTH_F32);
    __ubuf__ uint8_t* idx_ub = reinterpret_cast<__ubuf__ uint8_t*>(ub_base + I_UB_IDX);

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

    IndexCache idx_cache;
    idx_cache.init(gm_indices, idx_ub, row_start, row_count, idx_bytes);

    int64_t cur_idx = idx_cache.get(row_start);
    load_gate_only_param(cur_idx, D, d_blks, n_rep, gm_gate, param_bf, ubRaw);

    set_flag(PIPE_V, PIPE_MTE2, EV_I_X0);
    set_flag(PIPE_V, PIPE_MTE2, EV_I_X1);
    set_flag(PIPE_V, PIPE_MTE2, EV_I_OTH0);
    set_flag(PIPE_V, PIPE_MTE2, EV_I_OTH1);
    set_flag(PIPE_MTE3, PIPE_V, EV_I_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_I_OUT1);

    // Prefetch row 0 (`other` FIRST since branch is L2-hot!)
    {
        int64_t r0_off = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_V, PIPE_MTE2, EV_I_OTH0);
        copy_gm_to_ubuf(buf_oth0, gm_other + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_I_OTH0);

        wait_flag(PIPE_V, PIPE_MTE2, EV_I_X0);
        copy_gm_to_ubuf(buf_x0, gm_x + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_I_X0);
    }

    for (int32_t r = 0; r < row_count; ++r) {
        int32_t row  = row_start + r;
        int32_t side = r & 1;

        int64_t idx = idx_cache.get(row);
        if (idx != cur_idx) {
            cur_idx = idx;
            load_gate_only_param(cur_idx, D, d_blks, n_rep, gm_gate, param_bf, ubRaw);
        }

        if (r + 1 < row_count) {
            int32_t nside = side ^ 1;
            int64_t rn_off = static_cast<int64_t>(row + 1) * D;
            __ubuf__ half* nx   = (nside == 0) ? buf_x0   : buf_x1;
            __ubuf__ half* noth = (nside == 0) ? buf_oth0 : buf_oth1;
            event_t ev_xn       = (nside == 0) ? EV_I_X0   : EV_I_X1;
            event_t ev_on       = (nside == 0) ? EV_I_OTH0 : EV_I_OTH1;

            wait_flag(PIPE_V, PIPE_MTE2, ev_on);
            copy_gm_to_ubuf(noth, gm_other + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_on);

            wait_flag(PIPE_V, PIPE_MTE2, ev_xn);
            copy_gm_to_ubuf(nx, gm_x + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_xn);
        }

        uint32_t x_off   = (side == 0) ? I_UB_X0   : I_UB_X1;
        uint32_t oth_off = (side == 0) ? I_UB_OTH0 : I_UB_OTH1;
        uint32_t out_off = (side == 0) ? I_UB_OUT0 : I_UB_OUT1;
        __ubuf__ half* out_ub = (side == 0) ? buf_out0 : buf_out1;
        event_t ev_x     = (side == 0) ? EV_I_X0   : EV_I_X1;
        event_t ev_o     = (side == 0) ? EV_I_OTH0 : EV_I_OTH1;
        event_t ev_out   = (side == 0) ? EV_I_OUT0 : EV_I_OUT1;

        wait_flag(PIPE_MTE2, PIPE_V, ev_o);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I_UB_OTH_F32].ReinterpretCast<float>(),
            ubRaw[oth_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_o);

        wait_flag(PIPE_MTE2, PIPE_V, ev_x);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_x);
        maybe_bar_v(n_rep_i);

        vmul(oth_f32, oth_f32, g_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        vadd(x_f32, x_f32, oth_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);

        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[out_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[I_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        copy_ubuf_to_gm(gm_out + static_cast<int64_t>(row) * D, out_ub, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_I_X0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I_X1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I_OTH0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I_OTH1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_I_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_I_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 4: Add2 + Gate + Residual + RMSNorm + Indexed Scale/Shift
// ============================================================================
#define EV_A2_RES_REUSE0 EVENT_ID0  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A2_RES_REUSE1 EVENT_ID1  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A2_MOD_REUSE0 EVENT_ID2  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A2_MOD_REUSE1 EVENT_ID3  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A2_RES_IN0    EVENT_ID0  // PIPE_MTE2 -> PIPE_V
#define EV_A2_RES_IN1    EVENT_ID1  // PIPE_MTE2 -> PIPE_V
#define EV_A2_BA_IN0     EVENT_ID2  // PIPE_V <-> PIPE_MTE2
#define EV_A2_BA_IN1     EVENT_ID3  // PIPE_V <-> PIPE_MTE2
#define EV_A2_BB_IN0     EVENT_ID4  // PIPE_MTE2 -> PIPE_V (branch_b in buf_mod[0])
#define EV_A2_BB_IN1     EVENT_ID5  // PIPE_MTE2 -> PIPE_V (branch_b in buf_mod[1])
#define EV_A2_RES_OUT0   EVENT_ID0  // PIPE_V -> PIPE_MTE3
#define EV_A2_RES_OUT1   EVENT_ID1  // PIPE_V -> PIPE_MTE3
#define EV_A2_MOD_OUT0   EVENT_ID2  // PIPE_V -> PIPE_MTE3
#define EV_A2_MOD_OUT1   EVENT_ID3  // PIPE_V -> PIPE_MTE3

__aicore__ inline void run_add2_gate_rms_norm_scale_shift(
    __gm__ half*          __restrict__ gm_res,
    __gm__ half*          __restrict__ gm_bra,
    __gm__ half*          __restrict__ gm_brb,
    __gm__ half*          __restrict__ gm_w,
    __gm__ half*          __restrict__ gm_gate,
    __gm__ half*          __restrict__ gm_shift,
    __gm__ half*          __restrict__ gm_scale,
    __gm__ const uint8_t* __restrict__ gm_indices,
    __gm__ half*          __restrict__ gm_res_out,
    __gm__ half*          __restrict__ gm_mod_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = M / num_aiv;
    int32_t rem_rows  = M % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    uint16_t d_blks  = static_cast<uint16_t>((D * 2) / 32);
    uint8_t  n_rep   = static_cast<uint8_t>(D / 64);
    int32_t  n_rep_i = static_cast<int32_t>(n_rep);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, G_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

#if H3_MOD_FUSE_W_SC1 == 0
    __ubuf__ float* w_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_W_F32);
#endif
    __ubuf__ float* g_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_G_F32);
    __ubuf__ float* sc1_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SC1_F32);
    __ubuf__ float* sh_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SH_F32);
    __ubuf__ half*  buf_res0  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_RES0);
    __ubuf__ half*  buf_res1  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_RES1);
    __ubuf__ half*  buf_bra0  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_BR0);
    __ubuf__ half*  buf_bra1  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_BR1);
    __ubuf__ half*  buf_mod0  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_MOD0);
    __ubuf__ half*  buf_mod1  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_MOD1);
    __ubuf__ float* upd_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_UPD_F32);
    __ubuf__ float* tmp_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_TMP_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + G_UB_TMP_F32);
    __ubuf__ float* red_buf   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_RED_BUF);
    __ubuf__ float* sum_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SUM_F32);
    __ubuf__ float* sum1_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_SUM1_F32);
    __ubuf__ float* d_vec64   = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_D_VEC64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_ONES64);
    __ubuf__ float* brcb_inv  = reinterpret_cast<__ubuf__ float*>(ub_base + G_UB_BRCB_INV);
    __ubuf__ uint8_t* idx_ub  = reinterpret_cast<__ubuf__ uint8_t*>(ub_base + G_UB_IDX);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    float zero_f = 0.0f;
    float one_f  = 1.0f;
    float d_f    = static_cast<float>(D);
    vector_dup(ones64,   one_f,  1, 1, 1, 8, 1);
    vector_dup(d_vec64,  d_f,    1, 1, 1, 8, 1);
    vector_dup(red_buf,  zero_f, 2, 1, 1, 8, 1);
    vector_dup(sum_f32,  zero_f, 1, 1, 1, 8, 1);
    vector_dup(sum1_f32, zero_f, 1, 1, 1, 8, 1);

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

    IndexCache idx_cache;
    idx_cache.init(gm_indices, idx_ub, row_start, row_count, idx_bytes);

#if H3_MOD_FUSE_W_SC1 == 0
    copy_gm_to_ubuf(param_bf, gm_w, 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_G_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[G_UB_W_F32].ReinterpretCast<float>(),
        ubRaw[G_UB_TMP_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
#endif

    int64_t cur_idx = idx_cache.get(row_start);
    load_gate_mod_params(cur_idx, D, d_blks, n_rep, gm_w, gm_gate, gm_scale, gm_shift,
                         param_bf, sc1_f32, upd_f32, ubRaw);

    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_RES_REUSE0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_RES_REUSE1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_MOD_REUSE0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_MOD_REUSE1);
    set_flag(PIPE_V, PIPE_MTE2, EV_A2_BA_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_A2_BA_IN1);

    // Prefetch row 0 into slot 0 (bra, brb first -> res last!)
    {
        int64_t r0_off = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_V, PIPE_MTE2, EV_A2_BA_IN0);
        copy_gm_to_ubuf(buf_bra0, gm_bra + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_A2_BA_IN0);

        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_MOD_REUSE0);
        copy_gm_to_ubuf(buf_mod0, gm_brb + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_A2_BB_IN0);

        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_RES_REUSE0);
        copy_res_in(G_UB_RES0, buf_res0, gm_res + r0_off, d_blks, ubRaw);
        set_flag(PIPE_MTE2, PIPE_V, EV_A2_RES_IN0);
    }

#if H3_MOD_FUSE_W_SC1 == 0
    int32_t half_rep = (n_rep_i > 42) ? 42 : n_rep_i;
#endif

    for (int32_t r = 0; r < row_count; ++r) {
        int32_t row  = row_start + r;
        int32_t side = r & 1;

        int64_t idx = idx_cache.get(row);
        if (idx != cur_idx) {
            cur_idx = idx;
            load_gate_mod_params(cur_idx, D, d_blks, n_rep, gm_w, gm_gate, gm_scale, gm_shift,
                                 param_bf, sc1_f32, upd_f32, ubRaw);
        }

        if (r + 1 < row_count) {
            int32_t nside        = side ^ 1;
            int64_t rn_off       = static_cast<int64_t>(row + 1) * D;
            uint32_t nres_off    = (nside == 0) ? G_UB_RES0 : G_UB_RES1;
            __ubuf__ half* nres  = (nside == 0) ? buf_res0 : buf_res1;
            __ubuf__ half* nbra  = (nside == 0) ? buf_bra0 : buf_bra1;
            __ubuf__ half* nmod  = (nside == 0) ? buf_mod0 : buf_mod1;
            event_t ev_r_reuse_n = (nside == 0) ? EV_A2_RES_REUSE0 : EV_A2_RES_REUSE1;
            event_t ev_m_reuse_n = (nside == 0) ? EV_A2_MOD_REUSE0 : EV_A2_MOD_REUSE1;
            event_t ev_r_in_n    = (nside == 0) ? EV_A2_RES_IN0    : EV_A2_RES_IN1;
            event_t ev_ba_in_n   = (nside == 0) ? EV_A2_BA_IN0     : EV_A2_BA_IN1;
            event_t ev_bb_in_n   = (nside == 0) ? EV_A2_BB_IN0     : EV_A2_BB_IN1;

            wait_flag(PIPE_V, PIPE_MTE2, ev_ba_in_n);
            copy_gm_to_ubuf(nbra, gm_bra + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_ba_in_n);

            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_m_reuse_n);
            copy_gm_to_ubuf(nmod, gm_brb + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_bb_in_n);

            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_r_reuse_n);
            copy_res_in(nres_off, nres, gm_res + rn_off, d_blks, ubRaw);
            set_flag(PIPE_MTE2, PIPE_V, ev_r_in_n);
        }

        uint32_t res_off = (side == 0) ? G_UB_RES0 : G_UB_RES1;
        uint32_t bra_off = (side == 0) ? G_UB_BR0  : G_UB_BR1;
        uint32_t mod_off = (side == 0) ? G_UB_MOD0 : G_UB_MOD1;
        __ubuf__ half* res_ub = (side == 0) ? buf_res0 : buf_res1;
        __ubuf__ half* mod_ub = (side == 0) ? buf_mod0 : buf_mod1;
        event_t ev_r_reuse    = (side == 0) ? EV_A2_RES_REUSE0 : EV_A2_RES_REUSE1;
        event_t ev_m_reuse    = (side == 0) ? EV_A2_MOD_REUSE0 : EV_A2_MOD_REUSE1;
        event_t ev_r_in       = (side == 0) ? EV_A2_RES_IN0    : EV_A2_RES_IN1;
        event_t ev_ba_in      = (side == 0) ? EV_A2_BA_IN0     : EV_A2_BA_IN1;
        event_t ev_bb_in      = (side == 0) ? EV_A2_BB_IN0     : EV_A2_BB_IN1;
        event_t ev_r_out      = (side == 0) ? EV_A2_RES_OUT0   : EV_A2_RES_OUT1;
        event_t ev_m_out      = (side == 0) ? EV_A2_MOD_OUT0   : EV_A2_MOD_OUT1;

        // 1) Fused TP=2 reduce + gated residual
#if H3_MOD_FUSE_W_SC1 == 1
        wait_flag(PIPE_MTE2, PIPE_V, ev_ba_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[bra_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
#ifndef H3_MOD_ADD2_BF16_SUM
        set_flag(PIPE_V, PIPE_MTE2, ev_ba_in);
#endif
        wait_flag(PIPE_MTE2, PIPE_V, ev_bb_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
            ubRaw[mod_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        maybe_bar_v(n_rep_i);
        vadd(upd_f32, upd_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#ifdef H3_MOD_ADD2_BF16_SUM
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[bra_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        maybe_bar_v(n_rep_i);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[bra_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_ba_in);
        maybe_bar_v(n_rep_i);
#endif
        vmul(upd_f32, upd_f32, g_f32, n_rep, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, ev_r_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        maybe_bar_v(n_rep_i);
        vadd(upd_f32, upd_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#else
        wait_flag(PIPE_MTE2, PIPE_V, ev_ba_in);
        wait_flag(PIPE_MTE2, PIPE_V, ev_bb_in);
        wait_flag(PIPE_MTE2, PIPE_V, ev_r_in);

        for (int32_t r0 = 0; r0 < n_rep_i; r0 += half_rep) {
            int32_t cr = n_rep_i - r0;
            if (cr > half_rep) cr = half_rep;
            uint32_t f_off  = static_cast<uint32_t>(r0 * 64);
            uint32_t bf_off = static_cast<uint32_t>(r0 * 128);

            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[G_UB_UPD_F32 + f_off * 4].ReinterpretCast<float>(),
                ubRaw[bra_off + bf_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr),
                rp_bf2f);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
                ubRaw[mod_off + bf_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr),
                rp_bf2f);
            maybe_bar_v(cr);
            vadd(upd_f32 + f_off, upd_f32 + f_off, tmp_f32, static_cast<uint8_t>(cr), 1, 1, 1, 8, 8, 8);
            maybe_bar_v(cr);
#ifdef H3_MOD_ADD2_BF16_SUM
            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[bra_off + bf_off].ReinterpretCast<bfloat16_t>(),
                ubRaw[G_UB_UPD_F32 + f_off * 4].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr),
                rp_f2bf);
            maybe_bar_v(cr);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[G_UB_UPD_F32 + f_off * 4].ReinterpretCast<float>(),
                ubRaw[bra_off + bf_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr),
                rp_bf2f);
            maybe_bar_v(cr);
#endif
            vmul(upd_f32 + f_off, upd_f32 + f_off, g_f32 + f_off, static_cast<uint8_t>(cr), 1, 1, 1, 8, 8, 8);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[G_UB_TMP_F32].ReinterpretCast<float>(),
                ubRaw[res_off + bf_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(cr),
                rp_bf2f);
            maybe_bar_v(cr);
            vadd(upd_f32 + f_off, upd_f32 + f_off, tmp_f32, static_cast<uint8_t>(cr), 1, 1, 1, 8, 8, 8);
            maybe_bar_v(cr);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev_ba_in);
#endif

        // 2) Round residual to BF16 -> re-cast to upd_f32 -> store residual_out
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        maybe_bar_v(n_rep_i);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            ubRaw[res_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE3, ev_r_out);
        wait_flag(PIPE_V, PIPE_MTE3, ev_r_out);
        int64_t row_off = static_cast<int64_t>(row) * D;
        copy_res_out(gm_res_out + row_off, res_off, res_ub, d_blks, ubRaw);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev_r_reuse);

        // 3) Sum of squares
        maybe_bar_v(n_rep_i);
#if H3_MOD_FUSE_W_SC1 == 1
        vmul(tmp_f32, upd_f32, upd_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        if (n_rep_i <= 42) {
            vcadd(red_buf, tmp_f32, n_rep, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32, red_buf, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        } else {
            uint8_t r1 = static_cast<uint8_t>(n_rep_i - 42);
            vcadd(red_buf,      tmp_f32,        42, 1, 1, 8, false);
            vcadd(red_buf + 64, tmp_f32 + 2688, r1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32,  red_buf,      1, 1, 1, 8, false);
            vcadd(sum1_f32, red_buf + 64, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vadd(sum_f32, sum_f32, sum1_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
#else
        if (n_rep_i <= 42) {
            vmul(tmp_f32, upd_f32, upd_f32, n_rep, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(n_rep_i);
            vcadd(red_buf, tmp_f32, n_rep, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vcadd(sum_f32, red_buf, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        } else {
            int32_t r1_i = n_rep_i - 42;
            uint8_t r1   = static_cast<uint8_t>(r1_i);
            vmul(tmp_f32, upd_f32, upd_f32, 42, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(42);
            vcadd(red_buf, tmp_f32, 42, 1, 1, 8, false);
            maybe_bar_v(42);

            vmul(tmp_f32, upd_f32 + 2688, upd_f32 + 2688, r1, 1, 1, 1, 8, 8, 8);
            maybe_bar_v(r1_i);
            vcadd(red_buf + 64, tmp_f32, r1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);

            vcadd(sum_f32,  red_buf,      1, 1, 1, 8, false);
            vcadd(sum1_f32, red_buf + 64, 1, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
            vadd(sum_f32, sum_f32, sum1_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
#endif

        // 4) Exact IEEE-754 FP32 inv_rms + broadcast
        compute_inv_rms_brcb(eps, G_UB_SUM_F32, sum_f32, d_vec64, ones64, brcb_inv, ubRaw);

        // 5) RMSNorm + AdaLN -> buf_mod[side] -> drain to GM
        vmul(upd_f32, upd_f32, brcb_inv, n_rep, 1, 1, 0, 8, 8, 0);
        maybe_bar_v(n_rep_i);
#if H3_MOD_FUSE_W_SC1 == 0
        vmul(upd_f32, upd_f32, w_f32,    n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#endif
        vmul(upd_f32, upd_f32, sc1_f32,  n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        vadd(upd_f32, upd_f32, sh_f32,   n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);

        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[mod_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[G_UB_UPD_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_m_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_m_out);
        copy_ubuf_to_gm(gm_mod_out + row_off, mod_ub, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev_m_reuse);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_RES_REUSE0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_RES_REUSE1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_MOD_REUSE0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A2_MOD_REUSE1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_A2_BA_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_A2_BA_IN1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 5: Add2 + Indexed Gate Residual (Block 49 final residual after FC2 P2P)
//
// Static UB Map (176,384 B = 172.25 KiB <= 188 KiB, all 256B-aligned)
// ============================================================================
static constexpr uint32_t I2_UB_G_F32  = 0;
static constexpr uint32_t I2_UB_X0     = 21504;
static constexpr uint32_t I2_UB_X1     = 32256;
static constexpr uint32_t I2_UB_OA0    = 43008;
static constexpr uint32_t I2_UB_OA1    = 53760;
static constexpr uint32_t I2_UB_OB0    = 64512;
static constexpr uint32_t I2_UB_OB1    = 75264;
static constexpr uint32_t I2_UB_OUT0   = 86016;
static constexpr uint32_t I2_UB_OUT1   = 96768;
static constexpr uint32_t I2_UB_X_F32  = 107520;
static constexpr uint32_t I2_UB_OA_F32 = 129024;
static constexpr uint32_t I2_UB_OB_F32 = 150528;
static constexpr uint32_t I2_UB_IDX    = 172032;
static constexpr uint32_t I2_UB_POOL   = 176384;

static_assert((I2_UB_IDX % 256) == 0 && (I2_UB_POOL % 256) == 0 && I2_UB_POOL <= MAX_SAFE_UB,
              "Kernel 5 UB layout violation");

#define EV_I2_X0    EVENT_ID0
#define EV_I2_X1    EVENT_ID1
#define EV_I2_OA0   EVENT_ID2
#define EV_I2_OA1   EVENT_ID3
#define EV_I2_OB0   EVENT_ID4
#define EV_I2_OB1   EVENT_ID5
#define EV_I2_OUT0  EVENT_ID0
#define EV_I2_OUT1  EVENT_ID1
#define EV_I2_PARAM EVENT_ID6

__aicore__ inline void load_add2_gate_only_param(
    int64_t idx,
    int32_t D,
    uint16_t d_blks,
    uint8_t n_rep,
    __gm__ half* __restrict__ gm_gate,
    __ubuf__ half* param_bf16,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    set_flag(PIPE_V, PIPE_MTE2, EV_I2_PARAM);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_PARAM);

    copy_gm_to_ubuf(param_bf16, gm_gate + idx * static_cast<int64_t>(D), 0, 1, d_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_I2_PARAM);
    wait_flag(PIPE_MTE2, PIPE_V, EV_I2_PARAM);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[I2_UB_G_F32].ReinterpretCast<float>(),
        ubRaw[I2_UB_OB_F32].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void run_add2_indexed_gate(
    __gm__ half*          __restrict__ gm_x,
    __gm__ half*          __restrict__ gm_gate,
    __gm__ half*          __restrict__ gm_oa,
    __gm__ half*          __restrict__ gm_ob,
    __gm__ const uint8_t* __restrict__ gm_indices,
    __gm__ half*          __restrict__ gm_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = M / num_aiv;
    int32_t rem_rows  = M % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    uint16_t d_blks  = static_cast<uint16_t>((D * 2) / 32);
    uint8_t  n_rep   = static_cast<uint8_t>(D / 64);
    int32_t  n_rep_i = static_cast<int32_t>(n_rep);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, I2_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* g_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + I2_UB_G_F32);
    __ubuf__ half*  buf_x0   = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_X0);
    __ubuf__ half*  buf_x1   = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_X1);
    __ubuf__ half*  buf_oa0  = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OA0);
    __ubuf__ half*  buf_oa1  = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OA1);
    __ubuf__ half*  buf_ob0  = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OB0);
    __ubuf__ half*  buf_ob1  = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OB1);
    __ubuf__ half*  buf_out0 = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OUT0);
    __ubuf__ half*  buf_out1 = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OUT1);
    __ubuf__ float* x_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + I2_UB_X_F32);
    __ubuf__ float* oa_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + I2_UB_OA_F32);
    __ubuf__ float* ob_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + I2_UB_OB_F32);
    __ubuf__ half*  param_bf = reinterpret_cast<__ubuf__ half*> (ub_base + I2_UB_OB_F32);
    __ubuf__ uint8_t* idx_ub = reinterpret_cast<__ubuf__ uint8_t*>(ub_base + I2_UB_IDX);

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

    IndexCache idx_cache;
    idx_cache.init(gm_indices, idx_ub, row_start, row_count, idx_bytes);

    int64_t cur_idx = idx_cache.get(row_start);
    load_add2_gate_only_param(cur_idx, D, d_blks, n_rep, gm_gate, param_bf, ubRaw);

    set_flag(PIPE_V, PIPE_MTE2, EV_I2_X0);
    set_flag(PIPE_V, PIPE_MTE2, EV_I2_X1);
    set_flag(PIPE_V, PIPE_MTE2, EV_I2_OA0);
    set_flag(PIPE_V, PIPE_MTE2, EV_I2_OA1);
    set_flag(PIPE_V, PIPE_MTE2, EV_I2_OB0);
    set_flag(PIPE_V, PIPE_MTE2, EV_I2_OB1);
    set_flag(PIPE_MTE3, PIPE_V, EV_I2_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_I2_OUT1);

    // Prefetch row 0 (oa, ob first -> x last!)
    {
        int64_t r0_off = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OA0);
        copy_gm_to_ubuf(buf_oa0, gm_oa + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_I2_OA0);

        wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OB0);
        copy_gm_to_ubuf(buf_ob0, gm_ob + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_I2_OB0);

        wait_flag(PIPE_V, PIPE_MTE2, EV_I2_X0);
        copy_gm_to_ubuf(buf_x0, gm_x + r0_off, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_I2_X0);
    }

    for (int32_t r = 0; r < row_count; ++r) {
        int32_t row  = row_start + r;
        int32_t side = r & 1;

        int64_t idx = idx_cache.get(row);
        if (idx != cur_idx) {
            cur_idx = idx;
            load_add2_gate_only_param(cur_idx, D, d_blks, n_rep, gm_gate, param_bf, ubRaw);
        }

        if (r + 1 < row_count) {
            int32_t nside = side ^ 1;
            int64_t rn_off = static_cast<int64_t>(row + 1) * D;
            __ubuf__ half* nx  = (nside == 0) ? buf_x0  : buf_x1;
            __ubuf__ half* noa = (nside == 0) ? buf_oa0 : buf_oa1;
            __ubuf__ half* nob = (nside == 0) ? buf_ob0 : buf_ob1;
            event_t ev_xn  = (nside == 0) ? EV_I2_X0  : EV_I2_X1;
            event_t ev_oan = (nside == 0) ? EV_I2_OA0 : EV_I2_OA1;
            event_t ev_obn = (nside == 0) ? EV_I2_OB0 : EV_I2_OB1;

            wait_flag(PIPE_V, PIPE_MTE2, ev_oan);
            copy_gm_to_ubuf(noa, gm_oa + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_oan);

            wait_flag(PIPE_V, PIPE_MTE2, ev_obn);
            copy_gm_to_ubuf(nob, gm_ob + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_obn);

            wait_flag(PIPE_V, PIPE_MTE2, ev_xn);
            copy_gm_to_ubuf(nx, gm_x + rn_off, 0, 1, d_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_xn);
        }

        uint32_t x_off   = (side == 0) ? I2_UB_X0   : I2_UB_X1;
        uint32_t oa_off  = (side == 0) ? I2_UB_OA0  : I2_UB_OA1;
        uint32_t ob_off  = (side == 0) ? I2_UB_OB0  : I2_UB_OB1;
        uint32_t out_off = (side == 0) ? I2_UB_OUT0 : I2_UB_OUT1;
        __ubuf__ half* out_ub = (side == 0) ? buf_out0 : buf_out1;
        event_t ev_x     = (side == 0) ? EV_I2_X0   : EV_I2_X1;
        event_t ev_oa    = (side == 0) ? EV_I2_OA0  : EV_I2_OA1;
        event_t ev_ob    = (side == 0) ? EV_I2_OB0  : EV_I2_OB1;
        event_t ev_out   = (side == 0) ? EV_I2_OUT0 : EV_I2_OUT1;

        wait_flag(PIPE_MTE2, PIPE_V, ev_oa);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I2_UB_OA_F32].ReinterpretCast<float>(),
            ubRaw[oa_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_oa);

        wait_flag(PIPE_MTE2, PIPE_V, ev_ob);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I2_UB_OB_F32].ReinterpretCast<float>(),
            ubRaw[ob_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_ob);

        wait_flag(PIPE_MTE2, PIPE_V, ev_x);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I2_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_x);
        maybe_bar_v(n_rep_i);

        vadd(oa_f32, oa_f32, ob_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
#ifdef H3_MOD_ADD2_BF16_SUM
        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[out_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[I2_UB_OA_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        maybe_bar_v(n_rep_i);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[I2_UB_OA_F32].ReinterpretCast<float>(),
            ubRaw[out_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        maybe_bar_v(n_rep_i);
#endif
        vmul(oa_f32, oa_f32, g_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);
        vadd(x_f32, x_f32, oa_f32, n_rep, 1, 1, 1, 8, 8, 8);
        maybe_bar_v(n_rep_i);

#ifndef H3_MOD_ADD2_BF16_SUM
        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
#endif
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[out_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[I2_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        copy_ubuf_to_gm(gm_out + static_cast<int64_t>(row) * D, out_ub, 0, 1, d_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_X0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_X1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OA0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OA1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OB0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_I2_OB1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_I2_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_I2_OUT1);
    pipe_barrier(PIPE_ALL);
}

#endif  // __CCE_AICORE__ && __DAV_C220_VEC__

}  // namespace h3_mod

// ============================================================================
// Device Kernel Entry Points (Pure 40-AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fast_gate_rms_norm_scale_shift_kernel(
    __gm__ uint8_t* __restrict__ residual_gm,
    __gm__ uint8_t* __restrict__ branch_gm,
    __gm__ uint8_t* __restrict__ weight_gm,
    __gm__ uint8_t* __restrict__ gate_gm,
    __gm__ uint8_t* __restrict__ shift_gm,
    __gm__ uint8_t* __restrict__ scale_gm,
    __gm__ uint8_t* __restrict__ indices_gm,
    __gm__ uint8_t* __restrict__ residual_out_gm,
    __gm__ uint8_t* __restrict__ modulated_out_gm,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_mod::run_gate_rms_norm_scale_shift(
        reinterpret_cast<__gm__ half*>(residual_gm),
        reinterpret_cast<__gm__ half*>(branch_gm),
        reinterpret_cast<__gm__ half*>(weight_gm),
        reinterpret_cast<__gm__ half*>(gate_gm),
        reinterpret_cast<__gm__ half*>(shift_gm),
        reinterpret_cast<__gm__ half*>(scale_gm),
        reinterpret_cast<__gm__ const uint8_t*>(indices_gm),
        reinterpret_cast<__gm__ half*>(residual_out_gm),
        reinterpret_cast<__gm__ half*>(modulated_out_gm),
        M, D, idx_bytes, eps);
#else
    (void)residual_gm; (void)branch_gm; (void)weight_gm; (void)gate_gm;
    (void)shift_gm; (void)scale_gm; (void)indices_gm;
    (void)residual_out_gm; (void)modulated_out_gm;
    (void)M; (void)D; (void)idx_bytes; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_fast_rms_norm_scale_shift_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ weight_gm,
    __gm__ uint8_t* __restrict__ shift_gm,
    __gm__ uint8_t* __restrict__ scale_gm,
    __gm__ uint8_t* __restrict__ indices_gm,
    __gm__ uint8_t* __restrict__ modulated_out_gm,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_mod::run_rms_norm_scale_shift(
        reinterpret_cast<__gm__ half*>(x_gm),
        reinterpret_cast<__gm__ half*>(weight_gm),
        reinterpret_cast<__gm__ half*>(shift_gm),
        reinterpret_cast<__gm__ half*>(scale_gm),
        reinterpret_cast<__gm__ const uint8_t*>(indices_gm),
        reinterpret_cast<__gm__ half*>(modulated_out_gm),
        M, D, idx_bytes, eps);
#else
    (void)x_gm; (void)weight_gm; (void)shift_gm; (void)scale_gm;
    (void)indices_gm; (void)modulated_out_gm;
    (void)M; (void)D; (void)idx_bytes; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_fast_indexed_gate_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ gate_gm,
    __gm__ uint8_t* __restrict__ other_gm,
    __gm__ uint8_t* __restrict__ indices_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_mod::run_indexed_gate(
        reinterpret_cast<__gm__ half*>(x_gm),
        reinterpret_cast<__gm__ half*>(gate_gm),
        reinterpret_cast<__gm__ half*>(other_gm),
        reinterpret_cast<__gm__ const uint8_t*>(indices_gm),
        reinterpret_cast<__gm__ half*>(out_gm),
        M, D, idx_bytes);
#else
    (void)x_gm; (void)gate_gm; (void)other_gm; (void)indices_gm; (void)out_gm;
    (void)M; (void)D; (void)idx_bytes;
#endif
}

extern "C" __global__ __aicore__ void h3_fast_add2_gate_rms_norm_scale_shift_kernel(
    __gm__ uint8_t* __restrict__ residual_gm,
    __gm__ uint8_t* __restrict__ branch_a_gm,
    __gm__ uint8_t* __restrict__ branch_b_gm,
    __gm__ uint8_t* __restrict__ weight_gm,
    __gm__ uint8_t* __restrict__ gate_gm,
    __gm__ uint8_t* __restrict__ shift_gm,
    __gm__ uint8_t* __restrict__ scale_gm,
    __gm__ uint8_t* __restrict__ indices_gm,
    __gm__ uint8_t* __restrict__ residual_out_gm,
    __gm__ uint8_t* __restrict__ modulated_out_gm,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_mod::run_add2_gate_rms_norm_scale_shift(
        reinterpret_cast<__gm__ half*>(residual_gm),
        reinterpret_cast<__gm__ half*>(branch_a_gm),
        reinterpret_cast<__gm__ half*>(branch_b_gm),
        reinterpret_cast<__gm__ half*>(weight_gm),
        reinterpret_cast<__gm__ half*>(gate_gm),
        reinterpret_cast<__gm__ half*>(shift_gm),
        reinterpret_cast<__gm__ half*>(scale_gm),
        reinterpret_cast<__gm__ const uint8_t*>(indices_gm),
        reinterpret_cast<__gm__ half*>(residual_out_gm),
        reinterpret_cast<__gm__ half*>(modulated_out_gm),
        M, D, idx_bytes, eps);
#else
    (void)residual_gm; (void)branch_a_gm; (void)branch_b_gm;
    (void)weight_gm; (void)gate_gm; (void)shift_gm; (void)scale_gm;
    (void)indices_gm; (void)residual_out_gm; (void)modulated_out_gm;
    (void)M; (void)D; (void)idx_bytes; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_fast_add2_indexed_gate_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ gate_gm,
    __gm__ uint8_t* __restrict__ other_a_gm,
    __gm__ uint8_t* __restrict__ other_b_gm,
    __gm__ uint8_t* __restrict__ indices_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_mod::run_add2_indexed_gate(
        reinterpret_cast<__gm__ half*>(x_gm),
        reinterpret_cast<__gm__ half*>(gate_gm),
        reinterpret_cast<__gm__ half*>(other_a_gm),
        reinterpret_cast<__gm__ half*>(other_b_gm),
        reinterpret_cast<__gm__ const uint8_t*>(indices_gm),
        reinterpret_cast<__gm__ half*>(out_gm),
        M, D, idx_bytes);
#else
    (void)x_gm; (void)gate_gm; (void)other_a_gm; (void)other_b_gm;
    (void)indices_gm; (void)out_gm;
    (void)M; (void)D; (void)idx_bytes;
#endif
}

// ============================================================================
// Host C ABI Launchers (100% Identical to V1)
// ============================================================================
#ifndef __CCE_AICORE__

extern "C" int h3_fast_gate_rms_norm_scale_shift_launch(
    void* stream,
    const void* residual,
    const void* branch,
    const void* weight,
    const void* gate,
    const void* shift,
    const void* scale,
    const void* indices,
    void* residual_out,
    void* modulated_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    if (residual == nullptr || branch == nullptr || weight == nullptr || gate == nullptr ||
        shift == nullptr || scale == nullptr || indices == nullptr ||
        residual_out == nullptr || modulated_out == nullptr) {
        return -1;
    }
    if (M < 0 || D <= 0 || D > h3_mod::MAX_D || (D % 64) != 0 || (idx_bytes != 4 && idx_bytes != 8)) {
        return -2;
    }
    if (M == 0) {
        return 0;
    }
    int32_t grid = (M < h3_mod::NUM_AIV) ? M : h3_mod::NUM_AIV;
    h3_fast_gate_rms_norm_scale_shift_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(residual)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(branch)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(weight)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gate)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shift)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(scale)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(indices)),
        reinterpret_cast<uint8_t*>(residual_out),
        reinterpret_cast<uint8_t*>(modulated_out),
        M, D, idx_bytes, eps);
    return 0;
}

extern "C" int h3_fast_rms_norm_scale_shift_launch(
    void* stream,
    const void* x,
    const void* weight,
    const void* shift,
    const void* scale,
    const void* indices,
    void* modulated_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    if (x == nullptr || weight == nullptr || shift == nullptr || scale == nullptr ||
        indices == nullptr || modulated_out == nullptr) {
        return -1;
    }
    if (M < 0 || D <= 0 || D > h3_mod::MAX_D || (D % 64) != 0 || (idx_bytes != 4 && idx_bytes != 8)) {
        return -2;
    }
    if (M == 0) {
        return 0;
    }
    int32_t grid = (M < h3_mod::NUM_AIV) ? M : h3_mod::NUM_AIV;
    h3_fast_rms_norm_scale_shift_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(weight)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shift)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(scale)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(indices)),
        reinterpret_cast<uint8_t*>(modulated_out),
        M, D, idx_bytes, eps);
    return 0;
}

extern "C" int h3_fast_indexed_gate_launch(
    void* stream,
    const void* x,
    const void* gate,
    const void* other,
    const void* indices,
    void* out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    if (x == nullptr || gate == nullptr || other == nullptr || indices == nullptr || out == nullptr) {
        return -1;
    }
    if (M < 0 || D <= 0 || D > h3_mod::MAX_D || (D % 64) != 0 || (idx_bytes != 4 && idx_bytes != 8)) {
        return -2;
    }
    if (M == 0) {
        return 0;
    }
    int32_t grid = (M < h3_mod::NUM_AIV) ? M : h3_mod::NUM_AIV;
    h3_fast_indexed_gate_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gate)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(other)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(indices)),
        reinterpret_cast<uint8_t*>(out),
        M, D, idx_bytes);
    return 0;
}

extern "C" int h3_fast_add2_gate_rms_norm_scale_shift_launch(
    void* stream,
    const void* residual,
    const void* branch_a,
    const void* branch_b,
    const void* weight,
    const void* gate,
    const void* shift,
    const void* scale,
    const void* indices,
    void* residual_out,
    void* modulated_out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes,
    float eps)
{
    if (residual == nullptr || branch_a == nullptr || branch_b == nullptr || weight == nullptr ||
        gate == nullptr || shift == nullptr || scale == nullptr || indices == nullptr ||
        residual_out == nullptr || modulated_out == nullptr) {
        return -1;
    }
    if (M < 0 || D <= 0 || D > h3_mod::MAX_D || (D % 64) != 0 || (idx_bytes != 4 && idx_bytes != 8)) {
        return -2;
    }
    if (M == 0) {
        return 0;
    }
    int32_t grid = (M < h3_mod::NUM_AIV) ? M : h3_mod::NUM_AIV;
    h3_fast_add2_gate_rms_norm_scale_shift_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(residual)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(branch_a)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(branch_b)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(weight)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gate)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shift)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(scale)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(indices)),
        reinterpret_cast<uint8_t*>(residual_out),
        reinterpret_cast<uint8_t*>(modulated_out),
        M, D, idx_bytes, eps);
    return 0;
}

extern "C" int h3_fast_add2_indexed_gate_launch(
    void* stream,
    const void* x,
    const void* gate,
    const void* other_a,
    const void* other_b,
    const void* indices,
    void* out,
    int32_t M,
    int32_t D,
    int32_t idx_bytes)
{
    if (x == nullptr || gate == nullptr || other_a == nullptr || other_b == nullptr ||
        indices == nullptr || out == nullptr) {
        return -1;
    }
    if (M < 0 || D <= 0 || D > h3_mod::MAX_D || (D % 64) != 0 || (idx_bytes != 4 && idx_bytes != 8)) {
        return -2;
    }
    if (M == 0) {
        return 0;
    }
    int32_t grid = (M < h3_mod::NUM_AIV) ? M : h3_mod::NUM_AIV;
    h3_fast_add2_indexed_gate_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gate)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(other_a)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(other_b)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(indices)),
        reinterpret_cast<uint8_t*>(out),
        M, D, idx_bytes);
    return 0;
}

#endif  // !__CCE_AICORE__
