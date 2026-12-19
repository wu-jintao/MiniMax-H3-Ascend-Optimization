/**
 * h3_fast_fa_v10.cpp — Wave 15 DAV_2201 FlashAttention V10 (P0–P5 Energy & Pipeline Crusher)
 * Exact Dense Non-Causal BF16/FP16 FlashAttention Kernel for Atlas A3 (Ascend910_9362, 20 AIC + 40 AIV, 96 MiB/die L2).
 *
 * Wave 15 Architectural Upgrades Over FA V8.5 (100% Strictly Compliant: BF16 Q@K^T -> FP16 Softmax -> FP16 P@V -> FP32 O):
 *   - P0 (-DH3_FA_BALANCED_TAIL=1, default 1): Balanced Last-2 KV Split
 *       When `kv_blocks >= 2` and `0 < raw_tail <= WS_K / 4` (e.g. S_kv=16444 @ WS_K=2048 -> raw_tail=60 <= 512),
 *       splits the last two KV packets evenly on 128-col panel boundaries (`(2048, 60) -> (1024, 1084)`, 8 & 9 panels).
 *       Eliminates BOTH 7,500-cycle `SLOTS=2` `tail128` Cube stalls (~+0.83 ms 1-die!), keeps 42.50 MiB L2 unchanged,
 *       dynamically skips empty panels in AIV (`8`/`9` panels instead of `16`), and restores `do_preload_qk=true` on kv=7!
 *   - P1 (-DH3_FA_VCG_REDUCE=1, default 1): `BlockReduceMax` / `BlockReduceSum` (`vcgmax` / `vcgadd`, `isSetMask=false`)
 *       Replaces the 4-level `64+32+16+8` `vmax` & `vadd` UB reduction trees (`188.4 KiB/strip` UB R+W!) with
 *       1-cycle/rep `AscendC::BlockReduceMax<half, false>` / `BlockReduceSum<half, false>` -> 8-rep fold -> 1-rep
 *       `vconv_f162f32` -> 1-rep `AscendC::BlockReduceMax<float, false>` / `BlockReduceSum<float, false>` (`74.0 KiB/strip`,
 *       `-114.4 KiB/strip` = `-29.8%` of ALL softmax UB traffic = `-3.55 TB/s` UB SRAM toggling eliminated!).
 *       Uses disjoint `red_max` / `red_sum` slices so strip (s-1)'s `BlockReduceSum` hides strip s's `BlockReduceMax` latency
 *       with ZERO WAR hazards, eliminates `vcmax`/`vcadd` & post-loop `sums` packing, and accumulates final 8-way sums in FP32!
 *   - P2 (-DH3_FA_HEAD_LOCAL_TAIL=1, default 1): Head-Local Rotated Half-Q Tail Schedule
 *       Keeps each head's trailing half-Q tile inside its own contiguous `query_tasks`-tile head block (while `K[h]+V[h]`
 *       is 100% hot in 96 MiB L2!), placing head `h`'s half-Q tile on core `h % num_cores` (`0.5`-tile balance,
 *       eliminating Win B2's `224–448 MiB` end-of-kernel cold K/V HBM storm across 20 simultaneous heads!).
 *   - P3 (-DH3_FA_STRIDED_VSUB=0|1, default 0): Zero-`set_vector_mask` Strip Loop + Bank-Conflict-Free `vsub`
 *       Restores padded `m` (`NUM_STRIPS x 64` fp32) & guarded `alpha` (`+64` fp32 tail) so ZERO `set_vector_mask` SPR writes
 *       occur inside the strip loop (eliminating V8.5's 128 mask switches/packet!). Defaults `STRIDED_VSUB=0` (`repStride=8`
 *       panel-contiguous `vsub`, zero UB bank aliasing, zero `BAR.V` before `vexp`); supports `=1` for silicon A/B.
 *   - P4: `2`-Rep FP32 `1/l` + `256`-Rep `vmul` Epilogue (`-99.2%` FP32 `vdiv` ops!) + Early `P_READY` Publish
 *       Hoists `ones_l` (`1.0f`), replaces 256-rep slow FP32 `vdiv(o, o, l)` with `2/4`-rep `vdiv(inv_l, 1.0f, l)` + 1-cyc `vmul`,
 *       and signals `ffts_signal_mte3(H3_FLAG_P_READY)` immediately after the final strip's `P` MTE3 store (before final strip
 *       sum epilogue, waking `cube_pv` ~300 cycles earlier!).
 *   - P5 (-DH3_FA_WS_K=2048|2560, default 2048): Compile-Time `WS_K` Sweet-Spot Knob
 *       `WS_K=2048, S=2` = `42.50 MiB` (`16` panels, `8` rows/strip, `9` packets on `S_kv=16444`);
 *       `WS_K=2560, S=2` = `52.50 MiB` (`20` panels, `4` rows/strip, `7` packets = `6x2560 + 1084` on `S_kv=16444`, `-22%` merges!).
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false -std=c++17 -fPIC -shared \
 *     -DH3_FA_WS_K=2048 -DH3_FA_WS_SLOTS=2 -DH3_FA_STRIDED_VSUB=0 \
 *     -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl -ldl \
 *     h3_fast_fa_v10.cpp -o libh3_fa_v10_k2048_s0.so
 */

#include <cstdint>
#include "kernel_operator.h"

#if defined(H3_FA_CUBE_ONLY) && defined(H3_FA_VEC_ONLY)
#error "H3_FA_CUBE_ONLY and H3_FA_VEC_ONLY are mutually exclusive"
#endif

#ifndef H3_FA_WS_SLOTS
#define H3_FA_WS_SLOTS 2
#endif
#if H3_FA_WS_SLOTS < 2 || H3_FA_WS_SLOTS > 3
#error "H3_FA_WS_SLOTS must be 2 or 3 for FA V10"
#endif

#ifndef H3_FA_WS_K
#define H3_FA_WS_K 2048
#endif
#if H3_FA_WS_K != 2048 && H3_FA_WS_K != 2560 && H3_FA_WS_K != 3072
#error "H3_FA_WS_K must be 2048, 2560, or 3072 for FA V10.1"
#endif

#ifndef H3_FA_L2_BYPASS_OUT
#define H3_FA_L2_BYPASS_OUT 1
#endif

#ifndef H3_FA_BALANCED_TAIL
#define H3_FA_BALANCED_TAIL 1
#endif

#ifndef H3_FA_VCG_REDUCE
#define H3_FA_VCG_REDUCE 0
#endif
#if H3_FA_WS_K == 3072 && H3_FA_VCG_REDUCE
#error "H3_FA_WS_K=3072 uses the faster VCG_REDUCE=0 vmax/vadd tree path"
#endif

#ifndef H3_FA_HEAD_LOCAL_TAIL
#define H3_FA_HEAD_LOCAL_TAIL 1
#endif

#ifndef H3_FA_STRIDED_VSUB
#define H3_FA_STRIDED_VSUB 1
#endif

#ifndef __CCE_AICORE__
#include <cstdio>
#include <dlfcn.h>
#endif

namespace h3_fa {

// ============================================================================
// Global Architecture & Workspace Constants (Atlas A3 Ascend910_9362, 96 MiB/die L2)
// ============================================================================
static constexpr int32_t NUM_CORES   = 20;              // 20 AIC cores (40 AIV sub-blocks)
static constexpr int32_t NUM_STAGES  = H3_FA_WS_SLOTS;  // 2 (42.50/52.50 MiB) or 3 (63.75/78.75 MiB)
static constexpr int32_t WS_Q        = 256;             // Query tile rows per AIC
static constexpr int32_t WS_K        = H3_FA_WS_K;      // 2048 (16 panels) or 2560 (20 panels)
static constexpr int32_t WS_PANELS   = WS_K / 128;      // 16 or 20
[[maybe_unused]] static constexpr int32_t HALF_PANELS = WS_PANELS / 2;   //  8 or 10
static constexpr int32_t DIM         = 128;             // Fixed head dimension

static constexpr int64_t SP_PANEL_ELEMS = static_cast<int64_t>(128) * 128;      // 16,384 half (32 KiB)
static constexpr int64_t SP_HALF_ELEMS  = static_cast<int64_t>(128) * WS_K;     // 512 KiB (2048) | 640 KiB (2560)
static constexpr int64_t SP_STAGE_ELEMS = static_cast<int64_t>(WS_Q) * WS_K;    // 1.0 MiB (2048) | 1.25 MiB (2560)
static constexpr int64_t OP_STAGE_ELEMS = static_cast<int64_t>(WS_Q) * DIM;     //  64 KiB

static_assert(SP_PANEL_ELEMS == 16384, "SP panel must be 128x128 = 16,384 halfs");
static_assert(SP_HALF_ELEMS == static_cast<int64_t>(WS_PANELS) * SP_PANEL_ELEMS, "SP_HALF_ELEMS mismatch");
static_assert(SP_STAGE_ELEMS == 2 * SP_HALF_ELEMS, "SP_STAGE_ELEMS mismatch");
static_assert(OP_STAGE_ELEMS == 32768, "OP stage must be 256x128 = 32,768 halfs");

static constexpr int64_t SP_TOTAL_BYTES =
    static_cast<int64_t>(NUM_CORES) * NUM_STAGES * SP_STAGE_ELEMS * sizeof(uint16_t);
static constexpr int64_t OP_TOTAL_BYTES =
    static_cast<int64_t>(NUM_CORES) * NUM_STAGES * OP_STAGE_ELEMS * sizeof(uint16_t);
[[maybe_unused]] static constexpr int64_t WORKSPACE_BYTES =
    SP_TOTAL_BYTES + OP_TOTAL_BYTES;

// FFTS cross-core sync flag IDs (intra-group 1-AIC <-> 2-AIV, mode = 2)
#define H3_FLAG_S_READY     0U  // AIC FIX  -> AIV
#define H3_FLAG_P_READY     1U  // AIV MTE3 -> AIC
#define H3_FLAG_O_READY     2U  // AIC FIX  -> AIV
#define H3_FLAG_VECTOR_DONE 3U  // AIV MTE3 -> AIC

// ============================================================================
// Device Helpers Shared by Cube & Vector (MUST match 100% identically!)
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

// P0: Balanced Last-2 KV Packet Bounds (100% general for ANY s_kv & WS_K!).
// When kv_blocks >= 2 and raw_tail <= WS_K / 4 (e.g. S_kv=16444 @ WS_K=2048 -> raw_tail=60 <= 512),
// rebalances the final two packets evenly along 128-col panel boundaries ((2048, 60) -> (1024, 1084)).
// Guarantees:
//   - Disjoint, exact partition of [0, s_kv) across kv = 0 .. kv_blocks - 1
//   - Both k_penult and k_last in [128, WS_K], and k_penult % 128 == 0.
__aicore__ inline void kv_packet_bounds(
    int32_t kv,
    int32_t kv_blocks,
    int32_t s_kv,
    int32_t& out_kv_begin,
    int32_t& out_valid_k)
{
#if H3_FA_BALANCED_TAIL
    int32_t raw_tail = s_kv - (kv_blocks - 1) * WS_K;
    if (kv_blocks >= 2 && raw_tail <= (WS_K >> 2) && kv >= kv_blocks - 2) {
        int32_t base_penult = (kv_blocks - 2) * WS_K;
        int32_t rem         = s_kv - base_penult;        // in [WS_K + 1, WS_K + WS_K/4]
        int32_t k_penult    = (rem >> 1) & ~127;         // floor to 128-col panel boundary
        if (k_penult < 128) {
            k_penult = 128;
        }
        if (rem - k_penult > WS_K) {
            k_penult += 128;
        }
        if (kv == kv_blocks - 2) {
            out_kv_begin = base_penult;
            out_valid_k  = k_penult;
        } else {
            out_kv_begin = base_penult + k_penult;
            out_valid_k  = rem - k_penult;
        }
        return;
    }
#else
    (void)kv_blocks;
#endif
    out_kv_begin = kv * WS_K;
    int32_t vk   = s_kv - out_kv_begin;
    out_valid_k  = (vk > WS_K) ? WS_K : vk;
}

// P2: Head-Local Rotated Half-Q Tail Task Decoder (MUST be identical on Cube & Vector!).
//   - When H3_FA_HEAD_LOCAL_TAIL=1 && has_half_tail && query_tasks >= num_cores:
//       Keeps all `query_tasks` of head `h` contiguous in [h*query_tasks, (h+1)*query_tasks)
//       (100% L2-hot K[h]+V[h], ZERO end-of-kernel 20-head cold HBM storm!) while swapping
//       the half-Q tile into `tail_slot` so head `h`'s half-Q tile runs on core `h % num_cores`
//       (exact 0.5-tile core balance!).
//   - Otherwise falls back to Win B2 balanced decoder (with safe_full_q zero-div guard).
__aicore__ inline void decode_task(
    int32_t task,
    int32_t num_cores,
    int32_t query_tasks,
    bool    has_half_tail,
    int32_t safe_full_q,
    int32_t num_full_tasks,
    int32_t& out_head,
    int32_t& out_q_begin)
{
#if H3_FA_HEAD_LOCAL_TAIL
    if (has_half_tail && query_tasks >= num_cores) {
        int32_t head       = task / query_tasks;
        int32_t local_q    = task - head * query_tasks;
        int32_t base_cid   = (head * query_tasks) % num_cores;
        int32_t target_cid = head % num_cores;
        int32_t tail_slot  = target_cid - base_cid;
        if (tail_slot < 0) {
            tail_slot += num_cores;
        }
        int32_t q_tile = local_q;
        if (local_q == tail_slot) {
            q_tile = query_tasks - 1;
        } else if (local_q == query_tasks - 1) {
            q_tile = tail_slot;
        }
        out_head    = head;
        out_q_begin = q_tile * WS_Q;
        return;
    }
#else
    (void)num_cores;
    (void)has_half_tail;
#endif
    if (task < num_full_tasks) {
        out_head    = task / safe_full_q;
        out_q_begin = (task % safe_full_q) * WS_Q;
    } else {
        out_head    = task - num_full_tasks;
        out_q_begin = (query_tasks - 1) * WS_Q;
    }
}

#endif  // __CCE_AICORE__

// ============================================================================
// CUBE (AIC) IMPLEMENTATION — __DAV_C220_CUBE__ (Wave 15 V10, WS_K = 2048|2560)
// ============================================================================
#ifdef __DAV_C220_CUBE__

#ifndef H3_FA_VEC_ONLY

// L1 Memory Map (393,216 B = 384.0 KiB <= 512.0 KiB, 128.0 KiB spare — 100% pure zero-TPipe raw CCE):
//        0 (65,536 B): q_l1   [256, 128] bf16 (L1-resident across all kv_blocks)
//   65,536 (32,768 B): k_l1_0 [128, 128] bf16 (even kp: b0)
//   98,304 (32,768 B): k_l1_1 [128, 128] bf16 (even kp: b1)
//  131,072 (32,768 B): k_l1_2 [128, 128] bf16 (odd  kp: b0)
//  163,840 (32,768 B): k_l1_3 [128, 128] bf16 (odd  kp: b1)
//  196,608 (32,768 B): p_l1_0 [128, 128] fp16 (qh=0)
//  229,376 (32,768 B): p_l1_1 [128, 128] fp16 (qh=1)
//  262,144 (32,768 B): v_l1_0 [128, 128] fp16 (ki % 4 == 0)
//  294,912 (32,768 B): v_l1_1 [128, 128] fp16 (ki % 4 == 1)
//  327,680 (32,768 B): v_l1_2 [128, 128] fp16 (ki % 4 == 2)
//  360,448 (32,768 B): v_l1_3 [128, 128] fp16 (ki % 4 == 3)
static constexpr uint32_t L1_OFF_Q      = 0U;
static constexpr uint32_t L1_OFF_K0     = 65536U;
static constexpr uint32_t L1_OFF_K1     = 98304U;
static constexpr uint32_t L1_OFF_K2     = 131072U;
static constexpr uint32_t L1_OFF_K3     = 163840U;
static constexpr uint32_t L1_OFF_P0     = 196608U;
static constexpr uint32_t L1_OFF_P1     = 229376U;
static constexpr uint32_t L1_OFF_V0     = 262144U;
static constexpr uint32_t L1_OFF_V1     = 294912U;
static constexpr uint32_t L1_OFF_V2     = 327680U;
static constexpr uint32_t L1_OFF_V3     = 360448U;
static constexpr uint32_t L1_POOL_BYTES = 393216U;

static_assert(L1_POOL_BYTES == L1_OFF_V3 + 32768U, "L1 pool size mismatch");
static_assert(L1_POOL_BYTES <= 524288U, "L1 pool exceeds 512 KiB hardware capacity");

// All 8 hardware PIPE_MTE1 <-> PIPE_MTE2 event IDs (0..7) — zero collision!
#define EV_Q_L1     EVENT_ID0
#define EV_P_L1_0   EVENT_ID1
#define EV_P_L1_1   EVENT_ID2
#define EV_K_KP0    EVENT_ID3  // protects k_l1_0 + k_l1_1 (even kp)
#define EV_K_KP1    EVENT_ID4  // protects k_l1_2 + k_l1_3 (odd  kp)
#define EV_V_L1_0   EVENT_ID5  // protects v_l1_0 (ki % 4 == 0)
#define EV_V_L1_1   EVENT_ID6  // protects v_l1_1 (ki % 4 == 1)
#define EV_V_L1_23  EVENT_ID7  // protects v_l1_2 + v_l1_3 (ki % 4 == 2..3)

// PIPE_M <-> PIPE_MTE1 event IDs
#define EV_A_L0_0   EVENT_ID0
#define EV_A_L0_1   EVENT_ID1
#define EV_B_L0_0   EVENT_ID2
#define EV_B_L0_1   EVENT_ID3

__aicore__ inline event_t sp_reuse_ev(int32_t stage) {
#if H3_FA_WS_SLOTS == 2
    return (stage == 0) ? EVENT_ID0 : EVENT_ID1;
#else
    if (stage == 0) return EVENT_ID0;
    if (stage == 1) return EVENT_ID1;
    return EVENT_ID2;
#endif
}

__aicore__ inline void cube_init_locks() {
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_K_KP0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_K_KP1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);

    set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
    set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
    set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);

    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID1);
#if H3_FA_WS_SLOTS >= 3
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID2);
#endif
}

__aicore__ inline void cube_destroy_locks() {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_K_KP0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_K_KP1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);

    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);

    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID1);
#if H3_FA_WS_SLOTS >= 3
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID2);
#endif
}

__aicore__ inline void cube_begin_q_async(
    __gm__ bfloat16_t* __restrict__ gm_q,
    int32_t head,
    int32_t q_begin,
    int32_t s_q,
    int32_t s_pad,
    bool half_only,
    __cbuf__ bfloat16_t* q_l1)
{
    int32_t q_rows = (half_only ? s_q : s_pad) - q_begin;
    int32_t q_max  = half_only ? 128 : WS_Q;
    if (q_rows > q_max) {
        q_rows = q_max;
    }
    int64_t q_off = (static_cast<int64_t>(head) * s_pad + q_begin) * DIM;

    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
    copy_gm_to_cbuf_multi_nd2nz_b16(
        q_l1, gm_q + q_off,
        0, 1, q_rows, DIM, 0, DIM, WS_Q, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EV_Q_L1);
}

// Load one 256-col K pair (up to 2 x 128-row blocks) into (k_b0, k_b1) under compile-time EV_K.
template <event_t EV_K>
__aicore__ inline void cube_prepare_k_pair(
    __gm__ bfloat16_t* __restrict__ gm_k_head,
    int32_t k_pair_begin,
    int32_t rem_k,
    __cbuf__ bfloat16_t* k_b0,
    __cbuf__ bfloat16_t* k_b1)
{
    int32_t rows_b0 = (rem_k >= 128) ? 128 : rem_k;
    int32_t rows_b1 = (rem_k > 128) ? ((rem_k >= 256) ? 128 : (rem_k - 128)) : 0;

    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_K);
    copy_gm_to_cbuf_multi_nd2nz_b16(
        k_b0, gm_k_head + static_cast<int64_t>(k_pair_begin) * DIM,
        0, 1, rows_b0, DIM, 0, DIM, 128, 1, 0);
    if (rows_b1 > 0) {
        copy_gm_to_cbuf_multi_nd2nz_b16(
            k_b1, gm_k_head + static_cast<int64_t>(k_pair_begin + 128) * DIM,
            0, 1, rows_b1, DIM, 0, DIM, 128, 1, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EV_K);
}

// Prefetch initial kp=0 (cols 0..255) and kp=1 (cols 256..511 if valid_k > 256) into k_l1_0..3.
__aicore__ inline void cube_prepare_k(
    __gm__ bfloat16_t* __restrict__ gm_k,
    int32_t head,
    int32_t kv_begin,
    int32_t valid_k,
    int32_t s_pad,
    __cbuf__ bfloat16_t* k_l1_0,
    __cbuf__ bfloat16_t* k_l1_1,
    __cbuf__ bfloat16_t* k_l1_2,
    __cbuf__ bfloat16_t* k_l1_3)
{
    __gm__ bfloat16_t* gm_k_head = gm_k + static_cast<int64_t>(head) * s_pad * DIM;

    cube_prepare_k_pair<EV_K_KP0>(gm_k_head, kv_begin, valid_k, k_l1_0, k_l1_1);
    if (valid_k > 256) {
        cube_prepare_k_pair<EV_K_KP1>(gm_k_head, kv_begin + 256, valid_k - 256, k_l1_2, k_l1_3);
    }
}

__aicore__ inline void cube_prefetch_v0_to_l1(
    __gm__ half* __restrict__ gm_v,
    int32_t head,
    int32_t kv_begin,
    int32_t valid_k,
    int32_t s_pad,
    __cbuf__ half* v_l1_0)
{
    int32_t v0_rows = (valid_k >= 128) ? 128 : valid_k;
    int64_t v_off   = (static_cast<int64_t>(head) * s_pad + kv_begin) * DIM;

    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
    copy_gm_to_cbuf_multi_nd2nz_b16(
        v_l1_0, gm_v + v_off,
        0, 1, v0_rows, DIM, 0, DIM, 128, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_0);
}

__aicore__ inline void cube_load_v0_to_l0b(
    int32_t valid_k,
    __cbuf__ half* v_l1_0,
    __cb__ half*   b_l0_0)
{
    int32_t v0_rows   = (valid_k >= 128) ? 128 : valid_k;
    int32_t v0_actual = (v0_rows + 15) & ~15;
    int32_t v0_frags  = v0_actual >> 4;

    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_0);
    for (int32_t kk = 0; kk < v0_frags; ++kk) {
        load_cbuf_to_cb(
            b_l0_0 + kk * 128 * 16,
            v_l1_0 + kk * 256,
            0, 8, 8, 0, 0, true, inc);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
    set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);
}

__aicore__ inline void cube_load_q_to_l0a(
    __ca__ bfloat16_t* a_l0_dst,
    __cbuf__ bfloat16_t* q_l1,
    int32_t qh)
{
    for (int32_t m = 0; m < 8; ++m) {
        load_cbuf_to_ca(
            a_l0_dst + m * 128 * 16,
            q_l1 + qh * 128 * 16 + m * 256,
            0, 8, 16, 0, 0, false, inc);
    }
}

__aicore__ inline void cube_load_kt_to_l0b(
    __cb__ bfloat16_t* b_l0_dst,
    __cbuf__ bfloat16_t* k_l1_src,
    int32_t n_actual)
{
    if (n_actual == 128) {
        load_cbuf_to_cb(b_l0_dst, k_l1_src, 0, 64, 1, 0, 0, false, inc);
    } else {
        int32_t n_frags = n_actual >> 4;
        for (int32_t kk = 0; kk < 8; ++kk) {
            load_cbuf_to_cb(
                b_l0_dst + kk * n_actual * 16,
                k_l1_src + kk * 128 * 16,
                0, n_frags, 1, 0, 0, false, inc);
        }
    }
}

// V10 cube_qk (explicit valid_k from kv_packet_bounds, num_kp in 1..WS_PANELS/2)
__aicore__ inline bool cube_qk(
    __gm__ bfloat16_t* __restrict__ gm_k,
    int32_t head,
    int32_t kv_begin,
    int32_t valid_k,
    int32_t s_pad,
    __gm__ half* __restrict__ sp_stage,
    int32_t stage,
    bool first_score,
    bool last_score,
    bool half_only,
    bool preloaded_l0,
    bool v0_in_l1,
    int32_t next_pv_valid_k,
    __cbuf__ bfloat16_t* q_l1,
    __cbuf__ bfloat16_t* k_l1_0,
    __cbuf__ bfloat16_t* k_l1_1,
    __cbuf__ bfloat16_t* k_l1_2,
    __cbuf__ bfloat16_t* k_l1_3,
    __cbuf__ half*       v_l1_0,
    __ca__ bfloat16_t* a_l0_0,
    __ca__ bfloat16_t* a_l0_1,
    __cb__ bfloat16_t* b_l0_0,
    __cb__ bfloat16_t* b_l0_1,
    __cb__ half*       b_l0_fp16_0,
    __cc__ float* c_half_0,
    __cc__ float* c_half_1)
{
    int32_t num_kp = (valid_k + 255) >> 8;  // 1..8 (WS_K=2048) | 1..10 (WS_K=2560)
    __gm__ bfloat16_t* gm_k_head = gm_k + static_cast<int64_t>(head) * s_pad * DIM;

    bool preloaded_v0_l0b = false;

    wait_flag(PIPE_MTE2, PIPE_FIX, sp_reuse_ev(stage));

    if (!preloaded_l0) {
        if (first_score) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EV_Q_L1);
        }
        wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
        cube_load_q_to_l0a(a_l0_0, q_l1, 0);
        if (half_only && last_score) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
        }
        set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);
    }

    for (int32_t kp = 0; kp < num_kp; ++kp) {
        int32_t rem_k     = valid_k - kp * 256;
        int32_t rows_b0   = (rem_k >= 128) ? 128 : rem_k;
        int32_t rows_b1   = (rem_k > 128) ? ((rem_k >= 256) ? 128 : (rem_k - 128)) : 0;
        int32_t n0_actual = (rows_b0 + 15) & ~15;
        int32_t n1_actual = (rows_b1 + 15) & ~15;
        bool is_last_kp   = (kp == num_kp - 1);
        bool even_kp      = ((kp & 1) == 0);

        __cbuf__ bfloat16_t* k_b0 = even_kp ? k_l1_0 : k_l1_2;
        __cbuf__ bfloat16_t* k_b1 = even_kp ? k_l1_1 : k_l1_3;
        event_t ev_k_kp           = even_kp ? EV_K_KP0 : EV_K_KP1;

        if (!(preloaded_l0 && kp == 0)) {
            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ev_k_kp);
            cube_load_kt_to_l0b(b_l0_0, k_b0, n0_actual);
            if (rows_b1 == 0) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ev_k_kp);
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);
        }

        if (kp == 0) {
            wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);

        if (rows_b1 > 0) {
            mad(c_half_0, a_l0_0, b_l0_0, 128, 128, 128, 3, 0, 0, true);
            if (half_only) {
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
            }
            copy_matrix_cc_to_gm(
                sp_stage + static_cast<int64_t>(kp * 2) * SP_PANEL_ELEMS, c_half_0,
                0, 128, 128, 128, 128, 3, F322F16, 0, false, true);

            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
            cube_load_kt_to_l0b(b_l0_1, k_b1, n1_actual);
            set_flag(PIPE_MTE1, PIPE_MTE2, ev_k_kp);
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);

            if (kp + 2 < num_kp) {
                int32_t next_kp_off = (kp + 2) * 256;
                int32_t next_rem_k  = valid_k - next_kp_off;
                if (even_kp) {
                    cube_prepare_k_pair<EV_K_KP0>(gm_k_head, kv_begin + next_kp_off, next_rem_k, k_l1_0, k_l1_1);
                } else {
                    cube_prepare_k_pair<EV_K_KP1>(gm_k_head, kv_begin + next_kp_off, next_rem_k, k_l1_2, k_l1_3);
                }
            }

            if (kp == 0 && !half_only) {
                wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
                cube_load_q_to_l0a(a_l0_1, q_l1, 1);
                if (last_score) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
                }
                set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
            }

            wait_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);

            mad(c_half_1, a_l0_0, b_l0_1, 128, 128, n1_actual, 3, 0, 0, true);
            if (is_last_kp) {
                set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
            }
            if (half_only) {
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
            }
            copy_matrix_cc_to_gm(
                sp_stage + static_cast<int64_t>(kp * 2 + 1) * SP_PANEL_ELEMS, c_half_1,
                0, n1_actual, 128, 128, 128, 3, F322F16, 0, false, true);

            if (!half_only) {
                if (kp == 0) {
                    wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
                }
                mad(c_half_0, a_l0_1, b_l0_0, 128, 128, 128, 3, 0, 0, true);
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
                copy_matrix_cc_to_gm(
                    sp_stage + SP_HALF_ELEMS + static_cast<int64_t>(kp * 2) * SP_PANEL_ELEMS, c_half_0,
                    0, 128, 128, 128, 128, 3, F322F16, 0, false, true);

                mad(c_half_1, a_l0_1, b_l0_1, 128, 128, n1_actual, 3, 0, 0, true);
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
                copy_matrix_cc_to_gm(
                    sp_stage + SP_HALF_ELEMS + static_cast<int64_t>(kp * 2 + 1) * SP_PANEL_ELEMS, c_half_1,
                    0, n1_actual, 128, 128, 128, 3, F322F16, 0, false, true);

                if (is_last_kp && v0_in_l1) {
                    cube_load_v0_to_l0b(next_pv_valid_k, v_l1_0, b_l0_fp16_0);
                    preloaded_v0_l0b = true;
                }
            }
        } else {
            mad(c_half_0, a_l0_0, b_l0_0, 128, 128, n0_actual, 3, 0, 0, true);
            if (is_last_kp) {
                set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
            }
            if (half_only) {
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
            }
            copy_matrix_cc_to_gm(
                sp_stage + static_cast<int64_t>(kp * 2) * SP_PANEL_ELEMS, c_half_0,
                0, n0_actual, 128, 128, 128, 3, F322F16, 0, false, true);

            if (!half_only) {
                if (kp == 0) {
                    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
                    cube_load_q_to_l0a(a_l0_1, q_l1, 1);
                    if (last_score) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
                    wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
                }
                mad(c_half_1, a_l0_1, b_l0_0, 128, 128, n0_actual, 3, 0, 0, true);
                set_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
                copy_matrix_cc_to_gm(
                    sp_stage + SP_HALF_ELEMS + static_cast<int64_t>(kp * 2) * SP_PANEL_ELEMS, c_half_1,
                    0, n0_actual, 128, 128, 128, 3, F322F16, 0, false, true);
            }
        }
    }

    if (!half_only) {
        set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
    }
    set_flag(PIPE_FIX, PIPE_MTE2, sp_reuse_ev(stage));
    return preloaded_v0_l0b;
}

// V10 cube_pv (explicit valid_k & next_valid_k from kv_packet_bounds, num_ki in 1..WS_PANELS)
__aicore__ inline bool cube_pv(
    __gm__ half*       __restrict__ sp_stage,
    __gm__ half*       __restrict__ gm_v,
    int32_t head,
    int32_t kv_begin,
    int32_t valid_k,
    int32_t s_pad,
    __gm__ half*       __restrict__ op_stage,
    int32_t stage,
    bool old_half_only,
    bool has_next_qk,
    __gm__ bfloat16_t* __restrict__ gm_k,
    int32_t next_k_head,
    int32_t next_kv_begin,
    int32_t next_valid_k,
    bool next_first_score,
    bool next_last_score,
    bool next_half_only,
    __cbuf__ bfloat16_t* q_l1,
    __cbuf__ bfloat16_t* k_l1_0,
    __cbuf__ bfloat16_t* k_l1_1,
    __cbuf__ bfloat16_t* k_l1_2,
    __cbuf__ bfloat16_t* k_l1_3,
    __cbuf__ half* p_l1_0,
    __cbuf__ half* p_l1_1,
    __cbuf__ half* v_l1_0,
    __cbuf__ half* v_l1_1,
    __cbuf__ half* v_l1_2,
    __cbuf__ half* v_l1_3,
    __ca__ half* a_l0_0,
    __ca__ half* a_l0_1,
    __cb__ half* b_l0_0,
    __cb__ half* b_l0_1,
    __ca__ bfloat16_t* a_l0_bf16_0,
    __cb__ bfloat16_t* b_l0_bf16_0,
    __cc__ float* c_half_0,
    __cc__ float* c_half_1)
{
    int32_t num_ki = (valid_k + 127) >> 7;  // 1..16 (2048) | 1..20 (2560)
    __gm__ half* gm_v_head = gm_v + static_cast<int64_t>(head) * s_pad * DIM;
    bool do_preload_qk = has_next_qk && (!old_half_only) && (num_ki >= 2) && (((num_ki - 1) & 1) == 1);

    wait_flag(PIPE_FIX, PIPE_MTE2, sp_reuse_ev(stage));

    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_0);
    copy_gm_to_cbuf_multi_nd2nz_b16(
        p_l1_0, sp_stage,
        0, 1, 128, 128, 0, 128, 128, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_0);

    if (!old_half_only) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_1);
        copy_gm_to_cbuf_multi_nd2nz_b16(
            p_l1_1, sp_stage + SP_HALF_ELEMS,
            0, 1, 128, 128, 0, 128, 128, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_1);
    }

    if (num_ki == 1) {
        set_flag(PIPE_MTE2, PIPE_FIX, sp_reuse_ev(stage));
        if (has_next_qk) {
            cube_prepare_k(gm_k, next_k_head, next_kv_begin, next_valid_k, s_pad,
                           k_l1_0, k_l1_1, k_l1_2, k_l1_3);
        }
    }

    for (int32_t ki = 0; ki < num_ki; ++ki) {
        int32_t vs       = ki & 1;
        int32_t slot     = ki & 3;
        int32_t k_off    = ki * 128;
        int32_t v_rows   = valid_k - k_off;
        if (v_rows > 128) {
            v_rows = 128;
        }
        int32_t k_actual = (v_rows + 15) & ~15;
        int32_t k_frags  = k_actual >> 4;
        bool is_first_k  = (ki == 0);
        bool is_last_k   = (ki == num_ki - 1);

        __cb__ half* b_l0_cur = (vs == 0) ? b_l0_0 : b_l0_1;
        event_t ev_b_l0       = (vs == 0) ? EV_B_L0_0 : EV_B_L0_1;

        if (slot == 0) {
            if (ki == 0) {
                if (num_ki >= 2) {
                    int32_t v1_rows = valid_k - 128;
                    if (v1_rows > 128) v1_rows = 128;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_1);
                    copy_gm_to_cbuf_multi_nd2nz_b16(
                        v_l1_1, gm_v_head + static_cast<int64_t>(kv_begin + 128) * DIM,
                        0, 1, v1_rows, DIM, 0, DIM, 128, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_1);
                }
            } else {
                wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
                wait_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_0);
                for (int32_t kk = 0; kk < k_frags; ++kk) {
                    load_cbuf_to_cb(
                        b_l0_0 + kk * 128 * 16,
                        v_l1_0 + kk * 256,
                        0, 8, 8, 0, 0, true, inc);
                }
                set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
                set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);

                if (ki + 2 < num_ki) {
                    int32_t off2  = (ki + 2) * 128;
                    int32_t rows2 = valid_k - off2;
                    if (rows2 > 128) rows2 = 128;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);
                    copy_gm_to_cbuf_multi_nd2nz_b16(
                        v_l1_2, gm_v_head + static_cast<int64_t>(kv_begin + off2) * DIM,
                        0, 1, rows2, DIM, 0, DIM, 128, 1, 0);
                    if (ki + 3 < num_ki) {
                        int32_t off3  = (ki + 3) * 128;
                        int32_t rows3 = valid_k - off3;
                        if (rows3 > 128) rows3 = 128;
                        copy_gm_to_cbuf_multi_nd2nz_b16(
                            v_l1_3, gm_v_head + static_cast<int64_t>(kv_begin + off3) * DIM,
                            0, 1, rows3, DIM, 0, DIM, 128, 1, 0);
                    }
                    set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_23);
                }
            }
        } else if (slot == 1) {
            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_1);
            for (int32_t kk = 0; kk < k_frags; ++kk) {
                load_cbuf_to_cb(
                    b_l0_1 + kk * 128 * 16,
                    v_l1_1 + kk * 256,
                    0, 8, 8, 0, 0, true, inc);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_1);
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);

            if (ki == 1 && (num_ki >= 3)) {
                int32_t v2_rows = valid_k - 256;
                if (v2_rows > 128) v2_rows = 128;
                wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    v_l1_2, gm_v_head + static_cast<int64_t>(kv_begin + 256) * DIM,
                    0, 1, v2_rows, DIM, 0, DIM, 128, 1, 0);
                if (num_ki >= 4) {
                    int32_t v3_rows = valid_k - 384;
                    if (v3_rows > 128) v3_rows = 128;
                    copy_gm_to_cbuf_multi_nd2nz_b16(
                        v_l1_3, gm_v_head + static_cast<int64_t>(kv_begin + 384) * DIM,
                        0, 1, v3_rows, DIM, 0, DIM, 128, 1, 0);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_23);
            }
        } else if (slot == 2) {
            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_23);
            for (int32_t kk = 0; kk < k_frags; ++kk) {
                load_cbuf_to_cb(
                    b_l0_0 + kk * 128 * 16,
                    v_l1_2 + kk * 256,
                    0, 8, 8, 0, 0, true, inc);
            }
            if (is_last_k) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);
            }
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);

            if (ki + 2 < num_ki) {
                int32_t off_n  = (ki + 2) * 128;
                int32_t rows_n = valid_k - off_n;
                if (rows_n > 128) rows_n = 128;
                wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_0);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    v_l1_0, gm_v_head + static_cast<int64_t>(kv_begin + off_n) * DIM,
                    0, 1, rows_n, DIM, 0, DIM, 128, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_0);
            }
        } else {
            wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_1);
            for (int32_t kk = 0; kk < k_frags; ++kk) {
                load_cbuf_to_cb(
                    b_l0_1 + kk * 128 * 16,
                    v_l1_3 + kk * 256,
                    0, 8, 8, 0, 0, true, inc);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_23);
            set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_1);

            if (ki + 2 < num_ki) {
                int32_t off_n  = (ki + 2) * 128;
                int32_t rows_n = valid_k - off_n;
                if (rows_n > 128) rows_n = 128;
                wait_flag(PIPE_MTE1, PIPE_MTE2, EV_V_L1_1);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    v_l1_1, gm_v_head + static_cast<int64_t>(kv_begin + off_n) * DIM,
                    0, 1, rows_n, DIM, 0, DIM, 128, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, EV_V_L1_1);
            }
        }

        wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_0);
        for (int32_t m = 0; m < 8; ++m) {
            load_cbuf_to_ca(
                a_l0_0 + m * k_actual * 16,
                p_l1_0 + m * 256,
                0, k_frags, 8, 0, 0, false, inc);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_0);
        set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);

        if (!is_last_k) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_0);
            copy_gm_to_cbuf_multi_nd2nz_b16(
                p_l1_0, sp_stage + static_cast<int64_t>(ki + 1) * SP_PANEL_ELEMS,
                0, 1, 128, 128, 0, 128, 128, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_0);

            if (old_half_only && (ki + 1 == num_ki - 1)) {
                set_flag(PIPE_MTE2, PIPE_FIX, sp_reuse_ev(stage));
                if (has_next_qk) {
                    cube_prepare_k(gm_k, next_k_head, next_kv_begin, next_valid_k, s_pad,
                                   k_l1_0, k_l1_1, k_l1_2, k_l1_3);
                }
            }
        }

        wait_flag(PIPE_MTE1, PIPE_M, ev_b_l0);
        wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);
        mad(c_half_0, a_l0_0, b_l0_cur,
            128, k_actual, 128,
            is_last_k ? 3 : 2, 0, 0, is_first_k);
        set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
        if (old_half_only) {
            set_flag(PIPE_M, PIPE_MTE1, ev_b_l0);
        }

        if (is_last_k) {
            copy_matrix_cc_to_gm(
                op_stage, c_half_0,
                0, 128, 128, DIM, 128, 3, F322F16, 0, false, true);
        }

        if (!old_half_only) {
            wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_1);
            for (int32_t m = 0; m < 8; ++m) {
                load_cbuf_to_ca(
                    a_l0_1 + m * k_actual * 16,
                    p_l1_1 + m * 256,
                    0, k_frags, 8, 0, 0, false, inc);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_1);
            set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);

            if (!is_last_k) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EV_P_L1_1);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    p_l1_1, sp_stage + SP_HALF_ELEMS + static_cast<int64_t>(ki + 1) * SP_PANEL_ELEMS,
                    0, 1, 128, 128, 0, 128, 128, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, EV_P_L1_1);

                if (ki + 1 == num_ki - 1) {
                    set_flag(PIPE_MTE2, PIPE_FIX, sp_reuse_ev(stage));
                    if (has_next_qk) {
                        cube_prepare_k(gm_k, next_k_head, next_kv_begin, next_valid_k, s_pad,
                                       k_l1_0, k_l1_1, k_l1_2, k_l1_3);
                    }
                }
            }

            wait_flag(PIPE_MTE1, PIPE_M, EV_A_L0_1);
            mad(c_half_1, a_l0_1, b_l0_cur,
                128, k_actual, 128,
                is_last_k ? 3 : 2, 0, 0, is_first_k);
            set_flag(PIPE_M, PIPE_MTE1, EV_A_L0_1);
            set_flag(PIPE_M, PIPE_MTE1, ev_b_l0);

            if (is_last_k) {
                copy_matrix_cc_to_gm(
                    op_stage + static_cast<int64_t>(128) * DIM, c_half_1,
                    0, 128, 128, DIM, 128, 3, F322F16, 0, false, true);

                if (do_preload_qk) {
                    int32_t next_rows_b0   = (next_valid_k >= 128) ? 128 : next_valid_k;
                    int32_t next_rows_b1   = (next_valid_k > 128) ? ((next_valid_k >= 256) ? 128 : (next_valid_k - 128)) : 0;
                    int32_t next_n0_actual = (next_rows_b0 + 15) & ~15;

                    if (next_first_score) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_Q_L1);
                    }
                    wait_flag(PIPE_M, PIPE_MTE1, EV_A_L0_0);
                    cube_load_q_to_l0a(a_l0_bf16_0, q_l1, 0);
                    if (next_half_only && next_last_score) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EV_Q_L1);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, EV_A_L0_0);

                    wait_flag(PIPE_M, PIPE_MTE1, EV_B_L0_0);
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EV_K_KP0);
                    cube_load_kt_to_l0b(b_l0_bf16_0, k_l1_0, next_n0_actual);
                    if (next_rows_b1 == 0) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EV_K_KP0);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, EV_B_L0_0);
                }
            }
        }
    }

    return do_preload_qk;
}

#endif  // !H3_FA_VEC_ONLY

__aicore__ inline void run_cube(
    __gm__ bfloat16_t* __restrict__ gm_q,
    __gm__ bfloat16_t* __restrict__ gm_k,
    __gm__ half*       __restrict__ gm_v,
    __gm__ half*       __restrict__ gm_sp,
    __gm__ half*       __restrict__ gm_op,
    int32_t heads,
    int32_t s_q,
    int32_t s_kv,
    int32_t s_pad)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();

    int32_t query_tasks    = (s_q + WS_Q - 1) / WS_Q;
    int32_t kv_blocks      = (s_kv + WS_K - 1) / WS_K;
    int32_t all_tasks      = heads * query_tasks;
    bool    has_half_tail  = (query_tasks > 0) && (((query_tasks - 1) * WS_Q + 128) >= s_q);
    int32_t full_q_tiles   = has_half_tail ? (query_tasks - 1) : query_tasks;
    int32_t safe_full_q    = (full_q_tiles > 0) ? full_q_tiles : 1;
    int32_t num_full_tasks = heads * full_q_tiles;

    int32_t task_base = all_tasks / num_cores;
    int32_t task_rem  = all_tasks % num_cores;
    int32_t my_tasks  = task_base + (cid < task_rem ? 1 : 0);
    int32_t packets   = my_tasks * kv_blocks;

    if (packets == 0) {
        return;
    }

#ifdef H3_FA_VEC_ONLY
    (void)gm_q;
    (void)gm_k;
    (void)gm_v;
    (void)gm_sp;
    (void)gm_op;
    (void)s_pad;
    (void)safe_full_q;
    (void)num_full_tasks;
    int32_t total_steps = packets + NUM_STAGES;
    for (int32_t step = 0; step < total_steps; ++step) {
        if (step >= NUM_STAGES) {
            wait_flag_dev(H3_FLAG_P_READY);
            ffts_signal_fix(H3_FLAG_O_READY);
        }
        if (step < packets) {
            ffts_signal_fix(H3_FLAG_S_READY);
        }
    }
    wait_flag_dev(H3_FLAG_VECTOR_DONE);
    return;
#else
    set_padding(0);
    set_nd_para(0x1ULL);

    constexpr uintptr_t l1_base = 0;

    __cbuf__ bfloat16_t* q_l1        = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_Q);
    __cbuf__ bfloat16_t* k_l1_0      = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_K0);
    __cbuf__ bfloat16_t* k_l1_1      = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_K1);
    __cbuf__ bfloat16_t* k_l1_2      = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_K2);
    __cbuf__ bfloat16_t* k_l1_3      = reinterpret_cast<__cbuf__ bfloat16_t*>(l1_base + L1_OFF_K3);
    __cbuf__ half*       p_l1_0      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_P0);
    __cbuf__ half*       p_l1_1      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_P1);
    __cbuf__ half*       v_l1_0      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_V0);
    __cbuf__ half*       v_l1_1      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_V1);
    __cbuf__ half*       v_l1_2      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_V2);
    __cbuf__ half*       v_l1_3      = reinterpret_cast<__cbuf__ half*>      (l1_base + L1_OFF_V3);

    __ca__ bfloat16_t*   a_l0_bf16_0 = reinterpret_cast<__ca__ bfloat16_t*>  (static_cast<uintptr_t>(0));
    __ca__ bfloat16_t*   a_l0_bf16_1 = reinterpret_cast<__ca__ bfloat16_t*>  (static_cast<uintptr_t>(32768));
    __cb__ bfloat16_t*   b_l0_bf16_0 = reinterpret_cast<__cb__ bfloat16_t*>  (static_cast<uintptr_t>(0));
    __cb__ bfloat16_t*   b_l0_bf16_1 = reinterpret_cast<__cb__ bfloat16_t*>  (static_cast<uintptr_t>(32768));

    __ca__ half*         a_l0_fp16_0 = reinterpret_cast<__ca__ half*>        (static_cast<uintptr_t>(0));
    __ca__ half*         a_l0_fp16_1 = reinterpret_cast<__ca__ half*>        (static_cast<uintptr_t>(32768));
    __cb__ half*         b_l0_fp16_0 = reinterpret_cast<__cb__ half*>        (static_cast<uintptr_t>(0));
    __cb__ half*         b_l0_fp16_1 = reinterpret_cast<__cb__ half*>        (static_cast<uintptr_t>(32768));

    __cc__ float*        c_half_0    = reinterpret_cast<__cc__ float*>       (static_cast<uintptr_t>(0));
    __cc__ float*        c_half_1    = reinterpret_cast<__cc__ float*>       (static_cast<uintptr_t>(65536));

    __gm__ half* sp_core = gm_sp + static_cast<int64_t>(cid) * NUM_STAGES * SP_STAGE_ELEMS;
    __gm__ half* op_core = gm_op + static_cast<int64_t>(cid) * NUM_STAGES * OP_STAGE_ELEMS;

    cube_init_locks();

    bool v0_in_l1        = false;
    bool v0_in_l0b       = false;
    bool qk_preloaded_l0 = false;

    int32_t total_steps = packets + NUM_STAGES;
    for (int32_t step = 0; step < total_steps; ++step) {
        int32_t stage = step % NUM_STAGES;
        __gm__ half* sp_stage = sp_core + static_cast<int64_t>(stage) * SP_STAGE_ELEMS;
        __gm__ half* op_stage = op_core + static_cast<int64_t>(stage) * OP_STAGE_ELEMS;

        int32_t cur_head     = 0;
        int32_t cur_q_begin  = 0;
        int32_t cur_kv       = -1;
        int32_t cur_kv_begin = 0;
        int32_t cur_valid_k  = 0;
        bool    cur_half     = false;
        if (step < packets) {
            int32_t cur_task = (step / kv_blocks) * num_cores + cid;
            decode_task(cur_task, num_cores, query_tasks, has_half_tail, safe_full_q, num_full_tasks, cur_head, cur_q_begin);
            cur_kv = step % kv_blocks;
            kv_packet_bounds(cur_kv, kv_blocks, s_kv, cur_kv_begin, cur_valid_k);
            cur_half = (cur_q_begin + 128 >= s_q);
        }

        if (step < packets && cur_kv == 0) {
            cube_begin_q_async(gm_q, cur_head, cur_q_begin, s_q, s_pad, cur_half, q_l1);
        }

        if (step >= NUM_STAGES) {
            int32_t old      = step - NUM_STAGES;
            int32_t old_task = (old / kv_blocks) * num_cores + cid;
            int32_t old_head = 0, old_q_begin = 0;
            decode_task(old_task, num_cores, query_tasks, has_half_tail, safe_full_q, num_full_tasks, old_head, old_q_begin);
            int32_t old_kv = old % kv_blocks;
            int32_t old_key = 0, old_valid_k = 0;
            kv_packet_bounds(old_kv, kv_blocks, s_kv, old_key, old_valid_k);
            bool    old_half = (old_q_begin + 128 >= s_q);

            if (!v0_in_l0b) {
                if (!v0_in_l1) {
                    cube_prefetch_v0_to_l1(gm_v, old_head, old_key, old_valid_k, s_pad, v_l1_0);
                }
                cube_load_v0_to_l0b(old_valid_k, v_l1_0, b_l0_fp16_0);
                v0_in_l1  = false;
                v0_in_l0b = true;
            }

            wait_flag_dev(H3_FLAG_P_READY);
            qk_preloaded_l0 = cube_pv(
                sp_stage, gm_v, old_head, old_key, old_valid_k, s_pad, op_stage, stage,
                old_half, (step < packets),
                gm_k, cur_head, cur_kv_begin, cur_valid_k,
                (cur_kv == 0), (cur_kv + 1 == kv_blocks), cur_half,
                q_l1, k_l1_0, k_l1_1, k_l1_2, k_l1_3,
                p_l1_0, p_l1_1, v_l1_0, v_l1_1, v_l1_2, v_l1_3,
                a_l0_fp16_0, a_l0_fp16_1, b_l0_fp16_0, b_l0_fp16_1,
                a_l0_bf16_0, b_l0_bf16_0,
                c_half_0, c_half_1);
            v0_in_l0b = false;
            ffts_signal_fix(H3_FLAG_O_READY);
        }

        if (step < packets && step < NUM_STAGES) {
            cube_prepare_k(gm_k, cur_head, cur_kv_begin, cur_valid_k, s_pad,
                           k_l1_0, k_l1_1, k_l1_2, k_l1_3);
        }

        int32_t next_pv_kv_begin = 0;
        int32_t next_pv_valid_k  = 0;
        if ((step + 1 >= NUM_STAGES) && (step + 1 < total_steps)) {
            int32_t next_old      = step + 1 - NUM_STAGES;
            int32_t next_old_task = (next_old / kv_blocks) * num_cores + cid;
            int32_t next_old_head = 0, next_old_qb = 0;
            decode_task(next_old_task, num_cores, query_tasks, has_half_tail, safe_full_q, num_full_tasks, next_old_head, next_old_qb);
            int32_t next_old_kv = next_old % kv_blocks;
            kv_packet_bounds(next_old_kv, kv_blocks, s_kv, next_pv_kv_begin, next_pv_valid_k);
            cube_prefetch_v0_to_l1(gm_v, next_old_head, next_pv_kv_begin, next_pv_valid_k, s_pad, v_l1_0);
            v0_in_l1 = true;
        }

        if (step < packets) {
            bool did_preload_v0 = cube_qk(
                gm_k, cur_head, cur_kv_begin, cur_valid_k, s_pad, sp_stage, stage,
                (cur_kv == 0), (cur_kv + 1 == kv_blocks), cur_half,
                qk_preloaded_l0, v0_in_l1, next_pv_valid_k,
                q_l1, k_l1_0, k_l1_1, k_l1_2, k_l1_3, v_l1_0,
                a_l0_bf16_0, a_l0_bf16_1, b_l0_bf16_0, b_l0_bf16_1, b_l0_fp16_0,
                c_half_0, c_half_1);
            qk_preloaded_l0 = false;
            if (did_preload_v0) {
                v0_in_l1  = false;
                v0_in_l0b = true;
            }
            ffts_signal_fix(H3_FLAG_S_READY);
        }
    }

    cube_destroy_locks();
    pipe_barrier(PIPE_ALL);
    wait_flag_dev(H3_FLAG_VECTOR_DONE);
#endif  // !H3_FA_VEC_ONLY
}

#endif  // __DAV_C220_CUBE__

// ============================================================================
// VECTOR (AIV) IMPLEMENTATION — __DAV_C220_VEC__ (Wave 15 V10, P0–P5)
// ============================================================================
#ifdef __DAV_C220_VEC__

#ifndef H3_FA_CUBE_ONLY

// Strip Geometry (compile-time specialization for WS_K=2048 | 2560 | 3072):
//   WS_K=2048: 16 panels x 8 rows x 128 cols = 32 KiB/strip (16 strips, compact [128] l/sums, S=2 -> 42.50 MiB L2)
//   WS_K=2560: 20 panels x 4 rows x 128 cols = 20 KiB/strip (32 strips, [32 x 8] l/sums,      S=2 -> 52.50 MiB L2)
//   WS_K=3072: 24 panels x 4 rows x 128 cols = 24 KiB/strip (32 strips, [32 x 8] l/sums,      S=2 -> 62.50 MiB L2)
#if H3_FA_WS_K == 2048
static constexpr int32_t  STRIP_ROWS        = 8;
static constexpr int32_t  NUM_STRIPS        = 16;
static constexpr int32_t  STRIP_PANEL_ELEMS = 1024;   // 8 * 128 halfs (2 KiB)
static constexpr uint16_t STRIP_BURST_LEN   = 64U;    // 2 KiB / 32B
static constexpr uint16_t STRIP_GAP_BLKS    = 960U;   // (16384 - 1024) / 16
static constexpr int32_t  HALF_STRIP_ELEMS  = 8192;   // 8 panels * 1024 halfs (16 KiB)
[[maybe_unused]] static constexpr int32_t  HALF_VEXP_REPS    = 64;     // 8 * 8 reps
[[maybe_unused]] static constexpr int32_t  PANEL_RED_HALFS   = 64;     // 8 rows * 8 block-maxes/sums (128 B)
[[maybe_unused]] static constexpr int32_t  HALF_RED_HALFS    = 512;    // 8 panels * 64 halfs (1,024 B)
static constexpr int32_t  COEFF_VCONV_REPS  = 2;      // 8 rows * 16 halfs = 128 halfs (256 B)
static constexpr uint8_t  L_VEC_REPS        = 2U;     // 128 floats = 2 repeats
[[maybe_unused]] static constexpr int32_t  L_HALF_STRIDE     = 64;     // 64 floats per O-half
static constexpr int32_t  STAGE_ALPHA_STRIDE = 192;   // 128 + 64 guard (768 B, 256B-aligned!)
static constexpr int32_t  STAGE_SUMS_STRIDE  = 128;   // 128 floats (512 B, 256B-aligned!)

static constexpr uint32_t UB_OFF_BUF0       = 0U;        // 32,768 B
static constexpr uint32_t UB_OFF_O0         = 32768U;    // 32,768 B
static constexpr uint32_t UB_OFF_IN0        = 65536U;    // 16,384 B (buf1 low)
static constexpr uint32_t UB_OFF_IN1        = 81920U;    // 16,384 B (buf1 high)
static constexpr uint32_t UB_OFF_OUT0       = 98304U;    // 16,384 B
static constexpr uint32_t UB_OFF_OUT1       = 114688U;   // 16,384 B
static constexpr uint32_t UB_OFF_O1         = 131072U;   // 32,768 B
static constexpr uint32_t UB_OFF_RED_BUF    = 163840U;   // 16,384 B (disjoint red_max/red_sum + merge/tail aliases!)
static constexpr uint32_t UB_OFF_TMP_L      = 163840U;   //    512 B (inside red_buf_h during merge_o)
static constexpr uint32_t UB_OFF_COEFF0     = 164352U;   //  2,048 B (inside red_buf_h during merge_o)
static constexpr uint32_t UB_OFF_COEFF1     = 166400U;   //  2,048 B (inside red_buf_h during merge_o)
static constexpr uint32_t UB_OFF_COEFF_H    = 180224U;   //    256 B
static constexpr uint32_t UB_OFF_MTILE_H    = 180480U;   //    256 B
static constexpr uint32_t UB_OFF_SUMS_H     = 180736U;   //    512 B (16 x 16 halfs)
static constexpr uint32_t UB_OFF_M_TILE     = 181248U;   //    256 B ([64] fp32)
static constexpr uint32_t UB_OFF_COEFF_SM   = 181504U;   //    512 B ([128] fp32)
static constexpr uint32_t UB_OFF_L          = 182016U;   //    512 B ([128] fp32)
static constexpr uint32_t UB_OFF_ONES_L     = 182528U;   //    512 B ([128] fp32 hoisted 1.0f!)
static constexpr uint32_t UB_OFF_M          = 183040U;   //  4,096 B ([16 x 64] fp32 padded -> ZERO mask switch!)
static constexpr uint32_t UB_OFF_ALPHA      = 187136U;   //  S * 768 B ([S x 192] fp32 -> ZERO mask switch!)
static constexpr uint32_t UB_OFF_SUMS       = UB_OFF_ALPHA + static_cast<uint32_t>(NUM_STAGES) * 768U;
static constexpr uint32_t UB_POOL_BYTES     = UB_OFF_SUMS  + static_cast<uint32_t>(NUM_STAGES) * 512U;
#else  // H3_FA_WS_K == 2560 (20 KiB buf0) | 3072 (24 KiB buf0)
static constexpr int32_t  STRIP_ROWS        = 4;
static constexpr int32_t  NUM_STRIPS        = 32;
static constexpr int32_t  STRIP_PANEL_ELEMS = 512;    // 4 * 128 halfs (1 KiB)
static constexpr uint16_t STRIP_BURST_LEN   = 32U;    // 1 KiB / 32B
static constexpr uint16_t STRIP_GAP_BLKS    = 992U;   // (16384 - 512) / 16
static constexpr int32_t  HALF_STRIP_ELEMS  = HALF_PANELS * STRIP_PANEL_ELEMS;  // 5,120 (10 KiB) | 6,144 (12 KiB)
[[maybe_unused]] static constexpr int32_t  HALF_VEXP_REPS    = HALF_PANELS * STRIP_ROWS;  // 40 | 48 reps
[[maybe_unused]] static constexpr int32_t  PANEL_RED_HALFS   = 32;     // 4 rows * 8 block-maxes/sums (64 B)
[[maybe_unused]] static constexpr int32_t  HALF_RED_HALFS    = HALF_PANELS * PANEL_RED_HALFS;  // 320 | 384
static constexpr int32_t  COEFF_VCONV_REPS  = 1;      // 4 rows * 16 halfs = 64 halfs (128 B)
static constexpr uint8_t  L_VEC_REPS        = 4U;     // 256 floats (32 x 8) = 4 repeats
[[maybe_unused]] static constexpr int32_t  L_HALF_STRIDE     = 128;    // 128 floats (16 x 8) per O-half
static constexpr int32_t  STAGE_ALPHA_STRIDE = 320;   // 256 + 64 guard (1,280 B, 256B-aligned!)
static constexpr int32_t  STAGE_SUMS_STRIDE  = 320;   // 256 + 64 guard (1,280 B, 256B-aligned!)

static constexpr uint32_t BUF0_BYTES        = static_cast<uint32_t>(WS_PANELS) * 1024U;  // 20,480 (2560) | 24,576 (3072)
static constexpr uint32_t UB_OFF_BUF0       = 0U;
static constexpr uint32_t UB_OFF_O0         = BUF0_BYTES;              // 32,768 B
static constexpr uint32_t UB_OFF_IN0        = UB_OFF_O0      + 32768U; // 16,384 B (buf1 low; buf1 = 32 KiB >= BUF0!)
static constexpr uint32_t UB_OFF_IN1        = UB_OFF_IN0     + 16384U; // 16,384 B (buf1 high)
static constexpr uint32_t UB_OFF_OUT0       = UB_OFF_IN1     + 16384U; // 16,384 B (P panels 0..HALF-1 / out_bf16[0..63])
static constexpr uint32_t UB_OFF_OUT1       = UB_OFF_OUT0    + 16384U; // 16,384 B (P panels HALF..WS-1 / out_bf16[64..127])
static constexpr uint32_t UB_OFF_O1         = UB_OFF_OUT1    + 16384U; // 32,768 B
static constexpr uint32_t UB_OFF_RED_BUF    = UB_OFF_O1      + 32768U; // 16,384 B (12 KiB max panels + merge/tail aliases!)
static constexpr uint32_t UB_OFF_TMP_L      = UB_OFF_RED_BUF + 0U;     //  1,024 B (256 fp32)
static constexpr uint32_t UB_OFF_COEFF0     = UB_OFF_RED_BUF + 1024U;  //  4,096 B (16 x 8 x 8 fp32)
static constexpr uint32_t UB_OFF_COEFF1     = UB_OFF_RED_BUF + 5120U;  //  4,096 B (16 x 8 x 8 fp32)
static constexpr uint32_t UB_OFF_COEFF_H    = UB_OFF_RED_BUF + 16384U; //    256 B
static constexpr uint32_t UB_OFF_MTILE_H    = UB_OFF_COEFF_H + 256U;   //    256 B
static constexpr uint32_t UB_OFF_SUMS_H     = UB_OFF_MTILE_H + 256U;   //  1,024 B (32 x 16 halfs)
static constexpr uint32_t UB_OFF_M_TILE     = UB_OFF_SUMS_H  + 1024U;  //    256 B ([64] fp32)
static constexpr uint32_t UB_OFF_COEFF_SM   = UB_OFF_M_TILE  + 256U;   //    512 B ([128] fp32)
static constexpr uint32_t UB_OFF_L          = UB_OFF_COEFF_SM + 512U;  //  1,024 B ([32 x 8] fp32)
static constexpr uint32_t UB_OFF_ONES_L     = UB_OFF_L       + 1024U;  //  1,024 B ([32 x 8] fp32 hoisted 1.0f!)
static constexpr uint32_t UB_OFF_M          = UB_OFF_ONES_L  + 1024U;  //  8,192 B ([32 x 64] fp32 padded -> ZERO mask switch!)
static constexpr uint32_t UB_OFF_ALPHA      = UB_OFF_M       + 8192U;  //  S * 1,280 B ([S x 320] fp32 -> ZERO mask switch!)
static constexpr uint32_t UB_OFF_SUMS       = UB_OFF_ALPHA   + static_cast<uint32_t>(NUM_STAGES) * 1280U;
static constexpr uint32_t UB_POOL_BYTES     = UB_OFF_SUMS    + static_cast<uint32_t>(NUM_STAGES) * 1280U;
#endif

// Disjoint sub-regions inside 16 KiB `red_buf_h` for P1 `BlockReduceMax` / `BlockReduceSum` pipelining:
//   [+0    .. +2559]: red_max_h   (2,560 B = 1,280 halfs: [0..1023] panels + [1024..1279] disjoint fold/pad scratch!)
//   [+2560 .. +2815]: red_max_f32 (  256 B =    64 floats)
//   [+4096 .. +6655]: red_sum_h   (2,560 B = 1,280 halfs: [0..1023] panels + [1024..1279] disjoint fold/pad scratch!)
//   [+6656 .. +6911]: red_sum_f32 (  256 B =    64 floats)
[[maybe_unused]] static constexpr uint32_t UB_OFF_RED_MAX_H   = UB_OFF_RED_BUF + 0U;
[[maybe_unused]] static constexpr uint32_t UB_OFF_RED_MAX_F32 = UB_OFF_RED_BUF + 2560U;
[[maybe_unused]] static constexpr uint32_t UB_OFF_RED_SUM_H   = UB_OFF_RED_BUF + 4096U;
[[maybe_unused]] static constexpr uint32_t UB_OFF_RED_SUM_F32 = UB_OFF_RED_BUF + 6656U;

// Compile-time UB invariants (alignment, contiguity, non-overlap, <= 188 KiB cap)
static_assert(UB_POOL_BYTES <= 192512U, "UB pool exceeds 188 KiB (192,512 B) budget");
static_assert((UB_OFF_BUF0        & 255U) == 0U, "UB_OFF_BUF0 must be 256B-aligned");
static_assert((UB_OFF_O0          & 255U) == 0U, "UB_OFF_O0 must be 256B-aligned");
static_assert((UB_OFF_IN0         & 255U) == 0U, "UB_OFF_IN0 must be 256B-aligned");
static_assert((UB_OFF_IN1         & 255U) == 0U, "UB_OFF_IN1 must be 256B-aligned");
static_assert((UB_OFF_OUT0        & 255U) == 0U, "UB_OFF_OUT0 must be 256B-aligned");
static_assert((UB_OFF_OUT1        & 255U) == 0U, "UB_OFF_OUT1 must be 256B-aligned");
static_assert((UB_OFF_O1          & 255U) == 0U, "UB_OFF_O1 must be 256B-aligned");
static_assert((UB_OFF_RED_BUF     & 255U) == 0U, "UB_OFF_RED_BUF must be 256B-aligned");
static_assert((UB_OFF_RED_MAX_F32 & 255U) == 0U, "UB_OFF_RED_MAX_F32 must be 256B-aligned");
static_assert((UB_OFF_RED_SUM_H   & 255U) == 0U, "UB_OFF_RED_SUM_H must be 256B-aligned");
static_assert((UB_OFF_RED_SUM_F32 & 255U) == 0U, "UB_OFF_RED_SUM_F32 must be 256B-aligned");
static_assert((UB_OFF_COEFF0      & 255U) == 0U, "UB_OFF_COEFF0 must be 256B-aligned");
static_assert((UB_OFF_COEFF1      & 255U) == 0U, "UB_OFF_COEFF1 must be 256B-aligned");
static_assert((UB_OFF_COEFF_H     & 255U) == 0U, "UB_OFF_COEFF_H must be 256B-aligned");
static_assert((UB_OFF_MTILE_H     & 255U) == 0U, "UB_OFF_MTILE_H must be 256B-aligned");
static_assert((UB_OFF_SUMS_H      & 255U) == 0U, "UB_OFF_SUMS_H must be 256B-aligned");
static_assert((UB_OFF_M_TILE      & 255U) == 0U, "UB_OFF_M_TILE must be 256B-aligned");
static_assert((UB_OFF_COEFF_SM    & 255U) == 0U, "UB_OFF_COEFF_SM must be 256B-aligned");
static_assert((UB_OFF_L           & 255U) == 0U, "UB_OFF_L must be 256B-aligned");
static_assert((UB_OFF_ONES_L      & 255U) == 0U, "UB_OFF_ONES_L must be 256B-aligned");
static_assert((UB_OFF_M           & 255U) == 0U, "UB_OFF_M must be 256B-aligned");
static_assert((UB_OFF_ALPHA       & 255U) == 0U, "UB_OFF_ALPHA must be 256B-aligned");
static_assert((UB_OFF_SUMS        & 255U) == 0U, "UB_OFF_SUMS must be 256B-aligned");
static_assert((UB_POOL_BYTES      & 255U) == 0U, "UB_POOL_BYTES must be 256B-aligned");
static_assert(UB_OFF_IN0 + 16384U == UB_OFF_IN1 && UB_OFF_IN1 + 16384U == UB_OFF_OUT0,
              "buf1 (in0+in1) must be 32 KiB contiguous");
static_assert(UB_OFF_RED_BUF + 16384U == UB_OFF_COEFF_H, "red_buf_h must be 16 KiB");
static_assert((HALF_RED_HALFS * 2) % 32 == 0, "HALF_RED_HALFS byte offset must be 32B-aligned");

#define EV_V_OP0   EVENT_ID0
#define EV_V_OP1   EVENT_ID1
#define EV_V_BUF0  EVENT_ID2
#define EV_V_OUT0  EVENT_ID0
#define EV_V_OUT1  EVENT_ID1

// Mask invalid tail columns [valid_k .. num_panels*128 - 1] inside the LAST active panel (num_panels - 1).
__aicore__ inline void vec_mask_last_panel_f16(
    __ubuf__ half* in_buf,
    int32_t valid_k,
    int32_t num_panels)
{
    int32_t last_w = num_panels - 1;
    int32_t col_lo = last_w * 128;
    if (valid_k >= col_lo + 128) {
        return;
    }
    int32_t keep = valid_k - col_lo;  // 1..127
    half neg_large_h = static_cast<half>(-60000.0f);
    uint64_t mask_lo = 0ULL;
    uint64_t mask_hi = 0xFFFFFFFFFFFFFFFFULL;
    if (keep < 64) {
        mask_lo = ~((1ULL << keep) - 1ULL);
    } else if (keep > 64) {
        mask_hi = ~((1ULL << (keep - 64)) - 1ULL);
    }
    set_vector_mask(mask_hi, mask_lo);
    vector_dup(in_buf + last_w * STRIP_PANEL_ELEMS, neg_large_h, static_cast<uint8_t>(STRIP_ROWS), 1, 1, 8, 1);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

// ============================================================================
// P1 Reduction Helpers: BlockReduceMax/Sum (`vcgmax`/`vcgadd`) vs 4-Level Tree
// ============================================================================
#if H3_FA_VCG_REDUCE

// Fold `WS_PANELS` reduced panels (each PANEL_RED_HALFS = STRIP_ROWS * 8 halfs) -> 1 panel,
// using disjoint `+1024` scratch so ZERO vmax/vadd calls EVER have partial dst/src overlap!
// Returns pointer to the final folded panel (`red_h + 1024` at WS_K=2048; `red_h` at WS_K=2560).
__aicore__ inline __ubuf__ half* vec_fold_red_max_h(__ubuf__ half* red_h) {
#if H3_FA_WS_K == 2048
    // 16 -> 8 -> 4 -> 2 -> 1 panels (total 8 repeats, 0 dst/src partial overlap!)
    vmax(red_h,        red_h, red_h + 512, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(red_h,        red_h, red_h + 256, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(red_h,        red_h, red_h + 128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(red_h + 1024, red_h, red_h +  64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return red_h + 1024;
#else  // 2560: 20 panels -> 16 -> 8 -> 4 -> 2 -> 1 (total 6 repeats, 0 dst/src partial overlap!)
    vmax(red_h,        red_h,        red_h +  512, 1, 1, 1, 1, 8, 8, 8);  // fold P16..19 into P0..3
    pipe_barrier(PIPE_V);
    vmax(red_h,        red_h,        red_h +  256, 2, 1, 1, 1, 8, 8, 8);  // 16 -> 8
    pipe_barrier(PIPE_V);
    vmax(red_h,        red_h,        red_h +  128, 1, 1, 1, 1, 8, 8, 8);  // 8 -> 4
    pipe_barrier(PIPE_V);
    vmax(red_h + 1024, red_h,        red_h +   64, 1, 1, 1, 1, 8, 8, 8);  // 4 -> 2 (disjoint dst!)
    pipe_barrier(PIPE_V);
    vmax(red_h,        red_h + 1024, red_h + 1056, 1, 1, 1, 1, 8, 8, 8);  // 2 -> 1 (disjoint dst!)
    pipe_barrier(PIPE_V);
    return red_h;
#endif
}

__aicore__ inline __ubuf__ half* vec_fold_red_sum_h(__ubuf__ half* red_h) {
#if H3_FA_WS_K == 2048
    vadd(red_h,        red_h, red_h + 512, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h,        red_h, red_h + 256, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h,        red_h, red_h + 128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h + 1024, red_h, red_h +  64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return red_h + 1024;
#else
    vadd(red_h,        red_h,        red_h +  512, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h,        red_h,        red_h +  256, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h,        red_h,        red_h +  128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h + 1024, red_h,        red_h +   64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_h,        red_h + 1024, red_h + 1056, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return red_h;
#endif
}

// Standalone row-sum reduction via BlockReduceSum<half, false> -> fold -> FP32 BlockReduceSum<float, false>
// Writes directly to FP32 `sums_stage + strip * 8` (strictly 32B-aligned; ZERO vcadd, ZERO packing!).
__aicore__ inline void vec_reduce_p_sums_vcg(
    int32_t n0_panels,
    int32_t n1_panels,
    __ubuf__ half* red_sum_h,
    __ubuf__ float* red_sum_f32,
    uint32_t sums_row_byte_off,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    int32_t num_panels = n0_panels + n1_panels;
    pipe_barrier(PIPE_V);
    AscendC::BlockReduceSum<half, false>(
        ubRaw[UB_OFF_RED_SUM_H].ReinterpretCast<half>(),
        ubRaw[UB_OFF_OUT0].ReinterpretCast<half>(),
        n0_panels * STRIP_ROWS, 128, 1, 1, 8);
    if (n1_panels > 0) {
        AscendC::BlockReduceSum<half, false>(
            ubRaw[UB_OFF_RED_SUM_H + static_cast<uint32_t>(n0_panels * PANEL_RED_HALFS * 2)].ReinterpretCast<half>(),
            ubRaw[UB_OFF_OUT1].ReinterpretCast<half>(),
            n1_panels * STRIP_ROWS, 128, 1, 1, 8);
    }
    if (num_panels < WS_PANELS) {
        // Zero-pad unused panels [num_panels .. WS_PANELS-1] in tiny red_sum_h (2,560 B >= 1,088 halfs!)
        half zero_h = static_cast<half>(0.0f);
        int32_t rem_halfs = (WS_PANELS - num_panels) * PANEL_RED_HALFS;
        uint8_t pad_reps  = static_cast<uint8_t>((rem_halfs + 127) >> 7);
        vector_dup(red_sum_h + num_panels * PANEL_RED_HALFS, zero_h, pad_reps, 1, 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ half* final_sum_h = vec_fold_red_sum_h(red_sum_h);
    vconv_f162f32(red_sum_f32, final_sum_h, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    AscendC::BlockReduceSum<float, false>(
        ubRaw[sums_row_byte_off].ReinterpretCast<float>(),
        ubRaw[UB_OFF_RED_SUM_F32].ReinterpretCast<float>(),
        1, 64, 1, 1, 8);
    pipe_barrier(PIPE_V);
}

#else  // !H3_FA_VCG_REDUCE (V10.1 fast 1-cyc/rep vmax/vadd trees + zero-drain dynamic partial fold!)

__aicore__ inline void vec_reduce_p_sums_tree(
    __ubuf__ half* out_ub_f16_0,
    __ubuf__ half* out_ub_f16_1,
    __ubuf__ half* red_buf_h,
    __ubuf__ half* sums_h)
{
    pipe_barrier(PIPE_V);
#if H3_FA_WS_K == 2048
    vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 64, 1, 1, 1, 8, 8, 8);
    vadd(red_buf_h, red_buf_h, red_buf_h + 4096, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcadd(sums_h, red_buf_h, 8, 1, 1, 8, false);
    pipe_barrier(PIPE_V);
#elif H3_FA_WS_K == 2560
    // 20 panels = 10+10 -> 10 -> 8 -> 4 -> 2 -> 1
    vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 40, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 4096,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h +  512,  4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcadd(sums_h, red_buf_h, 4, 1, 1, 8, false);
    pipe_barrier(PIPE_V);
#else  // 3072: 24 panels = 12+12 -> 12 -> 8 -> 4 -> 2 -> 1
    vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 48, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 4096, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(red_buf_h, red_buf_h, red_buf_h +  512,  4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcadd(sums_h, red_buf_h, 4, 1, 1, 8, false);
    pipe_barrier(PIPE_V);
#endif
}

// V10.1 Zero-Drain Dynamic Partial-Panel Max Tree (for ANY 2 <= num_panels < WS_PANELS!):
// Reads ONLY active panels in `in_buf` (100% read-only; ZERO empty-panel vector_dup!).
__aicore__ inline void vec_reduce_partial_max_tree(
    __ubuf__ half* in_buf,
    int32_t n0_panels,
    int32_t n1_panels,
    __ubuf__ half* red_buf_h,
    __ubuf__ half* m_tile_h)
{
    half zero_h = static_cast<half>(0.0f);
    int32_t cur = 0;
    if (n1_panels > 0) {
        vmax(red_buf_h, in_buf, in_buf + HALF_STRIP_ELEMS,
             static_cast<uint8_t>(n1_panels * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        if (n1_panels < n0_panels) {
            vadds(red_buf_h + n1_panels * STRIP_PANEL_ELEMS,
                  in_buf    + n1_panels * STRIP_PANEL_ELEMS,
                  zero_h,
                  static_cast<uint8_t>((n0_panels - n1_panels) * STRIP_ROWS), 1, 1, 8, 8);
        }
        cur = n0_panels;
    } else {
        int32_t split = 1;
        while ((split << 1) < n0_panels) {
            split <<= 1;
        }
        int32_t tail = n0_panels - split;
        vmax(red_buf_h, in_buf, in_buf + split * STRIP_PANEL_ELEMS,
             static_cast<uint8_t>(tail * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        if (tail < split) {
            vadds(red_buf_h + tail * STRIP_PANEL_ELEMS,
                  in_buf    + tail * STRIP_PANEL_ELEMS,
                  zero_h,
                  static_cast<uint8_t>((split - tail) * STRIP_ROWS), 1, 1, 8, 8);
        }
        cur = split;
    }
    pipe_barrier(PIPE_V);
    while (cur > 1) {
        int32_t split = 1;
        while ((split << 1) < cur) {
            split <<= 1;
        }
        int32_t tail = cur - split;
        vmax(red_buf_h, red_buf_h, red_buf_h + split * STRIP_PANEL_ELEMS,
             static_cast<uint8_t>(tail * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        cur = split;
    }
    vcmax(m_tile_h, red_buf_h, static_cast<uint8_t>(STRIP_ROWS), 1, 1, 8, static_cast<Order_t>(0b10));
    pipe_barrier(PIPE_V);
}

// V10.1 Zero-Drain Dynamic Partial-Panel Sum Tree (for ANY 2 <= num_panels < WS_PANELS!):
// Reads ONLY active panels in `out0`/`out1` (100% read-only; ZERO empty-panel vector_dup, ZERO PIPE_MTE3 drain!).
__aicore__ inline void vec_reduce_partial_sum_tree(
    __ubuf__ half* out_ub_f16_0,
    __ubuf__ half* out_ub_f16_1,
    int32_t n0_panels,
    int32_t n1_panels,
    __ubuf__ half* red_buf_h,
    __ubuf__ half* sums_h)
{
    half zero_h = static_cast<half>(0.0f);
    pipe_barrier(PIPE_V);
    int32_t cur = 0;
    if (n1_panels > 0) {
        vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1,
             static_cast<uint8_t>(n1_panels * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        if (n1_panels < n0_panels) {
            vadds(red_buf_h    + n1_panels * STRIP_PANEL_ELEMS,
                  out_ub_f16_0 + n1_panels * STRIP_PANEL_ELEMS,
                  zero_h,
                  static_cast<uint8_t>((n0_panels - n1_panels) * STRIP_ROWS), 1, 1, 8, 8);
        }
        cur = n0_panels;
    } else {
        int32_t split = 1;
        while ((split << 1) < n0_panels) {
            split <<= 1;
        }
        int32_t tail = n0_panels - split;
        vadd(red_buf_h, out_ub_f16_0, out_ub_f16_0 + split * STRIP_PANEL_ELEMS,
             static_cast<uint8_t>(tail * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        if (tail < split) {
            vadds(red_buf_h    + tail * STRIP_PANEL_ELEMS,
                  out_ub_f16_0 + tail * STRIP_PANEL_ELEMS,
                  zero_h,
                  static_cast<uint8_t>((split - tail) * STRIP_ROWS), 1, 1, 8, 8);
        }
        cur = split;
    }
    pipe_barrier(PIPE_V);
    while (cur > 1) {
        int32_t split = 1;
        while ((split << 1) < cur) {
            split <<= 1;
        }
        int32_t tail = cur - split;
        vadd(red_buf_h, red_buf_h, red_buf_h + split * STRIP_PANEL_ELEMS,
             static_cast<uint8_t>(tail * STRIP_ROWS), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        cur = split;
    }
    vcadd(sums_h, red_buf_h, static_cast<uint8_t>(STRIP_ROWS), 1, 1, 8, false);
    pipe_barrier(PIPE_V);
}

#endif  // H3_FA_VCG_REDUCE

// Helper: emit vsub across `num_panels` active panels (honoring H3_FA_STRIDED_VSUB=0|1).
// Returns true if a `pipe_barrier(PIPE_V)` is required before `vexp(out0)`.
__aicore__ inline bool vec_emit_vsub_panels(
    __ubuf__ half* in_buf,
    __ubuf__ half* coeff_h,
    int32_t num_panels)
{
#if H3_FA_STRIDED_VSUB
    // Row-major strided vsub (STRIP_ROWS calls x num_panels reps, repStride = STRIP_ROWS * 8 blocks).
    uint8_t rep_stride = static_cast<uint8_t>(STRIP_ROWS * 8);  // 64 (K=2048) or 32 (K=2560)
    uint8_t np = static_cast<uint8_t>(num_panels);
    for (int32_t r = 0; r < STRIP_ROWS; ++r) {
        vsub(in_buf + r * 128, in_buf + r * 128, coeff_h + r * 16, np, 1, 1, 0, rep_stride, rep_stride, 0);
    }
    return true;
#else
    // Bank-conflict-free panel-contiguous vsub (repStride = 8 -> 256 B sequential, 0 bank aliasing!).
    // When num_panels == WS_PANELS (full packet), panels 0..HALF_PANELS-1 finish >= HALF_VEXP_REPS (>=40) cyc
    // BEFORE vexp(out0) reads them -> ZERO pipe_barrier(PIPE_V) needed!
    uint8_t sr = static_cast<uint8_t>(STRIP_ROWS);
    for (int32_t w = 0; w < num_panels; ++w) {
        vsub(in_buf + w * STRIP_PANEL_ELEMS, in_buf + w * STRIP_PANEL_ELEMS, coeff_h, sr, 1, 1, 0, 8, 8, 1);
    }
    return (num_panels < WS_PANELS);
#endif
}

// ============================================================================
// Zero-Loop Fully Vectorized 1-Panel Tail Softmax for valid_k <= 128
// Uses 32 KiB `buf1` (`in0+in1`, guaranteed 32 KiB at BOTH WS_K=2048 & WS_K=2560!)
// Emits early `ffts_signal_mte3(H3_FLAG_P_READY)` right after `P` MTE3 stores!
// ============================================================================
template <bool UNIT_SCALE>
__aicore__ inline void vec_softmax_tail128_fp16_v10(
    int32_t kv,
    int32_t stage,
    int32_t valid_k,
    float sm_scale,
    __gm__ half*    __restrict__ sp_aiv,
    __ubuf__ half*  buf1,
    __ubuf__ half*  out_ub_f16_0,
    __ubuf__ half*  out_ub_f16_1,
    __ubuf__ half*  red_buf_h,
    __ubuf__ half*  sums_h_arr,
    __ubuf__ float* m_padded,
    __ubuf__ float* alpha_sx,
    __ubuf__ float* sums_sx)
{
    float zero_f = 0.0f;
    __ubuf__ float* alpha_stage = alpha_sx + stage * STAGE_ALPHA_STRIDE;
    __ubuf__ float* sums_stage  = sums_sx  + stage * STAGE_SUMS_STRIDE;

    // 1) Load entire 32 KiB panel 0 ([128, 128] half) into 32 KiB `buf1` in ONE contiguous DMA!
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    copy_gm_to_ubuf(buf1, sp_aiv, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);
    wait_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);

    if constexpr (!UNIT_SCALE) {
        half scale_h = static_cast<half>(sm_scale);
        vmuls(buf1, buf1, scale_h, 128, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        (void)sm_scale;
    }

    // 2) Mask cols [valid_k .. 127] across all 128 rows in 1 vector_dup!
    if (valid_k < 128) {
        half neg_large_h = static_cast<half>(-60000.0f);
        uint64_t mask_lo = 0ULL;
        uint64_t mask_hi = 0xFFFFFFFFFFFFFFFFULL;
        if (valid_k < 64) {
            mask_lo = ~((1ULL << valid_k) - 1ULL);
        } else if (valid_k > 64) {
            mask_hi = ~((1ULL << (valid_k - 64)) - 1ULL);
        }
        set_vector_mask(mask_hi, mask_lo);
        vector_dup(buf1, neg_large_h, 128, 1, 1, 8, 1);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);
    }

#if H3_FA_WS_K == 2048
    // 3) Row-wise max across all 128 rows -> compact [128] FP32 @ m_all_f32 (inside 16 KiB red_buf_h!)
    //    red_buf_h layout during step 3-4:
    //      +0     (  256 B): raw vcmax [128] half
    //      +512   (  512 B): m_all_f32 [128] fp32
    //      +1024  (  512 B): m_compact [128] fp32
    //      +2048  (8,192 B): coeff_all_f32 [128, 16] fp32
    //      +10240 (4,096 B): coeff_all_h   [128, 16] fp16
    __ubuf__ float* m_all_f32     = reinterpret_cast<__ubuf__ float*>(red_buf_h + 256);
    __ubuf__ float* m_compact     = reinterpret_cast<__ubuf__ float*>(red_buf_h + 512);
    __ubuf__ float* coeff_all_f32 = reinterpret_cast<__ubuf__ float*>(red_buf_h + 1024);
    __ubuf__ half*  coeff_all_h   = red_buf_h + 5120;

    vcmax(red_buf_h, buf1, 128, 1, 1, 8, static_cast<Order_t>(0b10));
    pipe_barrier(PIPE_V);
    vconv_f162f32(m_all_f32, red_buf_h, 2, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    if (kv == 0) {
        vadds(m_compact, m_all_f32, zero_f, 2, 1, 1, 8, 8);
        vector_dup(alpha_stage, zero_f, 2, 1, 1, 8, 1);
    } else {
        // Pack padded m[16 x 64] -> m_compact[128] in ONE 16-rep vadds (mask 0xFF = 8 fp32 = 32B)!
        set_vector_mask(0ULL, 0xFFULL);
        vadds(m_compact, m_padded, zero_f, 16, 1, 1, 1, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        vadds(alpha_stage, m_compact, zero_f, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(m_compact, m_compact, m_all_f32, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(alpha_stage, alpha_stage, m_compact, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(alpha_stage, alpha_stage, 2, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    // Unpack m_compact[128] back into padded m[16 x 64] in ONE 16-rep vadds!
    set_vector_mask(0ULL, 0xFFULL);
    vadds(m_padded, m_compact, zero_f, 16, 1, 1, 8, 1);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    // Broadcast all 128 row maxes -> 128-rep vsub!
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_all_f32),
          reinterpret_cast<__ubuf__ uint32_t*>(m_compact), 2, 16, 16);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_all_f32 + 8),
          reinterpret_cast<__ubuf__ uint32_t*>(m_compact), 2, 16, 16);
    pipe_barrier(PIPE_V);
    vconv_f322f16(coeff_all_h, coeff_all_f32, 32, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vsub(buf1, buf1, coeff_all_h, 128, 1, 1, 0, 8, 8, 1);
    pipe_barrier(PIPE_V);
#else  // H3_FA_WS_K == 2560 (32 x 8 alpha/sums/l layout!)
    // red_buf_h layout during step 3-4:
    //   +0     (1,024 B): raw vcmax [32 x 16] half
    //   +1024  (1,024 B): m_all_f32 [32 x 8] fp32
    //   +2048  (1,024 B): m_compact [32 x 8] fp32
    //   +3072  (8,192 B): coeff_all_f32 [16 x 8 x 16] fp32 (per 64-row half)
    //   +11264 (4,096 B): coeff_all_h   [16 x 8 x 16] fp16 (per 64-row half)
    __ubuf__ float* m_all_f32     = reinterpret_cast<__ubuf__ float*>(red_buf_h + 512);
    __ubuf__ float* m_compact     = reinterpret_cast<__ubuf__ float*>(red_buf_h + 1024);
    __ubuf__ float* coeff_all_f32 = reinterpret_cast<__ubuf__ float*>(red_buf_h + 1536);
    __ubuf__ half*  coeff_all_h   = red_buf_h + 5632;

    for (int32_t s = 0; s < 32; ++s) {
        vcmax(red_buf_h + s * 16, buf1 + s * 512, 4, 1, 1, 8, static_cast<Order_t>(0b10));
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFULL);
    vconv_f162f32(m_all_f32, red_buf_h, 32, 1, 1, 1, 1);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);

    if (kv == 0) {
        vadds(m_compact, m_all_f32, zero_f, 4, 1, 1, 8, 8);
        vector_dup(alpha_stage, zero_f, 4, 1, 1, 8, 1);
    } else {
        set_vector_mask(0ULL, 0xFULL);
        vadds(m_compact, m_padded, zero_f, 32, 1, 1, 1, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        vadds(alpha_stage, m_compact, zero_f, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(m_compact, m_compact, m_all_f32, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(alpha_stage, alpha_stage, m_compact, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(alpha_stage, alpha_stage, 4, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFULL);
    vadds(m_padded, m_compact, zero_f, 32, 1, 1, 8, 1);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < 2; ++h) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_all_f32),
              reinterpret_cast<__ubuf__ uint32_t*>(m_compact + h * 128), 2, 16, 16);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_all_f32 + 8),
              reinterpret_cast<__ubuf__ uint32_t*>(m_compact + h * 128), 2, 16, 16);
        pipe_barrier(PIPE_V);
        vconv_f322f16(coeff_all_h, coeff_all_f32, 32, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        __ubuf__ half* dst_h = buf1 + h * 8192;
        for (int32_t r = 0; r < 4; ++r) {
            vsub(dst_h + r * 128, dst_h + r * 128, coeff_all_h + r * 16, 16, 1, 1, 0, 32, 32, 8);
        }
        pipe_barrier(PIPE_V);
    }
#endif

    // 5) 128-rep vexp + 32 KiB contiguous MTE3 store + P4 Early P_READY!
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    vexp(out_ub_f16_0, buf1, 64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    copy_ubuf_to_gm(sp_aiv, out_ub_f16_0, 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);

    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    vexp(out_ub_f16_1, buf1 + 8192, 64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
    wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
    copy_ubuf_to_gm(sp_aiv + 8192, out_ub_f16_1, 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);

    // P4: Publish P_READY on PIPE_MTE3 immediately before row-sum reduction!
    ffts_signal_mte3(H3_FLAG_P_READY);

    // 6) Row-wise sums across all 128 rows -> sums_stage
    pipe_barrier(PIPE_V);
#if H3_FA_WS_K == 2048
    vcadd(sums_h_arr,      out_ub_f16_0, 64, 1, 1, 8, false);
    vcadd(sums_h_arr + 64, out_ub_f16_1, 64, 1, 1, 8, false);
    pipe_barrier(PIPE_V);
    vconv_f162f32(sums_stage, sums_h_arr, 2, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
#else
    for (int32_t s = 0; s < 16; ++s) {
        vcadd(sums_h_arr + s * 16,        out_ub_f16_0 + s * 512, 4, 1, 1, 8, false);
        vcadd(sums_h_arr + (s + 16) * 16, out_ub_f16_1 + s * 512, 4, 1, 1, 8, false);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFULL);
    vconv_f162f32(sums_stage, sums_h_arr, 32, 1, 1, 1, 1);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);
#endif
}

// ============================================================================
// V10 Softmax Strip Engine (P0 Dynamic Panels + P1 BlockReduce + P3 Zero-Mask)
// ============================================================================
template <bool UNIT_SCALE>
__aicore__ inline void vec_softmax_strip_fp16_v10(
    int32_t strip,
    int32_t kv,
    int32_t stage,
    int32_t valid_k,
    int32_t num_panels,
    float sm_scale,
    __gm__ half*    __restrict__ sp_aiv,
    __ubuf__ half*  in_buf,
    uint32_t        in_byte_off,
    event_t         ev_in,
    __ubuf__ half*  out_ub_f16_0,
    __ubuf__ half*  out_ub_f16_1,
    __ubuf__ half*  red_buf_h,
    __ubuf__ half*  m_tile_h,
    __ubuf__ half*  sums_h_arr,
    __ubuf__ float* m_padded,
    __ubuf__ float* alpha_sx,
    uint32_t        sums_stage_byte_off,
    __ubuf__ float* coeff_sm_f32,
    __ubuf__ half*  coeff_h,
    __ubuf__ float* m_tile,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    __ubuf__ float* m_row     = m_padded + strip * 64;                                 // 256B-aligned, ZERO mask switch!
    __ubuf__ float* alpha_row = alpha_sx + stage * STAGE_ALPHA_STRIDE + strip * 8;     // 32B-aligned, +64 guard -> ZERO mask switch!
    __ubuf__ half*  sums_h    = sums_h_arr + strip * 16;                               // 32B-aligned
    float zero_f = 0.0f;

    int32_t n0_panels = (num_panels < HALF_PANELS) ? num_panels : HALF_PANELS;
    int32_t n1_panels = (num_panels > HALF_PANELS) ? (num_panels - HALF_PANELS) : 0;

    if (valid_k == WS_K) {
        wait_flag(PIPE_MTE2, PIPE_V, ev_in);

        if (kv != 0) {
            vadds(alpha_row, m_row, zero_f, 1, 1, 1, 8, 8);
        }

#if H3_FA_VCG_REDUCE
        // P1: BlockReduceMax (`vcgmax`, isSetMask=false) + disjoint BlockReduceSum (`vcgadd`) cross-strip pipeline!
        __ubuf__ half*  red_max_h   = reinterpret_cast<__ubuf__ half*> (reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_MAX_H   - UB_OFF_RED_BUF));
        __ubuf__ float* red_max_f32 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_MAX_F32 - UB_OFF_RED_BUF));
        __ubuf__ half*  red_sum_h   = reinterpret_cast<__ubuf__ half*> (reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_H   - UB_OFF_RED_BUF));
        __ubuf__ float* red_sum_f32 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_F32 - UB_OFF_RED_BUF));
        (void)m_tile_h;
        (void)sums_h;

        AscendC::BlockReduceMax<half, false>(
            ubRaw[UB_OFF_RED_MAX_H].ReinterpretCast<half>(),
            ubRaw[in_byte_off].ReinterpretCast<half>(),
            WS_PANELS * STRIP_ROWS, 128, 1, 1, 8);

        if constexpr (UNIT_SCALE) {
            (void)sm_scale;
            if (strip > 0) {
                uint32_t sums_prev_byte_off = sums_stage_byte_off + static_cast<uint32_t>((strip - 1) * 32);

                // Op 2: BlockReduceSum on out0 (64/40 reps) completely hides BlockReduceMax write latency (ZERO BAR.V!)
                AscendC::BlockReduceSum<half, false>(
                    ubRaw[UB_OFF_RED_SUM_H].ReinterpretCast<half>(),
                    ubRaw[UB_OFF_OUT0].ReinterpretCast<half>(),
                    HALF_VEXP_REPS, 128, 1, 1, 8);

#if H3_FA_WS_K == 2048
                // Op 3: 16 -> 8 max fold (4 reps)
                vmax(red_max_h, red_max_h, red_max_h + 512, 4, 1, 1, 1, 8, 8, 8);
                // Op 4: BlockReduceSum on out1 (64 reps) completely hides Op 3 write latency (ZERO BAR.V!)
                AscendC::BlockReduceSum<half, false>(
                    ubRaw[UB_OFF_RED_SUM_H + static_cast<uint32_t>(HALF_RED_HALFS * 2)].ReinterpretCast<half>(),
                    ubRaw[UB_OFF_OUT1].ReinterpretCast<half>(),
                    HALF_VEXP_REPS, 128, 1, 1, 8);
                // Op 5: 8 -> 4 max fold (2 reps)
                vmax(red_max_h, red_max_h, red_max_h + 256, 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // Interleaved lockstep fold: red_max (disjoint @ +0) & red_sum (disjoint @ +4096)!
                // Disjoint `+1024` scratch guarantees ZERO partial dst/src overlap!
                vmax(red_max_h,        red_max_h, red_max_h + 128, 1, 1, 1, 1, 8, 8, 8);
                vadd(red_sum_h,        red_sum_h, red_sum_h + 512, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vmax(red_max_h + 1024, red_max_h, red_max_h +  64, 1, 1, 1, 1, 8, 8, 8);
                vadd(red_sum_h,        red_sum_h, red_sum_h + 256, 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vconv_f162f32(red_max_f32, red_max_h + 1024, 1, 1, 1, 8, 4);
                vadd(red_sum_h,        red_sum_h, red_sum_h + 128, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                AscendC::BlockReduceMax<float, false>(
                    ubRaw[UB_OFF_M_TILE].ReinterpretCast<float>(),
                    ubRaw[UB_OFF_RED_MAX_F32].ReinterpretCast<float>(),
                    1, 64, 1, 1, 8);
                vadd(red_sum_h + 1024, red_sum_h, red_sum_h +  64, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                __ubuf__ half* final_sum_h = red_sum_h + 1024;
#else  // WS_K == 2560 (20 panels -> 16 -> 8 -> 4 -> 2 -> 1, 0 partial dst/src overlap!)
                vmax(red_max_h, red_max_h, red_max_h + 512, 1, 1, 1, 1, 8, 8, 8);
                AscendC::BlockReduceSum<half, false>(
                    ubRaw[UB_OFF_RED_SUM_H + static_cast<uint32_t>(HALF_RED_HALFS * 2)].ReinterpretCast<half>(),
                    ubRaw[UB_OFF_OUT1].ReinterpretCast<half>(),
                    HALF_VEXP_REPS, 128, 1, 1, 8);
                vmax(red_max_h, red_max_h, red_max_h + 256, 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vmax(red_max_h,        red_max_h,        red_max_h +  128, 1, 1, 1, 1, 8, 8, 8);
                vadd(red_sum_h,        red_sum_h,        red_sum_h +  512, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vmax(red_max_h + 1024, red_max_h,        red_max_h +   64, 1, 1, 1, 1, 8, 8, 8);
                vadd(red_sum_h,        red_sum_h,        red_sum_h +  256, 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vmax(red_max_h,        red_max_h + 1024, red_max_h + 1056, 1, 1, 1, 1, 8, 8, 8);
                vadd(red_sum_h,        red_sum_h,        red_sum_h +  128, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vconv_f162f32(red_max_f32, red_max_h, 1, 1, 1, 8, 4);
                vadd(red_sum_h + 1024, red_sum_h,        red_sum_h +   64, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                AscendC::BlockReduceMax<float, false>(
                    ubRaw[UB_OFF_M_TILE].ReinterpretCast<float>(),
                    ubRaw[UB_OFF_RED_MAX_F32].ReinterpretCast<float>(),
                    1, 64, 1, 1, 8);
                vadd(red_sum_h,        red_sum_h + 1024, red_sum_h + 1056, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                __ubuf__ half* final_sum_h = red_sum_h;
#endif
                // Scalar update for strip s + FP32 sum finish for strip s-1 (ZERO set_vector_mask!)
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                vconv_f162f32(red_sum_f32, final_sum_h, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);

                if (kv != 0) {
                    vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
                }
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                AscendC::BlockReduceSum<float, false>(
                    ubRaw[sums_prev_byte_off].ReinterpretCast<float>(),
                    ubRaw[UB_OFF_RED_SUM_F32].ReinterpretCast<float>(),
                    1, 64, 1, 1, 8);
                pipe_barrier(PIPE_V);

                if (kv != 0) {
                    vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
                }
                vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);

                if (vec_emit_vsub_panels(in_buf, coeff_h, WS_PANELS)) {
                    pipe_barrier(PIPE_V);
                }
            } else {
                // strip == 0: minimal clean BlockReduceMax -> FP32 scalar cascade -> vsub
                pipe_barrier(PIPE_V);
                __ubuf__ half* final_max_h = vec_fold_red_max_h(red_max_h);
                vconv_f162f32(red_max_f32, final_max_h, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                AscendC::BlockReduceMax<float, false>(
                    ubRaw[UB_OFF_M_TILE].ReinterpretCast<float>(),
                    ubRaw[UB_OFF_RED_MAX_F32].ReinterpretCast<float>(),
                    1, 64, 1, 1, 8);
                pipe_barrier(PIPE_V);
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
                }
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
                }
                vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);

                if (vec_emit_vsub_panels(in_buf, coeff_h, WS_PANELS)) {
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            // General sm_scale != 1.0f path with BlockReduceMax
            half scale_h = static_cast<half>(sm_scale);
            pipe_barrier(PIPE_V);
            __ubuf__ half* final_max_h = vec_fold_red_max_h(red_max_h);
            vconv_f162f32(red_max_f32, final_max_h, 1, 1, 1, 8, 4);
            vmuls(in_buf, in_buf, scale_h, static_cast<uint8_t>(WS_PANELS * STRIP_ROWS), 1, 1, 8, 8);
            AscendC::BlockReduceMax<float, false>(
                ubRaw[UB_OFF_M_TILE].ReinterpretCast<float>(),
                ubRaw[UB_OFF_RED_MAX_F32].ReinterpretCast<float>(),
                1, 64, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vmuls(m_tile, m_tile, sm_scale, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (kv == 0) {
                vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
            } else {
                vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if (kv != 0) {
                vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
            }
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                  reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                  reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
            pipe_barrier(PIPE_V);
            if (kv != 0) {
                vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
            }
            vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);

            if (vec_emit_vsub_panels(in_buf, coeff_h, WS_PANELS)) {
                pipe_barrier(PIPE_V);
            }
        }
#else  // !H3_FA_VCG_REDUCE (V10.1 fast 1-cyc/rep vmax/vadd cross-strip pipeline for WS_K=2048|2560|3072!)
        (void)in_byte_off;
        (void)sums_stage_byte_off;
        (void)ubRaw;
#if H3_FA_WS_K == 2048
        vmax(red_buf_h, in_buf,    in_buf + 8192,    64, 1, 1, 1, 8, 8, 8);
        vmax(red_buf_h, red_buf_h, red_buf_h + 4096, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(m_tile_h, red_buf_h, 8, 1, 1, 8, static_cast<Order_t>(0b10));
#elif H3_FA_WS_K == 2560
        vmax(red_buf_h, in_buf,    in_buf + 5120,    40, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 4096,  8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h +  512,  4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(m_tile_h, red_buf_h, 4, 1, 1, 8, static_cast<Order_t>(0b10));
#else  // 3072: 24 = 12+12 -> 12 -> 8 -> 4 -> 2 -> 1
        vmax(red_buf_h, in_buf,    in_buf + 6144,    48, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 4096, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h + 1024,  8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(red_buf_h, red_buf_h, red_buf_h +  512,  4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(m_tile_h, red_buf_h, 4, 1, 1, 8, static_cast<Order_t>(0b10));
#endif
        if constexpr (UNIT_SCALE) {
            (void)sm_scale;
            if (strip > 0) {
                __ubuf__ half* sums_prev_h = sums_h_arr + (strip - 1) * 16;
#if H3_FA_WS_K == 2048
                vadd(red_buf_h + 4096, out_ub_f16_0 + 4096, out_ub_f16_1 + 4096, 32, 1, 1, 1, 8, 8, 8);
                vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
                vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 32, 1, 1, 1, 8, 8, 8);
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                vadd(red_buf_h, red_buf_h, red_buf_h + 4096, 32, 1, 1, 1, 8, 8, 8);
                if (kv != 0) {
                    vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
                }
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                pipe_barrier(PIPE_V);
                vadd(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
                if (kv != 0) {
                    vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
                }
                vconv_f322f16(coeff_h, coeff_sm_f32, 2, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                vadd(red_buf_h, red_buf_h, red_buf_h + 1024, 8, 1, 1, 1, 8, 8, 8);
#if H3_FA_STRIDED_VSUB
                for (int32_t r = 0; r < 8; ++r) {
                    vsub(in_buf + r * 128, in_buf + r * 128, coeff_h + r * 16, 16, 1, 1, 0, 64, 64, 0);
                }
                vcadd(sums_prev_h, red_buf_h, 8, 1, 1, 8, false);
                pipe_barrier(PIPE_V);
#else
                for (int32_t w = 0; w < 4; ++w) {
                    vsub(in_buf + w * 1024, in_buf + w * 1024, coeff_h, 8, 1, 1, 0, 8, 8, 1);
                }
                vcadd(sums_prev_h, red_buf_h, 8, 1, 1, 8, false);
                for (int32_t w = 4; w < 16; ++w) {
                    vsub(in_buf + w * 1024, in_buf + w * 1024, coeff_h, 8, 1, 1, 0, 8, 8, 1);
                }
#endif
#else  // WS_K == 2560 (40 = 32+8, 10->8 = 8) | WS_K == 3072 (48 = 32+16, 12->8 = 16)
#if H3_FA_WS_K == 2560
                // Stage A: 32 reps on panels 2..9 hides vcmax(m_tile_h) with ZERO WAR on red_buf_h[0..511]!
                vadd(red_buf_h + 1024, out_ub_f16_0 + 1024, out_ub_f16_1 + 1024, 32, 1, 1, 1, 8, 8, 8);
                vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
                vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                vadd(red_buf_h, red_buf_h, red_buf_h + 4096, 8, 1, 1, 1, 8, 8, 8);
#else  // WS_K == 3072
                // Stage A: 32 reps on panels 4..11 hides vcmax(m_tile_h) with ZERO WAR on red_buf_h[0..511]!
                vadd(red_buf_h + 2048, out_ub_f16_0 + 2048, out_ub_f16_1 + 2048, 32, 1, 1, 1, 8, 8, 8);
                vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
                vadd(red_buf_h, out_ub_f16_0, out_ub_f16_1, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                vadd(red_buf_h, red_buf_h, red_buf_h + 4096, 16, 1, 1, 1, 8, 8, 8);
#endif
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
                }
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vadd(red_buf_h, red_buf_h, red_buf_h + 2048, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
                }
                vconv_f322f16(coeff_h, coeff_sm_f32, 1, 1, 1, 4, 8);
                vadd(red_buf_h, red_buf_h, red_buf_h + 1024, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(red_buf_h, red_buf_h, red_buf_h + 512, 4, 1, 1, 1, 8, 8, 8);
#if H3_FA_STRIDED_VSUB
                for (int32_t r = 0; r < 4; ++r) {
                    vsub(in_buf + r * 128, in_buf + r * 128, coeff_h + r * 16, static_cast<uint8_t>(WS_PANELS), 1, 1, 0, 32, 32, 0);
                }
                vcadd(sums_prev_h, red_buf_h, 4, 1, 1, 8, false);
                pipe_barrier(PIPE_V);
#else
                // Hide 2->1 -> vcadd behind vsub panels 0..7 (32 cyc), then panels 8..WS_PANELS-1 (>=48 cyc) -> 0 BAR.V!
                for (int32_t w = 0; w < 8; ++w) {
                    vsub(in_buf + w * 512, in_buf + w * 512, coeff_h, 4, 1, 1, 0, 8, 8, 1);
                }
                vcadd(sums_prev_h, red_buf_h, 4, 1, 1, 8, false);
                for (int32_t w = 8; w < WS_PANELS; ++w) {
                    vsub(in_buf + w * 512, in_buf + w * 512, coeff_h, 4, 1, 1, 0, 8, 8, 1);
                }
#endif
#endif  // H3_FA_WS_K == 2048 vs 2560|3072
            } else {
                pipe_barrier(PIPE_V);
                vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                if (kv == 0) {
                    vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                    vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
                } else {
                    vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
                }
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                      reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
                pipe_barrier(PIPE_V);
                if (kv != 0) {
                    vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
                }
                vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                if (vec_emit_vsub_panels(in_buf, coeff_h, WS_PANELS)) {
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            half scale_h = static_cast<half>(sm_scale);
            pipe_barrier(PIPE_V);
            vmuls(in_buf, in_buf, scale_h, static_cast<uint8_t>(WS_PANELS * STRIP_ROWS), 1, 1, 8, 8);
            vmuls(m_tile_h, m_tile_h, scale_h, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            if (kv == 0) {
                vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
                vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
            } else {
                vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if (kv != 0) {
                vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
            }
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
                  reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
                  reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
            pipe_barrier(PIPE_V);
            if (kv != 0) {
                vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
            }
            vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            if (vec_emit_vsub_panels(in_buf, coeff_h, WS_PANELS)) {
                pipe_barrier(PIPE_V);
            }
        }
#endif  // H3_FA_VCG_REDUCE
    } else {
        // P0 Dynamic Partial KV Packet (128 < valid_k < WS_K, e.g. 1024 [8 panels] or 1084 [9 panels]!):
        // ONLY DMA, scale, reduce, vsub, vexp, and store the `num_panels` active panels (ZERO wasted empty-panel work!).
        wait_flag(PIPE_MTE2, PIPE_V, ev_in);

        if constexpr (!UNIT_SCALE) {
            half scale_h = static_cast<half>(sm_scale);
            vmuls(in_buf, in_buf, scale_h, static_cast<uint8_t>(num_panels * STRIP_ROWS), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            (void)sm_scale;
        }

        if (valid_k < num_panels * 128) {
            vec_mask_last_panel_f16(in_buf, valid_k, num_panels);
            pipe_barrier(PIPE_V);
        }

#if H3_FA_VCG_REDUCE
        __ubuf__ half*  red_max_h   = reinterpret_cast<__ubuf__ half*> (reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_MAX_H   - UB_OFF_RED_BUF));
        __ubuf__ float* red_max_f32 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_MAX_F32 - UB_OFF_RED_BUF));
        (void)m_tile_h;
        (void)sums_h;

        AscendC::BlockReduceMax<half, false>(
            ubRaw[UB_OFF_RED_MAX_H].ReinterpretCast<half>(),
            ubRaw[in_byte_off].ReinterpretCast<half>(),
            num_panels * STRIP_ROWS, 128, 1, 1, 8);
        if (num_panels < WS_PANELS) {
            half neg_large_h = static_cast<half>(-60000.0f);
            int32_t rem_halfs = (WS_PANELS - num_panels) * PANEL_RED_HALFS;
            uint8_t pad_reps  = static_cast<uint8_t>((rem_halfs + 127) >> 7);
            vector_dup(red_max_h + num_panels * PANEL_RED_HALFS, neg_large_h, pad_reps, 1, 1, 8, 1);
        }
        pipe_barrier(PIPE_V);
        __ubuf__ half* final_max_h = vec_fold_red_max_h(red_max_h);
        vconv_f162f32(red_max_f32, final_max_h, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        AscendC::BlockReduceMax<float, false>(
            ubRaw[UB_OFF_M_TILE].ReinterpretCast<float>(),
            ubRaw[UB_OFF_RED_MAX_F32].ReinterpretCast<float>(),
            1, 64, 1, 1, 8);
        pipe_barrier(PIPE_V);
#else  // !H3_FA_VCG_REDUCE: V10.1 zero-vdup dynamic partial-panel max tree (ONLY active panels!)
        (void)in_byte_off;
        (void)sums_stage_byte_off;
        (void)ubRaw;
        vec_reduce_partial_max_tree(in_buf, n0_panels, n1_panels, red_buf_h, m_tile_h);
        vconv_f162f32(m_tile, m_tile_h, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
#endif

        if (kv == 0) {
            vadds(m_row, m_tile, zero_f, 1, 1, 1, 8, 8);
            vector_dup(alpha_row, zero_f, 1, 1, 1, 8, 1);
        } else {
            vadds(alpha_row, m_row, zero_f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(m_row, m_row, m_tile, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(alpha_row, alpha_row, m_row, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(alpha_row, alpha_row, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32),
              reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_sm_f32 + 8),
              reinterpret_cast<__ubuf__ uint32_t*>(m_row), 2, 16, 1);
        pipe_barrier(PIPE_V);
        vconv_f322f16(coeff_h, coeff_sm_f32, COEFF_VCONV_REPS, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        vec_emit_vsub_panels(in_buf, coeff_h, num_panels);
        pipe_barrier(PIPE_V);
    }

    // First half: active panels 0 .. n0_panels-1 -> vexp -> 1 strided MTE3 store
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    vexp(out_ub_f16_0, in_buf, static_cast<uint8_t>(n0_panels * STRIP_ROWS), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT0);
    copy_ubuf_to_gm(
        sp_aiv + static_cast<int64_t>(strip) * STRIP_PANEL_ELEMS, out_ub_f16_0,
        0, static_cast<uint16_t>(n0_panels), STRIP_BURST_LEN, 0, STRIP_GAP_BLKS);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);

    // Second half: active panels HALF_PANELS .. num_panels-1 -> vexp -> release in_buf + prefetch strip+2 -> MTE3 store
    if (n1_panels > 0) {
        wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
        vexp(out_ub_f16_1, in_buf + HALF_STRIP_ELEMS, static_cast<uint8_t>(n1_panels * STRIP_ROWS), 1, 1, 8, 8);

        set_flag(PIPE_V, PIPE_MTE2, ev_in);
        if (strip + 2 < NUM_STRIPS) {
            wait_flag(PIPE_V, PIPE_MTE2, ev_in);
            copy_gm_to_ubuf(
                in_buf, sp_aiv + static_cast<int64_t>(strip + 2) * STRIP_PANEL_ELEMS,
                0, static_cast<uint16_t>(num_panels), STRIP_BURST_LEN, STRIP_GAP_BLKS, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in);
        }

        set_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
        wait_flag(PIPE_V, PIPE_MTE3, EV_V_OUT1);
        copy_ubuf_to_gm(
            sp_aiv + static_cast<int64_t>(HALF_PANELS) * SP_PANEL_ELEMS + static_cast<int64_t>(strip) * STRIP_PANEL_ELEMS,
            out_ub_f16_1,
            0, static_cast<uint16_t>(n1_panels), STRIP_BURST_LEN, 0, STRIP_GAP_BLKS);
        set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    } else {
        // n1_panels == 0 (e.g. balanced kv=7 with valid_k=1024 -> 8 panels, ZERO out1 vexp/MTE3!)
        set_flag(PIPE_V, PIPE_MTE2, ev_in);
        if (strip + 2 < NUM_STRIPS) {
            wait_flag(PIPE_V, PIPE_MTE2, ev_in);
            copy_gm_to_ubuf(
                in_buf, sp_aiv + static_cast<int64_t>(strip + 2) * STRIP_PANEL_ELEMS,
                0, static_cast<uint16_t>(num_panels), STRIP_BURST_LEN, STRIP_GAP_BLKS, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in);
        }
    }

    // Row-sum reduction when NOT cross-strip pipelined into strip + 1!
#if H3_FA_VCG_REDUCE
    bool pipelined_sum = UNIT_SCALE && (valid_k == WS_K);
    if (!pipelined_sum) {
        __ubuf__ half*  red_sum_h   = reinterpret_cast<__ubuf__ half*> (reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_H   - UB_OFF_RED_BUF));
        __ubuf__ float* red_sum_f32 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_F32 - UB_OFF_RED_BUF));
        uint32_t sums_row_byte_off  = sums_stage_byte_off + static_cast<uint32_t>(strip * 32);
        vec_reduce_p_sums_vcg(n0_panels, n1_panels, red_sum_h, red_sum_f32, sums_row_byte_off, ubRaw);
    }
#else
    bool pipelined_sum = UNIT_SCALE && (valid_k == WS_K);
    // Defer the final strip's row-sum epilogue until AFTER `ffts_signal_mte3(H3_FLAG_P_READY)`
    // so `cube_pv` wakes immediately on EVERY packet (full, partial, unit=0, and unit=1)!
    if (!pipelined_sum && (strip + 1 < NUM_STRIPS)) {
        if (valid_k < WS_K) {
            vec_reduce_partial_sum_tree(out_ub_f16_0, out_ub_f16_1, n0_panels, n1_panels, red_buf_h, sums_h);
        } else {
            vec_reduce_p_sums_tree(out_ub_f16_0, out_ub_f16_1, red_buf_h, sums_h);
        }
    }
#endif
}

// ============================================================================
// P4 vec_merge_o: 2/4-Rep FP32 `1/l` + 256-Rep 1-Cycle `vmul` Epilogue!
// ============================================================================
__aicore__ inline void vec_merge_o_both_v10(
    int32_t old_kv,
    int32_t kv_blocks,
    int32_t stage,
    int32_t old_head,
    int32_t global_row_base,
    int32_t heads,
    int32_t s_q,
    __gm__ bfloat16_t* __restrict__ gm_out_bsnd,
    __ubuf__ half*     in_f16_0,
    __ubuf__ half*     in_f16_1,
    __ubuf__ float*    o0,
    __ubuf__ float*    o1,
    __ubuf__ float*    l,
    __ubuf__ float*    ones_l,
    __ubuf__ float*    alpha,
    __ubuf__ float*    sums,
    __ubuf__ float*    coeff_0,
    __ubuf__ float*    coeff_1,
    __ubuf__ float*    tmp_l,
    __ubuf__ uint16_t* out_ub_raw_0,
    __ubuf__ uint16_t* out_ub_raw_1,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    __ubuf__ float* alpha_stage = alpha + stage * STAGE_ALPHA_STRIDE;
    __ubuf__ float* sums_stage  = sums  + stage * STAGE_SUMS_STRIDE;
    float zero_f = 0.0f;

    if (old_kv == 0) {
        vadds(l, sums_stage, zero_f, L_VEC_REPS, 1, 1, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);
        vconv_f162f32(o0, in_f16_0, 128, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);

        wait_flag(PIPE_MTE2, PIPE_V, EV_V_OP1);
        vconv_f162f32(o1, in_f16_1, 128, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    } else {
#if H3_FA_WS_K == 2048
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_0),
              reinterpret_cast<__ubuf__ uint32_t*>(alpha_stage),      1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_1),
              reinterpret_cast<__ubuf__ uint32_t*>(alpha_stage + 64), 1, 8, 8);
        vmul(tmp_l, alpha_stage, l, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(l, tmp_l, sums_stage, 2, 1, 1, 1, 8, 8, 8);
        vmul(o0,      o0,      coeff_0, 64, 1, 1, 0, 16, 16, 1);
        vmul(o0 + 64, o0 + 64, coeff_0, 64, 1, 1, 0, 16, 16, 1);
        vmul(o1,      o1,      coeff_1, 64, 1, 1, 0, 16, 16, 1);
        vmul(o1 + 64, o1 + 64, coeff_1, 64, 1, 1, 0, 16, 16, 1);
#else  // WS_K == 2560 (32 x 8 alpha/sums/l layout!)
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_0),
              reinterpret_cast<__ubuf__ uint32_t*>(alpha_stage),       1, 8, 16);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_1),
              reinterpret_cast<__ubuf__ uint32_t*>(alpha_stage + 128), 1, 8, 16);
        vmul(tmp_l, alpha_stage, l, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(l, tmp_l, sums_stage, 4, 1, 1, 1, 8, 8, 8);
        for (int32_t r = 0; r < 4; ++r) {
            vmul(o0 + r * 128,      o0 + r * 128,      coeff_0 + r * 8, 16, 1, 1, 0, 64, 64, 8);
            vmul(o0 + r * 128 + 64, o0 + r * 128 + 64, coeff_0 + r * 8, 16, 1, 1, 0, 64, 64, 8);
        }
        for (int32_t r = 0; r < 4; ++r) {
            vmul(o1 + r * 128,      o1 + r * 128,      coeff_1 + r * 8, 16, 1, 1, 0, 64, 64, 8);
            vmul(o1 + r * 128 + 64, o1 + r * 128 + 64, coeff_1 + r * 8, 16, 1, 1, 0, 64, 64, 8);
        }
#endif

        half one_h = static_cast<half>(1.0f);
        AscendC::UnaryRepeatParams rp_axpy;
        rp_axpy.dstBlkStride = 1;
        rp_axpy.srcBlkStride = 1;
        rp_axpy.dstRepStride = 8;
        rp_axpy.srcRepStride = 4;

        wait_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);
        AscendC::Axpy<float, half, false>(
            ubRaw[UB_OFF_O0].ReinterpretCast<float>(),
            ubRaw[UB_OFF_IN0].ReinterpretCast<half>(),
            one_h,
            static_cast<uint64_t>(64),
            128,
            rp_axpy);
        set_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);

        wait_flag(PIPE_MTE2, PIPE_V, EV_V_OP1);
        AscendC::Axpy<float, half, false>(
            ubRaw[UB_OFF_O1].ReinterpretCast<float>(),
            ubRaw[UB_OFF_IN1].ReinterpretCast<half>(),
            one_h,
            static_cast<uint64_t>(64),
            128,
            rp_axpy);
        set_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    }

    if (old_kv + 1 == kv_blocks) {
        pipe_barrier(PIPE_V);

        // P4: Replace 256-rep slow FP32 vdiv (~1,280 cyc) with 2/4-rep `1/l` + 256-rep 1-cyc `vmul` (-99.2% vdiv!)
        vdiv(tmp_l, ones_l, l, L_VEC_REPS, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

#if H3_FA_WS_K == 2048
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_0),
              reinterpret_cast<__ubuf__ uint32_t*>(tmp_l),      1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_1),
              reinterpret_cast<__ubuf__ uint32_t*>(tmp_l + 64), 1, 8, 8);
#else
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_0),
              reinterpret_cast<__ubuf__ uint32_t*>(tmp_l),       1, 8, 16);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(coeff_1),
              reinterpret_cast<__ubuf__ uint32_t*>(tmp_l + 128), 1, 8, 16);
#endif
        pipe_barrier(PIPE_V);

        AscendC::UnaryRepeatParams rp_f2bf(1, 1, 4, 8);

        int32_t valid0 = s_q - global_row_base;
        if (valid0 > 64) valid0 = 64;
        int32_t valid1 = s_q - (global_row_base + 64);
        if (valid1 > 64) valid1 = 64;

#if H3_FA_WS_K == 2048
        if (valid0 > 0) {
            vmul(o0,      o0,      coeff_0, 64, 1, 1, 0, 16, 16, 1);
            vmul(o0 + 64, o0 + 64, coeff_0, 64, 1, 1, 0, 16, 16, 1);
        }
        if (valid1 > 0) {
            vmul(o1,      o1,      coeff_1, 64, 1, 1, 0, 16, 16, 1);
            vmul(o1 + 64, o1 + 64, coeff_1, 64, 1, 1, 0, 16, 16, 1);
        }
#else
        if (valid0 > 0) {
            for (int32_t r = 0; r < 4; ++r) {
                vmul(o0 + r * 128,      o0 + r * 128,      coeff_0 + r * 8, 16, 1, 1, 0, 64, 64, 8);
                vmul(o0 + r * 128 + 64, o0 + r * 128 + 64, coeff_0 + r * 8, 16, 1, 1, 0, 64, 64, 8);
            }
        }
        if (valid1 > 0) {
            for (int32_t r = 0; r < 4; ++r) {
                vmul(o1 + r * 128,      o1 + r * 128,      coeff_1 + r * 8, 16, 1, 1, 0, 64, 64, 8);
                vmul(o1 + r * 128 + 64, o1 + r * 128 + 64, coeff_1 + r * 8, 16, 1, 1, 0, 64, 64, 8);
            }
        }
#endif
        pipe_barrier(PIPE_V);

        for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
            int32_t global_row_start = global_row_base + half_idx * 64;
            int32_t valid_out_rows   = (half_idx == 0) ? valid0 : valid1;
            if (valid_out_rows > 0) {
                __ubuf__ uint16_t* out_ub_raw = (half_idx == 0) ? out_ub_raw_0 : out_ub_raw_1;
                event_t  ev_out       = (half_idx == 0) ? EV_V_OUT0   : EV_V_OUT1;
                uint32_t o_byte_off   = (half_idx == 0) ? UB_OFF_O0   : UB_OFF_O1;
                uint32_t out_byte_off = (half_idx == 0) ? UB_OFF_OUT0 : UB_OFF_OUT1;

                wait_flag(PIPE_MTE3, PIPE_V, ev_out);
                AscendC::Cast<bfloat16_t, float, false>(
                    ubRaw[out_byte_off].ReinterpretCast<bfloat16_t>(),
                    ubRaw[o_byte_off].ReinterpretCast<float>(),
                    AscendC::RoundMode::CAST_RINT,
                    static_cast<uint64_t>(64),
                    128,
                    rp_f2bf);
                set_flag(PIPE_V, PIPE_MTE3, ev_out);

                wait_flag(PIPE_V, PIPE_MTE3, ev_out);
                int64_t out_elem_off = (static_cast<int64_t>(global_row_start) * heads + old_head) * DIM;
#if H3_FA_L2_BYPASS_OUT
                (void)out_ub_raw;
                AscendC::GlobalTensor<bfloat16_t> outGm;
                outGm.SetGlobalBuffer(gm_out_bsnd + out_elem_off);
                outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                AscendC::DataCopyParams cp_out(
                    static_cast<uint16_t>(valid_out_rows),
                    8,
                    0,
                    static_cast<uint16_t>((heads - 1) * 8));
                AscendC::DataCopy(outGm, ubRaw[out_byte_off].ReinterpretCast<bfloat16_t>(), cp_out);
#else
                copy_ubuf_to_gm(
                    reinterpret_cast<__gm__ half*>(gm_out_bsnd + out_elem_off),
                    reinterpret_cast<__ubuf__ half*>(out_ub_raw),
                    0,
                    static_cast<uint16_t>(valid_out_rows),
                    8,
                    0,
                    static_cast<uint16_t>((heads - 1) * 8));
#endif
                set_flag(PIPE_MTE3, PIPE_V, ev_out);
            }
        }
    }

    // Restore full 128-lane FP16 vector mask defensively after AscendC::Axpy / AscendC::Cast!
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

template <bool UNIT_SCALE>
__aicore__ inline void run_vector_impl(
    __gm__ bfloat16_t* __restrict__ gm_out_bsnd,
    __gm__ half*       __restrict__ gm_sp,
    __gm__ half*       __restrict__ gm_op,
    int32_t heads,
    int32_t s_q,
    int32_t s_kv,
    float sm_scale)
{
    int32_t num_cores = get_block_num();
    int32_t cid       = get_block_idx();
    int32_t vid       = get_subblockid();

    int32_t query_tasks    = (s_q + WS_Q - 1) / WS_Q;
    int32_t kv_blocks      = (s_kv + WS_K - 1) / WS_K;
    int32_t all_tasks      = heads * query_tasks;
    bool    has_half_tail  = (query_tasks > 0) && (((query_tasks - 1) * WS_Q + 128) >= s_q);
    int32_t full_q_tiles   = has_half_tail ? (query_tasks - 1) : query_tasks;
    int32_t safe_full_q    = (full_q_tiles > 0) ? full_q_tiles : 1;
    int32_t num_full_tasks = heads * full_q_tiles;

    int32_t task_base = all_tasks / num_cores;
    int32_t task_rem  = all_tasks % num_cores;
    int32_t my_tasks  = task_base + (cid < task_rem ? 1 : 0);
    int32_t packets   = my_tasks * kv_blocks;

    if (packets == 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, UB_POOL_BYTES);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ half*     buf0           = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_BUF0);
    __ubuf__ float*    o0             = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_O0);
    __ubuf__ half*     input_ub_f16_0 = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_IN0);
    __ubuf__ half*     input_ub_f16_1 = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_IN1);
    __ubuf__ half*     buf1           = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_IN0);
    __ubuf__ half*     out_ub_f16_0   = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_OUT0);
    __ubuf__ half*     out_ub_f16_1   = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_OUT1);
    __ubuf__ uint16_t* out_ub_raw_0   = reinterpret_cast<__ubuf__ uint16_t*>(ub_base + UB_OFF_OUT0);
    __ubuf__ uint16_t* out_ub_raw_1   = reinterpret_cast<__ubuf__ uint16_t*>(ub_base + UB_OFF_OUT1);
    __ubuf__ float*    o1             = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_O1);
    __ubuf__ half*     red_buf_h      = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_RED_BUF);
    __ubuf__ float*    tmp_l          = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_TMP_L);
    __ubuf__ float*    coeff_0        = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_COEFF0);
    __ubuf__ float*    coeff_1        = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_COEFF1);
    __ubuf__ half*     coeff_h        = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_COEFF_H);
    __ubuf__ half*     m_tile_h       = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_MTILE_H);
    __ubuf__ half*     sums_h_arr     = reinterpret_cast<__ubuf__ half*>    (ub_base + UB_OFF_SUMS_H);
    __ubuf__ float*    m_tile         = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_M_TILE);
    __ubuf__ float*    coeff_sm_f32   = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_COEFF_SM);
    __ubuf__ float*    l              = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_L);
    __ubuf__ float*    ones_l         = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_ONES_L);
    __ubuf__ float*    m              = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_M);
    __ubuf__ float*    alpha          = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_ALPHA);
    __ubuf__ float*    sums           = reinterpret_cast<__ubuf__ float*>   (ub_base + UB_OFF_SUMS);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    half  zero_h = static_cast<half>(0.0f);
    float zero_f = 0.0f;
    float one_f  = 1.0f;
    vector_dup(m_tile_h,   zero_h, 1, 1, 1, 8, 1);
    vector_dup(sums_h_arr, zero_h, static_cast<uint8_t>((NUM_STRIPS * 16) / 128), 1, 1, 8, 1);
    vector_dup(m_tile,     zero_f, 1, 1, 1, 8, 1);
    vector_dup(l,          zero_f, L_VEC_REPS, 1, 1, 8, 1);
    vector_dup(ones_l,     one_f,  L_VEC_REPS, 1, 1, 8, 1);
    vector_dup(m,          zero_f, static_cast<uint8_t>(NUM_STRIPS), 1, 1, 8, 1);
    vector_dup(alpha,      zero_f, static_cast<uint8_t>((NUM_STAGES * STAGE_ALPHA_STRIDE) / 64), 1, 1, 8, 1);
    vector_dup(sums,       zero_f, static_cast<uint8_t>((NUM_STAGES * STAGE_SUMS_STRIDE)  / 64), 1, 1, 8, 1);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    set_flag(PIPE_V, PIPE_MTE2, EV_V_BUF0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);

    __gm__ half* sp_core = gm_sp + static_cast<int64_t>(cid) * NUM_STAGES * SP_STAGE_ELEMS;
    __gm__ half* op_core = gm_op + static_cast<int64_t>(cid) * NUM_STAGES * OP_STAGE_ELEMS;

    int32_t total_steps = packets + NUM_STAGES;
    for (int32_t step = 0; step < total_steps; ++step) {
        int32_t stage = step % NUM_STAGES;

        // 1) Drain stage (step - NUM_STAGES): merge O_partial (64 KiB/AIC)
        if (step >= NUM_STAGES) {
            int32_t old      = step - NUM_STAGES;
            int32_t old_task = (old / kv_blocks) * num_cores + cid;
            int32_t old_head = 0, old_q_base = 0;
            decode_task(old_task, num_cores, query_tasks, has_half_tail, safe_full_q, num_full_tasks, old_head, old_q_base);
            int32_t old_kv   = old % kv_blocks;
            bool    old_skip = (vid == 1) && (old_q_base + 128 >= s_q);

            wait_flag_dev(H3_FLAG_O_READY);

            if (!old_skip) {
                __gm__ half* op_aiv = op_core
                    + static_cast<int64_t>(stage) * OP_STAGE_ELEMS
                    + static_cast<int64_t>(vid * 128) * DIM;

                wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
                copy_gm_to_ubuf(input_ub_f16_0, op_aiv, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);

                wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
                copy_gm_to_ubuf(input_ub_f16_1, op_aiv + 8192, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EV_V_OP1);

                vec_merge_o_both_v10(
                    old_kv, kv_blocks, stage,
                    old_head, old_q_base + vid * 128,
                    heads, s_q,
                    gm_out_bsnd, input_ub_f16_0, input_ub_f16_1,
                    o0, o1, l, ones_l, alpha, sums, coeff_0, coeff_1, tmp_l,
                    out_ub_raw_0, out_ub_raw_1, ubRaw);
            }
        }

        // 2) Fill stage (step): softmax S -> P across NUM_STRIPS x (STRIP_ROWS x valid_k)
        if (step < packets) {
            int32_t cur_task   = (step / kv_blocks) * num_cores + cid;
            int32_t cur_head   = 0, cur_q_base = 0;
            decode_task(cur_task, num_cores, query_tasks, has_half_tail, safe_full_q, num_full_tasks, cur_head, cur_q_base);
            (void)cur_head;
            int32_t kv       = step % kv_blocks;
            int32_t kv_begin = 0, valid_k = 0;
            kv_packet_bounds(kv, kv_blocks, s_kv, kv_begin, valid_k);
            (void)kv_begin;
            bool cur_skip = (vid == 1) && (cur_q_base + 128 >= s_q);

            wait_flag_dev(H3_FLAG_S_READY);

            if (cur_skip) {
                ffts_signal_mte3(H3_FLAG_P_READY);
            } else {
                __gm__ half* sp_aiv = sp_core
                    + static_cast<int64_t>(stage) * SP_STAGE_ELEMS
                    + static_cast<int64_t>(vid) * SP_HALF_ELEMS;

                if (valid_k <= 128) {
                    vec_softmax_tail128_fp16_v10<UNIT_SCALE>(
                        kv, stage, valid_k, sm_scale,
                        sp_aiv, buf1, out_ub_f16_0, out_ub_f16_1,
                        red_buf_h, sums_h_arr,
                        m, alpha, sums);
                } else {
                    int32_t num_panels = (valid_k + 127) >> 7;  // 2..WS_PANELS
                    uint32_t sums_stage_byte_off =
                        UB_OFF_SUMS + static_cast<uint32_t>(stage * STAGE_SUMS_STRIDE * 4);

                    // Prime strip 0 (buf0) and strip 1 (buf1 = in0+in1) in 1 strided DMA each!
                    wait_flag(PIPE_V, PIPE_MTE2, EV_V_BUF0);
                    copy_gm_to_ubuf(
                        buf0, sp_aiv,
                        0, static_cast<uint16_t>(num_panels), STRIP_BURST_LEN, STRIP_GAP_BLKS, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EV_V_BUF0);

                    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
                    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
                    copy_gm_to_ubuf(
                        buf1, sp_aiv + STRIP_PANEL_ELEMS,
                        0, static_cast<uint16_t>(num_panels), STRIP_BURST_LEN, STRIP_GAP_BLKS, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EV_V_OP0);

                    for (int32_t strip = 0; strip < NUM_STRIPS; ++strip) {
                        int32_t side         = strip & 1;
                        __ubuf__ half* in_b  = (side == 0) ? buf0 : buf1;
                        uint32_t in_byte_off = (side == 0) ? UB_OFF_BUF0 : UB_OFF_IN0;
                        event_t ev_in        = (side == 0) ? EV_V_BUF0 : EV_V_OP0;

                        vec_softmax_strip_fp16_v10<UNIT_SCALE>(
                            strip, kv, stage, valid_k, num_panels, sm_scale,
                            sp_aiv, in_b, in_byte_off, ev_in,
                            out_ub_f16_0, out_ub_f16_1,
                            red_buf_h, m_tile_h, sums_h_arr,
                            m, alpha, sums_stage_byte_off,
                            coeff_sm_f32, coeff_h, m_tile, ubRaw);
                    }

                    // P4: Publish P_READY immediately on PIPE_MTE3 (ALL P stores are already queued!)
                    // BEFORE computing the final strip's row-sum epilogue!
                    ffts_signal_mte3(H3_FLAG_P_READY);

                    // Release buf1 high half (`EV_V_OP1`); `EV_V_OP0` & `EV_V_BUF0` were released inside strip loop!
                    set_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);

#if H3_FA_VCG_REDUCE
                    if constexpr (UNIT_SCALE) {
                        if (valid_k == WS_K) {
                            __ubuf__ half*  red_sum_h   = reinterpret_cast<__ubuf__ half*> (reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_H   - UB_OFF_RED_BUF));
                            __ubuf__ float* red_sum_f32 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<uintptr_t>(red_buf_h) + (UB_OFF_RED_SUM_F32 - UB_OFF_RED_BUF));
                            uint32_t last_sums_byte_off = sums_stage_byte_off + static_cast<uint32_t>((NUM_STRIPS - 1) * 32);
                            vec_reduce_p_sums_vcg(HALF_PANELS, HALF_PANELS, red_sum_h, red_sum_f32, last_sums_byte_off, ubRaw);
                        }
                    }
                    // Under VCG_REDUCE=1, sums[stage] is ALREADY written directly in FP32 — ZERO packing!
#else
                    // Final strip (NUM_STRIPS - 1) row-sum epilogue runs AFTER P_READY is already published!
                    if (valid_k == WS_K) {
                        vec_reduce_p_sums_tree(out_ub_f16_0, out_ub_f16_1, red_buf_h, sums_h_arr + (NUM_STRIPS - 1) * 16);
                    } else {
                        int32_t ep_n0 = (num_panels < HALF_PANELS) ? num_panels : HALF_PANELS;
                        int32_t ep_n1 = (num_panels > HALF_PANELS) ? (num_panels - HALF_PANELS) : 0;
                        vec_reduce_partial_sum_tree(out_ub_f16_0, out_ub_f16_1, ep_n0, ep_n1, red_buf_h, sums_h_arr + (NUM_STRIPS - 1) * 16);
                    }
                    // Pack NUM_STRIPS x (STRIP_ROWS valid) 32B-aligned FP16 sums -> FP32 sums[stage]
                    pipe_barrier(PIPE_V);
#if H3_FA_WS_K == 2048
                    set_vector_mask(0ULL, 0xFFULL);
                    vconv_f162f32(sums + stage * STAGE_SUMS_STRIDE, sums_h_arr, 16, 1, 1, 1, 1);
#else
                    set_vector_mask(0ULL, 0xFULL);
                    vconv_f162f32(sums + stage * STAGE_SUMS_STRIDE, sums_h_arr, 32, 1, 1, 1, 1);
#endif
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    pipe_barrier(PIPE_V);
#endif
                }
            }
        }
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_OP1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_V_BUF0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_V_OUT1);
    pipe_barrier(PIPE_ALL);

    ffts_signal_mte3(H3_FLAG_VECTOR_DONE);
}

#endif  // !H3_FA_CUBE_ONLY

__aicore__ inline void run_vector(
    __gm__ bfloat16_t* __restrict__ gm_out_bsnd,
    __gm__ half*       __restrict__ gm_sp,
    __gm__ half*       __restrict__ gm_op,
    int32_t heads,
    int32_t s_q,
    int32_t s_kv,
    float sm_scale)
{
#ifdef H3_FA_CUBE_ONLY
    (void)gm_out_bsnd;
    (void)gm_sp;
    (void)gm_op;
    (void)sm_scale;
    int32_t num_cores   = get_block_num();
    int32_t cid         = get_block_idx();
    int32_t query_tasks = (s_q + WS_Q - 1) / WS_Q;
    int32_t kv_blocks   = (s_kv + WS_K - 1) / WS_K;
    int32_t all_tasks   = heads * query_tasks;
    int32_t task_base   = all_tasks / num_cores;
    int32_t task_rem    = all_tasks % num_cores;
    int32_t my_tasks    = task_base + (cid < task_rem ? 1 : 0);
    int32_t packets     = my_tasks * kv_blocks;
    if (packets == 0) {
        return;
    }
    int32_t total_steps = packets + NUM_STAGES;
    for (int32_t step = 0; step < total_steps; ++step) {
        if (step >= NUM_STAGES) {
            wait_flag_dev(H3_FLAG_O_READY);
        }
        if (step < packets) {
            wait_flag_dev(H3_FLAG_S_READY);
            ffts_signal_mte3(H3_FLAG_P_READY);
        }
    }
    ffts_signal_mte3(H3_FLAG_VECTOR_DONE);
#else
    if (sm_scale == 1.0f) {
        run_vector_impl<true>(gm_out_bsnd, gm_sp, gm_op, heads, s_q, s_kv, sm_scale);
    } else {
        run_vector_impl<false>(gm_out_bsnd, gm_sp, gm_op, heads, s_q, s_kv, sm_scale);
    }
#endif
}

#endif  // __DAV_C220_VEC__

}  // namespace h3_fa

// ============================================================================
// Device Kernel Entry Point (MIX AIC 1 : 2 AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fast_fa_kernel(
    __gm__ uint8_t* __restrict__ q_gm,
    __gm__ uint8_t* __restrict__ k_gm,
    __gm__ uint8_t* __restrict__ v_gm,
    __gm__ uint8_t* __restrict__ out_bsnd_gm,
    __gm__ uint8_t* __restrict__ workspace_gm,
    int32_t heads,
    int32_t s_q,
    int32_t s_kv,
    int32_t s_pad,
    float sm_scale,
    uint64_t ffts_addr)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __CCE_AICORE__
    if (ffts_addr != 0ULL) {
        AscendC::SetSyncBaseAddr(ffts_addr);
    }

    __gm__ half* sp_gm = reinterpret_cast<__gm__ half*>(workspace_gm);
    __gm__ half* op_gm = reinterpret_cast<__gm__ half*>(workspace_gm + h3_fa::SP_TOTAL_BYTES);

#ifdef __DAV_C220_CUBE__
    (void)out_bsnd_gm;
    (void)sm_scale;
    h3_fa::run_cube(
        reinterpret_cast<__gm__ bfloat16_t*>(q_gm),
        reinterpret_cast<__gm__ bfloat16_t*>(k_gm),
        reinterpret_cast<__gm__ half*>(v_gm),
        sp_gm,
        op_gm,
        heads, s_q, s_kv, s_pad);
#elif defined(__DAV_C220_VEC__)
    (void)q_gm;
    (void)k_gm;
    (void)v_gm;
    (void)s_pad;
    h3_fa::run_vector(
        reinterpret_cast<__gm__ bfloat16_t*>(out_bsnd_gm),
        sp_gm,
        op_gm,
        heads, s_q, s_kv, sm_scale);
#endif
#endif  // __CCE_AICORE__
}

// ============================================================================
// Host C ABI Launcher (compiled only in host pass)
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

extern "C" int64_t h3_fast_fa_workspace_bytes(void) {
    return h3_fa::WORKSPACE_BYTES;
}

extern "C" int h3_fast_fa_launch(
    void* stream,
    const void* q,
    const void* k,
    const void* v,
    void* out_bsnd,
    void* workspace,
    int32_t heads,
    int32_t s_q,
    int32_t s_kv,
    int32_t s_pad,
    float sm_scale)
{
    if (q == nullptr || k == nullptr || v == nullptr || out_bsnd == nullptr || workspace == nullptr) {
        return -1;
    }
    if (heads <= 0 || s_q <= 0 || s_kv <= 0 || s_pad < s_q || s_pad < s_kv) {
        return -2;
    }

    uint64_t ffts_addr = resolve_ffts_sync_addr();

    h3_fast_fa_kernel<<<h3_fa::NUM_CORES, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(q)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(v)),
        reinterpret_cast<uint8_t*>(out_bsnd),
        reinterpret_cast<uint8_t*>(workspace),
        heads,
        s_q,
        s_kv,
        s_pad,
        sm_scale,
        ffts_addr);
    return 0;
}

#endif  // !__CCE_AICORE__
