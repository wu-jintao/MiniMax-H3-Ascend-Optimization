/**
 * h3_vae_fast_ops.cpp — Wave 12 Breakthrough D Pure 40-AIV DAV_2201 (Atlas A3 / Ascend910_9362)
 * Ultra-fast Fused Vector Kernels for the MiniMax-H3-Image 24-layer ViT2D VAE Decoder.
 *
 * Exports three clean, NPUGraph-capturable C ABI launchers in one shared library
 * (libh3_vae_fast_ops.so), all using exact IEEE-754 FP32 math and pure 40-AIV execution
 * (KERNEL_TYPE_AIV_ONLY, zero scalar GM loads, safe with -cce-aicore-dcci-insert-for-scalar=false):
 *
 *   1. h3_vae_qkv_norm_rope_bnsd_launch:
 *        Input:  qkv [B, S, H, 3*D] BF16 contiguous (per-head interleaved [q(64) | k(64) | v(64)])
 *                cos, sin [1, S, 1, D_rot] (or [S, D_rot]) contiguous, BF16 or FP32
 *        Output: q_out, k_out, v_out [B, H, S, D] BF16 contiguous (BNSD layout for SDPA)
 *        Math (exact match to image_vae.py _Attention):
 *          - Q, K: affine-free FP32 RMSNorm -> RNE BF16 -> NeoX split-half FP32 RoPE on [0:D_rot]
 *                  (general cos/sin halves, pass-through [D_rot:64]) -> RNE BF16 -> BNSD store
 *          - V:    direct MTE3 transpose-on-store from UB -> BNSD (zero PIPE_V overhead!)
 *        Supports: arbitrary B >= 1, S >= 1 (incl. odd S=261), 1 <= H <= 64, D == 64,
 *                  D_rot in {16, 32, 48, 64} (D_rot % 16 == 0), BF16 or FP32 cos/sin.
 *        UB budget: 182,784 B = 178.50 KiB <= 188 KiB (S_BLK=16, H_CHUNK=8, SUB_S=8).
 *
 *   2. h3_vae_res_scale_rmsnorm_launch:
 *        Fuses residual-scale-add + next RMSNorm in a single pass over [N, DIM] BF16:
 *          - Fused mode (y != nullptr, norm_out != nullptr):
 *              x_out    = bf16_rne(fp32(x) + fp32(y) * fp32(scale))     (in-place x_out == x safe!)
 *              norm_out = bf16_rne(fp32(x_out) * inv_rms(fp32(x_out)) * fp32(gamma))
 *          - Standalone RMSNorm (y == nullptr, norm_out != nullptr; e.g. block 0 norm1):
 *              norm_out = bf16_rne(fp32(x) * inv_rms(fp32(x)) * fp32(gamma))
 *          - Standalone residual-scale (y != nullptr, norm_out == nullptr; e.g. block 23 post-FF):
 *              x_out    = bf16_rne(fp32(x) + fp32(y) * fp32(scale))     (in-place x_out == x safe!)
 *        Supports: arbitrary N >= 1, 64 <= DIM <= 2048 (DIM % 64 == 0), BF16 or FP32 scale & gamma.
 *        Multi-row tiling (R_BLK=8 for DIM=1024 -> 16 KiB contiguous MTE2/MTE3 bursts!).
 *        UB budgets: fused 183,296 B (179.00 KiB), rms_only 142,336 B (139.00 KiB),
 *                    res_only 139,264 B (136.00 KiB).
 *
 *   3. h3_vae_swiglu_launch:
 *        Input:  proj [N, 2*INNER] BF16 contiguous ([gate | up])
 *        Output: out  [N, INNER]   BF16 contiguous
 *        Math:   out = bf16_rne((gate / (1.0f + exp(-gate))) * up) in exact IEEE-754 FP32.
 *        Supports: arbitrary N >= 1, INNER >= 64 (INNER % 64 == 0).
 *        Fast path (INNER <= 4096): 2 rows/tile for INNER=4096 -> 32 KiB MTE2 + 16 KiB MTE3 bursts!
 *        UB budget: 147,456 B = 144.00 KiB <= 188 KiB.
 *
 * Offline compilation on Atlas A3 (Ascend910_9362, CANN 9.2.1):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl \
 *     h3_vae_fast_ops.cpp -o libh3_vae_fast_ops.so
 */

#include <cstdint>
#include "kernel_operator.h"

namespace h3_vae {

[[maybe_unused]] static constexpr int32_t NUM_AIV = 40;

// Kernel 1 constants (D == 64 specialized)
[[maybe_unused]] static constexpr int32_t QKV_DIM     = 64;
[[maybe_unused]] static constexpr int32_t QKV_S_BLK   = 16;
[[maybe_unused]] static constexpr int32_t QKV_H_CHUNK = 8;
[[maybe_unused]] static constexpr int32_t QKV_SUB_S   = 8;
[[maybe_unused]] static constexpr int32_t QKV_NUM_SUB = QKV_S_BLK / QKV_SUB_S;       // 2
[[maybe_unused]] static constexpr int32_t QKV_N_SUB   = QKV_SUB_S * QKV_H_CHUNK;     // 64

// Kernel 2 constants (64 <= DIM <= 2048, DIM % 64 == 0)
[[maybe_unused]] static constexpr int32_t RN_MAX_D     = 2048;
[[maybe_unused]] static constexpr int32_t RN_MAX_R_BLK = 8;
[[maybe_unused]] static constexpr int32_t RN_TILE_ELEM = 8192;  // 8 * 1024 = 16 KiB BF16 / 32 KiB FP32

// Kernel 3 constants (INNER >= 64, INNER % 64 == 0)
[[maybe_unused]] static constexpr int32_t SW_C_BLK     = 4096;
[[maybe_unused]] static constexpr int32_t SW_FAST_ELEM = 8192;  // 2 * 4096 = 16 KiB out / 32 KiB proj

#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)

// ============================================================================
// KERNEL 1: Fused QKV [B, S, H, 3*64] -> QK-RMSNorm + NeoX RoPE -> BNSD [B, H, S, 64]
//
// Static UB Memory Map (182,784 B = 178.50 KiB <= 188.00 KiB, all 256B-aligned):
//        0 (49,152 B): in0       ([16, 8, 192] bf16 input ping slot 0)
//   49,152 (49,152 B): in1       ([16, 8, 192] bf16 input pong slot 1)
//   98,304 (16,384 B): out0      ([16, 8,  64] bf16 Q output slot 0)
//  114,688 (16,384 B): out1      ([16, 8,  64] bf16 K output slot 1)
//  131,072 (16,384 B): x_f32     ([64, 64] fp32 sub-chunk working buffer)
//  147,456 (16,384 B): sq_f32    ([64, 64] fp32 x^2; overlays tmp0(8K)+tmp1(8K) & cos_bf(2K)+sin_bf(2K)!)
//  163,840 ( 8,192 B): tmp2      ([64, 32] fp32 RoPE scratch b*cos1)
//  172,032 ( 4,096 B): cos_f32   ([16, 64] fp32 hoisted cos for active s-block)
//  176,128 ( 4,096 B): sin_f32   ([16, 64] fp32 hoisted sin for active s-block)
//  180,224 (   256 B): rms_f32   ([64] fp32 sum_sq -> inv_rms)
//  180,480 (   256 B): ones64    ([64] fp32 constant 1.0f)
//  180,736 ( 2,048 B): inv_brcb  ([64, 8] fp32 broadcasted inv_rms)
//  TOTAL = 182,784 B (178.50 KiB)
// ============================================================================
static constexpr uint32_t Q_UB_IN0      = 0;
static constexpr uint32_t Q_UB_IN1      = 49152;
static constexpr uint32_t Q_UB_OUT0     = 98304;
static constexpr uint32_t Q_UB_OUT1     = 114688;
static constexpr uint32_t Q_UB_X_F32    = 131072;
static constexpr uint32_t Q_UB_SQ_F32   = 147456;
static constexpr uint32_t Q_UB_TMP0     = Q_UB_SQ_F32;
static constexpr uint32_t Q_UB_TMP1     = Q_UB_SQ_F32 + 8192;
static constexpr uint32_t Q_UB_COS_BF   = Q_UB_SQ_F32;
static constexpr uint32_t Q_UB_SIN_BF   = Q_UB_SQ_F32 + 2048;
static constexpr uint32_t Q_UB_TMP2     = 163840;
static constexpr uint32_t Q_UB_COS_F32  = 172032;
static constexpr uint32_t Q_UB_SIN_F32  = 176128;
static constexpr uint32_t Q_UB_RMS_F32  = 180224;
static constexpr uint32_t Q_UB_ONES64   = 180480;
static constexpr uint32_t Q_UB_INV_BRCB = 180736;
static constexpr uint32_t Q_UB_POOL     = 182784;

static_assert(Q_UB_POOL <= 192512, "Kernel 1 UB pool exceeds safe 188 KiB budget");
static_assert((Q_UB_IN1 % 256) == 0 && (Q_UB_OUT0 % 256) == 0 && (Q_UB_X_F32 % 256) == 0 &&
              (Q_UB_COS_F32 % 256) == 0 && (Q_UB_INV_BRCB % 256) == 0,
              "Kernel 1 UB buffers must be 256B-aligned");

#define EV_Q_IN0   EVENT_ID0  // PIPE_V <-> PIPE_MTE2
#define EV_Q_IN1   EVENT_ID1  // PIPE_V <-> PIPE_MTE2
#define EV_Q_ROPE  EVENT_ID2  // PIPE_V <-> PIPE_MTE2 (cos/sin reload)
#define EV_Q_V0    EVENT_ID0  // PIPE_MTE2 -> PIPE_MTE3 & PIPE_MTE3 -> PIPE_MTE2
#define EV_Q_V1    EVENT_ID1  // PIPE_MTE2 -> PIPE_MTE3 & PIPE_MTE3 -> PIPE_MTE2
#define EV_Q_OUT0  EVENT_ID0  // PIPE_V <-> PIPE_MTE3 (Q store)
#define EV_Q_OUT1  EVENT_ID1  // PIPE_V <-> PIPE_MTE3 (K store)

__aicore__ inline void issue_vae_qkv_load(
    __ubuf__ half* dst_in,
    event_t ev_in,
    event_t ev_v,
    __gm__ half* __restrict__ gm_qkv,
    int32_t b,
    int32_t s0,
    int32_t valid_s,
    int32_t h0,
    int32_t hc_len,
    int32_t S,
    int32_t H)
{
    int64_t tok_idx = static_cast<int64_t>(b) * S + s0;
    int64_t src_off = (tok_idx * H + h0) * (3 * QKV_DIM);

    // Each head is 3*64 = 192 bf16 = 384 B = 12 blocks of 32B.
    uint16_t n_burst = static_cast<uint16_t>(valid_s);
    uint16_t len_blk = static_cast<uint16_t>(hc_len * 12);
    uint16_t src_gap = static_cast<uint16_t>((H - hc_len) * 12);

    wait_flag(PIPE_V, PIPE_MTE2, ev_in);
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev_v);
    if (src_gap == 0) {
        copy_gm_to_ubuf(dst_in, gm_qkv + src_off, 0, 1, static_cast<uint16_t>(n_burst * len_blk), 0, 0);
    } else {
        copy_gm_to_ubuf(dst_in, gm_qkv + src_off, 0, n_burst, len_blk, src_gap, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev_in);
    set_flag(PIPE_MTE2, PIPE_MTE3, ev_v);
}

__aicore__ inline void load_vae_rope_sblock(
    __gm__ uint8_t* __restrict__ gm_cos_u8,
    __gm__ uint8_t* __restrict__ gm_sin_u8,
    int32_t s0,
    int32_t valid_s,
    int32_t d_rot,
    int32_t rope_is_fp32,
    __ubuf__ half*  cos_bf,
    __ubuf__ half*  sin_bf,
    __ubuf__ float* cos_f32,
    __ubuf__ float* sin_f32,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    int64_t rope_elem_off = static_cast<int64_t>(s0) * d_rot;

    // Wait for prior PIPE_V to finish reading cos_f32/sin_f32 and sq_f32 (aliased as cos_bf/sin_bf).
    set_flag(PIPE_V, PIPE_MTE2, EV_Q_ROPE);
    wait_flag(PIPE_V, PIPE_MTE2, EV_Q_ROPE);

    if (rope_is_fp32 != 0) {
        uint16_t blks = static_cast<uint16_t>(valid_s * (d_rot >> 3));
        __gm__ float* gm_cos_f = reinterpret_cast<__gm__ float*>(gm_cos_u8) + rope_elem_off;
        __gm__ float* gm_sin_f = reinterpret_cast<__gm__ float*>(gm_sin_u8) + rope_elem_off;
        copy_gm_to_ubuf(cos_f32, gm_cos_f, 0, 1, blks, 0, 0);
        copy_gm_to_ubuf(sin_f32, gm_sin_f, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_Q_ROPE);
        wait_flag(PIPE_MTE2, PIPE_V, EV_Q_ROPE);
    } else {
        uint16_t blks = static_cast<uint16_t>(valid_s * (d_rot >> 4));
        __gm__ half* gm_cos_h = reinterpret_cast<__gm__ half*>(gm_cos_u8) + rope_elem_off;
        __gm__ half* gm_sin_h = reinterpret_cast<__gm__ half*>(gm_sin_u8) + rope_elem_off;
        copy_gm_to_ubuf(cos_bf, gm_cos_h, 0, 1, blks, 0, 0);
        copy_gm_to_ubuf(sin_bf, gm_sin_h, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_Q_ROPE);
        wait_flag(PIPE_MTE2, PIPE_V, EV_Q_ROPE);

        AscendC::UnaryRepeatParams rp_bf2f;
        rp_bf2f.dstBlkStride = 1;
        rp_bf2f.srcBlkStride = 1;
        rp_bf2f.dstRepStride = 8;
        rp_bf2f.srcRepStride = 4;

        uint8_t rep = static_cast<uint8_t>((valid_s * d_rot + 63) >> 6);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[Q_UB_COS_F32].ReinterpretCast<float>(),
            ubRaw[Q_UB_COS_BF].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            rep,
            rp_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[Q_UB_SIN_F32].ReinterpretCast<float>(),
            ubRaw[Q_UB_SIN_BF].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            rep,
            rp_bf2f);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void issue_vae_v_store(
    __gm__ half* __restrict__ gm_v_out,
    __ubuf__ half* src_qkv_in,
    event_t ev_v,
    int32_t b,
    int32_t s0,
    int32_t valid_s,
    int32_t h0,
    int32_t hc_len,
    int32_t S,
    int32_t H)
{
    uint16_t n_burst = static_cast<uint16_t>(valid_s);
    uint16_t src_gap = static_cast<uint16_t>(hc_len * 12 - 4);

    wait_flag(PIPE_MTE2, PIPE_MTE3, ev_v);
    for (int32_t lh = 0; lh < hc_len; ++lh) {
        int64_t dst_off = ((static_cast<int64_t>(b) * H + (h0 + lh)) * S + s0) * QKV_DIM;
        copy_ubuf_to_gm(
            gm_v_out + dst_off,
            src_qkv_in + (lh * 3 + 2) * QKV_DIM,
            0,
            n_burst,
            4,
            src_gap,
            0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, ev_v);
}

__aicore__ inline void issue_vae_qk_store(
    __gm__ half* __restrict__ gm_out,
    __ubuf__ half* src_out,
    event_t ev_out,
    int32_t b,
    int32_t s0,
    int32_t valid_s,
    int32_t h0,
    int32_t hc_len,
    int32_t S,
    int32_t H)
{
    uint16_t n_burst = static_cast<uint16_t>(valid_s);
    uint16_t src_gap = static_cast<uint16_t>((hc_len - 1) * 4);

    wait_flag(PIPE_V, PIPE_MTE3, ev_out);
    for (int32_t lh = 0; lh < hc_len; ++lh) {
        int64_t dst_off = ((static_cast<int64_t>(b) * H + (h0 + lh)) * S + s0) * QKV_DIM;
        if (src_gap == 0) {
            copy_ubuf_to_gm(
                gm_out + dst_off,
                src_out + lh * QKV_DIM,
                0,
                1,
                static_cast<uint16_t>(n_burst * 4),
                0,
                0);
        } else {
            copy_ubuf_to_gm(
                gm_out + dst_off,
                src_out + lh * QKV_DIM,
                0,
                n_burst,
                4,
                src_gap,
                0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_V, ev_out);
}

// Compute Q (kind_byte_off = 0, release_in = false) or K (kind_byte_off = 128, release_in = true)
// for tile [valid_s, hc_len, 64] BF16 -> affine-free RMSNorm -> BF16 -> NeoX FP32 RoPE -> BF16.
__aicore__ inline void compute_vae_qk_tile(
    int32_t hc_len,
    int32_t valid_s,
    int32_t d_rot,
    float eps,
    uint32_t in_byte_off,
    uint32_t kind_byte_off,
    uint32_t out_byte_off,
    event_t ev_in,
    event_t ev_out,
    bool wait_in,
    bool release_in,
    __ubuf__ float* x_f32,
    __ubuf__ float* sq_f32,
    __ubuf__ float* tmp0,
    __ubuf__ float* tmp1,
    __ubuf__ float* tmp2,
    __ubuf__ float* cos_f32,
    __ubuf__ float* sin_f32,
    __ubuf__ float* rms_f32,
    __ubuf__ float* ones64,
    __ubuf__ float* inv_brcb,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    float inv64  = 1.0f / 64.0f;  // Exact IEEE-754 power of 2 (0.015625f)
    float eps_f  = eps;
    float zero_f = 0.0f;

    int32_t  half_rot     = d_rot >> 1;  // 8, 16, 24, or 32
    uint64_t half_mask    = (1ULL << half_rot) - 1ULL;
    uint8_t  x_row_rep    = static_cast<uint8_t>(hc_len * 8);
    uint8_t  rope_row_rep = static_cast<uint8_t>(d_rot >> 3);  // 2, 4, 6, or 8

    // De-interleaving Cast: stride 12 blocks (384 B = 192 bf16 = [q|k|v]) -> contiguous 8 blocks (256 B = 64 fp32)!
    AscendC::UnaryRepeatParams rp_qkv_bf2f;
    rp_qkv_bf2f.dstBlkStride = 1;
    rp_qkv_bf2f.srcBlkStride = 1;
    rp_qkv_bf2f.dstRepStride = 8;
    rp_qkv_bf2f.srcRepStride = 12;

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

    AscendC::UnaryRepeatParams rp_f2f;
    rp_f2f.dstBlkStride = 1;
    rp_f2f.srcBlkStride = 1;
    rp_f2f.dstRepStride = 8;
    rp_f2f.srcRepStride = 8;

    if (wait_in) {
        wait_flag(PIPE_MTE2, PIPE_V, ev_in);
    }
    wait_flag(PIPE_MTE3, PIPE_V, ev_out);

    for (int32_t sub = 0; sub < QKV_NUM_SUB; ++sub) {
        int32_t sub_s0    = sub * QKV_SUB_S;
        int32_t sub_valid = valid_s - sub_s0;
        if (sub_valid <= 0) {
            break;
        }
        if (sub_valid > QKV_SUB_S) {
            sub_valid = QKV_SUB_S;
        }
        bool is_last_sub = (sub_s0 + QKV_SUB_S >= valid_s);

        int32_t  valid_vecs = sub_valid * hc_len;  // 1 .. 64
        uint8_t  vecs_u8    = static_cast<uint8_t>(valid_vecs);
        uint8_t  sv_u8      = static_cast<uint8_t>(sub_valid);
        uint8_t  brcb_rep   = static_cast<uint8_t>((valid_vecs + 7) >> 3);

        uint32_t cur_in_b   = in_byte_off + static_cast<uint32_t>(sub_s0 * hc_len * 3 * QKV_DIM * 2) + kind_byte_off;
        uint32_t cur_out_b  = out_byte_off + static_cast<uint32_t>(sub_s0 * hc_len * QKV_DIM * 2);

        // 1) De-interleave [q|k|v] BF16 -> packed FP32 [valid_vecs, 64] in ONE Cast!
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[Q_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[cur_in_b].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            vecs_u8,
            rp_qkv_bf2f);
        if (release_in && is_last_sub) {
            set_flag(PIPE_V, PIPE_MTE2, ev_in);
        }
        vector_dup(rms_f32, zero_f, 1, 1, 1, 8, 1);
        pipe_barrier(PIPE_V);

        // 2) Affine-free exact IEEE-754 FP32 RMSNorm (D = 64 -> 1 single vcadd per head!)
        vmul(sq_f32, x_f32, x_f32, vecs_u8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vcadd(rms_f32, sq_f32, vecs_u8, 1, 1, 8, false);
        pipe_barrier(PIPE_V);

        vmuls(rms_f32, rms_f32, inv64, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(rms_f32, rms_f32, eps_f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        AscendC::Sqrt<float, false>(
            ubRaw[Q_UB_RMS_F32].ReinterpretCast<float>(),
            ubRaw[Q_UB_RMS_F32].ReinterpretCast<float>(),
            static_cast<uint64_t>(64),
            1,
            rp_f2f);
        pipe_barrier(PIPE_V);
        vdiv(rms_f32, ones64, rms_f32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(inv_brcb),
              reinterpret_cast<__ubuf__ uint32_t*>(rms_f32),
              1, 8, brcb_rep);
        pipe_barrier(PIPE_V);

        vmul(x_f32, x_f32, inv_brcb, vecs_u8, 1, 1, 0, 8, 8, 1);
        pipe_barrier(PIPE_V);

        // 3) Round normalized Q/K to BF16 (exact match to _fp32_norm return dtype) and re-widen to FP32.
        //    Columns [d_rot : 64] remain untouched in x_f32 through step 4 (exact pass-through!).
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[cur_out_b].ReinterpretCast<bfloat16_t>(),
            ubRaw[Q_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            vecs_u8,
            rp_f2bf);
        pipe_barrier(PIPE_V);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[Q_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[cur_out_b].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            vecs_u8,
            rp_bf2f);
        pipe_barrier(PIPE_V);

        // 4) NeoX split-half FP32 RoPE on [0 : d_rot]:
        //      out[0 : half]     = a * cos[0 : half]    - b * sin[0 : half]
        //      out[half : d_rot] = b * cos[half : d_rot] + a * sin[half : d_rot]
        //      out[d_rot : 64]   = x_f32[d_rot : 64] (preserved by half_mask!)
        __ubuf__ float* cos_sub = cos_f32 + sub_s0 * d_rot;
        __ubuf__ float* sin_sub = sin_f32 + sub_s0 * d_rot;

        set_vector_mask(0ULL, half_mask);

        for (int32_t lh = 0; lh < hc_len; ++lh) {
            __ubuf__ float* a_h = x_f32 + lh * QKV_DIM;
            __ubuf__ float* b_h = a_h + half_rot;
            int32_t t_off = lh * sub_valid * 32;
            vmul(tmp0 + t_off, a_h, cos_sub,            sv_u8, 1, 1, 1, 4, x_row_rep, rope_row_rep);
            vmul(tmp1 + t_off, b_h, sin_sub,            sv_u8, 1, 1, 1, 4, x_row_rep, rope_row_rep);
            vmul(tmp2 + t_off, b_h, cos_sub + half_rot, sv_u8, 1, 1, 1, 4, x_row_rep, rope_row_rep);
        }
        pipe_barrier(PIPE_V);

        vsub(tmp0, tmp0, tmp1, vecs_u8, 1, 1, 1, 4, 4, 4);
        pipe_barrier(PIPE_V);

        for (int32_t lh = 0; lh < hc_len; ++lh) {
            __ubuf__ float* a_h = x_f32 + lh * QKV_DIM;
            int32_t t_off = lh * sub_valid * 32;
            vmul(tmp1 + t_off, a_h, sin_sub + half_rot, sv_u8, 1, 1, 1, 4, x_row_rep, rope_row_rep);
        }
        pipe_barrier(PIPE_V);

        // Write rotated halves directly back into x_f32 (x_f32[:, d_rot:64] untouched!)
        for (int32_t lh = 0; lh < hc_len; ++lh) {
            __ubuf__ float* a_h = x_f32 + lh * QKV_DIM;
            __ubuf__ float* b_h = a_h + half_rot;
            int32_t t_off = lh * sub_valid * 32;
            vadds(a_h, tmp0 + t_off, zero_f,       sv_u8, 1, 1,    x_row_rep, 4);
            vadd (b_h, tmp2 + t_off, tmp1 + t_off, sv_u8, 1, 1, 1, x_row_rep, 4, 4);
        }

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        // 5) Final RNE BF16 cast of all 64 lanes into out_bf
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[cur_out_b].ReinterpretCast<bfloat16_t>(),
            ubRaw[Q_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            vecs_u8,
            rp_f2bf);
        pipe_barrier(PIPE_V);
    }

    set_flag(PIPE_V, PIPE_MTE3, ev_out);
}

__aicore__ inline void run_vae_qkv_norm_rope_bnsd(
    __gm__ half*    __restrict__ gm_qkv,
    __gm__ uint8_t* __restrict__ gm_cos_u8,
    __gm__ uint8_t* __restrict__ gm_sin_u8,
    __gm__ half*    __restrict__ gm_q_out,
    __gm__ half*    __restrict__ gm_k_out,
    __gm__ half*    __restrict__ gm_v_out,
    int32_t B,
    int32_t S,
    int32_t H,
    int32_t d_rot,
    int32_t rope_is_fp32,
    float eps)
{
    int32_t num_aiv     = get_block_num();
    int32_t pid         = get_block_idx();
    int32_t num_sb      = (S + QKV_S_BLK - 1) / QKV_S_BLK;
    int32_t num_hc      = (H + QKV_H_CHUNK - 1) / QKV_H_CHUNK;
    int32_t total_tiles = B * num_sb * num_hc;

    int32_t t_base  = total_tiles / num_aiv;
    int32_t t_rem   = total_tiles % num_aiv;
    int32_t t_start = pid * t_base + (pid < t_rem ? pid : t_rem);
    int32_t t_count = t_base + (pid < t_rem ? 1 : 0);

    if (t_count <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, Q_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ half*  ub_in0   = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_IN0);
    __ubuf__ half*  ub_in1   = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_IN1);
    __ubuf__ half*  ub_out0  = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_OUT0);
    __ubuf__ half*  ub_out1  = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_OUT1);
    __ubuf__ float* x_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_X_F32);
    __ubuf__ float* sq_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_SQ_F32);
    __ubuf__ float* tmp0     = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_TMP0);
    __ubuf__ float* tmp1     = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_TMP1);
    __ubuf__ half*  cos_bf   = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_COS_BF);
    __ubuf__ half*  sin_bf   = reinterpret_cast<__ubuf__ half*> (ub_base + Q_UB_SIN_BF);
    __ubuf__ float* tmp2     = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_TMP2);
    __ubuf__ float* cos_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_COS_F32);
    __ubuf__ float* sin_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_SIN_F32);
    __ubuf__ float* rms_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_RMS_F32);
    __ubuf__ float* ones64   = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_ONES64);
    __ubuf__ float* inv_brcb = reinterpret_cast<__ubuf__ float*>(ub_base + Q_UB_INV_BRCB);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    float one_f = 1.0f;
    vector_dup(ones64, one_f, 1, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);

    // Initialize ping-pong sync locks
    set_flag(PIPE_V, PIPE_MTE2, EV_Q_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_Q_IN1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_Q_V0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_Q_V1);
    set_flag(PIPE_MTE3, PIPE_V, EV_Q_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_Q_OUT1);

    // Prime tile 0 into slot 0
    {
        int32_t bs0     = t_start / num_hc;
        int32_t hc0     = t_start - bs0 * num_hc;
        int32_t b0      = bs0 / num_sb;
        int32_t sb0     = bs0 - b0 * num_sb;
        int32_t s0      = sb0 * QKV_S_BLK;
        int32_t valid_s = S - s0;
        if (valid_s > QKV_S_BLK) valid_s = QKV_S_BLK;
        int32_t h0      = hc0 * QKV_H_CHUNK;
        int32_t hc_len  = H - h0;
        if (hc_len > QKV_H_CHUNK) hc_len = QKV_H_CHUNK;
        issue_vae_qkv_load(ub_in0, EV_Q_IN0, EV_Q_V0, gm_qkv, b0, s0, valid_s, h0, hc_len, S, H);
    }

    int32_t cur_sb = -1;

    for (int32_t ti = 0; ti < t_count; ++ti) {
        int32_t tid     = t_start + ti;
        int32_t side    = ti & 1;

        int32_t bs      = tid / num_hc;
        int32_t hc      = tid - bs * num_hc;
        int32_t b       = bs / num_sb;
        int32_t sb      = bs - b * num_sb;
        int32_t s0      = sb * QKV_S_BLK;
        int32_t valid_s = S - s0;
        if (valid_s > QKV_S_BLK) valid_s = QKV_S_BLK;
        int32_t h0      = hc * QKV_H_CHUNK;
        int32_t hc_len  = H - h0;
        if (hc_len > QKV_H_CHUNK) hc_len = QKV_H_CHUNK;

        // Reload cos/sin BEFORE prefetching next tile so tiny L2 rope load never queues behind 48 KiB MTE2!
        if (sb != cur_sb) {
            cur_sb = sb;
            load_vae_rope_sblock(
                gm_cos_u8, gm_sin_u8, s0, valid_s, d_rot, rope_is_fp32,
                cos_bf, sin_bf, cos_f32, sin_f32, ubRaw);
        }

        // Prefetch tile ti + 1 into opposite slot while computing tile ti!
        if (ti + 1 < t_count) {
            int32_t ntid     = tid + 1;
            int32_t nside    = side ^ 1;
            int32_t nbs      = ntid / num_hc;
            int32_t nhc      = ntid - nbs * num_hc;
            int32_t nb       = nbs / num_sb;
            int32_t nsb      = nbs - nb * num_sb;
            int32_t ns0      = nsb * QKV_S_BLK;
            int32_t nvalid_s = S - ns0;
            if (nvalid_s > QKV_S_BLK) nvalid_s = QKV_S_BLK;
            int32_t nh0      = nhc * QKV_H_CHUNK;
            int32_t nhc_len  = H - nh0;
            if (nhc_len > QKV_H_CHUNK) nhc_len = QKV_H_CHUNK;

            __ubuf__ half* in_next = (nside == 0) ? ub_in0   : ub_in1;
            event_t ev_in_next     = (nside == 0) ? EV_Q_IN0 : EV_Q_IN1;
            event_t ev_v_next      = (nside == 0) ? EV_Q_V0  : EV_Q_V1;
            issue_vae_qkv_load(in_next, ev_in_next, ev_v_next, gm_qkv, nb, ns0, nvalid_s, nh0, nhc_len, S, H);
        }

        uint32_t in_byte_off = (side == 0) ? Q_UB_IN0 : Q_UB_IN1;
        __ubuf__ half* in_ub = (side == 0) ? ub_in0   : ub_in1;
        event_t ev_in        = (side == 0) ? EV_Q_IN0 : EV_Q_IN1;
        event_t ev_v         = (side == 0) ? EV_Q_V0  : EV_Q_V1;

        // 1) Launch direct MTE3 transpose-on-store for V from in_ub (overlaps with Q & K compute!)
        issue_vae_v_store(gm_v_out, in_ub, ev_v, b, s0, valid_s, h0, hc_len, S, H);

        // 2) Compute Q -> out0, then launch MTE3 Q store
        compute_vae_qk_tile(
            hc_len, valid_s, d_rot, eps,
            in_byte_off, 0U, Q_UB_OUT0,
            ev_in, EV_Q_OUT0, true, false,
            x_f32, sq_f32, tmp0, tmp1, tmp2,
            cos_f32, sin_f32, rms_f32, ones64, inv_brcb, ubRaw);
        issue_vae_qk_store(gm_q_out, ub_out0, EV_Q_OUT0, b, s0, valid_s, h0, hc_len, S, H);

        // 3) Compute K -> out1 (releases ev_in immediately after last Cast!), then launch MTE3 K store
        compute_vae_qk_tile(
            hc_len, valid_s, d_rot, eps,
            in_byte_off, static_cast<uint32_t>(QKV_DIM * 2), Q_UB_OUT1,
            ev_in, EV_Q_OUT1, false, true,
            x_f32, sq_f32, tmp0, tmp1, tmp2,
            cos_f32, sin_f32, rms_f32, ones64, inv_brcb, ubRaw);
        issue_vae_qk_store(gm_k_out, ub_out1, EV_Q_OUT1, b, s0, valid_s, h0, hc_len, S, H);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_Q_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_Q_IN1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_Q_V0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_Q_V1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_Q_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_Q_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 2A/2B/2C: Fused Residual + Scale + RMSNorm (and Standalone Modes)
// ============================================================================

// Shared helper: hoist a 1D parameter vector [D] (BF16 or FP32) into dst_f32 (using param_bf scratch).
__aicore__ inline void hoist_1d_param_f32(
    __gm__ uint8_t* __restrict__ gm_param_u8,
    int32_t D,
    int32_t is_fp32,
    uint32_t dst_f32_off,
    uint32_t scratch_bf_off,
    __ubuf__ float* dst_f32,
    __ubuf__ half*  scratch_bf,
    event_t ev_param,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    if (is_fp32 != 0) {
        uint16_t blks = static_cast<uint16_t>(D >> 3);  // D * 4 / 32
        copy_gm_to_ubuf(dst_f32, reinterpret_cast<__gm__ float*>(gm_param_u8), 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev_param);
        wait_flag(PIPE_MTE2, PIPE_V, ev_param);
    } else {
        uint16_t blks = static_cast<uint16_t>(D >> 4);  // D * 2 / 32
        uint8_t  rep  = static_cast<uint8_t>(D >> 6);   // D / 64
        copy_gm_to_ubuf(scratch_bf, reinterpret_cast<__gm__ half*>(gm_param_u8), 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev_param);
        wait_flag(PIPE_MTE2, PIPE_V, ev_param);

        AscendC::UnaryRepeatParams rp_bf2f;
        rp_bf2f.dstBlkStride = 1;
        rp_bf2f.srcBlkStride = 1;
        rp_bf2f.dstRepStride = 8;
        rp_bf2f.srcRepStride = 4;

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[dst_f32_off].ReinterpretCast<float>(),
            ubRaw[scratch_bf_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            rep,
            rp_bf2f);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev_param);
        wait_flag(PIPE_V, PIPE_MTE2, ev_param);
    }
}

// Shared helper: exact IEEE-754 FP32 RMSNorm over `cr` contiguous rows [cr, D] in x_f32 -> in-place x_f32.
// `tmp_f32` holds [cr, D] scratch; `red_buf` holds >= 2048 B (8 * 64 floats).
__aicore__ inline void compute_multirow_rmsnorm_inplace(
    int32_t cr,
    int32_t D,
    uint8_t n_rep,
    float eps,
    uint32_t sum_byte_off,
    __ubuf__ float* x_f32,
    __ubuf__ float* tmp_f32,
    __ubuf__ float* gamma_f32,
    __ubuf__ float* red_buf,
    __ubuf__ float* sum_f32,
    __ubuf__ float* d_vec64,
    __ubuf__ float* ones64,
    __ubuf__ float* brcb_inv,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    float zero_f = 0.0f;
    float eps_f  = eps;

    AscendC::UnaryRepeatParams rp_f2f;
    rp_f2f.dstBlkStride = 1;
    rp_f2f.srcBlkStride = 1;
    rp_f2f.dstRepStride = 8;
    rp_f2f.srcRepStride = 8;

    uint8_t total_rep = static_cast<uint8_t>(cr * static_cast<int32_t>(n_rep));

    vmul(tmp_f32, x_f32, x_f32, total_rep, 1, 1, 1, 8, 8, 8);
    vector_dup(sum_f32, zero_f, 1, 1, 1, 8, 1);
    if ((n_rep & 7U) != 0U) {
        vector_dup(red_buf, zero_f, static_cast<uint8_t>(cr), 1, 1, 8, 1);
    }
    pipe_barrier(PIPE_V);

    // Fast path for D in {512, 1024, 1536, 2048}: 2 single vcadd instructions reduce ALL cr rows!
    if ((n_rep & 7U) == 0U && n_rep <= 32U) {
        vcadd(red_buf, tmp_f32, total_rep, 1, 1, 8, false);
        pipe_barrier(PIPE_V);
        uint64_t red_mask = (1ULL << static_cast<uint32_t>(n_rep)) - 1ULL;
        uint8_t  red_rep_stride = static_cast<uint8_t>(n_rep >> 3);
        set_vector_mask(0ULL, red_mask);
        vcadd(sum_f32, red_buf, static_cast<uint8_t>(cr), 1, 1, red_rep_stride, false);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);
    } else {
        for (int32_t r = 0; r < cr; ++r) {
            vcadd(red_buf + r * 64, tmp_f32 + r * D, n_rep, 1, 1, 8, false);
        }
        pipe_barrier(PIPE_V);
        vcadd(sum_f32, red_buf, static_cast<uint8_t>(cr), 1, 1, 8, false);
        pipe_barrier(PIPE_V);
    }

    // Exact IEEE-754 inv_rms = 1 / sqrt(sum_sq / D + eps) for all cr <= 8 rows in ONE 64-lane vector!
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

    // Apply (x_f32 * inv_rms) * gamma_f32 (preserving exact FP32 associativity)
    for (int32_t r = 0; r < cr; ++r) {
        vmul(x_f32 + r * D, x_f32 + r * D, brcb_inv + r * 8, n_rep, 1, 1, 0, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    for (int32_t r = 0; r < cr; ++r) {
        vmul(x_f32 + r * D, x_f32 + r * D, gamma_f32, n_rep, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// ---- KERNEL 2A: Fused Residual + Optional y_bias + Scale + RMSNorm ----
// Static UB Map (191,488 B = 187.00 KiB <= 188.00 KiB, all 256B-aligned):
//        0 ( 8,192 B): scale_f32  ([<=2048] fp32 hoisted scale)
//    8,192 ( 8,192 B): gamma_f32  ([<=2048] fp32 hoisted gamma)
//   16,384 (16,384 B): buf_x0     ([<=8192] bf16 x in & x_out out, slot 0)
//   32,768 (16,384 B): buf_x1     ([<=8192] bf16 x in & x_out out, slot 1)
//   49,152 (16,384 B): buf_y0     ([<=8192] bf16 y in, slot 0)
//   65,536 (16,384 B): buf_y1     ([<=8192] bf16 y in, slot 1)
//   81,920 (16,384 B): buf_n0     ([<=8192] bf16 norm_out out, slot 0)
//   98,304 (16,384 B): buf_n1     ([<=8192] bf16 norm_out out, slot 1)
//  114,688 (32,768 B): x_f32      ([<=8192] fp32)
//  147,456 (32,768 B): tmp_f32    ([<=8192] fp32; overlays prologue param_bf)
//  180,224 ( 2,048 B): red_buf    ([8, 64] fp32 partial sums)
//  182,272 (   256 B): sum_f32    ([64] fp32)
//  182,528 (   256 B): d_vec64    ([64] fp32)
//  182,784 (   256 B): ones64     ([64] fp32)
//  183,040 (   256 B): brcb_inv   ([8, 8] fp32)
//  183,296 ( 8,192 B): bias_f32   ([<=2048] fp32 hoisted optional y_bias)
//  TOTAL = 191,488 B (187.00 KiB)
static constexpr uint32_t F_UB_SCALE_F32 = 0;
static constexpr uint32_t F_UB_GAMMA_F32 = 8192;
static constexpr uint32_t F_UB_X0        = 16384;
static constexpr uint32_t F_UB_X1        = 32768;
static constexpr uint32_t F_UB_Y0        = 49152;
static constexpr uint32_t F_UB_Y1        = 65536;
static constexpr uint32_t F_UB_N0        = 81920;
static constexpr uint32_t F_UB_N1        = 98304;
static constexpr uint32_t F_UB_X_F32     = 114688;
static constexpr uint32_t F_UB_TMP_F32   = 147456;
static constexpr uint32_t F_UB_RED_BUF   = 180224;
static constexpr uint32_t F_UB_SUM_F32   = 182272;
static constexpr uint32_t F_UB_D_VEC64   = 182528;
static constexpr uint32_t F_UB_ONES64    = 182784;
static constexpr uint32_t F_UB_BRCB_INV  = 183040;
static constexpr uint32_t F_UB_BIAS_F32  = 183296;
static constexpr uint32_t F_UB_POOL      = 191488;

static_assert(F_UB_POOL <= 192512, "Kernel 2A UB pool exceeds safe 188 KiB budget");
static_assert((F_UB_BIAS_F32 % 256) == 0, "Kernel 2A bias_f32 must be 256B-aligned");

#define EV_F_X_REUSE0 EVENT_ID0  // PIPE_MTE3 -> PIPE_MTE2
#define EV_F_X_REUSE1 EVENT_ID1  // PIPE_MTE3 -> PIPE_MTE2
#define EV_F_X_IN0    EVENT_ID0  // PIPE_MTE2 -> PIPE_V
#define EV_F_X_IN1    EVENT_ID1  // PIPE_MTE2 -> PIPE_V
#define EV_F_Y_IN0    EVENT_ID2  // PIPE_V <-> PIPE_MTE2
#define EV_F_Y_IN1    EVENT_ID3  // PIPE_V <-> PIPE_MTE2
#define EV_F_X_OUT0   EVENT_ID0  // PIPE_V -> PIPE_MTE3
#define EV_F_X_OUT1   EVENT_ID1  // PIPE_V -> PIPE_MTE3
#define EV_F_N_OUT0   EVENT_ID2  // PIPE_V <-> PIPE_MTE3
#define EV_F_N_OUT1   EVENT_ID3  // PIPE_V <-> PIPE_MTE3
#define EV_F_PARAM    EVENT_ID6  // prologue hoist

__aicore__ inline void run_res_scale_rmsnorm_fused(
    __gm__ half*    __restrict__ gm_x,
    __gm__ half*    __restrict__ gm_y,
    __gm__ uint8_t* __restrict__ gm_y_bias_u8,
    __gm__ uint8_t* __restrict__ gm_scale_u8,
    __gm__ uint8_t* __restrict__ gm_gamma_u8,
    __gm__ half*    __restrict__ gm_x_out,
    __gm__ half*    __restrict__ gm_norm_out,
    int32_t N,
    int32_t D,
    int32_t bias_is_fp32,
    int32_t scale_is_fp32,
    int32_t gamma_is_fp32,
    float eps)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = N / num_aiv;
    int32_t rem_rows  = N % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    int32_t r_blk = RN_TILE_ELEM / D;
    if (r_blk > RN_MAX_R_BLK) r_blk = RN_MAX_R_BLK;
    if (r_blk < 1)            r_blk = 1;
    int32_t num_chunks = (row_count + r_blk - 1) / r_blk;
    uint8_t n_rep      = static_cast<uint8_t>(D >> 6);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, F_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* scale_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_SCALE_F32);
    __ubuf__ float* gamma_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_GAMMA_F32);
    __ubuf__ half*  buf_x0    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_X0);
    __ubuf__ half*  buf_x1    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_X1);
    __ubuf__ half*  buf_y0    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_Y0);
    __ubuf__ half*  buf_y1    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_Y1);
    __ubuf__ half*  buf_n0    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_N0);
    __ubuf__ half*  buf_n1    = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_N1);
    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_X_F32);
    __ubuf__ float* tmp_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_TMP_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + F_UB_TMP_F32);
    __ubuf__ float* red_buf   = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_RED_BUF);
    __ubuf__ float* sum_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_SUM_F32);
    __ubuf__ float* d_vec64   = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_D_VEC64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_ONES64);
    __ubuf__ float* brcb_inv  = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_BRCB_INV);
    __ubuf__ float* bias_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + F_UB_BIAS_F32);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    float one_f = 1.0f;
    float d_f   = static_cast<float>(D);
    vector_dup(ones64,  one_f, 1, 1, 1, 8, 1);
    vector_dup(d_vec64, d_f,   1, 1, 1, 8, 1);

    // Hoist scale, gamma, and optional y_bias ONCE per AIV!
    bool has_bias = (gm_y_bias_u8 != nullptr);
    hoist_1d_param_f32(gm_scale_u8, D, scale_is_fp32, F_UB_SCALE_F32, F_UB_TMP_F32,
                       scale_f32, param_bf, EV_F_PARAM, ubRaw);
    hoist_1d_param_f32(gm_gamma_u8, D, gamma_is_fp32, F_UB_GAMMA_F32, F_UB_TMP_F32,
                       gamma_f32, param_bf, EV_F_PARAM, ubRaw);
    if (has_bias) {
        hoist_1d_param_f32(gm_y_bias_u8, D, bias_is_fp32, F_UB_BIAS_F32, F_UB_TMP_F32,
                           bias_f32, param_bf, EV_F_PARAM, ubRaw);
    }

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

    // Init ping-pong locks
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_F_X_REUSE0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_F_X_REUSE1);
    set_flag(PIPE_V, PIPE_MTE2, EV_F_Y_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_F_Y_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_F_N_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_F_N_OUT1);

    // Prefetch chunk 0 into slot 0
    {
        int32_t cr0 = (row_count < r_blk) ? row_count : r_blk;
        uint16_t blks0 = static_cast<uint16_t>(cr0 * (D >> 4));
        int64_t off0   = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_F_X_REUSE0);
        copy_gm_to_ubuf(buf_x0, gm_x + off0, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_F_X_IN0);

        wait_flag(PIPE_V, PIPE_MTE2, EV_F_Y_IN0);
        copy_gm_to_ubuf(buf_y0, gm_y + off0, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_F_Y_IN0);
    }

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        int32_t side   = ci & 1;
        int32_t r0_loc = ci * r_blk;
        int32_t row0   = row_start + r0_loc;
        int32_t cr     = row_count - r0_loc;
        if (cr > r_blk) cr = r_blk;

        // Prefetch chunk ci + 1 into opposite slot
        if (ci + 1 < num_chunks) {
            int32_t nside  = side ^ 1;
            int32_t nr0    = (ci + 1) * r_blk;
            int32_t ncr    = row_count - nr0;
            if (ncr > r_blk) ncr = r_blk;
            uint16_t nblks = static_cast<uint16_t>(ncr * (D >> 4));
            int64_t  noff  = static_cast<int64_t>(row_start + nr0) * D;

            __ubuf__ half* nx = (nside == 0) ? buf_x0 : buf_x1;
            __ubuf__ half* ny = (nside == 0) ? buf_y0 : buf_y1;
            event_t ev_xr     = (nside == 0) ? EV_F_X_REUSE0 : EV_F_X_REUSE1;
            event_t ev_xi     = (nside == 0) ? EV_F_X_IN0    : EV_F_X_IN1;
            event_t ev_yi     = (nside == 0) ? EV_F_Y_IN0    : EV_F_Y_IN1;

            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_xr);
            copy_gm_to_ubuf(nx, gm_x + noff, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_xi);

            wait_flag(PIPE_V, PIPE_MTE2, ev_yi);
            copy_gm_to_ubuf(ny, gm_y + noff, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_yi);
        }

        uint32_t x_off  = (side == 0) ? F_UB_X0 : F_UB_X1;
        uint32_t y_off  = (side == 0) ? F_UB_Y0 : F_UB_Y1;
        uint32_t n_off  = (side == 0) ? F_UB_N0 : F_UB_N1;
        __ubuf__ half* x_ub = (side == 0) ? buf_x0 : buf_x1;
        __ubuf__ half* n_ub = (side == 0) ? buf_n0 : buf_n1;
        event_t ev_xr   = (side == 0) ? EV_F_X_REUSE0 : EV_F_X_REUSE1;
        event_t ev_xi   = (side == 0) ? EV_F_X_IN0    : EV_F_X_IN1;
        event_t ev_yi   = (side == 0) ? EV_F_Y_IN0    : EV_F_Y_IN1;
        event_t ev_xo   = (side == 0) ? EV_F_X_OUT0   : EV_F_X_OUT1;
        event_t ev_no   = (side == 0) ? EV_F_N_OUT0   : EV_F_N_OUT1;

        uint8_t  total_rep = static_cast<uint8_t>(cr * static_cast<int32_t>(n_rep));
        uint16_t blks      = static_cast<uint16_t>(cr * (D >> 4));
        int64_t  row_off   = static_cast<int64_t>(row0) * D;

        // 1) Gated residual: x_f32 = fp32(x) + (fp32(y) [+ bias_f32]) * scale_f32
        wait_flag(PIPE_MTE2, PIPE_V, ev_xi);
        wait_flag(PIPE_MTE2, PIPE_V, ev_yi);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[F_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[F_UB_TMP_F32].ReinterpretCast<float>(),
            ubRaw[y_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_yi);
        pipe_barrier(PIPE_V);

        if (has_bias) {
            for (int32_t r = 0; r < cr; ++r) {
                vadd(tmp_f32 + r * D, tmp_f32 + r * D, bias_f32, n_rep, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }
        for (int32_t r = 0; r < cr; ++r) {
            vmul(tmp_f32 + r * D, tmp_f32 + r * D, scale_f32, n_rep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vadd(x_f32, x_f32, tmp_f32, total_rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // 2) Round x_out to BF16 (in-place into x_ub), re-cast back to x_f32, launch MTE3 x_out!
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[F_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            total_rep,
            rp_f2bf);
        pipe_barrier(PIPE_V);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[F_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE3, ev_xo);
        wait_flag(PIPE_V, PIPE_MTE3, ev_xo);
        copy_ubuf_to_gm(gm_x_out + row_off, x_ub, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev_xr);
        pipe_barrier(PIPE_V);

        // 3) Exact FP32 RMSNorm over all cr rows -> RNE BF16 -> MTE3 norm_out!
        compute_multirow_rmsnorm_inplace(
            cr, D, n_rep, eps, F_UB_SUM_F32,
            x_f32, tmp_f32, gamma_f32, red_buf, sum_f32, d_vec64, ones64, brcb_inv, ubRaw);

        wait_flag(PIPE_MTE3, PIPE_V, ev_no);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[n_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[F_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            total_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_no);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_V, PIPE_MTE3, ev_no);
        copy_ubuf_to_gm(gm_norm_out + row_off, n_ub, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_no);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_F_X_REUSE0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_F_X_REUSE1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_F_Y_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_F_Y_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_F_N_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_F_N_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ---- KERNEL 2B: Standalone RMSNorm (e.g., Block 0 norm1) ----
// Static UB Map (142,336 B = 139.00 KiB <= 188.00 KiB, all 256B-aligned):
//        0 ( 8,192 B): gamma_f32
//    8,192 (16,384 B): buf_x0
//   24,576 (16,384 B): buf_x1
//   40,960 (16,384 B): buf_n0
//   57,344 (16,384 B): buf_n1
//   73,728 (32,768 B): x_f32
//  106,496 (32,768 B): tmp_f32 (overlays prologue param_bf)
//  139,264 ( 2,048 B): red_buf
//  141,312 (   256 B): sum_f32
//  141,568 (   256 B): d_vec64
//  141,824 (   256 B): ones64
//  142,080 (   256 B): brcb_inv
//  TOTAL = 142,336 B (139.00 KiB)
static constexpr uint32_t R_UB_GAMMA_F32 = 0;
static constexpr uint32_t R_UB_X0        = 8192;
static constexpr uint32_t R_UB_X1        = 24576;
static constexpr uint32_t R_UB_N0        = 40960;
static constexpr uint32_t R_UB_N1        = 57344;
static constexpr uint32_t R_UB_X_F32     = 73728;
static constexpr uint32_t R_UB_TMP_F32   = 106496;
static constexpr uint32_t R_UB_RED_BUF   = 139264;
static constexpr uint32_t R_UB_SUM_F32   = 141312;
static constexpr uint32_t R_UB_D_VEC64   = 141568;
static constexpr uint32_t R_UB_ONES64    = 141824;
static constexpr uint32_t R_UB_BRCB_INV  = 142080;
static constexpr uint32_t R_UB_POOL      = 142336;

static_assert(R_UB_POOL <= 192512, "Kernel 2B UB pool exceeds safe 188 KiB budget");

#define EV_R_IN0   EVENT_ID0
#define EV_R_IN1   EVENT_ID1
#define EV_R_OUT0  EVENT_ID0
#define EV_R_OUT1  EVENT_ID1
#define EV_R_PARAM EVENT_ID6

__aicore__ inline void run_rmsnorm_only(
    __gm__ half*    __restrict__ gm_x,
    __gm__ uint8_t* __restrict__ gm_gamma_u8,
    __gm__ half*    __restrict__ gm_norm_out,
    int32_t N,
    int32_t D,
    int32_t gamma_is_fp32,
    float eps)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = N / num_aiv;
    int32_t rem_rows  = N % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    int32_t r_blk = RN_TILE_ELEM / D;
    if (r_blk > RN_MAX_R_BLK) r_blk = RN_MAX_R_BLK;
    if (r_blk < 1)            r_blk = 1;
    int32_t num_chunks = (row_count + r_blk - 1) / r_blk;
    uint8_t n_rep      = static_cast<uint8_t>(D >> 6);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, R_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* gamma_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_GAMMA_F32);
    __ubuf__ half*  buf_x0    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_X0);
    __ubuf__ half*  buf_x1    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_X1);
    __ubuf__ half*  buf_n0    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_N0);
    __ubuf__ half*  buf_n1    = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_N1);
    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_X_F32);
    __ubuf__ float* tmp_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_TMP_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + R_UB_TMP_F32);
    __ubuf__ float* red_buf   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_RED_BUF);
    __ubuf__ float* sum_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_SUM_F32);
    __ubuf__ float* d_vec64   = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_D_VEC64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_ONES64);
    __ubuf__ float* brcb_inv  = reinterpret_cast<__ubuf__ float*>(ub_base + R_UB_BRCB_INV);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    float one_f = 1.0f;
    float d_f   = static_cast<float>(D);
    vector_dup(ones64,  one_f, 1, 1, 1, 8, 1);
    vector_dup(d_vec64, d_f,   1, 1, 1, 8, 1);

    hoist_1d_param_f32(gm_gamma_u8, D, gamma_is_fp32, R_UB_GAMMA_F32, R_UB_TMP_F32,
                       gamma_f32, param_bf, EV_R_PARAM, ubRaw);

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

    set_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_R_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_R_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_R_OUT1);

    {
        int32_t cr0 = (row_count < r_blk) ? row_count : r_blk;
        uint16_t blks0 = static_cast<uint16_t>(cr0 * (D >> 4));
        wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
        copy_gm_to_ubuf(buf_x0, gm_x + static_cast<int64_t>(row_start) * D, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_R_IN0);
    }

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        int32_t side   = ci & 1;
        int32_t r0_loc = ci * r_blk;
        int32_t row0   = row_start + r0_loc;
        int32_t cr     = row_count - r0_loc;
        if (cr > r_blk) cr = r_blk;

        if (ci + 1 < num_chunks) {
            int32_t nside  = side ^ 1;
            int32_t nr0    = (ci + 1) * r_blk;
            int32_t ncr    = row_count - nr0;
            if (ncr > r_blk) ncr = r_blk;
            uint16_t nblks = static_cast<uint16_t>(ncr * (D >> 4));
            __ubuf__ half* nx = (nside == 0) ? buf_x0   : buf_x1;
            event_t ev_in_n   = (nside == 0) ? EV_R_IN0 : EV_R_IN1;
            wait_flag(PIPE_V, PIPE_MTE2, ev_in_n);
            copy_gm_to_ubuf(nx, gm_x + static_cast<int64_t>(row_start + nr0) * D, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in_n);
        }

        uint32_t x_off = (side == 0) ? R_UB_X0 : R_UB_X1;
        uint32_t n_off = (side == 0) ? R_UB_N0 : R_UB_N1;
        __ubuf__ half* n_ub = (side == 0) ? buf_n0 : buf_n1;
        event_t ev_in  = (side == 0) ? EV_R_IN0  : EV_R_IN1;
        event_t ev_out = (side == 0) ? EV_R_OUT0 : EV_R_OUT1;

        uint8_t  total_rep = static_cast<uint8_t>(cr * static_cast<int32_t>(n_rep));
        uint16_t blks      = static_cast<uint16_t>(cr * (D >> 4));

        wait_flag(PIPE_MTE2, PIPE_V, ev_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[R_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_in);
        pipe_barrier(PIPE_V);

        compute_multirow_rmsnorm_inplace(
            cr, D, n_rep, eps, R_UB_SUM_F32,
            x_f32, tmp_f32, gamma_f32, red_buf, sum_f32, d_vec64, ones64, brcb_inv, ubRaw);

        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[n_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[R_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            total_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_out);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        copy_ubuf_to_gm(gm_norm_out + static_cast<int64_t>(row0) * D, n_ub, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_R_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_R_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_R_OUT1);
    pipe_barrier(PIPE_ALL);
}

// ---- KERNEL 2C: Standalone Residual + Optional y_bias + Scale (e.g., Block 23 final post-FF) ----
// Static UB Map (147,456 B = 144.00 KiB <= 188.00 KiB, all 256B-aligned):
//        0 ( 8,192 B): scale_f32
//    8,192 (16,384 B): buf_x0 (x in & x_out out, slot 0)
//   24,576 (16,384 B): buf_x1 (x in & x_out out, slot 1)
//   40,960 (16,384 B): buf_y0 (y in, slot 0)
//   57,344 (16,384 B): buf_y1 (y in, slot 1)
//   73,728 (32,768 B): x_f32
//  106,496 (32,768 B): y_f32 (overlays prologue param_bf)
//  139,264 ( 8,192 B): bias_f32 ([<=2048] fp32 hoisted optional y_bias)
//  TOTAL = 147,456 B (144.00 KiB)
static constexpr uint32_t A_UB_SCALE_F32 = 0;
static constexpr uint32_t A_UB_X0        = 8192;
static constexpr uint32_t A_UB_X1        = 24576;
static constexpr uint32_t A_UB_Y0        = 40960;
static constexpr uint32_t A_UB_Y1        = 57344;
static constexpr uint32_t A_UB_X_F32     = 73728;
static constexpr uint32_t A_UB_Y_F32     = 106496;
static constexpr uint32_t A_UB_BIAS_F32  = 139264;
static constexpr uint32_t A_UB_POOL      = 147456;

static_assert(A_UB_POOL <= 192512, "Kernel 2C UB pool exceeds safe 188 KiB budget");
static_assert((A_UB_BIAS_F32 % 256) == 0, "Kernel 2C bias_f32 must be 256B-aligned");

#define EV_A_X_REUSE0 EVENT_ID0  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A_X_REUSE1 EVENT_ID1  // PIPE_MTE3 -> PIPE_MTE2
#define EV_A_X_IN0    EVENT_ID0  // PIPE_MTE2 -> PIPE_V
#define EV_A_X_IN1    EVENT_ID1  // PIPE_MTE2 -> PIPE_V
#define EV_A_Y_IN0    EVENT_ID2  // PIPE_V <-> PIPE_MTE2
#define EV_A_Y_IN1    EVENT_ID3  // PIPE_V <-> PIPE_MTE2
#define EV_A_X_OUT0   EVENT_ID0  // PIPE_V -> PIPE_MTE3
#define EV_A_X_OUT1   EVENT_ID1  // PIPE_V -> PIPE_MTE3
#define EV_A_PARAM    EVENT_ID6

__aicore__ inline void run_res_scale_only(
    __gm__ half*    __restrict__ gm_x,
    __gm__ half*    __restrict__ gm_y,
    __gm__ uint8_t* __restrict__ gm_y_bias_u8,
    __gm__ uint8_t* __restrict__ gm_scale_u8,
    __gm__ half*    __restrict__ gm_x_out,
    int32_t N,
    int32_t D,
    int32_t bias_is_fp32,
    int32_t scale_is_fp32)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = N / num_aiv;
    int32_t rem_rows  = N % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    int32_t r_blk = RN_TILE_ELEM / D;
    if (r_blk > RN_MAX_R_BLK) r_blk = RN_MAX_R_BLK;
    if (r_blk < 1)            r_blk = 1;
    int32_t num_chunks = (row_count + r_blk - 1) / r_blk;
    uint8_t n_rep      = static_cast<uint8_t>(D >> 6);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, A_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ float* scale_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + A_UB_SCALE_F32);
    __ubuf__ half*  buf_x0    = reinterpret_cast<__ubuf__ half*> (ub_base + A_UB_X0);
    __ubuf__ half*  buf_x1    = reinterpret_cast<__ubuf__ half*> (ub_base + A_UB_X1);
    __ubuf__ half*  buf_y0    = reinterpret_cast<__ubuf__ half*> (ub_base + A_UB_Y0);
    __ubuf__ half*  buf_y1    = reinterpret_cast<__ubuf__ half*> (ub_base + A_UB_Y1);
    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + A_UB_X_F32);
    __ubuf__ float* y_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + A_UB_Y_F32);
    __ubuf__ half*  param_bf  = reinterpret_cast<__ubuf__ half*> (ub_base + A_UB_Y_F32);
    __ubuf__ float* bias_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + A_UB_BIAS_F32);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    bool has_bias = (gm_y_bias_u8 != nullptr);
    hoist_1d_param_f32(gm_scale_u8, D, scale_is_fp32, A_UB_SCALE_F32, A_UB_Y_F32,
                       scale_f32, param_bf, EV_A_PARAM, ubRaw);
    if (has_bias) {
        hoist_1d_param_f32(gm_y_bias_u8, D, bias_is_fp32, A_UB_BIAS_F32, A_UB_Y_F32,
                           bias_f32, param_bf, EV_A_PARAM, ubRaw);
    }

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

    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A_X_REUSE0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV_A_X_REUSE1);
    set_flag(PIPE_V, PIPE_MTE2, EV_A_Y_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_A_Y_IN1);

    {
        int32_t cr0    = (row_count < r_blk) ? row_count : r_blk;
        uint16_t blks0 = static_cast<uint16_t>(cr0 * (D >> 4));
        int64_t off0   = static_cast<int64_t>(row_start) * D;
        wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A_X_REUSE0);
        copy_gm_to_ubuf(buf_x0, gm_x + off0, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_A_X_IN0);

        wait_flag(PIPE_V, PIPE_MTE2, EV_A_Y_IN0);
        copy_gm_to_ubuf(buf_y0, gm_y + off0, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_A_Y_IN0);
    }

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        int32_t side   = ci & 1;
        int32_t r0_loc = ci * r_blk;
        int32_t row0   = row_start + r0_loc;
        int32_t cr     = row_count - r0_loc;
        if (cr > r_blk) cr = r_blk;

        if (ci + 1 < num_chunks) {
            int32_t nside  = side ^ 1;
            int32_t nr0    = (ci + 1) * r_blk;
            int32_t ncr    = row_count - nr0;
            if (ncr > r_blk) ncr = r_blk;
            uint16_t nblks = static_cast<uint16_t>(ncr * (D >> 4));
            int64_t  noff  = static_cast<int64_t>(row_start + nr0) * D;

            __ubuf__ half* nx = (nside == 0) ? buf_x0 : buf_x1;
            __ubuf__ half* ny = (nside == 0) ? buf_y0 : buf_y1;
            event_t ev_xr     = (nside == 0) ? EV_A_X_REUSE0 : EV_A_X_REUSE1;
            event_t ev_xi     = (nside == 0) ? EV_A_X_IN0    : EV_A_X_IN1;
            event_t ev_yi     = (nside == 0) ? EV_A_Y_IN0    : EV_A_Y_IN1;

            wait_flag(PIPE_MTE3, PIPE_MTE2, ev_xr);
            copy_gm_to_ubuf(nx, gm_x + noff, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_xi);

            wait_flag(PIPE_V, PIPE_MTE2, ev_yi);
            copy_gm_to_ubuf(ny, gm_y + noff, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_yi);
        }

        uint32_t x_off  = (side == 0) ? A_UB_X0 : A_UB_X1;
        uint32_t y_off  = (side == 0) ? A_UB_Y0 : A_UB_Y1;
        __ubuf__ half* x_ub = (side == 0) ? buf_x0 : buf_x1;
        event_t ev_xr   = (side == 0) ? EV_A_X_REUSE0 : EV_A_X_REUSE1;
        event_t ev_xi   = (side == 0) ? EV_A_X_IN0    : EV_A_X_IN1;
        event_t ev_yi   = (side == 0) ? EV_A_Y_IN0    : EV_A_Y_IN1;
        event_t ev_xo   = (side == 0) ? EV_A_X_OUT0   : EV_A_X_OUT1;

        uint8_t  total_rep = static_cast<uint8_t>(cr * static_cast<int32_t>(n_rep));
        uint16_t blks      = static_cast<uint16_t>(cr * (D >> 4));

        wait_flag(PIPE_MTE2, PIPE_V, ev_xi);
        wait_flag(PIPE_MTE2, PIPE_V, ev_yi);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[A_UB_X_F32].ReinterpretCast<float>(),
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[A_UB_Y_F32].ReinterpretCast<float>(),
            ubRaw[y_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            total_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_yi);
        pipe_barrier(PIPE_V);

        if (has_bias) {
            for (int32_t r = 0; r < cr; ++r) {
                vadd(y_f32 + r * D, y_f32 + r * D, bias_f32, n_rep, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }
        for (int32_t r = 0; r < cr; ++r) {
            vmul(y_f32 + r * D, y_f32 + r * D, scale_f32, n_rep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vadd(x_f32, x_f32, y_f32, total_rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[x_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[A_UB_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            total_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_xo);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_V, PIPE_MTE3, ev_xo);
        copy_ubuf_to_gm(gm_x_out + static_cast<int64_t>(row0) * D, x_ub, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev_xr);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A_X_REUSE0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EV_A_X_REUSE1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_A_Y_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_A_Y_IN1);
    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// KERNEL 3: High-Bandwidth Exact FP32 SwiGLU ([N, 2*INNER] BF16 -> [N, INNER] BF16)
//
// Static UB Map (147,456 B = 144.00 KiB <= 188.00 KiB, all 256B-aligned):
//        0 (32,768 B): proj0     (fast: [rows_per_tile, 2*INNER] bf16; large: gate0(16K)+up0(16K))
//   32,768 (32,768 B): proj1     (pong slot 1)
//   65,536 (16,384 B): out0      (output ping slot 0)
//   81,920 (16,384 B): out1      (output pong slot 1)
//   98,304 (16,384 B): gate_f32  ([<=4096] fp32)
//  114,688 (16,384 B): up_f32    ([<=4096] fp32)
//  131,072 (16,384 B): tmp_f32   ([<=4096] fp32)
//  TOTAL = 147,456 B (144.00 KiB)
// ============================================================================
static constexpr uint32_t S_UB_PROJ0    = 0;
static constexpr uint32_t S_UB_PROJ1    = 32768;
static constexpr uint32_t S_UB_OUT0     = 65536;
static constexpr uint32_t S_UB_OUT1     = 81920;
static constexpr uint32_t S_UB_GATE_F32 = 98304;
static constexpr uint32_t S_UB_UP_F32   = 114688;
static constexpr uint32_t S_UB_TMP_F32  = 131072;
static constexpr uint32_t S_UB_POOL     = 147456;

static_assert(S_UB_POOL <= 192512, "Kernel 3 UB pool exceeds safe 188 KiB budget");

#define EV_S_IN0  EVENT_ID0
#define EV_S_IN1  EVENT_ID1
#define EV_S_OUT0 EVENT_ID0
#define EV_S_OUT1 EVENT_ID1

// Fast path (64 <= INNER <= 4096, INNER % 64 == 0):
// For INNER=4096: loads 2 full rows per tile in ONE contiguous 32 KiB MTE2 burst,
// computes exact FP32 SiLU(gate)*up, and writes 2 rows in ONE contiguous 16 KiB MTE3 burst!
__aicore__ inline void run_vae_swiglu_fast(
    __gm__ half* __restrict__ gm_proj,
    __gm__ half* __restrict__ gm_out,
    int32_t N,
    int32_t INNER)
{
    int32_t num_aiv   = get_block_num();
    int32_t pid       = get_block_idx();
    int32_t base_rows = N / num_aiv;
    int32_t rem_rows  = N % num_aiv;
    int32_t row_start = pid * base_rows + (pid < rem_rows ? pid : rem_rows);
    int32_t row_count = base_rows + (pid < rem_rows ? 1 : 0);

    if (row_count <= 0) {
        return;
    }

    int32_t rows_per_tile = SW_FAST_ELEM / INNER;  // 2 for INNER=4096, 4 for 2048, 8 for 1024...
    if (rows_per_tile < 1) rows_per_tile = 1;
    int32_t num_tiles = (row_count + rows_per_tile - 1) / rows_per_tile;
    uint8_t n_rep     = static_cast<uint8_t>(INNER >> 6);  // <= 64

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, S_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ half*  buf_proj0 = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ0);
    __ubuf__ half*  buf_proj1 = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ1);
    __ubuf__ half*  buf_out0  = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_OUT0);
    __ubuf__ half*  buf_out1  = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_OUT1);
    __ubuf__ float* gate_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_GATE_F32);
    __ubuf__ float* up_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_UP_F32);
    __ubuf__ float* tmp_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_TMP_F32);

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

    float neg_one_f = -1.0f;
    float one_f     = 1.0f;

    set_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_S_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_S_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_S_OUT1);

    // Prefetch tile 0 into slot 0
    {
        int32_t cr0 = (row_count < rows_per_tile) ? row_count : rows_per_tile;
        uint16_t in_blks0 = static_cast<uint16_t>(cr0 * (INNER >> 3));  // cr0 * 2*INNER * 2 / 32
        wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
        copy_gm_to_ubuf(buf_proj0, gm_proj + static_cast<int64_t>(row_start) * (2 * INNER), 0, 1, in_blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_S_IN0);
    }

    for (int32_t ti = 0; ti < num_tiles; ++ti) {
        int32_t side   = ti & 1;
        int32_t r0_loc = ti * rows_per_tile;
        int32_t row0   = row_start + r0_loc;
        int32_t cr     = row_count - r0_loc;
        if (cr > rows_per_tile) cr = rows_per_tile;

        // Prefetch tile ti + 1 into opposite slot
        if (ti + 1 < num_tiles) {
            int32_t nside = side ^ 1;
            int32_t nr0   = (ti + 1) * rows_per_tile;
            int32_t ncr   = row_count - nr0;
            if (ncr > rows_per_tile) ncr = rows_per_tile;
            uint16_t nin_blks = static_cast<uint16_t>(ncr * (INNER >> 3));
            __ubuf__ half* nproj = (nside == 0) ? buf_proj0 : buf_proj1;
            event_t ev_in_n      = (nside == 0) ? EV_S_IN0  : EV_S_IN1;
            wait_flag(PIPE_V, PIPE_MTE2, ev_in_n);
            copy_gm_to_ubuf(nproj, gm_proj + static_cast<int64_t>(row_start + nr0) * (2 * INNER),
                            0, 1, nin_blks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in_n);
        }

        uint32_t proj_off = (side == 0) ? S_UB_PROJ0 : S_UB_PROJ1;
        uint32_t out_off  = (side == 0) ? S_UB_OUT0  : S_UB_OUT1;
        __ubuf__ half* out_ub = (side == 0) ? buf_out0 : buf_out1;
        event_t ev_in     = (side == 0) ? EV_S_IN0  : EV_S_IN1;
        event_t ev_out    = (side == 0) ? EV_S_OUT0 : EV_S_OUT1;

        wait_flag(PIPE_MTE2, PIPE_V, ev_in);
        wait_flag(PIPE_MTE3, PIPE_V, ev_out);

        for (int32_t rr = 0; rr < cr; ++rr) {
            uint32_t gate_b    = proj_off + static_cast<uint32_t>(rr * 2 * INNER * 2);
            uint32_t up_b      = gate_b + static_cast<uint32_t>(INNER * 2);
            uint32_t row_out_b = out_off + static_cast<uint32_t>(rr * INNER * 2);

            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[S_UB_GATE_F32].ReinterpretCast<float>(),
                ubRaw[gate_b].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                n_rep,
                rp_bf2f);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[S_UB_UP_F32].ReinterpretCast<float>(),
                ubRaw[up_b].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                n_rep,
                rp_bf2f);
            if (rr + 1 == cr) {
                set_flag(PIPE_V, PIPE_MTE2, ev_in);
            }
            pipe_barrier(PIPE_V);

            // Exact IEEE-754 FP32 SwiGLU: (gate / (1.0f + exp(-gate))) * up
            vmuls(tmp_f32, gate_f32, neg_one_f, n_rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(tmp_f32, tmp_f32, n_rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(tmp_f32, tmp_f32, one_f, n_rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(tmp_f32, gate_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(tmp_f32, tmp_f32, up_f32, n_rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[row_out_b].ReinterpretCast<bfloat16_t>(),
                ubRaw[S_UB_TMP_F32].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(64),
                n_rep,
                rp_f2bf);
            pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev_out);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        uint16_t out_blks = static_cast<uint16_t>(cr * (INNER >> 4));
        copy_ubuf_to_gm(gm_out + static_cast<int64_t>(row0) * INNER, out_ub, 0, 1, out_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_S_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_S_OUT1);
    pipe_barrier(PIPE_ALL);
}

// General large-INNER path (INNER > 4096, INNER % 64 == 0):
// Column-tiled in 4096-element chunks across 40 AIVs using the same 144 KiB ping-pong UB map.
__aicore__ inline void run_vae_swiglu_large(
    __gm__ half* __restrict__ gm_proj,
    __gm__ half* __restrict__ gm_out,
    int32_t N,
    int32_t INNER)
{
    int32_t num_aiv     = get_block_num();
    int32_t pid         = get_block_idx();
    int32_t num_cb      = (INNER + SW_C_BLK - 1) / SW_C_BLK;
    int32_t total_tiles = N * num_cb;

    int32_t t_base  = total_tiles / num_aiv;
    int32_t t_rem   = total_tiles % num_aiv;
    int32_t t_start = pid * t_base + (pid < t_rem ? pid : t_rem);
    int32_t t_count = t_base + (pid < t_rem ? 1 : 0);

    if (t_count <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, S_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ half*  buf_g0   = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ0);
    __ubuf__ half*  buf_u0   = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ0 + 16384);
    __ubuf__ half*  buf_g1   = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ1);
    __ubuf__ half*  buf_u1   = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_PROJ1 + 16384);
    __ubuf__ half*  buf_out0 = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_OUT0);
    __ubuf__ half*  buf_out1 = reinterpret_cast<__ubuf__ half*> (ub_base + S_UB_OUT1);
    __ubuf__ float* gate_f32 = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_GATE_F32);
    __ubuf__ float* up_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_UP_F32);
    __ubuf__ float* tmp_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + S_UB_TMP_F32);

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

    float neg_one_f = -1.0f;
    float one_f     = 1.0f;

    set_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_S_IN1);
    set_flag(PIPE_MTE3, PIPE_V, EV_S_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_S_OUT1);

    // Prefetch tile 0
    {
        int32_t row0 = t_start / num_cb;
        int32_t cb0  = t_start - row0 * num_cb;
        int32_t c0   = cb0 * SW_C_BLK;
        int32_t cc   = INNER - c0;
        if (cc > SW_C_BLK) cc = SW_C_BLK;
        uint16_t blks = static_cast<uint16_t>(cc >> 4);
        int64_t base  = static_cast<int64_t>(row0) * (2 * INNER) + c0;
        wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
        copy_gm_to_ubuf(buf_g0, gm_proj + base,         0, 1, blks, 0, 0);
        copy_gm_to_ubuf(buf_u0, gm_proj + base + INNER, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_S_IN0);
    }

    for (int32_t ti = 0; ti < t_count; ++ti) {
        int32_t tid  = t_start + ti;
        int32_t side = ti & 1;
        int32_t row  = tid / num_cb;
        int32_t cb   = tid - row * num_cb;
        int32_t c0   = cb * SW_C_BLK;
        int32_t cc   = INNER - c0;
        if (cc > SW_C_BLK) cc = SW_C_BLK;

        if (ti + 1 < t_count) {
            int32_t ntid  = tid + 1;
            int32_t nside = side ^ 1;
            int32_t nrow  = ntid / num_cb;
            int32_t ncb   = ntid - nrow * num_cb;
            int32_t nc0   = ncb * SW_C_BLK;
            int32_t ncc   = INNER - nc0;
            if (ncc > SW_C_BLK) ncc = SW_C_BLK;
            uint16_t nblks = static_cast<uint16_t>(ncc >> 4);
            int64_t nbase  = static_cast<int64_t>(nrow) * (2 * INNER) + nc0;
            __ubuf__ half* ng = (nside == 0) ? buf_g0 : buf_g1;
            __ubuf__ half* nu = (nside == 0) ? buf_u0 : buf_u1;
            event_t ev_in_n   = (nside == 0) ? EV_S_IN0 : EV_S_IN1;
            wait_flag(PIPE_V, PIPE_MTE2, ev_in_n);
            copy_gm_to_ubuf(ng, gm_proj + nbase,         0, 1, nblks, 0, 0);
            copy_gm_to_ubuf(nu, gm_proj + nbase + INNER, 0, 1, nblks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev_in_n);
        }

        uint32_t g_off   = (side == 0) ? S_UB_PROJ0 : S_UB_PROJ1;
        uint32_t u_off   = g_off + 16384;
        uint32_t out_off = (side == 0) ? S_UB_OUT0  : S_UB_OUT1;
        __ubuf__ half* out_ub = (side == 0) ? buf_out0 : buf_out1;
        event_t ev_in    = (side == 0) ? EV_S_IN0  : EV_S_IN1;
        event_t ev_out   = (side == 0) ? EV_S_OUT0 : EV_S_OUT1;

        uint8_t  n_rep = static_cast<uint8_t>(cc >> 6);
        uint16_t blks  = static_cast<uint16_t>(cc >> 4);

        wait_flag(PIPE_MTE2, PIPE_V, ev_in);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[S_UB_GATE_F32].ReinterpretCast<float>(),
            ubRaw[g_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[S_UB_UP_F32].ReinterpretCast<float>(),
            ubRaw[u_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep,
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, ev_in);
        pipe_barrier(PIPE_V);

        vmuls(tmp_f32, gate_f32, neg_one_f, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(tmp_f32, tmp_f32, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmp_f32, tmp_f32, one_f, n_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(tmp_f32, gate_f32, tmp_f32, n_rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(tmp_f32, tmp_f32, up_f32, n_rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE3, PIPE_V, ev_out);
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[out_off].ReinterpretCast<bfloat16_t>(),
            ubRaw[S_UB_TMP_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            n_rep,
            rp_f2bf);
        set_flag(PIPE_V, PIPE_MTE3, ev_out);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_V, PIPE_MTE3, ev_out);
        copy_ubuf_to_gm(gm_out + static_cast<int64_t>(row) * INNER + c0, out_ub, 0, 1, blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev_out);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_S_IN1);
    wait_flag(PIPE_MTE3, PIPE_V, EV_S_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_S_OUT1);
    pipe_barrier(PIPE_ALL);
}

#endif  // __CCE_AICORE__ && __DAV_C220_VEC__

}  // namespace h3_vae

// ============================================================================
// Device Kernel Entry Points (Pure 40-AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_vae_qkv_norm_rope_bnsd_kernel(
    __gm__ uint8_t* __restrict__ qkv_gm,
    __gm__ uint8_t* __restrict__ cos_gm,
    __gm__ uint8_t* __restrict__ sin_gm,
    __gm__ uint8_t* __restrict__ q_out_gm,
    __gm__ uint8_t* __restrict__ k_out_gm,
    __gm__ uint8_t* __restrict__ v_out_gm,
    int32_t B,
    int32_t S,
    int32_t H,
    int32_t d_rot,
    int32_t rope_is_fp32,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_vae_qkv_norm_rope_bnsd(
        reinterpret_cast<__gm__ half*>(qkv_gm),
        cos_gm,
        sin_gm,
        reinterpret_cast<__gm__ half*>(q_out_gm),
        reinterpret_cast<__gm__ half*>(k_out_gm),
        reinterpret_cast<__gm__ half*>(v_out_gm),
        B, S, H, d_rot, rope_is_fp32, eps);
#else
    (void)qkv_gm; (void)cos_gm; (void)sin_gm;
    (void)q_out_gm; (void)k_out_gm; (void)v_out_gm;
    (void)B; (void)S; (void)H; (void)d_rot; (void)rope_is_fp32; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_vae_res_scale_rmsnorm_fused_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ y_gm,
    __gm__ uint8_t* __restrict__ y_bias_gm,
    __gm__ uint8_t* __restrict__ scale_gm,
    __gm__ uint8_t* __restrict__ gamma_gm,
    __gm__ uint8_t* __restrict__ x_out_gm,
    __gm__ uint8_t* __restrict__ norm_out_gm,
    int32_t N,
    int32_t D,
    int32_t bias_is_fp32,
    int32_t scale_is_fp32,
    int32_t gamma_is_fp32,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_res_scale_rmsnorm_fused(
        reinterpret_cast<__gm__ half*>(x_gm),
        reinterpret_cast<__gm__ half*>(y_gm),
        y_bias_gm,
        scale_gm,
        gamma_gm,
        reinterpret_cast<__gm__ half*>(x_out_gm),
        reinterpret_cast<__gm__ half*>(norm_out_gm),
        N, D, bias_is_fp32, scale_is_fp32, gamma_is_fp32, eps);
#else
    (void)x_gm; (void)y_gm; (void)y_bias_gm; (void)scale_gm; (void)gamma_gm;
    (void)x_out_gm; (void)norm_out_gm;
    (void)N; (void)D; (void)bias_is_fp32; (void)scale_is_fp32; (void)gamma_is_fp32; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_vae_rmsnorm_only_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ gamma_gm,
    __gm__ uint8_t* __restrict__ norm_out_gm,
    int32_t N,
    int32_t D,
    int32_t gamma_is_fp32,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_rmsnorm_only(
        reinterpret_cast<__gm__ half*>(x_gm),
        gamma_gm,
        reinterpret_cast<__gm__ half*>(norm_out_gm),
        N, D, gamma_is_fp32, eps);
#else
    (void)x_gm; (void)gamma_gm; (void)norm_out_gm;
    (void)N; (void)D; (void)gamma_is_fp32; (void)eps;
#endif
}

extern "C" __global__ __aicore__ void h3_vae_res_scale_only_kernel(
    __gm__ uint8_t* __restrict__ x_gm,
    __gm__ uint8_t* __restrict__ y_gm,
    __gm__ uint8_t* __restrict__ y_bias_gm,
    __gm__ uint8_t* __restrict__ scale_gm,
    __gm__ uint8_t* __restrict__ x_out_gm,
    int32_t N,
    int32_t D,
    int32_t bias_is_fp32,
    int32_t scale_is_fp32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_res_scale_only(
        reinterpret_cast<__gm__ half*>(x_gm),
        reinterpret_cast<__gm__ half*>(y_gm),
        y_bias_gm,
        scale_gm,
        reinterpret_cast<__gm__ half*>(x_out_gm),
        N, D, bias_is_fp32, scale_is_fp32);
#else
    (void)x_gm; (void)y_gm; (void)y_bias_gm; (void)scale_gm; (void)x_out_gm;
    (void)N; (void)D; (void)bias_is_fp32; (void)scale_is_fp32;
#endif
}

extern "C" __global__ __aicore__ void h3_vae_swiglu_fast_kernel(
    __gm__ uint8_t* __restrict__ proj_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    int32_t N,
    int32_t INNER)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_vae_swiglu_fast(
        reinterpret_cast<__gm__ half*>(proj_gm),
        reinterpret_cast<__gm__ half*>(out_gm),
        N, INNER);
#else
    (void)proj_gm; (void)out_gm; (void)N; (void)INNER;
#endif
}

extern "C" __global__ __aicore__ void h3_vae_swiglu_large_kernel(
    __gm__ uint8_t* __restrict__ proj_gm,
    __gm__ uint8_t* __restrict__ out_gm,
    int32_t N,
    int32_t INNER)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae::run_vae_swiglu_large(
        reinterpret_cast<__gm__ half*>(proj_gm),
        reinterpret_cast<__gm__ half*>(out_gm),
        N, INNER);
#else
    (void)proj_gm; (void)out_gm; (void)N; (void)INNER;
#endif
}

// ============================================================================
// Host C ABI Launchers (compiled only in host pass; 100% NPUGraph-capturable)
// ============================================================================
#ifndef __CCE_AICORE__

extern "C" int h3_vae_qkv_norm_rope_bnsd_launch(
    void* stream,
    const void* qkv,
    const void* cos,
    const void* sin,
    void* q_out,
    void* k_out,
    void* v_out,
    int32_t B,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t D_rot,
    int32_t rope_is_fp32,
    float eps)
{
    if (qkv == nullptr || cos == nullptr || sin == nullptr ||
        q_out == nullptr || k_out == nullptr || v_out == nullptr) {
        return -1;
    }
    if (B < 0 || S < 0 || H <= 0 || H > 64 || D != h3_vae::QKV_DIM ||
        D_rot <= 0 || D_rot > h3_vae::QKV_DIM || (D_rot % 16) != 0 ||
        (rope_is_fp32 != 0 && rope_is_fp32 != 1)) {
        return -2;
    }
    if (B == 0 || S == 0) {
        return 0;
    }

    int32_t num_sb      = (S + h3_vae::QKV_S_BLK - 1) / h3_vae::QKV_S_BLK;
    int32_t num_hc      = (H + h3_vae::QKV_H_CHUNK - 1) / h3_vae::QKV_H_CHUNK;
    int32_t total_tiles = B * num_sb * num_hc;
    int32_t grid        = (total_tiles < h3_vae::NUM_AIV) ? total_tiles : h3_vae::NUM_AIV;

    h3_vae_qkv_norm_rope_bnsd_kernel<<<grid, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(qkv)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(cos)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sin)),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        B, S, H, D_rot, rope_is_fp32, eps);
    return 0;
}

// Wave 13 extension: absorbs optional 1D `y_bias` ([DIM], BF16/FP32, nullable)
// computing exact `x_f32 = fp32(x) + (fp32(y) + fp32(y_bias)) * fp32(scale)`.
extern "C" int h3_vae_res_scale_rmsnorm_bias_launch(
    void* stream,
    const void* x,
    const void* y,
    const void* y_bias,
    const void* scale,
    const void* gamma,
    void* x_out,
    void* norm_out,
    int32_t N,
    int32_t DIM,
    int32_t bias_is_fp32,
    int32_t scale_is_fp32,
    int32_t gamma_is_fp32,
    float eps)
{
    if (x == nullptr) {
        return -1;
    }
    bool has_y    = (y != nullptr);
    bool has_norm = (norm_out != nullptr);
    if (!has_y && !has_norm) {
        return -1;
    }
    if (!has_y && y_bias != nullptr) {
        return -1;
    }
    if (has_y && (scale == nullptr || x_out == nullptr)) {
        return -1;
    }
    if (has_norm && gamma == nullptr) {
        return -1;
    }
    if (N < 0 || DIM <= 0 || DIM > h3_vae::RN_MAX_D || (DIM % 64) != 0 ||
        (bias_is_fp32 != 0 && bias_is_fp32 != 1) ||
        (scale_is_fp32 != 0 && scale_is_fp32 != 1) ||
        (gamma_is_fp32 != 0 && gamma_is_fp32 != 1)) {
        return -2;
    }
    if (N == 0) {
        return 0;
    }

    int32_t grid = (N < h3_vae::NUM_AIV) ? N : h3_vae::NUM_AIV;

    if (has_y && has_norm) {
        h3_vae_res_scale_rmsnorm_fused_kernel<<<grid, nullptr, stream>>>(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(y)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(y_bias)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(scale)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gamma)),
            reinterpret_cast<uint8_t*>(x_out),
            reinterpret_cast<uint8_t*>(norm_out),
            N, DIM, bias_is_fp32, scale_is_fp32, gamma_is_fp32, eps);
    } else if (has_norm) {
        h3_vae_rmsnorm_only_kernel<<<grid, nullptr, stream>>>(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gamma)),
            reinterpret_cast<uint8_t*>(norm_out),
            N, DIM, gamma_is_fp32, eps);
    } else {
        h3_vae_res_scale_only_kernel<<<grid, nullptr, stream>>>(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(y)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(y_bias)),
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(scale)),
            reinterpret_cast<uint8_t*>(x_out),
            N, DIM, bias_is_fp32, scale_is_fp32);
    }
    return 0;
}

extern "C" int h3_vae_res_scale_rmsnorm_launch(
    void* stream,
    const void* x,
    const void* y,
    const void* scale,
    const void* gamma,
    void* x_out,
    void* norm_out,
    int32_t N,
    int32_t DIM,
    int32_t scale_is_fp32,
    int32_t gamma_is_fp32,
    float eps)
{
    return h3_vae_res_scale_rmsnorm_bias_launch(
        stream, x, y, nullptr, scale, gamma, x_out, norm_out,
        N, DIM, 0, scale_is_fp32, gamma_is_fp32, eps);
}

extern "C" int h3_vae_swiglu_launch(
    void* stream,
    const void* proj,
    void* out,
    int32_t N,
    int32_t INNER)
{
    if (proj == nullptr || out == nullptr) {
        return -1;
    }
    if (N < 0 || INNER <= 0 || (INNER % 64) != 0) {
        return -2;
    }
    if (N == 0) {
        return 0;
    }

    if (INNER <= h3_vae::SW_C_BLK) {
        int32_t grid = (N < h3_vae::NUM_AIV) ? N : h3_vae::NUM_AIV;
        h3_vae_swiglu_fast_kernel<<<grid, nullptr, stream>>>(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(proj)),
            reinterpret_cast<uint8_t*>(out),
            N, INNER);
    } else {
        int32_t num_cb      = (INNER + h3_vae::SW_C_BLK - 1) / h3_vae::SW_C_BLK;
        int32_t total_tiles = N * num_cb;
        int32_t grid        = (total_tiles < h3_vae::NUM_AIV) ? total_tiles : h3_vae::NUM_AIV;
        h3_vae_swiglu_large_kernel<<<grid, nullptr, stream>>>(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(proj)),
            reinterpret_cast<uint8_t*>(out),
            N, INNER);
    }
    return 0;
}

#endif  // !__CCE_AICORE__
