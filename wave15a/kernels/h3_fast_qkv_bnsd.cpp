/**
 * h3_fast_qkv_bnsd.cpp — Wave 10A Pure 40-AIV DAV_2201 (Atlas A3 / Ascend910_9362)
 * Fused QKV -> QK-RMSNorm + Partial-96 NeoX RoPE + BNSD + FP16 V + Zero-Pad Kernel.
 *
 * Matches vllm_omni/diffusion/layers/fused_qk_norm_rope.py bit-for-bit (0.000000 max_abs
 * verified on live Atlas A3 Ascend910_9362 + NPUGraph bit-exact):
 *   - Q (0 <= s < s_in, 0 <= h < H):
 *       x = fp32(qkv[s, h*128 : (h+1)*128])
 *       inv = 1 / sqrt(sum(x*x) * (1/128) + eps)    (exact IEEE-754 FP32 vsqrt + vdiv)
 *       xn_bf16 = bf16_rne(x * inv * fp32(q_weight))
 *       Partial-96 NeoX RoPE in FP32 on xn_bf16[0..95] with rope_table[s, 0..95] (cos[0..47], sin[48..95]):
 *         q_out[h, s, 0..47]   = bf16_rne(a * c - b * sn)
 *         q_out[h, s, 48..95]  = bf16_rne(b * c + a * sn)
 *         q_out[h, s, 96..127] = xn_bf16[96..127]
 *     For s_in <= s < s_pad: q_out[h, s, :] = 0 (BF16).
 *   - K (0 <= s < kv_seqlen, 0 <= h < H): same using k_weight and qkv[s, (H+h)*128..].
 *     For kv_seqlen <= s < s_pad: k_out[h, s, :] = 0 (BF16).
 *   - V (0 <= s < kv_seqlen, 0 <= h < H):
 *       v_out[h, s, :] = fp16(fp32(qkv[s, (2*H+h)*128..])).
 *     For kv_seqlen <= s < s_pad: v_out[h, s, :] = 0 (FP16).
 *
 * Compile-time HBM Burst Tiling Modes (-DH3_QKV_MODE=0..5, default 0):
 *   MODE 0: S_BLK=16, H_CHUNK=4,  SUB_S=16 -> 1.00 KiB MTE2, 4 KiB MTE3, UB=145.0 KiB (verified baseline)
 *   MODE 1: S_BLK=32, H_CHUNK=2,  SUB_S=32 -> 0.50 KiB MTE2, 8 KiB MTE3, UB=154.0 KiB (2x wider MTE3!)
 *   MODE 2: S_BLK=8,  H_CHUNK=7,  SUB_S=8  -> 1.75 KiB MTE2, 2 KiB MTE3, UB=122.5 KiB (1.75x wider MTE2!)
 *   MODE 3: S_BLK=4,  H_CHUNK=14, SUB_S=4  -> 3.50 KiB MTE2, 1 KiB MTE3, UB=119.3 KiB (3.5x wider MTE2!)
 *   MODE 4: S_BLK=16, H_CHUNK=7,  SUB_S=8  -> 1.75 KiB MTE2, 4 KiB MTE3, UB=185.0 KiB (wide MTE2 + 4K MTE3!)
 *   MODE 5: S_BLK=32, H_CHUNK=4,  SUB_S=8  -> 1.00 KiB MTE2, 8 KiB MTE3, UB=186.0 KiB (1K MTE2 + 8K MTE3!)
 *
 * Offline compilation on Atlas A3 (Ascend910_9362):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off -std=c++17 -fPIC -shared \
 *     -DH3_QKV_MODE=0 -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl \
 *     h3_fast_qkv_bnsd.cpp -o libh3_fast_qkv_bnsd.so
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef H3_QKV_MODE
#define H3_QKV_MODE 0
#endif

namespace h3_qkv {

[[maybe_unused]] static constexpr int32_t NUM_AIV = 40;
[[maybe_unused]] static constexpr int32_t DIM     = 128;
[[maybe_unused]] static constexpr int32_t ROPE_D  = 96;
[[maybe_unused]] static constexpr int32_t HALF_R  = 48;

#if H3_QKV_MODE == 0
[[maybe_unused]] static constexpr int32_t S_BLK   = 16;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 4;
[[maybe_unused]] static constexpr int32_t SUB_S   = 16;
#elif H3_QKV_MODE == 1
[[maybe_unused]] static constexpr int32_t S_BLK   = 32;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 2;
[[maybe_unused]] static constexpr int32_t SUB_S   = 32;
#elif H3_QKV_MODE == 2
[[maybe_unused]] static constexpr int32_t S_BLK   = 8;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 7;
[[maybe_unused]] static constexpr int32_t SUB_S   = 8;
#elif H3_QKV_MODE == 3
[[maybe_unused]] static constexpr int32_t S_BLK   = 4;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 14;
[[maybe_unused]] static constexpr int32_t SUB_S   = 4;
#elif H3_QKV_MODE == 4
[[maybe_unused]] static constexpr int32_t S_BLK   = 16;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 7;
[[maybe_unused]] static constexpr int32_t SUB_S   = 8;
#elif H3_QKV_MODE == 5
[[maybe_unused]] static constexpr int32_t S_BLK   = 32;
[[maybe_unused]] static constexpr int32_t H_CHUNK = 4;
[[maybe_unused]] static constexpr int32_t SUB_S   = 8;
#else
#error "Unsupported H3_QKV_MODE (expected 0..5)"
#endif

static_assert((S_BLK % SUB_S) == 0, "S_BLK must be divisible by SUB_S");
static_assert(SUB_S * H_CHUNK <= 64, "SUB_S * H_CHUNK must be <= 64");
static_assert(H_CHUNK * 16 <= 255, "H_CHUNK * 16 must fit uint8_t repeat stride");

[[maybe_unused]] static constexpr int32_t NUM_SUB    = S_BLK / SUB_S;
[[maybe_unused]] static constexpr int32_t N_SUB_MAX  = SUB_S * H_CHUNK;  // <= 64
[[maybe_unused]] static constexpr int32_t ZERO_ROWS  = (S_BLK > 16) ? 16 : S_BLK;

#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)

// Parameterized Static UB Memory Map (all offsets exact multiples of 256 B, <= 186.0 KiB):
static constexpr uint32_t TILE_BF_BYTES   = static_cast<uint32_t>(S_BLK * H_CHUNK * DIM * 2);
static constexpr uint32_t SUB_F32_BYTES   = static_cast<uint32_t>(N_SUB_MAX * DIM * 4);
static constexpr uint32_t TMP_HALF_BYTES  = static_cast<uint32_t>(N_SUB_MAX * 64 * 4);
static constexpr uint32_t ZERO_BYTES      = static_cast<uint32_t>(ZERO_ROWS * DIM * 2);
static constexpr uint32_t ROPE_BF_BYTES   = static_cast<uint32_t>(S_BLK * ROPE_D * 2);
static constexpr uint32_t ROPE_F32_BYTES  = static_cast<uint32_t>(S_BLK * ROPE_D * 4);

static constexpr uint32_t UB_OFF_IN0      = 0;
static constexpr uint32_t UB_OFF_IN1      = UB_OFF_IN0      + TILE_BF_BYTES;
static constexpr uint32_t UB_OFF_OUT0     = UB_OFF_IN1      + TILE_BF_BYTES;
static constexpr uint32_t UB_OFF_OUT1     = UB_OFF_OUT0     + TILE_BF_BYTES;
static constexpr uint32_t UB_OFF_X_F32    = UB_OFF_OUT1     + TILE_BF_BYTES;
static constexpr uint32_t UB_OFF_SQ_F32   = UB_OFF_X_F32    + SUB_F32_BYTES;
static constexpr uint32_t UB_OFF_TMP0     = UB_OFF_SQ_F32;
static constexpr uint32_t UB_OFF_TMP1     = UB_OFF_SQ_F32   + TMP_HALF_BYTES;
static constexpr uint32_t UB_OFF_ZERO     = UB_OFF_SQ_F32   + SUB_F32_BYTES;
static constexpr uint32_t UB_OFF_ROPE_BF  = UB_OFF_ZERO     + ZERO_BYTES;
static constexpr uint32_t UB_OFF_ROPE_F32 = UB_OFF_ROPE_BF  + ROPE_BF_BYTES;
static constexpr uint32_t UB_OFF_QW_BF    = UB_OFF_ROPE_F32 + ROPE_F32_BYTES;
static constexpr uint32_t UB_OFF_KW_BF    = UB_OFF_QW_BF    + 256;
static constexpr uint32_t UB_OFF_QW_F32   = UB_OFF_KW_BF    + 256;
static constexpr uint32_t UB_OFF_KW_F32   = UB_OFF_QW_F32   + 512;
static constexpr uint32_t UB_OFF_RMS_F32  = UB_OFF_KW_F32   + 512;
static constexpr uint32_t UB_OFF_ONES64   = UB_OFF_RMS_F32  + 256;
static constexpr uint32_t UB_OFF_INV_BRCB = UB_OFF_ONES64   + 256;
static constexpr uint32_t UB_POOL_BYTES   = UB_OFF_INV_BRCB + 2048;

static_assert(UB_POOL_BYTES <= 192512, "UB_POOL_BYTES exceeds safe 188 KiB budget");
static_assert((UB_OFF_IN1 % 256) == 0 && (UB_OFF_OUT0 % 256) == 0 && (UB_OFF_X_F32 % 256) == 0,
              "UB buffers must be 256B-aligned");

#define EV_QKV_IN0   EVENT_ID0
#define EV_QKV_IN1   EVENT_ID1
#define EV_QKV_MISC  EVENT_ID2
#define EV_QKV_OUT0  EVENT_ID0
#define EV_QKV_OUT1  EVENT_ID1

// Helper: issue MTE2 load of [valid_rows, hc_len, 128] bf16 from qkv into ub_in[side]
__aicore__ inline void issue_qkv_tile_load(
    __ubuf__ half* dst_in,
    event_t ev_in,
    __gm__ half* __restrict__ gm_qkv,
    int32_t kind,
    int32_t h0,
    int32_t hc_len,
    int32_t s0,
    int32_t valid_rows,
    int32_t heads)
{
    int64_t row_stride = static_cast<int64_t>(3 * heads) * DIM;
    int64_t col_off    = (static_cast<int64_t>(kind) * heads + h0) * DIM;
    int64_t src_off    = static_cast<int64_t>(s0) * row_stride + col_off;

    uint16_t n_burst  = static_cast<uint16_t>(valid_rows);
    uint16_t len_blk  = static_cast<uint16_t>(hc_len * 8);
    uint16_t src_gap  = static_cast<uint16_t>((3 * heads - hc_len) * 8);

    wait_flag(PIPE_V, PIPE_MTE2, ev_in);
    copy_gm_to_ubuf(dst_in, gm_qkv + src_off, 0, n_burst, len_blk, src_gap, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev_in);
}

// Helper: store [S_BLK, hc_len, 128] (16-bit elements) from ub_out[side] -> BNSD [1, H, S_pad, 128]
__aicore__ inline void issue_bnsd_tile_store(
    __gm__ half* __restrict__ gm_out,
    __ubuf__ half* src_out,
    event_t ev_out,
    int32_t h0,
    int32_t hc_len,
    int32_t s0,
    int32_t s_pad)
{
    uint16_t src_gap = static_cast<uint16_t>((hc_len - 1) * 8);

    wait_flag(PIPE_V, PIPE_MTE3, ev_out);
    for (int32_t lh = 0; lh < hc_len; ++lh) {
        int64_t dst_off = (static_cast<int64_t>(h0 + lh) * s_pad + s0) * DIM;
        copy_ubuf_to_gm(
            gm_out + dst_off,
            src_out + lh * DIM,
            0,
            static_cast<uint16_t>(S_BLK),
            8,
            src_gap,
            0);
    }
    set_flag(PIPE_MTE3, PIPE_V, ev_out);
}

// Helper: zero-pad all H heads for one s-block [s0 .. s0+S_BLK-1] in a BNSD output tensor
__aicore__ inline void zero_pad_bnsd_sblock(
    __gm__ half* __restrict__ gm_out,
    __ubuf__ half* zero_buf,
    int32_t heads,
    int32_t s0,
    int32_t s_pad)
{
    uint16_t z_blks = static_cast<uint16_t>(ZERO_ROWS * 8);
    for (int32_t h = 0; h < heads; ++h) {
        int64_t dst_base = (static_cast<int64_t>(h) * s_pad + s0) * DIM;
        for (int32_t r0 = 0; r0 < S_BLK; r0 += ZERO_ROWS) {
            copy_ubuf_to_gm(
                gm_out + dst_base + static_cast<int64_t>(r0) * DIM,
                zero_buf,
                0, 1, z_blks, 0, 0);
        }
    }
}

// Compute Q or K tile: [S_BLK, hc_len, 128] BF16 -> RMSNorm + Partial-96 NeoX RoPE
// Processes NUM_SUB sub-chunks of SUB_S rows each (SUB_S * hc_len <= 64).
__aicore__ inline void compute_qk_tile(
    int32_t hc_len,
    int32_t valid_rows,
    float eps,
    uint32_t in_byte_off,
    uint32_t out_byte_off,
    event_t ev_in,
    event_t ev_out,
    __ubuf__ half*  out_ub_h,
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
    half  zero_h = static_cast<half>(0.0f);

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

    AscendC::UnaryRepeatParams rp_a_bf2f;
    rp_a_bf2f.dstBlkStride = 1;
    rp_a_bf2f.srcBlkStride = 1;
    rp_a_bf2f.dstRepStride = 16;
    rp_a_bf2f.srcRepStride = 8;

    AscendC::UnaryRepeatParams rp_rot_f2bf;
    rp_rot_f2bf.dstBlkStride = 1;
    rp_rot_f2bf.srcBlkStride = 1;
    rp_rot_f2bf.dstRepStride = static_cast<uint8_t>(hc_len * 8);
    rp_rot_f2bf.srcRepStride = 8;

    int32_t sub_vecs = SUB_S * hc_len;  // <= 64
    uint8_t sub_rep  = static_cast<uint8_t>(sub_vecs * 2);
    uint8_t brcb_rep = static_cast<uint8_t>((sub_vecs + 7) >> 3);
    uint8_t x_row_stride = static_cast<uint8_t>(hc_len * 16);

    wait_flag(PIPE_MTE2, PIPE_V, ev_in);
    wait_flag(PIPE_MTE3, PIPE_V, ev_out);

    for (int32_t sub = 0; sub < NUM_SUB; ++sub) {
        int32_t sub_s0    = sub * SUB_S;
        int32_t sub_valid = valid_rows - sub_s0;
        if (sub_valid > SUB_S) sub_valid = SUB_S;
        if (sub_valid < 0)     sub_valid = 0;

        uint32_t sub_bf_off = static_cast<uint32_t>(sub_s0 * hc_len * DIM * 2);
        uint32_t cur_in_b   = in_byte_off  + sub_bf_off;
        uint32_t cur_out_b  = out_byte_off + sub_bf_off;

        if (sub_valid == 0) {
            // Pure padded sub-chunk on partial kv_seqlen boundary
            if (sub + 1 == NUM_SUB) {
                set_flag(PIPE_V, PIPE_MTE2, ev_in);
            }
            vector_dup(out_ub_h + sub_s0 * hc_len * DIM, zero_h, static_cast<uint8_t>(sub_vecs), 1, 1, 8, 1);
            continue;
        }

        int32_t valid_vecs = sub_valid * hc_len;
        uint8_t valid_rep  = static_cast<uint8_t>(valid_vecs * 2);

        // 1) BF16 -> FP32 (release ev_in immediately after reading the final sub-chunk!)
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[UB_OFF_X_F32].ReinterpretCast<float>(),
            ubRaw[cur_in_b].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            valid_rep,
            rp_bf2f);
        if (sub + 1 == NUM_SUB) {
            set_flag(PIPE_V, PIPE_MTE2, ev_in);
        }
        if (sub_valid < SUB_S) {
            uint8_t pad_rep = static_cast<uint8_t>(sub_rep - valid_rep);
            vector_dup(x_f32 + valid_vecs * DIM, zero_f, pad_rep, 1, 1, 8, 1);
        }
        pipe_barrier(PIPE_V);

        // 2) Exact FP32 sum of squares (in-place fold with repStride=16 -> zero extra sq_red buffer!)
        vmul(sq_f32, x_f32, x_f32, sub_rep, 1, 1, 1, 8, 8, 8);
        if (sub_vecs < 64) {
            vector_dup(rms_f32, zero_f, 1, 1, 1, 8, 1);
        }
        pipe_barrier(PIPE_V);

        vadd(sq_f32, sq_f32, sq_f32 + 64, static_cast<uint8_t>(sub_vecs), 1, 1, 1, 16, 16, 16);
        pipe_barrier(PIPE_V);

        vcadd(rms_f32, sq_f32, static_cast<uint8_t>(sub_vecs), 1, 1, 16, false);
        pipe_barrier(PIPE_V);

        // 3) Exact IEEE-754 FP32 inv_rms = 1 / sqrt(mean_sq + eps)
        vmuls(rms_f32, rms_f32, inv128, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(rms_f32, rms_f32, eps_f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        AscendC::Sqrt<float, false>(
            ubRaw[UB_OFF_RMS_F32].ReinterpretCast<float>(),
            ubRaw[UB_OFF_RMS_F32].ReinterpretCast<float>(),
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

        // 4) x_f32 = x_f32 * inv_rms * w_f32
        //    When sub_vecs >= 32, cols 0..63 finish >= 32 cyc before w_f32 reads them (zero BAR.V!).
        vmul(x_f32,      x_f32,      inv_brcb, static_cast<uint8_t>(sub_vecs), 1, 1, 0, 16, 16, 1);
        vmul(x_f32 + 64, x_f32 + 64, inv_brcb, static_cast<uint8_t>(sub_vecs), 1, 1, 0, 16, 16, 1);
        if (sub_vecs < 32) {
            pipe_barrier(PIPE_V);
        }
        vmul(x_f32,      x_f32,      w_f32,      static_cast<uint8_t>(sub_vecs), 1, 1, 1, 16, 16, 0);
        vmul(x_f32 + 64, x_f32 + 64, w_f32 + 64, static_cast<uint8_t>(sub_vecs), 1, 1, 1, 16, 16, 0);
        pipe_barrier(PIPE_V);

        // 5) Round normalized Q/K to BF16 (RNE) directly into out_bf16[side]: cols 96..127 are FINAL!
        AscendC::Cast<bfloat16_t, float, false>(
            ubRaw[cur_out_b].ReinterpretCast<bfloat16_t>(),
            ubRaw[UB_OFF_X_F32].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_RINT,
            static_cast<uint64_t>(64),
            sub_rep,
            rp_f2bf);
        pipe_barrier(PIPE_V);

        // 6) Partial-96 NeoX RoPE in FP32 on rounded xn_bf16[0..95] (2-pass tmp0/tmp1 reuse!)
        set_vector_mask(0ULL, (1ULL << HALF_R) - 1ULL);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[UB_OFF_X_F32].ReinterpretCast<float>(),
            ubRaw[cur_out_b].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(HALF_R),
            static_cast<uint8_t>(sub_vecs),
            rp_a_bf2f);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[UB_OFF_X_F32 + 192].ReinterpretCast<float>(),
            ubRaw[cur_out_b + 96].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(HALF_R),
            static_cast<uint8_t>(sub_vecs),
            rp_a_bf2f);
        pipe_barrier(PIPE_V);

        __ubuf__ float* rope_sub = rope_f32 + sub_s0 * ROPE_D;

        // Pass A: r_a = a * c - b * sn -> out cols 0..47
        for (int32_t lh = 0; lh < hc_len; ++lh) {
            __ubuf__ float* a_h = x_f32 + lh * DIM;
            __ubuf__ float* b_h = a_h + HALF_R;
            int32_t t_off = lh * SUB_S * 64;
            vmul(tmp0 + t_off, a_h, rope_sub,          static_cast<uint8_t>(SUB_S), 1, 1, 1, 8, x_row_stride, 12);
            vmul(tmp1 + t_off, b_h, rope_sub + HALF_R, static_cast<uint8_t>(SUB_S), 1, 1, 1, 8, x_row_stride, 12);
        }
        pipe_barrier(PIPE_V);
        vsub(tmp0, tmp0, tmp1, static_cast<uint8_t>(sub_vecs), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t lh = 0; lh < hc_len; ++lh) {
            uint32_t t_byte = static_cast<uint32_t>(lh * SUB_S * 64 * 4);
            uint32_t o_byte = cur_out_b + static_cast<uint32_t>(lh * DIM * 2);
            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[o_byte].ReinterpretCast<bfloat16_t>(),
                ubRaw[UB_OFF_TMP0 + t_byte].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(HALF_R),
                static_cast<uint8_t>(SUB_S),
                rp_rot_f2bf);
        }
        pipe_barrier(PIPE_V);

        // Pass B: r_b = b * c + a * sn -> out cols 48..95 (48-lane mask preserves 96..127!)
        for (int32_t lh = 0; lh < hc_len; ++lh) {
            __ubuf__ float* a_h = x_f32 + lh * DIM;
            __ubuf__ float* b_h = a_h + HALF_R;
            int32_t t_off = lh * SUB_S * 64;
            vmul(tmp0 + t_off, b_h, rope_sub,          static_cast<uint8_t>(SUB_S), 1, 1, 1, 8, x_row_stride, 12);
            vmul(tmp1 + t_off, a_h, rope_sub + HALF_R, static_cast<uint8_t>(SUB_S), 1, 1, 1, 8, x_row_stride, 12);
        }
        pipe_barrier(PIPE_V);
        vadd(tmp0, tmp0, tmp1, static_cast<uint8_t>(sub_vecs), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t lh = 0; lh < hc_len; ++lh) {
            uint32_t t_byte = static_cast<uint32_t>(lh * SUB_S * 64 * 4);
            uint32_t o_byte = cur_out_b + static_cast<uint32_t>(lh * DIM * 2);
            AscendC::Cast<bfloat16_t, float, false>(
                ubRaw[o_byte + 96].ReinterpretCast<bfloat16_t>(),
                ubRaw[UB_OFF_TMP0 + t_byte].ReinterpretCast<float>(),
                AscendC::RoundMode::CAST_RINT,
                static_cast<uint64_t>(HALF_R),
                static_cast<uint8_t>(SUB_S),
                rp_rot_f2bf);
        }

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (sub + 1 < NUM_SUB) {
            pipe_barrier(PIPE_V);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, ev_out);
}

// Compute V tile: [S_BLK, hc_len, 128] BF16 -> FP16 (with exact zero-pad for rows >= valid_rows)
__aicore__ inline void compute_v_tile(
    int32_t hc_len,
    int32_t valid_rows,
    uint32_t in_byte_off,
    event_t ev_in,
    event_t ev_out,
    __ubuf__ float* x_f32,
    __ubuf__ half* out_f16,
    AscendC::LocalTensor<uint8_t>& ubRaw)
{
    half zero_h = static_cast<half>(0.0f);

    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    int32_t sub_vecs = SUB_S * hc_len;

    wait_flag(PIPE_MTE2, PIPE_V, ev_in);
    wait_flag(PIPE_MTE3, PIPE_V, ev_out);

    for (int32_t sub = 0; sub < NUM_SUB; ++sub) {
        int32_t sub_s0    = sub * SUB_S;
        int32_t sub_valid = valid_rows - sub_s0;
        if (sub_valid > SUB_S) sub_valid = SUB_S;
        if (sub_valid < 0)     sub_valid = 0;

        int32_t  sub_elem   = sub_s0 * hc_len * DIM;
        uint32_t cur_in_b   = in_byte_off + static_cast<uint32_t>(sub_elem * 2);
        __ubuf__ half* out_s = out_f16 + sub_elem;

        if (sub_valid == 0) {
            if (sub + 1 == NUM_SUB) {
                set_flag(PIPE_V, PIPE_MTE2, ev_in);
            }
            vector_dup(out_s, zero_h, static_cast<uint8_t>(sub_vecs), 1, 1, 8, 1);
            continue;
        }

        int32_t valid_vecs = sub_valid * hc_len;
        uint8_t valid_rep  = static_cast<uint8_t>(valid_vecs * 2);

        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[UB_OFF_X_F32].ReinterpretCast<float>(),
            ubRaw[cur_in_b].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            valid_rep,
            rp_bf2f);
        if (sub + 1 == NUM_SUB) {
            set_flag(PIPE_V, PIPE_MTE2, ev_in);
        }
        pipe_barrier(PIPE_V);

        vconv_f322f16(out_s, x_f32, valid_rep, 1, 1, 4, 8);
        if (sub_valid < SUB_S) {
            uint8_t pad_vecs = static_cast<uint8_t>((SUB_S - sub_valid) * hc_len);
            vector_dup(out_s + valid_vecs * DIM, zero_h, pad_vecs, 1, 1, 8, 1);
        }
        if (sub + 1 < NUM_SUB) {
            pipe_barrier(PIPE_V);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, ev_out);
}

__aicore__ inline void run_qkv_bnsd(
    __gm__ half* __restrict__ gm_qkv,
    __gm__ half* __restrict__ gm_qw,
    __gm__ half* __restrict__ gm_kw,
    __gm__ half* __restrict__ gm_rope,
    __gm__ half* __restrict__ gm_q_out,
    __gm__ half* __restrict__ gm_k_out,
    __gm__ half* __restrict__ gm_v_out,
    int32_t heads,
    int32_t s_in,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps,
    float q_scale)
{
    int32_t num_aiv  = get_block_num();
    int32_t pid      = get_block_idx();

    int32_t num_s    = s_pad / S_BLK;
    int32_t sb_base  = num_s / num_aiv;
    int32_t sb_rem   = num_s % num_aiv;
    int32_t sb_start = pid * sb_base + (pid < sb_rem ? pid : sb_rem);
    int32_t sb_count = sb_base + (pid < sb_rem ? 1 : 0);

    if (sb_count <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, UB_POOL_BYTES);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    uintptr_t ub_base = static_cast<uintptr_t>(ubRaw.GetPhyAddr());

    __ubuf__ half*  ub_in_0   = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_IN0);
    __ubuf__ half*  ub_in_1   = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_IN1);
    __ubuf__ half*  ub_out_0  = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_OUT0);
    __ubuf__ half*  ub_out_1  = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_OUT1);
    __ubuf__ float* x_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_X_F32);
    __ubuf__ float* sq_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_SQ_F32);
    __ubuf__ float* tmp0      = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_TMP0);
    __ubuf__ float* tmp1      = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_TMP1);
    __ubuf__ half*  zero_buf  = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_ZERO);
    __ubuf__ half*  rope_bf16 = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_ROPE_BF);
    __ubuf__ float* rope_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_ROPE_F32);
    __ubuf__ half*  qw_bf16   = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_QW_BF);
    __ubuf__ half*  kw_bf16   = reinterpret_cast<__ubuf__ half*> (ub_base + UB_OFF_KW_BF);
    __ubuf__ float* qw_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_QW_F32);
    __ubuf__ float* kw_f32    = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_KW_F32);
    __ubuf__ float* rms_f32   = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_RMS_F32);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_ONES64);
    __ubuf__ float* inv_brcb  = reinterpret_cast<__ubuf__ float*>(ub_base + UB_OFF_INV_BRCB);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    half  zero_h = static_cast<half>(0.0f);
    float one_f  = 1.0f;
    vector_dup(zero_buf, zero_h, static_cast<uint8_t>(ZERO_ROWS), 1, 1, 8, 1);
    vector_dup(ones64,   one_f,  1, 1, 1, 8, 1);

    copy_gm_to_ubuf(qw_bf16, gm_qw, 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(kw_bf16, gm_kw, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_QKV_MISC);
    wait_flag(PIPE_MTE2, PIPE_V, EV_QKV_MISC);

    AscendC::UnaryRepeatParams rp_bf2f;
    rp_bf2f.dstBlkStride = 1;
    rp_bf2f.srcBlkStride = 1;
    rp_bf2f.dstRepStride = 8;
    rp_bf2f.srcRepStride = 4;

    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[UB_OFF_QW_F32].ReinterpretCast<float>(),
        ubRaw[UB_OFF_QW_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        2,
        rp_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[UB_OFF_KW_F32].ReinterpretCast<float>(),
        ubRaw[UB_OFF_KW_BF].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        2,
        rp_bf2f);
    if (q_scale != 1.0f) {
        float qs_f = q_scale;
        pipe_barrier(PIPE_V);
        vmuls(qw_f32, qw_f32, qs_f, 2, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EV_QKV_OUT0);
    wait_flag(PIPE_V, PIPE_MTE3, EV_QKV_OUT0);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, EV_QKV_IN0);
    set_flag(PIPE_V, PIPE_MTE2, EV_QKV_IN1);
    set_flag(PIPE_V, PIPE_MTE2, EV_QKV_MISC);
    set_flag(PIPE_MTE3, PIPE_V, EV_QKV_OUT0);
    set_flag(PIPE_MTE3, PIPE_V, EV_QKV_OUT1);

    int32_t num_hc = (heads + H_CHUNK - 1) / H_CHUNK;

    for (int32_t bi = 0; bi < sb_count; ++bi) {
        int32_t sb = sb_start + bi;
        int32_t s0 = sb * S_BLK;

        if (s0 >= s_in) {
            zero_pad_bnsd_sblock(gm_q_out, zero_buf, heads, s0, s_pad);
            zero_pad_bnsd_sblock(gm_k_out, zero_buf, heads, s0, s_pad);
            zero_pad_bnsd_sblock(gm_v_out, zero_buf, heads, s0, s_pad);
            continue;
        }

        int32_t valid_q  = s_in - s0;
        if (valid_q > S_BLK) valid_q = S_BLK;
        int32_t valid_kv = kv_seqlen - s0;
        if (valid_kv > S_BLK) valid_kv = S_BLK;
        if (valid_kv < 0)     valid_kv = 0;

        wait_flag(PIPE_V, PIPE_MTE2, EV_QKV_MISC);
        copy_gm_to_ubuf(
            rope_bf16,
            gm_rope + static_cast<int64_t>(s0) * ROPE_D,
            0, 1, static_cast<uint16_t>(valid_q * 6), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_QKV_MISC);

        bool has_kv = (valid_kv > 0);
        if (!has_kv) {
            zero_pad_bnsd_sblock(gm_k_out, zero_buf, heads, s0, s_pad);
            zero_pad_bnsd_sblock(gm_v_out, zero_buf, heads, s0, s_pad);
        }

        int32_t num_kinds   = has_kv ? 3 : 1;
        int32_t total_tiles = num_kinds * num_hc;

        int32_t hc0_len = (heads < H_CHUNK) ? heads : H_CHUNK;
        issue_qkv_tile_load(ub_in_0, EV_QKV_IN0, gm_qkv, 0, 0, hc0_len, s0, valid_q, heads);

        wait_flag(PIPE_MTE2, PIPE_V, EV_QKV_MISC);
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[UB_OFF_ROPE_F32].ReinterpretCast<float>(),
            ubRaw[UB_OFF_ROPE_BF].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            static_cast<uint8_t>((valid_q * ROPE_D + 63) / 64),
            rp_bf2f);
        set_flag(PIPE_V, PIPE_MTE2, EV_QKV_MISC);
        pipe_barrier(PIPE_V);

        for (int32_t t = 0; t < total_tiles; ++t) {
            int32_t side   = t & 1;
            int32_t kind   = t / num_hc;
            int32_t hc     = t - kind * num_hc;
            int32_t h0     = hc * H_CHUNK;
            int32_t hc_len = heads - h0;
            if (hc_len > H_CHUNK) hc_len = H_CHUNK;
            int32_t v_rows = (kind == 0) ? valid_q : valid_kv;

            if (t + 1 < total_tiles) {
                int32_t nt       = t + 1;
                int32_t nside    = side ^ 1;
                int32_t nkind    = nt / num_hc;
                int32_t nhc      = nt - nkind * num_hc;
                int32_t nh0      = nhc * H_CHUNK;
                int32_t nhc_len  = heads - nh0;
                if (nhc_len > H_CHUNK) nhc_len = H_CHUNK;
                int32_t nv_rows  = (nkind == 0) ? valid_q : valid_kv;

                __ubuf__ half* in_next = (nside == 0) ? ub_in_0 : ub_in_1;
                event_t ev_in_next     = (nside == 0) ? EV_QKV_IN0 : EV_QKV_IN1;
                issue_qkv_tile_load(in_next, ev_in_next, gm_qkv, nkind, nh0, nhc_len, s0, nv_rows, heads);
            }

            uint32_t in_byte_off  = (side == 0) ? UB_OFF_IN0  : UB_OFF_IN1;
            uint32_t out_byte_off = (side == 0) ? UB_OFF_OUT0 : UB_OFF_OUT1;
            __ubuf__ half* out_ub = (side == 0) ? ub_out_0    : ub_out_1;
            event_t ev_in         = (side == 0) ? EV_QKV_IN0  : EV_QKV_IN1;
            event_t ev_out        = (side == 0) ? EV_QKV_OUT0 : EV_QKV_OUT1;

            if (kind == 0) {
                compute_qk_tile(
                    hc_len, v_rows, eps,
                    in_byte_off, out_byte_off, ev_in, ev_out,
                    out_ub, x_f32, sq_f32, tmp0, tmp1,
                    rope_f32, qw_f32, rms_f32, ones64, inv_brcb, ubRaw);
                issue_bnsd_tile_store(gm_q_out, out_ub, ev_out, h0, hc_len, s0, s_pad);
            } else if (kind == 1) {
                compute_qk_tile(
                    hc_len, v_rows, eps,
                    in_byte_off, out_byte_off, ev_in, ev_out,
                    out_ub, x_f32, sq_f32, tmp0, tmp1,
                    rope_f32, kw_f32, rms_f32, ones64, inv_brcb, ubRaw);
                issue_bnsd_tile_store(gm_k_out, out_ub, ev_out, h0, hc_len, s0, s_pad);
            } else {
                compute_v_tile(
                    hc_len, v_rows,
                    in_byte_off, ev_in, ev_out,
                    x_f32, out_ub, ubRaw);
                issue_bnsd_tile_store(gm_v_out, out_ub, ev_out, h0, hc_len, s0, s_pad);
            }
        }
    }

    wait_flag(PIPE_V, PIPE_MTE2, EV_QKV_IN0);
    wait_flag(PIPE_V, PIPE_MTE2, EV_QKV_IN1);
    wait_flag(PIPE_V, PIPE_MTE2, EV_QKV_MISC);
    wait_flag(PIPE_MTE3, PIPE_V, EV_QKV_OUT0);
    wait_flag(PIPE_MTE3, PIPE_V, EV_QKV_OUT1);
    pipe_barrier(PIPE_ALL);
}

#endif  // __CCE_AICORE__ && __DAV_C220_VEC__

}  // namespace h3_qkv

// ============================================================================
// Device Kernel Entry Point (Pure 40-AIV)
// ============================================================================
extern "C" __global__ __aicore__ void h3_fast_qkv_bnsd_kernel(
    __gm__ uint8_t* __restrict__ qkv_gm,
    __gm__ uint8_t* __restrict__ q_weight_gm,
    __gm__ uint8_t* __restrict__ k_weight_gm,
    __gm__ uint8_t* __restrict__ rope_table_gm,
    __gm__ uint8_t* __restrict__ q_out_gm,
    __gm__ uint8_t* __restrict__ k_out_gm,
    __gm__ uint8_t* __restrict__ v_out_gm,
    int32_t heads,
    int32_t s_in,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps,
    float q_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_qkv::run_qkv_bnsd(
        reinterpret_cast<__gm__ half*>(qkv_gm),
        reinterpret_cast<__gm__ half*>(q_weight_gm),
        reinterpret_cast<__gm__ half*>(k_weight_gm),
        reinterpret_cast<__gm__ half*>(rope_table_gm),
        reinterpret_cast<__gm__ half*>(q_out_gm),
        reinterpret_cast<__gm__ half*>(k_out_gm),
        reinterpret_cast<__gm__ half*>(v_out_gm),
        heads, s_in, kv_seqlen, s_pad, eps, q_scale);
#endif
}

// ============================================================================
// Host C ABI Launcher
// ============================================================================
#ifndef __CCE_AICORE__

extern "C" int32_t h3_fast_qkv_bnsd_s_blk(void) {
    return h3_qkv::S_BLK;
}

extern "C" int h3_fast_qkv_bnsd_scaled_launch(
    void* stream,
    const void* qkv,
    const void* q_weight,
    const void* k_weight,
    const void* rope_table,
    void* q_out,
    void* k_out,
    void* v_out,
    int32_t heads,
    int32_t s_in,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps,
    float q_scale)
{
    if (qkv == nullptr || q_weight == nullptr || k_weight == nullptr || rope_table == nullptr ||
        q_out == nullptr || k_out == nullptr || v_out == nullptr) {
        return -1;
    }
    if (heads <= 0 || heads > 64 || s_in <= 0 || (s_in % h3_qkv::S_BLK) != 0 ||
        kv_seqlen <= 0 || kv_seqlen > s_in || s_pad < s_in || (s_pad % h3_qkv::S_BLK) != 0) {
        return -2;
    }

    h3_fast_qkv_bnsd_kernel<<<h3_qkv::NUM_AIV, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(qkv)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(q_weight)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k_weight)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(rope_table)),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        heads,
        s_in,
        kv_seqlen,
        s_pad,
        eps,
        q_scale);
    return 0;
}

extern "C" int h3_fast_qkv_bnsd_launch(
    void* stream,
    const void* qkv,
    const void* q_weight,
    const void* k_weight,
    const void* rope_table,
    void* q_out,
    void* k_out,
    void* v_out,
    int32_t heads,
    int32_t s_in,
    int32_t kv_seqlen,
    int32_t s_pad,
    float eps)
{
    return h3_fast_qkv_bnsd_scaled_launch(
        stream, qkv, q_weight, k_weight, rope_table,
        q_out, k_out, v_out,
        heads, s_in, kv_seqlen, s_pad, eps, 1.0f);
}

#endif  // !__CCE_AICORE__
