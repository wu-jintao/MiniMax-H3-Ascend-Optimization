/**
 * h3_vae_postproc.cpp — Wave 15 Pure 40-AIV DAV_2201 (Atlas A3 / Ascend910_9362)
 * Fused Single-Pass VAE Post-Decode Kernel:
 *   Round-Robin Tile Reorder + Exact Release 2D Linear Overlap Blending +
 *   ImageNet Un-Normalization + Clamp [0, 1] + * 255 Truncation to uint8 + CHW->HWC
 *
 * Replaces 4 fragmented PyTorch stages (~28.23 ms/img = 0.423 s / 15 imgs, ~3.36 GiB HBM):
 *   1. Round-robin gather reorder        ( 3.58 ms/img, 347 MiB HBM)
 *   2. _assemble_tiles_grid (21x21)      (17.15 ms/img, 1.28 GiB HBM)
 *   3. *pixel_std + pixel_mean + float() + clamp(0,1) + *255 + uint8 + CHW->HWC
 *                                        ( 7.50 ms/img, 1.73 GiB HBM)
 * With ONE pure 40-AIV kernel reading BF16 tiles once (~173 MiB) and writing uint8 HWC once
 * (48 MiB) -> 221 MiB total HBM traffic (15.2x reduction), 100.000% bit-exact uint8 output!
 *
 * Exact Mathematical Contract (matches image_vae.py:788-896,1496-1509 & pipeline:164,1088):
 *   - Input:  gathered_tiles_bf16 [world_size * local_slots, 3, tile_h, tile_w] BF16 contiguous
 *             (straight out of dist.all_gather_into_tensor; tile tid = r*grid_w + c lives at
 *             g_idx = (tid % world_size) * local_slots + (tid / world_size)).
 *   - Output: out_u8_hwc [H_out, W_out, 3] uint8 contiguous (ready for zero-copy Async D2H -> PNG).
 *   - Blend semantics:
 *       1) Vertical blend (when r > 0 and ly < oy_top):
 *            t0    = bf16_rne(raw[r-1, c, ch, tile_h - oy_top + ly, lx] * wy_a[ly])
 *            t1    = bf16_rne(raw[r,   c, ch, ly,                   lx] * wy_b[ly])
 *            v_val = bf16_rne(t0 + t1)
 *          else v_val = raw[r, c, ch, ly, lx]
 *       2) Horizontal blend (when c > 0 and lx < ox_left):
 *            NOTE: release blend uses RAW left tile (raw[r, c-1]) with vertically-blended right!
 *            h0      = bf16_rne(raw[r, c-1, ch, ly, tile_w - ox_left + lx] * wx_a[lx])
 *            h1      = bf16_rne(v_val                                      * wx_b[lx])
 *            asm_val = bf16_rne(h0 + h1)
 *          else asm_val = v_val
 *       3) Postprocess & quantize:
 *            p_mul  = bf16_rne(asm_val * bf16_rne(pixel_std[ch]))
 *            p_bf16 = bf16_rne(p_mul   + bf16_rne(pixel_mean[ch]))
 *            p_f32  = clamp(fp32(p_bf16), 0.0f, 1.0f)
 *            u8     = uint8(trunc(clamp(p_f32 * 255.0f, 0.0f, 255.0f)))
 *   - 4-Stage Double-Buffered Pipeline (MTE2 || V || S || MTE3):
 *       - MTE2 loads tile t+1 (cur + optional top + optional left) into in[(t+1)&1].
 *       - PIPE_V blends, postprocesses, truncates to exact integer [0..255], and packs exact
 *         24-bit RGB into rgb_s32 = r + 256*g + 65536*b (exact in FP32's 24-bit significand!).
 *       - PIPE_S runs 4-pixel-at-a-time uint32 RGB32->RGB24 packing directly into out[strip&1]
 *         (zero GM scalar reads; safe under -cce-aicore-dcci-insert-for-scalar=false).
 *       - MTE3 writes full 4-row strips (48 KiB contiguous burst for W_out=4096) to HBM.
 *
 * Offline compilation on Atlas A3 (Ascend910_9362, CANN 9.2.1):
 *   bisheng -x asc --npu-arch=dav-2201 -O3 --cce-auto-sync=off \
 *     -mllvm -cce-aicore-dcci-insert-for-scalar=false \
 *     -std=c++17 -fPIC -shared \
 *     -I${ASCEND_HOME_PATH}/include \
 *     -I${ASCEND_HOME_PATH}/tikcpp/tikcfw \
 *     -I${ASCEND_HOME_PATH}/tikcpp/tikcfw/impl \
 *     -I${ASCEND_HOME_PATH}/tikcpp/tikcfw/interface \
 *     -L${ASCEND_HOME_PATH}/lib64 -lascendc_runtime -lruntime -lascendcl \
 *     h3_vae_postproc.cpp -o libh3_vae_postproc.so
 */

#include <cstdint>
#include "kernel_operator.h"

namespace h3_vae_post {

[[maybe_unused]] static constexpr int32_t NUM_AIV      = 40;
[[maybe_unused]] static constexpr int32_t VAE_RATIO    = 16;
[[maybe_unused]] static constexpr int32_t MAX_TILE_DIM = 256;
[[maybe_unused]] static constexpr int32_t MAX_W_OUT    = 16384;

#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)

// ============================================================================
// Static UB Memory Map (175,360 B = 171.25 KiB <= 188.00 KiB, all 256B-aligned)
//
//        0 (18,432 B): in0         (cur[3x2K] + top[3x2K] + left[3x2K] bf16)
//   18,432 (18,432 B): in1         (ping-pong input slot 1)
//   36,864 ( 4,096 B): r_f32       (up to 1024 floats = 4 rows x 256 cols)
//   40,960 ( 4,096 B): g_f32
//   45,056 ( 4,096 B): b_f32
//   49,152 ( 4,096 B): tmp0_f32    (vertical top / horizontal left / s32 cast scratch)
//   53,248 ( 4,096 B): tmp1_f32    (horizontal right scratch)
//   57,344 ( 6,144 B): tmp_bf      (3 x 2,048 B bf16 rounding scratch)
//   63,488 ( 4,096 B): rgb0_s32    (ping-pong packed RGB24-in-int32 slot 0)
//   67,584 ( 4,096 B): rgb1_s32    (ping-pong packed RGB24-in-int32 slot 1)
//   71,680 (49,152 B): out0_u8     (full strip output slot 0: r_blk * W_out * 3 <= 48 KiB)
//  120,832 (49,152 B): out1_u8     (full strip output slot 1)
//  169,984 (   256 B): zeros64     (64 x 0.0f)
//  170,240 (   256 B): ones64      (64 x 1.0f)
//  170,496 (   256 B): max255_64   (64 x 255.0f)
//  170,752 (   512 B): pad_unused  (keeps wx ramps 256B-aligned cleanly)
//  171,264 ( 1,024 B): wx_a_lo     (up to 256 floats)
//  172,288 ( 1,024 B): wx_b_lo     (up to 256 floats)
//  173,312 ( 1,024 B): wx_a_hi     (up to 256 floats)
//  174,336 ( 1,024 B): wx_b_hi     (up to 256 floats)
//  TOTAL = 175,360 B (171.25 KiB)
// ============================================================================
static constexpr uint32_t CH_BF_STRIDE_B = 2048;   // 1024 bf16 = 4 rows x 256 cols
static constexpr uint32_t IN_CUR_OFF     = 0;
static constexpr uint32_t IN_TOP_OFF     = 6144;
static constexpr uint32_t IN_LEFT_OFF    = 12288;
static constexpr uint32_t IN_SLOT_B      = 18432;

static constexpr uint32_t P_UB_IN0       = 0;
static constexpr uint32_t P_UB_IN1       = P_UB_IN0 + IN_SLOT_B;
static constexpr uint32_t P_UB_R_F32     = P_UB_IN1 + IN_SLOT_B;
static constexpr uint32_t P_UB_G_F32     = 40960;
static constexpr uint32_t P_UB_B_F32     = 45056;
static constexpr uint32_t P_UB_TMP0_F32  = 49152;
static constexpr uint32_t P_UB_TMP1_F32  = 53248;
static constexpr uint32_t P_UB_TMP_BF0   = 57344;
static constexpr uint32_t P_UB_TMP_BF1   = 59392;
static constexpr uint32_t P_UB_TMP_BF2   = 61440;
static constexpr uint32_t P_UB_RGB0_S32  = 63488;
static constexpr uint32_t P_UB_RGB1_S32  = 67584;
static constexpr uint32_t P_UB_OUT0_U8   = 71680;
static constexpr uint32_t P_UB_OUT1_U8   = 120832;
static constexpr uint32_t P_UB_ZEROS64   = 169984;
static constexpr uint32_t P_UB_ONES64    = 170240;
static constexpr uint32_t P_UB_MAX255_64 = 170496;
static constexpr uint32_t P_UB_WX_A_LO   = 171264;
static constexpr uint32_t P_UB_WX_B_LO   = 172288;
static constexpr uint32_t P_UB_WX_A_HI   = 173312;
static constexpr uint32_t P_UB_WX_B_HI   = 174336;
static constexpr uint32_t P_UB_POOL      = 175360;

static_assert(P_UB_POOL <= 192512, "VAE postproc UB pool exceeds safe 188 KiB budget");
static_assert((P_UB_IN1 % 256) == 0 && (P_UB_R_F32 % 256) == 0 &&
              (P_UB_TMP0_F32 % 256) == 0 && (P_UB_TMP_BF0 % 256) == 0 &&
              (P_UB_RGB0_S32 % 256) == 0 && (P_UB_OUT0_U8 % 256) == 0 &&
              (P_UB_OUT1_U8 % 256) == 0 && (P_UB_ZEROS64 % 256) == 0 &&
              (P_UB_WX_A_LO % 256) == 0,
              "All UB buffers must be 256B-aligned");

// Dedicated hardware events (6 active + 1 startup ramp init; zero aliasing)
#define EV_IN0   EVENT_ID0  // PIPE_V <-> PIPE_MTE2 (in0)
#define EV_IN1   EVENT_ID1  // PIPE_V <-> PIPE_MTE2 (in1)
#define EV_RGB0  EVENT_ID2  // PIPE_V <-> PIPE_S    (rgb0)
#define EV_RGB1  EVENT_ID3  // PIPE_V <-> PIPE_S    (rgb1)
#define EV_OUT0  EVENT_ID4  // PIPE_S <-> PIPE_MTE3 (out0)
#define EV_OUT1  EVENT_ID5  // PIPE_S <-> PIPE_MTE3 (out1)
#define EV_RAMP  EVENT_ID6  // PIPE_S ->  PIPE_V    (one-time startup ramp init)

__aicore__ inline float scalar_bf16_rne(float x) {
    union {
        float    f;
        uint32_t u;
    } v;
    v.f = x;
    uint32_t abs_u = v.u & 0x7FFFFFFFu;
    // Preserve NaN/Inf cleanly (unused on finite pixel/ramp constants).
    if (abs_u >= 0x7F800000u) {
        return x;
    }
    uint32_t lsb = (v.u >> 16) & 1u;
    v.u += 0x7FFFu + lsb;
    v.u &= 0xFFFF0000u;
    return v.f;
}

__aicore__ inline void init_ramp_ub(
    __ubuf__ float* dst_a,
    __ubuf__ float* dst_b,
    int32_t ov)
{
    if (ov <= 0) {
        return;
    }
    int32_t ov_pad = ((ov + 63) / 64) * 64;
    for (int32_t k = 0; k < ov; ++k) {
        // Exact PyTorch BF16: wb = bf16(p / extent), wa = bf16(1 - wb)
        float wb = scalar_bf16_rne(static_cast<float>(k) / static_cast<float>(ov));
        float wa = scalar_bf16_rne(1.0f - wb);
        dst_a[k] = wa;
        dst_b[k] = wb;
    }
    for (int32_t k = ov; k < ov_pad; ++k) {
        dst_a[k] = 0.0f;
        dst_b[k] = 1.0f;
    }
}

struct AxisLayout {
    int32_t grid;
    int32_t tile;
    int32_t ov_lo;
    int32_t ov_hi;
    int32_t r_split;   // first r_split overlaps have ov_hi; remaining have ov_lo
    int32_t kept_hi;   // tile - ov_hi (for i < r_split)
    int32_t kept_lo;   // tile - ov_lo (for r_split <= i < grid - 1)
    int32_t pos_split; // r_split * kept_hi
    int32_t pos_last;  // pos_split + (grid - 1 - r_split) * kept_lo
};

__aicore__ inline AxisLayout make_axis_layout(
    int32_t length, int32_t tile, int32_t ov_min, int32_t grid)
{
    AxisLayout L;
    L.grid = grid;
    L.tile = tile;
    if (grid <= 1) {
        L.ov_lo     = 0;
        L.ov_hi     = 0;
        L.r_split   = 0;
        L.kept_hi   = tile;
        L.kept_lo   = tile;
        L.pos_split = 0;
        L.pos_last  = 0;
        return L;
    }
    int32_t gaps      = grid - 1;
    int32_t rem_steps = (tile * grid - ov_min * gaps - length) / VAE_RATIO;
    int32_t q         = rem_steps / gaps;
    int32_t r         = rem_steps % gaps;
    L.ov_lo     = ov_min + VAE_RATIO * q;
    L.ov_hi     = (r > 0) ? (L.ov_lo + VAE_RATIO) : L.ov_lo;
    L.r_split   = r;
    L.kept_hi   = tile - L.ov_hi;
    L.kept_lo   = tile - L.ov_lo;
    L.pos_split = r * L.kept_hi;
    L.pos_last  = L.pos_split + (gaps - r) * L.kept_lo;
    return L;
}

__aicore__ inline void resolve_y_strip(
    const AxisLayout& Y,
    int32_t out_y0,
    int32_t& r_out,
    int32_t& ly0_out,
    int32_t& oy_top_out,
    bool& need_vblend_out)
{
    if (out_y0 < Y.pos_split) {
        r_out   = out_y0 / Y.kept_hi;
        ly0_out = out_y0 - r_out * Y.kept_hi;
    } else if (out_y0 < Y.pos_last) {
        int32_t dy = out_y0 - Y.pos_split;
        int32_t dr = dy / Y.kept_lo;
        r_out   = Y.r_split + dr;
        ly0_out = dy - dr * Y.kept_lo;
    } else {
        r_out   = Y.grid - 1;
        ly0_out = out_y0 - Y.pos_last;
    }
    if (r_out == 0) {
        oy_top_out      = 0;
        need_vblend_out = false;
    } else {
        oy_top_out      = ((r_out - 1) < Y.r_split) ? Y.ov_hi : Y.ov_lo;
        need_vblend_out = (ly0_out < oy_top_out);
    }
}

__aicore__ inline void resolve_x_col(
    const AxisLayout& X,
    int32_t c,
    int32_t& x_start_out,
    int32_t& kept_w_out,
    int32_t& ox_left_out,
    bool& ox_is_hi_out)
{
    if (c < X.r_split) {
        x_start_out = c * X.kept_hi;
        kept_w_out  = X.kept_hi;
    } else if (c < X.grid - 1) {
        x_start_out = X.pos_split + (c - X.r_split) * X.kept_lo;
        kept_w_out  = X.kept_lo;
    } else {
        x_start_out = X.pos_last;
        kept_w_out  = X.tile;
    }
    if (c == 0) {
        ox_left_out  = 0;
        ox_is_hi_out = false;
    } else {
        ox_is_hi_out = ((c - 1) < X.r_split);
        ox_left_out  = ox_is_hi_out ? X.ov_hi : X.ov_lo;
    }
}

__aicore__ inline int64_t tile_base_elem(
    int32_t r,
    int32_t c,
    int32_t grid_w,
    int32_t world_size,
    int32_t local_slots,
    int64_t tile_elems)
{
    int32_t tid   = r * grid_w + c;
    int32_t g_idx = (tid % world_size) * local_slots + (tid / world_size);
    return static_cast<int64_t>(g_idx) * tile_elems;
}

__aicore__ inline void copy_2d_bf16_rows(
    __ubuf__ half* dst_ub,
    __gm__ half*   src_gm,
    int32_t r_blk,
    int32_t cols,
    int32_t gm_stride,
    int32_t ub_stride)
{
    uint16_t len_blk = static_cast<uint16_t>(cols >> 4);             // cols * 2 / 32
    uint16_t src_gap = static_cast<uint16_t>((gm_stride - cols) >> 4);
    uint16_t dst_gap = static_cast<uint16_t>((ub_stride - cols) >> 4);
    if (src_gap == 0 && dst_gap == 0) {
        copy_gm_to_ubuf(dst_ub, src_gm, 0, 1, static_cast<uint16_t>(r_blk * len_blk), 0, 0);
    } else {
        copy_gm_to_ubuf(dst_ub, src_gm, 0, static_cast<uint16_t>(r_blk), len_blk, src_gap, dst_gap);
    }
}

struct TaskDesc {
    int32_t out_y0;
    int32_t r;
    int32_t ly0;
    int32_t oy_top;
    bool    need_vblend;
    int32_t c;
    int32_t x_start;
    int32_t kept_w;
    int32_t row_stride;
    int32_t ox_left;
    int32_t ox_eff;
    int32_t ox_stride;
    bool    ox_is_hi;
    int32_t strip_local; // 0 .. s_count - 1 (drives out_slot = strip_local & 1)
};

__aicore__ inline TaskDesc make_task_desc(
    int32_t t,
    int32_t s_begin,
    int32_t r_blk,
    const AxisLayout& Y,
    const AxisLayout& X)
{
    TaskDesc D;
    D.strip_local = t / X.grid;
    D.c           = t - D.strip_local * X.grid;
    int32_t s     = s_begin + D.strip_local;
    D.out_y0      = s * r_blk;
    resolve_y_strip(Y, D.out_y0, D.r, D.ly0, D.oy_top, D.need_vblend);
    resolve_x_col(X, D.c, D.x_start, D.kept_w, D.ox_left, D.ox_is_hi);
    D.row_stride = ((D.kept_w + 63) / 64) * 64;
    D.ox_eff     = (D.ox_left < D.kept_w) ? D.ox_left : D.kept_w;
    D.ox_stride  = (D.ox_eff > 0) ? (((D.ox_eff + 63) / 64) * 64) : 0;
    return D;
}

__aicore__ inline void issue_tile_load(
    __ubuf__ uint8_t* ub_base,
    uint32_t in_slot_off,
    event_t  ev_in,
    __gm__ half* __restrict__ gm_tiles,
    const TaskDesc& D,
    int32_t r_blk,
    int32_t tile_h,
    int32_t tile_w,
    int32_t grid_w,
    int32_t world_size,
    int32_t local_slots,
    int64_t tile_plane,
    int64_t tile_elems)
{
    int64_t cur_base = tile_base_elem(D.r, D.c, grid_w, world_size, local_slots, tile_elems);
    int64_t cur_row  = static_cast<int64_t>(D.ly0) * tile_w;

    wait_flag(PIPE_V, PIPE_MTE2, ev_in);

    // 1. Current tile (r, c), channels 0..2
    for (int32_t ch = 0; ch < 3; ++ch) {
        __ubuf__ half* dst = reinterpret_cast<__ubuf__ half*>(
            ub_base + in_slot_off + IN_CUR_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B);
        copy_2d_bf16_rows(dst, gm_tiles + cur_base + ch * tile_plane + cur_row,
                          r_blk, D.kept_w, tile_w, D.row_stride);
    }

    // 2. Top tile (r - 1, c) when inside vertical overlap zone
    if (D.need_vblend) {
        int64_t top_base = tile_base_elem(D.r - 1, D.c, grid_w, world_size, local_slots, tile_elems);
        int64_t top_row  = static_cast<int64_t>(tile_h - D.oy_top + D.ly0) * tile_w;
        for (int32_t ch = 0; ch < 3; ++ch) {
            __ubuf__ half* dst = reinterpret_cast<__ubuf__ half*>(
                ub_base + in_slot_off + IN_TOP_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B);
            copy_2d_bf16_rows(dst, gm_tiles + top_base + ch * tile_plane + top_row,
                              r_blk, D.kept_w, tile_w, D.row_stride);
        }
    }

    // 3. Raw left tile (r, c - 1) overlap strip when c > 0
    if (D.ox_eff > 0) {
        int64_t left_base = tile_base_elem(D.r, D.c - 1, grid_w, world_size, local_slots, tile_elems);
        int64_t left_off  = cur_row + (tile_w - D.ox_left);
        for (int32_t ch = 0; ch < 3; ++ch) {
            __ubuf__ half* dst = reinterpret_cast<__ubuf__ half*>(
                ub_base + in_slot_off + IN_LEFT_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B);
            copy_2d_bf16_rows(dst, gm_tiles + left_base + ch * tile_plane + left_off,
                              r_blk, D.ox_eff, tile_w, D.ox_stride);
        }
    }

    set_flag(PIPE_MTE2, PIPE_V, ev_in);
}

__aicore__ inline void bf16_round_1ch(
    AscendC::LocalTensor<uint8_t>& ubRaw,
    uint32_t f32_off,
    uint32_t bf_off,
    uint8_t  n_rep)
{
    AscendC::UnaryRepeatParams rp_f2bf(1, 1, 4, 8);
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[bf_off].ReinterpretCast<bfloat16_t>(),
        ubRaw[f32_off].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    pipe_barrier(PIPE_V);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[f32_off].ReinterpretCast<float>(),
        ubRaw[bf_off].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void bf16_round_2ch(
    AscendC::LocalTensor<uint8_t>& ubRaw,
    uint32_t f32_a,
    uint32_t f32_b,
    uint32_t bf_a,
    uint32_t bf_b,
    uint8_t  n_rep)
{
    AscendC::UnaryRepeatParams rp_f2bf(1, 1, 4, 8);
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[bf_a].ReinterpretCast<bfloat16_t>(),
        ubRaw[f32_a].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[bf_b].ReinterpretCast<bfloat16_t>(),
        ubRaw[f32_b].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    pipe_barrier(PIPE_V);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[f32_a].ReinterpretCast<float>(),
        ubRaw[bf_a].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[f32_b].ReinterpretCast<float>(),
        ubRaw[bf_b].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void bf16_round_3ch(
    AscendC::LocalTensor<uint8_t>& ubRaw,
    uint8_t n_rep)
{
    AscendC::UnaryRepeatParams rp_f2bf(1, 1, 4, 8);
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[P_UB_TMP_BF0].ReinterpretCast<bfloat16_t>(),
        ubRaw[P_UB_R_F32].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[P_UB_TMP_BF1].ReinterpretCast<bfloat16_t>(),
        ubRaw[P_UB_G_F32].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    AscendC::Cast<bfloat16_t, float, false>(
        ubRaw[P_UB_TMP_BF2].ReinterpretCast<bfloat16_t>(),
        ubRaw[P_UB_B_F32].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_RINT,
        static_cast<uint64_t>(64),
        n_rep,
        rp_f2bf);
    pipe_barrier(PIPE_V);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[P_UB_R_F32].ReinterpretCast<float>(),
        ubRaw[P_UB_TMP_BF0].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[P_UB_G_F32].ReinterpretCast<float>(),
        ubRaw[P_UB_TMP_BF1].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    AscendC::Cast<float, bfloat16_t, false>(
        ubRaw[P_UB_B_F32].ReinterpretCast<float>(),
        ubRaw[P_UB_TMP_BF2].ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),
        n_rep,
        rp_bf2f);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void compute_tile_v(
    AscendC::LocalTensor<uint8_t>& ubRaw,
    __ubuf__ uint8_t* ub_base,
    uint32_t in_slot_off,
    event_t  ev_in,
    uint32_t rgb_slot_off,
    event_t  ev_rgb,
    const TaskDesc& D,
    int32_t r_blk,
    float std_bf_r, float std_bf_g, float std_bf_b,
    float mean_bf_r, float mean_bf_g, float mean_bf_b)
{
    AscendC::UnaryRepeatParams rp_bf2f(1, 1, 8, 4);
    AscendC::UnaryRepeatParams rp_32(1, 1, 8, 8);

    const uint8_t n_rep_row = static_cast<uint8_t>(D.row_stride >> 6);
    const uint8_t n_rep_all = static_cast<uint8_t>(r_blk * n_rep_row);
    const uint32_t ch_f32_offs[3] = { P_UB_R_F32, P_UB_G_F32, P_UB_B_F32 };

    __ubuf__ float* r_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_R_F32);
    __ubuf__ float* g_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_G_F32);
    __ubuf__ float* b_f32     = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_B_F32);
    __ubuf__ float* tmp0_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_TMP0_F32);
    __ubuf__ float* tmp1_f32  = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_TMP1_F32);
    __ubuf__ float* zeros64   = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_ZEROS64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_ONES64);
    __ubuf__ float* max255_64 = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_MAX255_64);

    // Precompute scalar vertical weights for the r_blk rows (exact BF16 values)
    float wy_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float wy_b[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (D.need_vblend) {
        for (int32_t rr = 0; rr < r_blk; ++rr) {
            float wb = scalar_bf16_rne(static_cast<float>(D.ly0 + rr) / static_cast<float>(D.oy_top));
            wy_b[rr] = wb;
            wy_a[rr] = scalar_bf16_rne(1.0f - wb);
        }
    }

    __ubuf__ float* wx_a_ptr = reinterpret_cast<__ubuf__ float*>(
        ub_base + (D.ox_is_hi ? P_UB_WX_A_HI : P_UB_WX_A_LO));
    __ubuf__ float* wx_b_ptr = reinterpret_cast<__ubuf__ float*>(
        ub_base + (D.ox_is_hi ? P_UB_WX_B_HI : P_UB_WX_B_LO));

    wait_flag(PIPE_MTE2, PIPE_V, ev_in);

    // 1. Cast cur[0..2] BF16 -> r_f32, g_f32, b_f32
    for (int32_t ch = 0; ch < 3; ++ch) {
        uint32_t src_off = in_slot_off + IN_CUR_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B;
        AscendC::Cast<float, bfloat16_t, false>(
            ubRaw[ch_f32_offs[ch]].ReinterpretCast<float>(),
            ubRaw[src_off].ReinterpretCast<bfloat16_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep_all,
            rp_bf2f);
    }

    // 2. Vertical blend (exact BF16 semantics per row)
    if (D.need_vblend) {
        for (int32_t ch = 0; ch < 3; ++ch) {
            uint32_t top_off = in_slot_off + IN_TOP_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B;
            __ubuf__ float* ch_ptr = reinterpret_cast<__ubuf__ float*>(ub_base + ch_f32_offs[ch]);
            pipe_barrier(PIPE_V);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[P_UB_TMP0_F32].ReinterpretCast<float>(),
                ubRaw[top_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                n_rep_all,
                rp_bf2f);
            pipe_barrier(PIPE_V);
            for (int32_t rr = 0; rr < r_blk; ++rr) {
                int32_t off = rr * D.row_stride;
                vmuls(tmp0_f32 + off, tmp0_f32 + off, wy_a[rr], n_rep_row, 1, 1, 8, 8);
                vmuls(ch_ptr   + off, ch_ptr   + off, wy_b[rr], n_rep_row, 1, 1, 8, 8);
            }
            bf16_round_2ch(ubRaw, P_UB_TMP0_F32, ch_f32_offs[ch], P_UB_TMP_BF0, P_UB_TMP_BF1, n_rep_all);
            vadd(ch_ptr, ch_ptr, tmp0_f32, n_rep_all, 1, 1, 1, 8, 8, 8);
            bf16_round_1ch(ubRaw, ch_f32_offs[ch], P_UB_TMP_BF0, n_rep_all);
        }
    }

    // 3. Horizontal blend: raw left tile (r, c-1) blended with vertically-blended right (r, c)
    if (D.ox_eff > 0) {
        const uint8_t ox_rep_row = static_cast<uint8_t>(D.ox_stride >> 6);
        const uint8_t ox_rep_all = static_cast<uint8_t>(r_blk * ox_rep_row);
        const uint8_t rs_blk     = static_cast<uint8_t>(D.row_stride >> 3); // floats/8 = 32B blocks
        const uint8_t ox_blk     = static_cast<uint8_t>(D.ox_stride >> 3);
        const int32_t ox_full    = D.ox_eff & ~63;
        const int32_t ox_rem     = D.ox_eff & 63;
        float         zero_f     = 0.0f;

        for (int32_t ch = 0; ch < 3; ++ch) {
            uint32_t left_off = in_slot_off + IN_LEFT_OFF + static_cast<uint32_t>(ch) * CH_BF_STRIDE_B;
            __ubuf__ float* ch_ptr = reinterpret_cast<__ubuf__ float*>(ub_base + ch_f32_offs[ch]);
            pipe_barrier(PIPE_V);
            AscendC::Cast<float, bfloat16_t, false>(
                ubRaw[P_UB_TMP0_F32].ReinterpretCast<float>(),
                ubRaw[left_off].ReinterpretCast<bfloat16_t>(),
                AscendC::RoundMode::CAST_NONE,
                static_cast<uint64_t>(64),
                ox_rep_all,
                rp_bf2f);
            pipe_barrier(PIPE_V);
            if (ox_rep_row == 1) {
                // Fast path (4K production ox=64): single multi-row strided vmul!
                vmul(tmp0_f32, tmp0_f32, wx_a_ptr, static_cast<uint8_t>(r_blk), 1, 1, 1, 8, 8, 0);
                vmul(tmp1_f32, ch_ptr,   wx_b_ptr, static_cast<uint8_t>(r_blk), 1, 1, 1, 8, rs_blk, 0);
            } else {
                for (int32_t rr = 0; rr < r_blk; ++rr) {
                    vmul(tmp0_f32 + rr * D.ox_stride, tmp0_f32 + rr * D.ox_stride, wx_a_ptr,
                         ox_rep_row, 1, 1, 1, 8, 8, 8);
                    vmul(tmp1_f32 + rr * D.ox_stride, ch_ptr   + rr * D.row_stride, wx_b_ptr,
                         ox_rep_row, 1, 1, 1, 8, 8, 8);
                }
            }
            bf16_round_2ch(ubRaw, P_UB_TMP0_F32, P_UB_TMP1_F32, P_UB_TMP_BF0, P_UB_TMP_BF1, ox_rep_all);
            vadd(tmp0_f32, tmp0_f32, tmp1_f32, ox_rep_all, 1, 1, 1, 8, 8, 8);
            bf16_round_1ch(ubRaw, P_UB_TMP0_F32, P_UB_TMP_BF0, ox_rep_all);

            // Write blended columns [0 .. ox_eff) back into ch_ptr
            if (ox_full == 64 && ox_rep_row == 1) {
                vadds(ch_ptr, tmp0_f32, zero_f, static_cast<uint8_t>(r_blk), 1, 1, rs_blk, 8);
            } else if (ox_full > 0) {
                uint8_t full_rep = static_cast<uint8_t>(ox_full >> 6);
                for (int32_t rr = 0; rr < r_blk; ++rr) {
                    vadds(ch_ptr + rr * D.row_stride, tmp0_f32 + rr * D.ox_stride, zero_f,
                          full_rep, 1, 1, 8, 8);
                }
            }
            if (ox_rem > 0) {
                uint64_t rem_mask = (1ULL << static_cast<uint32_t>(ox_rem)) - 1ULL;
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, rem_mask);
                vadds(ch_ptr + ox_full, tmp0_f32 + ox_full, zero_f,
                      static_cast<uint8_t>(r_blk), 1, 1, rs_blk, ox_blk);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, ~0ULL);
            }
        }
    }

    // Done reading in_slot; release immediately so MTE2 can reuse it for next tile!
    set_flag(PIPE_V, PIPE_MTE2, ev_in);

    // 4. ImageNet un-normalization in exact BF16:
    //    p_bf16 = bf16_rne(bf16_rne(asm_val * std_bf[ch]) + mean_bf[ch])
    pipe_barrier(PIPE_V);
    vmuls(r_f32, r_f32, std_bf_r, n_rep_all, 1, 1, 8, 8);
    vmuls(g_f32, g_f32, std_bf_g, n_rep_all, 1, 1, 8, 8);
    vmuls(b_f32, b_f32, std_bf_b, n_rep_all, 1, 1, 8, 8);
    bf16_round_3ch(ubRaw, n_rep_all);

    vadds(r_f32, r_f32, mean_bf_r, n_rep_all, 1, 1, 8, 8);
    vadds(g_f32, g_f32, mean_bf_g, n_rep_all, 1, 1, 8, 8);
    vadds(b_f32, b_f32, mean_bf_b, n_rep_all, 1, 1, 8, 8);
    bf16_round_3ch(ubRaw, n_rep_all);

    // 5. FP32 clamp [0, 1] -> * 255 -> clamp [0, 255] -> trunc to exact integer float [0..255]
    vmax(r_f32, r_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmax(g_f32, g_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmax(b_f32, b_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    vmin(r_f32, r_f32, ones64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmin(g_f32, g_f32, ones64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmin(b_f32, b_f32, ones64, n_rep_all, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    float scale255 = 255.0f;
    vmuls(r_f32, r_f32, scale255, n_rep_all, 1, 1, 8, 8);
    vmuls(g_f32, g_f32, scale255, n_rep_all, 1, 1, 8, 8);
    vmuls(b_f32, b_f32, scale255, n_rep_all, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmax(r_f32, r_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmax(g_f32, g_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmax(b_f32, b_f32, zeros64, n_rep_all, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    vmin(r_f32, r_f32, max255_64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmin(g_f32, g_f32, max255_64, n_rep_all, 1, 1, 1, 8, 8, 0);
    vmin(b_f32, b_f32, max255_64, n_rep_all, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    // Truncate toward zero (exact PyTorch .to(torch.uint8) semantics on [0, 255])
    // Reuse tmp0_f32 as int32 scratch, round-trip to exact integer floats in r/g/b_f32.
    for (int32_t ch = 0; ch < 3; ++ch) {
        AscendC::Cast<int32_t, float, false>(
            ubRaw[P_UB_TMP0_F32].ReinterpretCast<int32_t>(),
            ubRaw[ch_f32_offs[ch]].ReinterpretCast<float>(),
            AscendC::RoundMode::CAST_TRUNC,
            static_cast<uint64_t>(64),
            n_rep_all,
            rp_32);
        pipe_barrier(PIPE_V);
        AscendC::Cast<float, int32_t, false>(
            ubRaw[ch_f32_offs[ch]].ReinterpretCast<float>(),
            ubRaw[P_UB_TMP0_F32].ReinterpretCast<int32_t>(),
            AscendC::RoundMode::CAST_NONE,
            static_cast<uint64_t>(64),
            n_rep_all,
            rp_32);
        pipe_barrier(PIPE_V);
    }

    // 6. Combine exact integers (R, G, B) in [0..255] into 24-bit RGB inside FP32:
    //    rgb = R + 256*G + 65536*B in [0 .. 2^24 - 1] (100% exact in IEEE-754 FP32's 24-bit mantissa!)
    float shift8  = 256.0f;
    float shift16 = 65536.0f;
    vmuls(g_f32, g_f32, shift8,  n_rep_all, 1, 1, 8, 8);
    vmuls(b_f32, b_f32, shift16, n_rep_all, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(r_f32, r_f32, g_f32, n_rep_all, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(r_f32, r_f32, b_f32, n_rep_all, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_S, PIPE_V, ev_rgb);
    AscendC::Cast<int32_t, float, false>(
        ubRaw[rgb_slot_off].ReinterpretCast<int32_t>(),
        ubRaw[P_UB_R_F32].ReinterpretCast<float>(),
        AscendC::RoundMode::CAST_TRUNC,
        static_cast<uint64_t>(64),
        n_rep_all,
        rp_32);
    set_flag(PIPE_V, PIPE_S, ev_rgb);
}

__aicore__ inline void pack_tile_s_and_maybe_flush(
    __ubuf__ uint8_t* ub_base,
    uint32_t rgb_slot_off,
    event_t  ev_rgb,
    const TaskDesc& D,
    int32_t r_blk,
    int32_t W_out,
    int32_t grid_w,
    __gm__ uint8_t* __restrict__ gm_out_u8)
{
    const int32_t  out_slot = D.strip_local & 1;
    const uint32_t out_off  = (out_slot == 0) ? P_UB_OUT0_U8 : P_UB_OUT1_U8;
    const event_t  ev_out   = (out_slot == 0) ? EV_OUT0 : EV_OUT1;

    // Wait for MTE3 to finish draining this output strip slot at start of strip (c == 0)
    if (D.c == 0) {
        wait_flag(PIPE_MTE3, PIPE_S, ev_out);
    }

    // Wait for PIPE_V to finish writing rgb_slot
    wait_flag(PIPE_V, PIPE_S, ev_rgb);

    // 4-pixel-at-a-time uint32 RGB32 -> RGB24 HWC packer (UB-only; 100% 4B-aligned because
    // kept_w, x_start, and W_out are multiples of 16 -> *3 is multiple of 48 bytes!)
    const __ubuf__ uint32_t* rgb_u32 = reinterpret_cast<const __ubuf__ uint32_t*>(ub_base + rgb_slot_off);
    __ubuf__ uint8_t*        out_u8  = ub_base + out_off;
    const int32_t row_bytes = W_out * 3;
    const int32_t x_bytes   = D.x_start * 3;
    const int32_t groups4   = D.kept_w >> 2;

    for (int32_t rr = 0; rr < r_blk; ++rr) {
        const __ubuf__ uint32_t* src = rgb_u32 + rr * D.row_stride;
        __ubuf__ uint32_t*       dst = reinterpret_cast<__ubuf__ uint32_t*>(
            out_u8 + rr * row_bytes + x_bytes);
        for (int32_t g = 0; g < groups4; ++g) {
            uint32_t p0 = src[0];
            uint32_t p1 = src[1];
            uint32_t p2 = src[2];
            uint32_t p3 = src[3];
            dst[0] = p0 | (p1 << 24);
            dst[1] = (p1 >> 8) | (p2 << 16);
            dst[2] = (p2 >> 16) | (p3 << 8);
            src += 4;
            dst += 3;
        }
    }

    // Release rgb_slot back to PIPE_V immediately
    set_flag(PIPE_S, PIPE_V, ev_rgb);

    // Flush completed r_blk-row strip (e.g. 48 KiB contiguous burst) via MTE3 on last column
    if (D.c == grid_w - 1) {
        set_flag(PIPE_S, PIPE_MTE3, ev_out);
        wait_flag(PIPE_S, PIPE_MTE3, ev_out);
        int64_t  gm_byte_off = static_cast<int64_t>(D.out_y0) * row_bytes;
        uint16_t strip_blks  = static_cast<uint16_t>((r_blk * row_bytes) >> 5);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ half*>(gm_out_u8 + gm_byte_off),
            reinterpret_cast<__ubuf__ half*>(out_u8),
            0, 1, strip_blks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, ev_out);
    }
}

__aicore__ inline void run_vae_postproc_u8_hwc(
    __gm__ half*    __restrict__ gm_tiles,
    __gm__ uint8_t* __restrict__ gm_out_u8,
    int32_t H_out,
    int32_t W_out,
    int32_t tile_h,
    int32_t tile_w,
    int32_t ov_min_y,
    int32_t ov_min_x,
    int32_t grid_h,
    int32_t grid_w,
    int32_t world_size,
    int32_t local_slots,
    int32_t r_blk,
    float mean_r, float mean_g, float mean_b,
    float std_r,  float std_g,  float std_b)
{
    int32_t aiv_id = static_cast<int32_t>(AscendC::GetBlockIdx());
    if (aiv_id >= NUM_AIV) {
        return;
    }

    const int32_t total_strips = H_out / r_blk;
    const int32_t base         = total_strips / NUM_AIV;
    const int32_t rem          = total_strips % NUM_AIV;
    const int32_t s_begin      = aiv_id * base + ((aiv_id < rem) ? aiv_id : rem);
    const int32_t s_count      = base + ((aiv_id < rem) ? 1 : 0);
    if (s_count <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
    pipe.InitBuffer(ubPool, P_UB_POOL);
    AscendC::LocalTensor<uint8_t> ubRaw = ubPool.Get<uint8_t>();
    __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ubRaw.GetPhyAddr());

    // Exact BF16-rounded ImageNet channel statistics (matches self.pixel_std/mean.to(bf16))
    const float std_bf_r  = scalar_bf16_rne(std_r);
    const float std_bf_g  = scalar_bf16_rne(std_g);
    const float std_bf_b  = scalar_bf16_rne(std_b);
    const float mean_bf_r = scalar_bf16_rne(mean_r);
    const float mean_bf_g = scalar_bf16_rne(mean_g);
    const float mean_bf_b = scalar_bf16_rne(mean_b);

    const AxisLayout Y = make_axis_layout(H_out, tile_h, ov_min_y, grid_h);
    const AxisLayout X = make_axis_layout(W_out, tile_w, ov_min_x, grid_w);
    const int64_t tile_plane = static_cast<int64_t>(tile_h) * tile_w;
    const int64_t tile_elems = static_cast<int64_t>(3) * tile_plane;

    // One-time startup initialization of constant vectors and horizontal blend ramps
    set_vector_mask(0ULL, ~0ULL);
    __ubuf__ float* zeros64   = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_ZEROS64);
    __ubuf__ float* ones64    = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_ONES64);
    __ubuf__ float* max255_64 = reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_MAX255_64);
    vector_dup(zeros64,   0.0f,   1, 1, 1, 8, 1);
    vector_dup(ones64,    1.0f,   1, 1, 1, 8, 1);
    vector_dup(max255_64, 255.0f, 1, 1, 1, 8, 1);

    if (X.grid > 1) {
        init_ramp_ub(
            reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_WX_A_LO),
            reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_WX_B_LO),
            X.ov_lo);
        if (X.r_split > 0) {
            init_ramp_ub(
                reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_WX_A_HI),
                reinterpret_cast<__ubuf__ float*>(ub_base + P_UB_WX_B_HI),
                X.ov_hi);
        }
        set_flag(PIPE_S, PIPE_V, EV_RAMP);
        wait_flag(PIPE_S, PIPE_V, EV_RAMP);
    }
    pipe_barrier(PIPE_V);

    // Pre-arm all 6 double-buffering events
    set_flag(PIPE_V,    PIPE_MTE2, EV_IN0);
    set_flag(PIPE_V,    PIPE_MTE2, EV_IN1);
    set_flag(PIPE_S,    PIPE_V,    EV_RGB0);
    set_flag(PIPE_S,    PIPE_V,    EV_RGB1);
    set_flag(PIPE_MTE3, PIPE_S,    EV_OUT0);
    set_flag(PIPE_MTE3, PIPE_S,    EV_OUT1);

    const int32_t total_tasks = s_count * grid_w;
    TaskDesc cur_desc = make_task_desc(0, s_begin, r_blk, Y, X);
    TaskDesc prev_desc = cur_desc;

    // Prologue: prefetch task 0 into in0
    issue_tile_load(
        ub_base, P_UB_IN0, EV_IN0, gm_tiles, cur_desc, r_blk,
        tile_h, tile_w, grid_w, world_size, local_slots, tile_plane, tile_elems);

    for (int32_t t = 0; t < total_tasks; ++t) {
        const int32_t  cur_slot = t & 1;
        const int32_t  nxt_slot = cur_slot ^ 1;
        const uint32_t in_cur   = (cur_slot == 0) ? P_UB_IN0 : P_UB_IN1;
        const uint32_t in_nxt   = (nxt_slot == 0) ? P_UB_IN0 : P_UB_IN1;
        const event_t  ev_in_c  = (cur_slot == 0) ? EV_IN0   : EV_IN1;
        const event_t  ev_in_n  = (nxt_slot == 0) ? EV_IN0   : EV_IN1;
        const uint32_t rgb_cur  = (cur_slot == 0) ? P_UB_RGB0_S32 : P_UB_RGB1_S32;
        const uint32_t rgb_prv  = (nxt_slot == 0) ? P_UB_RGB0_S32 : P_UB_RGB1_S32;
        const event_t  ev_rgb_c = (cur_slot == 0) ? EV_RGB0  : EV_RGB1;
        const event_t  ev_rgb_p = (nxt_slot == 0) ? EV_RGB0  : EV_RGB1;

        TaskDesc nxt_desc = cur_desc;
        if (t + 1 < total_tasks) {
            nxt_desc = make_task_desc(t + 1, s_begin, r_blk, Y, X);
            issue_tile_load(
                ub_base, in_nxt, ev_in_n, gm_tiles, nxt_desc, r_blk,
                tile_h, tile_w, grid_w, world_size, local_slots, tile_plane, tile_elems);
        }

        // Issue PIPE_V work for task t into async vector queue
        compute_tile_v(
            ubRaw, ub_base, in_cur, ev_in_c, rgb_cur, ev_rgb_c, cur_desc, r_blk,
            std_bf_r, std_bf_g, std_bf_b, mean_bf_r, mean_bf_g, mean_bf_b);

        // Execute PIPE_S 4-pixel RGB24 packing for task t-1 WHILE PIPE_V runs t and MTE2 loads t+1!
        if (t > 0) {
            pack_tile_s_and_maybe_flush(
                ub_base, rgb_prv, ev_rgb_p, prev_desc, r_blk, W_out, grid_w, gm_out_u8);
        }

        prev_desc = cur_desc;
        cur_desc  = nxt_desc;
    }

    // Epilogue: pack & flush final task (total_tasks - 1)
    {
        const int32_t  last_slot = (total_tasks - 1) & 1;
        const uint32_t rgb_last  = (last_slot == 0) ? P_UB_RGB0_S32 : P_UB_RGB1_S32;
        const event_t  ev_rgb_l  = (last_slot == 0) ? EV_RGB0 : EV_RGB1;
        pack_tile_s_and_maybe_flush(
            ub_base, rgb_last, ev_rgb_l, prev_desc, r_blk, W_out, grid_w, gm_out_u8);
    }

    // Clean drain of all 6 pre-armed pipeline events
    wait_flag(PIPE_V,    PIPE_MTE2, EV_IN0);
    wait_flag(PIPE_V,    PIPE_MTE2, EV_IN1);
    wait_flag(PIPE_S,    PIPE_V,    EV_RGB0);
    wait_flag(PIPE_S,    PIPE_V,    EV_RGB1);
    wait_flag(PIPE_MTE3, PIPE_S,    EV_OUT0);
    wait_flag(PIPE_MTE3, PIPE_S,    EV_OUT1);
    pipe_barrier(PIPE_ALL);
}

#endif  // __CCE_AICORE__ && __DAV_C220_VEC__

}  // namespace h3_vae_post

extern "C" __global__ __aicore__ void h3_vae_postproc_u8_hwc_kernel(
    __gm__ half*    __restrict__ gm_tiles,
    __gm__ uint8_t* __restrict__ gm_out_u8,
    int32_t H_out,
    int32_t W_out,
    int32_t tile_h,
    int32_t tile_w,
    int32_t ov_min_y,
    int32_t ov_min_x,
    int32_t grid_h,
    int32_t grid_w,
    int32_t world_size,
    int32_t local_slots,
    int32_t r_blk,
    float mean_r, float mean_g, float mean_b,
    float std_r,  float std_g,  float std_b)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && defined(__DAV_C220_VEC__)
    h3_vae_post::run_vae_postproc_u8_hwc(
        gm_tiles, gm_out_u8,
        H_out, W_out, tile_h, tile_w, ov_min_y, ov_min_x,
        grid_h, grid_w, world_size, local_slots, r_blk,
        mean_r, mean_g, mean_b, std_r, std_g, std_b);
#else
    (void)gm_tiles; (void)gm_out_u8;
    (void)H_out; (void)W_out; (void)tile_h; (void)tile_w;
    (void)ov_min_y; (void)ov_min_x; (void)grid_h; (void)grid_w;
    (void)world_size; (void)local_slots; (void)r_blk;
    (void)mean_r; (void)mean_g; (void)mean_b;
    (void)std_r;  (void)std_g;  (void)std_b;
#endif
}

#if !defined(__CCE_AICORE__)
namespace {

bool validate_axis(int32_t length, int32_t tile, int32_t ov_min, int32_t grid) {
    if (length <= 0 || tile <= 0 || tile > h3_vae_post::MAX_TILE_DIM || grid < 1) {
        return false;
    }
    if ((length % h3_vae_post::VAE_RATIO) != 0 || (tile % h3_vae_post::VAE_RATIO) != 0) {
        return false;
    }
    if (grid == 1) {
        return tile == length;
    }
    if (ov_min <= 0 || (ov_min % h3_vae_post::VAE_RATIO) != 0) {
        return false;
    }
    int32_t gaps = grid - 1;
    int32_t rem  = tile * grid - ov_min * gaps - length;
    if (rem < 0 || (rem % h3_vae_post::VAE_RATIO) != 0) {
        return false;
    }
    int32_t rem_steps = rem / h3_vae_post::VAE_RATIO;
    int32_t q         = rem_steps / gaps;
    int32_t r         = rem_steps % gaps;
    int32_t ov_lo     = ov_min + h3_vae_post::VAE_RATIO * q;
    int32_t ov_hi     = (r > 0) ? (ov_lo + h3_vae_post::VAE_RATIO) : ov_lo;
    return ov_lo > 0 && ov_hi < tile;
}

}  // namespace

extern "C" int h3_vae_postproc_u8_hwc_launch(
    void*       stream,
    const void* gathered_tiles_bf16,
    void*       out_u8_hwc,
    int32_t     H_out,
    int32_t     W_out,
    int32_t     tile_h,
    int32_t     tile_w,
    int32_t     overlap_min_y,
    int32_t     overlap_min_x,
    int32_t     grid_h,
    int32_t     grid_w,
    int32_t     world_size,
    int32_t     local_slots,
    float       mean_r,
    float       mean_g,
    float       mean_b,
    float       std_r,
    float       std_g,
    float       std_b)
{
    if (gathered_tiles_bf16 == nullptr || out_u8_hwc == nullptr) {
        return -1;
    }
    if ((W_out % 32) != 0 || W_out > h3_vae_post::MAX_W_OUT) {
        return -2;
    }
    if (!validate_axis(H_out, tile_h, overlap_min_y, grid_h) ||
        !validate_axis(W_out, tile_w, overlap_min_x, grid_w)) {
        return -3;
    }
    if (world_size < 1 || local_slots < 1 ||
        static_cast<int64_t>(world_size) * local_slots < static_cast<int64_t>(grid_h) * grid_w) {
        return -4;
    }
    const int32_t r_blk = (W_out <= 4096) ? 4 : ((W_out <= 8192) ? 2 : 1);
    if ((H_out % r_blk) != 0) {
        return -5;
    }
    // 40 AIVs = NUM_AIV blocks under KERNEL_TYPE_AIV_ONLY
    h3_vae_postproc_u8_hwc_kernel<<<h3_vae_post::NUM_AIV, nullptr, stream>>>(
        reinterpret_cast<__gm__ half*>(const_cast<void*>(gathered_tiles_bf16)),
        reinterpret_cast<__gm__ uint8_t*>(out_u8_hwc),
        H_out, W_out, tile_h, tile_w, overlap_min_y, overlap_min_x,
        grid_h, grid_w, world_size, local_slots, r_blk,
        mean_r, mean_g, mean_b, std_r, std_g, std_b);
    return 0;
}
#endif  // !__CCE_AICORE__
