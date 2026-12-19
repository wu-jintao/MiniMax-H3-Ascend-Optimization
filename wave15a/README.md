# Wave15A implementation

[中文导读](#中文导读) · [Measurements](../benchmarks/README.md) · [Prepare the source tree](../guide/RUNNING.md) · [Interactive report](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#kernels)

Start with [the transformer blocks](changes/minimax_h3_blocks.py.patch). Follow `forward_sp` from the input rows owned by each die to the point where the next layer receives its rows. The public launcher sets `H3_NPU_FUSED_COMM_MODE=nslice` through [flags.sh](flags.sh). Reading a function's default argument alone can lead you down a different path.

## Follow a measurement to the code

| Row in [tp2.csv](../benchmarks/tp2.csv) | Paired median, ms | Where to look |
|---|---:|---|
| `qkv` | 8.1893 → 7.9149 | [Start work on local rows](changes/minimax_h3_blocks.py.patch#L1032) during the gather. [Project QKV and lay out the heads](kernels/h3_fused_qkv_rope_bnsd.cpp) with QK normalization and partial rotation. |
| `out_proj` | 3.5094 → 2.6142 | [Output projection](changes/minimax_h3_blocks.py.patch#L1484) calls `torch_npu`'s `npu_mm_reduce_scatter_base`. The collective returns the rows this die owns. |
| `fc1` | 10.5897 → 10.2876 | Compare [the local and gathered phases](changes/minimax_h3_blocks.py.patch#L1608) with [the FC1 region launcher](kernels/h3_fused_fc1_swiglu.py). |
| `fc2` | 6.1691 → 5.0457 | [The MLP output](changes/minimax_h3_blocks.py.patch#L1760) also uses matrix multiplication with reduce-scatter. |

These are synchronized, synthetic two-die measurements at 16,512 rows. Run `python3 tools/verify.py` at the repository root to recompute them. The [timing protocol](../benchmarks/README.md) explains why they should be read separately. The line links above point into the published patch, so the line numbers change after application.

## Eight Ascend C build targets

Each row links the implementation to its Python entry points. A shared library may expose several routines. Compilation and runtime selection are separate checks.

| Data path | C++ source | Python binding |
|---|---|---|
| Project hidden states, normalize Q/K, rotate 96 channels and pack BNSD | [Fused QKV](kernels/h3_fused_qkv_rope_bnsd.cpp) | [Projection and packing](kernels/h3_fused_qkv_rope_bnsd.py) |
| Pack an already projected QKV tensor | [QKV conversion](kernels/h3_fast_qkv_bnsd.cpp) | [Conversion](kernels/h3_fast_qkv_bnsd.py) |
| Attend over the full valid KV sequence | [Dense attention](kernels/h3_fast_fa.cpp) | [Attention](kernels/h3_fast_fa.py) |
| Apply residual gates, indexed modulation and normalization | [Modulation](kernels/h3_fast_mod.cpp) | [Gate and norm](kernels/h3_fast_mod.py) |
| Fuse the first MLP projection with SwiGLU | [FC1](kernels/h3_fused_fc1_swiglu.cpp) | [Regions and bias](kernels/h3_fused_fc1_swiglu.py) |
| Multiply with a weight in FRACTAL_NZ layout | [NZ GEMM](kernels/h3_fast_gemm_nz.cpp) | [GEMM](kernels/h3_fast_gemm_nz.py) |
| Run decoder QKV preparation, residual normalization and SwiGLU | [VAE operations](kernels/h3_vae_fast_ops.cpp) | [Decoder](kernels/h3_vae_fast_ops.py) |
| Reorder, blend and convert tiles to uint8 HWC | [VAE output](kernels/h3_vae_postproc.cpp) | [Postprocessing](kernels/h3_vae_postproc.py) |

The [manifest](manifest.json) maps 16 patches and 23 new files to their locations in vLLM-Omni. [The build plan](../tools/run_a3.sh) prints the source name, library environment variable and target-specific flags. Actual dispatch also depends on shape, layout, dtype and the installed runtime.

## 中文导读

想看双芯怎样分工，可以先读 [`run_overlapped_nslice`](changes/minimax_h3_blocks.py.patch#L340)。以 QKV 为例，本芯已有一部分输入行，可以先用它们计算一部分输出列。等另一芯的数据到齐，再补齐剩余区域。FC1 也分两段执行。具体切分方式见[运行参数](flags.sh)。

输出投影和 FC2 走另一条路径。对照[注意力输出](changes/minimax_h3_blocks.py.patch#L1484)和 [MLP 输出](changes/minimax_h3_blocks.py.patch#L1760)，两处都能找到 `torch_npu` 的矩阵乘与归约分片接口。上表列出的 8 个 C++ 编译目标中，融合 QKV 和已投影 QKV 的整理分别适用于不同入口。编译成功后，还要结合张量形状、布局和精度查看实际选路。

[比赛版 VAE 后处理](kernels/h3_vae_postproc.cpp)与[独立的 vLLM-Omni PR](../community/README.md)基于不同的上游提交。两者分别还原，分别测量。可从[中文运行指南](../guide/RUNNING.zh-CN.md)开始，在普通电脑上先复核记录。
