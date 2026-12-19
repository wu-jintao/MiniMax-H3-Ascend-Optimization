[![MiniMax-H3 on Ascend A3 · 4096 × 4096 · six denoising steps · two dies](website/public/header.png)](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/)

<div align="center">

**[Interactive report](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/)** · [简体中文](README.zh-CN.md) · [A3 setup](guide/RUNNING.md) · [Measurements](benchmarks/README.md) · [vLLM-Omni PR #12464](https://github.com/vllm-project/vllm-omni/pull/12464)

</div>

# 4K image inference on two Ascend dies

Our team reduced the time to generate **15 images from 297.71 s to 200.91 s** in the [MiniMax-H3-Image competition](https://competition.gitcode.com/competition/2128344276733841409/intro). This release contains the Wave15A implementation, including eight Ascend C kernels, the vLLM-Omni integration and data you can check on a laptop.

| Official batch time | Time saved vs. B8 | Team score | Official mean CLIP |
|---:|---:|---:|---:|
| **200.906 s** | **32.52%** | **66.515614** | **0.394867** |

Each run used the official weights, six denoising steps and 4096 × 4096 PNG output. Batch time covers all 15 timed requests after warm-up. CLIP covers 10 samples. B8 is our earlier submission with eight VAE tiles per decoder call.

## Start with the evidence

```bash
git clone https://github.com/wu-jintao/MiniMax-H3-Ascend-Optimization.git
cd MiniMax-H3-Ascend-Optimization
python3 tools/verify.py
```

The checker uses the Python standard library. It validates the distributed code and records, then recomputes medians from both ranks. For a prepared A3 machine, see the [source assembly and launch guide](guide/RUNNING.md). The public launcher was checked offline. The scores above come from the original competition deployment.

## Where the time went

One output projection produces contributions on both dies. Writing each full product out, reading it back and then reducing it cost **3.5094 ms** in isolation. The fused path reduces the rows as part of the matrix operation. Each die receives the rows it needs in **2.6142 ms**.

| Operation at 16,512 rows | Serial | Wave15A | Less time | Read the implementation |
|---|---:|---:|---:|---|
| Output projection | 3.5094 ms | 2.6142 ms | **25.51%** | [Matmul + reduce-scatter](wave15a/changes/minimax_h3_blocks.py.patch) |
| FC2 | 6.1691 ms | 5.0457 ms | **18.21%** | [Return to sequence shards](wave15a/changes/minimax_h3_blocks.py.patch) |
| QKV | 8.1893 ms | 7.9149 ms | 3.35% | [Overlap AllGather and projection](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp) |
| FC1 + SwiGLU | 10.5897 ms | 10.2876 ms | 2.85% | [Fuse gate and up projection](wave15a/kernels/h3_fused_fc1_swiglu.cpp) |

These are separate two-rank experiments on synthetic inputs. For each synchronized group of four calls, we take the slower rank's per-call time, then the median across groups. Adding the savings would double-count overlapping work. [Inspect all 240 measurements](benchmarks/tp2.csv) or [compare the paths interactively](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#kernels).

### Follow a request through the code

1. **Start local work while remote rows arrive.** [The transformer blocks](wave15a/changes/minimax_h3_blocks.py.patch) schedule projection slices on a compute stream alongside communication. The [QKV kernel](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp) applies normalization and partial RoPE, then writes a head-major layout.
2. **Compute dense attention.** [The attention kernel](wave15a/kernels/h3_fast_fa.cpp) visits the full valid key/value sequence. It uses BF16 queries and keys, FP16 probabilities and values, and FP32 accumulation.
3. **Reuse intermediate results within a block.** [Modulation](wave15a/kernels/h3_fast_mod.cpp) and [FC1 + SwiGLU](wave15a/kernels/h3_fused_fc1_swiglu.cpp) keep intermediate tensors close to the computation. [The VAE path](wave15a/changes/image_vae.py.patch) handles tiled decoding and [output assembly](wave15a/kernels/h3_vae_postproc.cpp).

[All eight kernels and bindings](wave15a/README.md) · [Execution defaults](wave15a/flags.sh) · [Source manifest](wave15a/manifest.json)

## A separate contribution to vLLM-Omni

How do you stitch 441 overlapping tiles without allocating another full grid? [PR #12464](https://github.com/vllm-project/vllm-omni/pull/12464) preserves the edge strips needed at intersections and writes directly into the result. It targets a separate upstream revision.

| Ascend A3 measurement | Before | After |
|---|---:|---:|
| Assembly only, synthetic 4K tiles | 9.896 ms | 8.723 ms |
| Full eager VAE decode, rainy street | 894.406 ms | 891.447 ms |
| Full eager VAE decode, coral reef | 894.977 ms | 891.527 ms |
| Peak allocated per die | 3,087.52 MiB | **2,162.75 MiB** |
| Peak reserved per die | 3,306 MiB | 3,306 MiB |

Both fixed inputs produced byte-identical 4K PNG pairs. The memory reduction of **924.76 MiB per die** applies to eager VAE decoding. This experiment excludes denoising and serving.

[Explore all 441 tiles](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#vae) · [Patch, tests and reproduction](community/README.md) · [CLIP and image hashes](benchmarks/samples.json)

## Credits and scope

**Thebearcoding** and **[wu-jintao](https://github.com/wu-jintao)** collaborated on the competition solution. Thebearcoding led the Wave implementation. Wu Jintao prepared this public release and authored the independent VAE PR. Thanks to the [vLLM-Omni community](https://github.com/vllm-project/vllm-omni) for the inference framework and review.

Source code is available under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for provenance. Obtain [model weights](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) separately under the model's own terms. The [illustrations](website/scripts/landscapes.mjs) are drawn from mathematical curves.
