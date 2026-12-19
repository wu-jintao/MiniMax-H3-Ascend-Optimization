[![MiniMax-H3 on Ascend A3 · 4096 × 4096 · six denoising steps · two dies · 5 upstream PRs](website/public/header.png)](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/)

<div align="center">

**[Interactive report](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/)** · [简体中文](README.zh-CN.md) · [A3 setup](guide/RUNNING.md) · [Measurements](benchmarks/README.md) · [5 Upstream PRs](#five-upstream-open-source-prs)

</div>

# 4K image inference on two Ascend A3 dies

In the [MiniMax-H3-Image Ascend Challenge](https://competition.gitcode.com/competition/2128344276733841409/intro), our team (`wu-jintao` & `Thebearcoding`) cut 15-image 4096 × 4096 generation time from **454.04 s** (initial 8c) and **297.71 s** (B8) down to **200.91 s** (Wave15A release) and **202.13 s** under strict per-step `TokenRefiner` compliance (Wave 18 official PASS, **66.3116**), with Wave 22 `SDMA_0AIV` reaching **202.734 s** (`1.47×` vs B8, `2.24×` vs 8c) and cutting host RSS from `30.71` to `21.23 GiB`.

This repository publishes the offline-verifiable Wave15A implementation (eight Ascend C kernels, vLLM-Omni integration, and paired timing records) alongside the interactive bilingual showcase featuring real Ascend A3 4K outputs and all **five non-overlapping upstream PRs** contributed by our team.

| Release / Scope | 15 × 4K time ↓ | Speedup vs. B8 | Official score | Precision & compliance |
|---|---:|---:|---:|---|
| 8c initial baseline (local `C=5`) | 454.041 s | 0.65× | — | Dense BF16 |
| Stock B8 baseline (official / local) | 297.710 / 297.315 s | 1.00× | 50.3816 | 8-tile VAE · RSS `30.71 GiB` |
| **Wave15A** (published in repo) | **200.906 s** | **−32.52%** | **66.5156** | Official CLIP `0.394867` · 8 Ascend C kernels |
| **Wave 18 compliant** (official PASS) | **202.13 s** | **1.47×** | **66.3116** | Live per-step `TokenRefiner` (`SINGLE_REFINER=0`) |
| **Wave 22 `SDMA_0AIV`** (local `NPU 0`) | **202.734 s** | **1.47×** (`2.24×` vs 8c) | `15/15 OK` | Zero low-bit quant · RSS `21.23 GiB` (`−9.48 GiB`) |

> **Precision discipline**: Zero low-bit quantization (no INT8 / FP8 / INT4 / NVFP4 / W8A8 / HF32). All weights, DiT GEMMs, and residual streams remain BF16 with FP32 softmax/accumulation (`FA V11a` uses FP16 `P×V` in the `[0, 1]` probability domain; inputs/outputs remain BF16).

## Real Ascend A3 outputs

<table>
  <tr>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-02-opt.webp" alt="Coral reef 4K" /><br/><sub><b>Coral reef</b> · 4096² · Seed <code>20276950</code><br/>CLIP cos <code>0.9879</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-01-opt.webp" alt="Rainy street 4K" /><br/><sub><b>Rainy street</b> · 4096² · Seed <code>20269031</code><br/>CLIP cos <code>0.9810</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-03-opt.webp" alt="Glass-dome library 4K" /><br/><sub><b>Glass-dome library</b> · 4096² · Seed <code>20270101</code><br/>CLIP cos <code>0.9771</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-04-opt.webp" alt="Winter portrait 4K" /><br/><sub><b>Winter portrait</b> · 4096² · Seed <code>20270102</code><br/>CLIP cos <code>0.9943</code></sub></td>
  </tr>
</table>

[Drag before/after real comparisons interactively](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#gallery) · [Inspect 441-tile 4K seams](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#vae)

## Five upstream open-source PRs

Every stage of our 4K Ascend A3 serving pipeline is contributed upstream as an independent, zero-conflict PR (verified open & mergeable as of `2026-12-19`):

| Stage | Target repo | PR & author | Verified highlight |
|---|---|---|---|
| **01 Text Encode** | `vllm-project/vllm-omni` | **[#12456](https://github.com/vllm-project/vllm-omni/pull/12456)** (`@Thebearcoding`) | Opt-in `StreamPreEncode`: **`3.31×`** 63 GB Qwen3-VL TP=2 (`413.06 → 124.61 ms / 5 prompts`), `−387.2 ms` steady-state makespan, `0.9917` CLIP cos, `Priority: high` |
| **02 DiT Cross-Die** | `vllm-project/vllm-omni` | **[#12454](https://github.com/vllm-project/vllm-omni/pull/12454)** (`@Thebearcoding`) | Pure-Python `ctypes` SDMA IPC ring: **`1.32×`** NPUGraph BW (`133.7 → 175.9 GB/s/dir`), **`11.5×`** graph capture (`35.6 → 3.1 ms`), `max_abs = 0.0` |
| **03 4K VAE Stitch** | `vllm-project/vllm-omni` | **[#12464](https://github.com/vllm-project/vllm-omni/pull/12464)** (`@wu-jintao`) | Preserve edge strips across 441 tiles: **`−924.76 MiB/die`** peak allocation (`3,087.52 → 2,162.75 MiB`), `9.896 → 8.723 ms` 4K assembly, byte-identical PNGs, CUDA verified by `twu3202` |
| **04 Host SHM Ring** | `vllm-project/vllm-omni` | **[#12455](https://github.com/vllm-project/vllm-omni/pull/12455)** (`@Thebearcoding`) | Hardware-agnostic pre-faulted `/dev/shm` ring + pinned D2H: **`12.63×`** transfer (`36.42 → 2.88 ms/frame`), `−12.7×` page faults, `posix_fallocate` SIGBUS guard, cited in [RFC #12231](https://github.com/vllm-project/vllm-omni/issues/12231) |
| **05 Skill & Audit** | `Ascend/model-agent` | **[#10435](https://gitcode.com/Ascend/model-agent/pull/10435)** (`@Thebearcoding`) | Reusable Ascend A3 optimization skill (`97/100 Tier 1`, `9/9` lint PASS, `10/10` unit tests, `ascend-cla/yes`, `atomgit-bot` 0 issues) + AST compliance & 750W TDP Roofline CLIs |

## Start with the evidence

```bash
git clone https://github.com/wu-jintao/MiniMax-H3-Ascend-Optimization.git
cd MiniMax-H3-Ascend-Optimization
python3 tools/verify.py
```

The checker uses only the Python standard library. It verifies all 39 Wave15A source files and SHA-256 digests, then recomputes medians from both ranks. For a prepared A3 machine, see the [source assembly and launch guide](guide/RUNNING.md).

## Where the time went (Wave15A TP2 microbenchmarks)

One output projection produces contributions on both dies. Writing each full product out, reading it back and then reducing it cost **3.5094 ms** in isolation. The fused path reduces the rows as part of the matrix operation; each die receives the rows it needs in **2.6142 ms**.

| Operation at 16,512 rows | Serial | Wave15A | Less time | Read the implementation |
|---|---:|---:|---:|---|
| Output projection | 3.5094 ms | 2.6142 ms | **25.51%** | [Matmul + reduce-scatter](wave15a/changes/minimax_h3_blocks.py.patch) |
| FC2 | 6.1691 ms | 5.0457 ms | **18.21%** | [Return to sequence shards](wave15a/changes/minimax_h3_blocks.py.patch) |
| QKV | 8.1893 ms | 7.9149 ms | 3.35% | [Overlap AllGather and projection](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp) |
| FC1 + SwiGLU | 10.5897 ms | 10.2876 ms | 2.85% | [Fuse gate and up projection](wave15a/kernels/h3_fused_fc1_swiglu.cpp) |

[All eight kernels and bindings](wave15a/README.md) · [Inspect all 240 measurements](benchmarks/tp2.csv) · [VAE patch & reproduction](community/README.md)

## License and scope

Source code is available under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for provenance. Model weights are obtained separately under the [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE). Displayed showcase previews and 1:1 seam crops are non-commercial benchmark outputs generated by MiniMax-H3-Image on Huawei Ascend Atlas 800I A3.
