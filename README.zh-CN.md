[![MiniMax-H3 昇腾 A3 双芯推理优化 · 4096 × 4096 · 六步去噪 · 5 项开源 PR](website/public/header.png)](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/)

<div align="center">

**[中文交互报告](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/)** · [English](README.md) · [A3 运行指南](guide/RUNNING.zh-CN.md) · [实验记录](benchmarks/README.md) · [5 项上游开源 PR](#五项零撞车上游开源-pr)

</div>

# 昇腾 A3 双芯如何加速 4K 生图

在 [MiniMax-H3-Image 昇腾调优挑战赛](https://competition.gitcode.com/competition/2128344276733841409/intro) 中，我们团队（`wu-jintao` & `Thebearcoding`）将 **15 张 4096 × 4096 图像的总耗时**从 **454.04 秒**（初始 8c）和 **297.71 秒**（B8）缩短到 **200.91 秒**（本仓发布的 Wave15A），并在后续严格每步 `TokenRefiner` 合规版取得 **202.13 秒官方 PASS（66.3116 分）**；Wave 22 `SDMA_0AIV` 本地同口径达 **202.734 秒**（较 B8 **1.47×**、较 8c **2.24×**），同时将宿主机 RSS 从 `30.71` 压低至 **`21.23 GiB`**（`-9.48 GiB`）。

本仓库完整公开可离线复算的 Wave15A 方案（8 个 Ascend C 算子、vLLM-Omni 补丁与双芯实测数据），以及带有真实昇腾 A3 实拍前后对比与**全部 5 项上游开源 PR** 的交互式展示站。

| 版本与口径 | 15 张 4K 总耗时 ↓ | 相对 B8 加速 | 官方正式得分 | 精度与合规说明 |
|---|---:|---:|---:|---|
| 8c 初始基线（本地 `C=5`） | 454.041 s | 0.65× | — | 全稠密 BF16 |
| Stock B8 对照（官方 / 本地） | 297.710 / 297.315 s | 1.00× | 50.3816 | 8 块合批 VAE · RSS `30.71 GiB` |
| **Wave15A**（本仓公开发布） | **200.906 s** | **−32.52%** | **66.5156** | 官方 CLIP `0.394867` · 8 个 Ascend C 算子 |
| **Wave 18 严格合规**（官方 PASS） | **202.13 s** | **1.47×** | **66.3116** | 每步真实 `TokenRefiner`（`SINGLE_REFINER=0`） |
| **Wave 22 `SDMA_0AIV`**（本地 `NPU 0`） | **202.734 s** | **1.47×**（较 8c `2.24×`） | `15/15 OK` | 零低比特量化 · RSS `21.23 GiB`（`-9.48 GiB`） |

> **精度与合规口径**：零低比特量化（零 INT8 / FP8 / INT4 / NVFP4 / W8A8 / HF32），全部权重、DiT GEMM 与残差流为 BF16，Softmax 与累加为 FP32（自定义 `FA V11a` 内部 `[0,1]` 概率域 `P×V` 使用 FP16 中间表示，对外输入输出保持 BF16）。

## 昇腾 A3 真机 4K 实拍产出

<table>
  <tr>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-02-opt.webp" alt="深海珊瑚礁 4K" /><br/><sub><b>深海珊瑚礁</b> · 4096² · 种子 <code>20276950</code><br/>CLIP 余弦 <code>0.9879</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-01-opt.webp" alt="雨后江城老街 4K" /><br/><sub><b>雨后江城老街</b> · 4096² · 种子 <code>20269031</code><br/>CLIP 余弦 <code>0.9810</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-03-opt.webp" alt="玻璃穹顶图书馆 4K" /><br/><sub><b>玻璃穹顶图书馆</b> · 4096² · 种子 <code>20270101</code><br/>CLIP 余弦 <code>0.9771</code></sub></td>
    <td align="center" width="25%"><img src="website/public/gallery/cmp-w22-04-opt.webp" alt="冬日围巾与小猫 4K" /><br/><sub><b>冬日围巾与小猫</b> · 4096² · 种子 <code>20270102</code><br/>CLIP 余弦 <code>0.9943</code></sub></td>
  </tr>
</table>

[在线拖动对比优化前后实拍图](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/#gallery) · [在真实 4K 图上放大检视 441 块拼缝](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/#vae)

## 五项零撞车上游开源 PR

我们将整条 4K 昇腾 A3 推理链路拆解为 **5 项独立、无冲突、可复用的开源 PR**（状态核验截至 `2026-12-19`）：

| 阶段 | 目标仓库 | PR 链接与作者 | 精确头实测亮点 |
|---|---|---|---|
| **01 文本预编码** | `vllm-project/vllm-omni` | **[#12456](https://github.com/vllm-project/vllm-omni/pull/12456)** (`@Thebearcoding`) | 默认关闭的 `StreamPreEncode`：独立 63 GB Qwen3-VL `TP=2` **`3.31×`**（`413.06 → 124.61 ms / 5 条`），稳态 makespan `−387.2 ms`，CLIP 余弦 `0.9917`，获自动分诊 `Priority: high` |
| **02 DiT 跨芯互联** | `vllm-project/vllm-omni` | **[#12454](https://github.com/vllm-project/vllm-omni/pull/12454)** (`@Thebearcoding`) | 纯 Python `ctypes` 无锁 SDMA IPC 权重环：NPUGraph 单向带宽 **`1.32×`**（`133.7 → 175.9 GB/s`），8 层图捕获提速 **`11.5×`**（`35.6 → 3.1 ms`），全载荷 `max_abs = 0.0` |
| **03 4K VAE 拼接** | `vllm-project/vllm-omni` | **[#12464](https://github.com/vllm-project/vllm-omni/pull/12464)** (`@wu-jintao`) | 441 图块保留左邻原始边条直写输出：**每芯框架峰值分配降 `924.76 MiB`**（`3,087.52 → 2,162.75 MiB`），4K 拼接 `9.896 → 8.723 ms`，PNG 逐字节一致，已获 `twu3202` CUDA 复测 |
| **04 宿主机 SHM 环** | `vllm-project/vllm-omni` | **[#12455](https://github.com/vllm-project/vllm-omni/pull/12455)** (`@Thebearcoding`) | 全硬件通用预缺页 `/dev/shm` 共享内存环与锁页 D2H：ARM64 传输提速 **`12.63×`**（`36.42 → 2.88 ms/帧`），缺页降 `12.7×`，内置 `posix_fallocate` 防 SIGBUS，获 [RFC #12231](https://github.com/vllm-project/vllm-omni/issues/12231) 引用 |
| **05 昇腾 Skill 与审计** | `Ascend/model-agent` | **[#10435](https://gitcode.com/Ascend/model-agent/pull/10435)** (`@Thebearcoding`) | 可复用昇腾 A3 调优 Skill（`evaluate_skills 97/100 Tier 1`、`lint 9/9 PASS`、`10/10` 单测、`ascend-cla/yes`、`atomgit-bot` 零问题）+ AST 合规审计与 750W TDP Roofline 工具 |

## 在电脑上复算

```bash
git clone https://github.com/wu-jintao/MiniMax-H3-Ascend-Optimization.git
cd MiniMax-H3-Ascend-Optimization
python3 tools/verify.py
```

脚本只依赖 Python 标准库，核对全部 39 个 Wave15A 源码文件与摘要，并按双芯配对记录重算中位数。需要上机运行模型请参见 [A3 环境、代码还原与启动指南](guide/RUNNING.zh-CN.md)。

## 时间省在哪里（Wave15A 双芯微基准）

| 操作，固定 16,512 行 | 串行对照 | Wave15A | 耗时降低 | 对应实现 |
|---|---:|---:|---:|---|
| 注意力输出投影 | 3.5094 ms | 2.6142 ms | **25.51%** | [矩阵乘与归约分片融合](wave15a/changes/minimax_h3_blocks.py.patch) |
| 前馈下投影 FC2 | 6.1691 ms | 5.0457 ms | **18.21%** | [恢复序列分片](wave15a/changes/minimax_h3_blocks.py.patch) |
| QKV 投影 | 8.1893 ms | 7.9149 ms | 3.35% | [边通信边计算本地投影](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp) |
| FC1 与 SwiGLU | 10.5897 ms | 10.2876 ms | 2.85% | [融合门控与上投影](wave15a/kernels/h3_fused_fc1_swiglu.cpp) |

[8 个算子与 Python 绑定](wave15a/README.md) · [全部 240 组实测记录](benchmarks/tp2.csv) · [VAE 补丁与复核](community/README.md)

## 许可与说明

源码采用 [Apache-2.0](LICENSE) 许可，来源说明见 [NOTICE](NOTICE)。[模型权重](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) 需按模型条款单独获取。展示页中的实拍预览图与 1:1 接缝裁切图均由 MiniMax-H3-Image 在华为昇腾 Atlas 800I A3 上生成，仅用于非商业科研与评测展示。
