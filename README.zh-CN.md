[![MiniMax-H3 昇腾 A3 双芯推理优化 · 4096 × 4096 · 六步去噪](website/public/header.png)](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/)

<div align="center">

**[中文交互报告](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/)** · [English](README.md) · [A3 运行指南](guide/RUNNING.zh-CN.md) · [实验记录](benchmarks/README.md) · [vLLM-Omni PR #12464](https://github.com/vllm-project/vllm-omni/pull/12464)

</div>

# 昇腾 A3 双芯如何加速 4K 生图

我们在 [MiniMax-H3-Image 生图比赛](https://competition.gitcode.com/competition/2128344276733841409/intro) 中，将 **15 张图的正式总耗时从 297.71 秒缩短到 200.91 秒**。这里公开的是团队的 Wave15A 方案，包含 8 个 Ascend C 算子、vLLM-Omni 适配补丁和能在普通电脑上复算的实测数据。

| 15 张图总耗时 | 相对 B8 降时 | 团队正式得分 | 官方 CLIP 均值 |
|---:|---:|---:|---:|
| **200.906 秒** | **32.52%** | **66.515614** | **0.394867** |

评测使用官方权重，去噪 6 步，输出 4096 × 4096 PNG。计时覆盖预热后的整批 15 次请求，CLIP 取其中 10 题的均值。对照版本 B8 是我们较早提交的版本，已经能一次解码 8 个 VAE 图块。

## 在电脑上复算

```bash
git clone https://github.com/wu-jintao/MiniMax-H3-Ascend-Optimization.git
cd MiniMax-H3-Ascend-Optimization
python3 tools/verify.py
```

脚本只依赖 Python 标准库。它核对发布文件和数据摘要，再按两颗芯片的配对记录重新计算耗时。需要运行模型时，可参照 [A3 环境、代码还原与启动指南](guide/RUNNING.zh-CN.md)。公开版启动脚本已通过离线检查，正式成绩来自原比赛环境。

## 时间省在哪里

以注意力输出投影为例。两颗芯片各自计算一部分矩阵乘，先写出完整的局部乘积，再读回来做归约分片，独立测量需要 **3.5094 毫秒**。把归约分片与矩阵乘融合后，每颗芯片直接接收自己负责的行，耗时降至 **2.6142 毫秒**。

| 操作，固定 16,512 行 | 串行对照 | Wave15A | 耗时降低 | 对应实现 |
|---|---:|---:|---:|---|
| 注意力输出投影 | 3.5094 ms | 2.6142 ms | **25.51%** | [矩阵乘与归约分片融合](wave15a/changes/minimax_h3_blocks.py.patch) |
| 前馈下投影 FC2 | 6.1691 ms | 5.0457 ms | **18.21%** | [恢复序列分片](wave15a/changes/minimax_h3_blocks.py.patch) |
| QKV 投影 | 8.1893 ms | 7.9149 ms | 3.35% | [边通信边计算本地投影](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp) |
| FC1 与 SwiGLU | 10.5897 ms | 10.2876 ms | 2.85% | [融合门控与上投影](wave15a/kernels/h3_fused_fc1_swiglu.cpp) |

四个实验分别使用合成输入。每组调用 4 次，取两颗芯片中较慢一方的单次平均耗时，再对各组取中位数。算子之间存在重叠，不能把节省的时间直接相加来估算整图收益。可以下载 [240 组实测记录](benchmarks/tp2.csv)，或在[交互报告](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/#kernels)里逐项切换。

### 沿着一次请求读代码

1. **先算本地已有的数据。** [Transformer 的调度逻辑](wave15a/changes/minimax_h3_blocks.py.patch)让通信流收集远端行，同时在计算流上完成一部分投影。[QKV 算子](wave15a/kernels/h3_fused_qkv_rope_bnsd.cpp)接着做归一化和部分维度的旋转位置编码，直接按注意力头排列结果。
2. **保留全部有效的键和值。** [稠密注意力算子](wave15a/kernels/h3_fast_fa.cpp)使用 BF16 的 Q、K，FP16 的概率与 V，以及 FP32 累加。
3. **减少中间结果的写回和重读。** [调制算子](wave15a/kernels/h3_fast_mod.cpp)与 [FC1 + SwiGLU](wave15a/kernels/h3_fused_fc1_swiglu.cpp)合并相邻操作。最后由 [VAE](wave15a/changes/image_vae.py.patch) 分块解码并完成[图像拼接与格式转换](wave15a/kernels/h3_vae_postproc.cpp)。

[8 个算子与 Python 绑定](wave15a/README.md) · [运行参数](wave15a/flags.sh) · [源码校验清单](wave15a/manifest.json)

## 独立提交给 vLLM-Omni 的改进

441 个图块彼此重叠，如何避免为了保留接缝而复制整张网格？我在 [PR #12464](https://github.com/vllm-project/vllm-omni/pull/12464) 中保留交叉接缝需要的原始边条，将拼好的区域直接写入输出。这个 PR 对应另一个上游版本，单独测量。

| 昇腾 A3 实测范围 | 改动前 | 改动后 |
|---|---:|---:|
| 仅拼接，4K 合成图块 | 9.896 ms | 8.723 ms |
| 完整 eager VAE 解码，雨后老街 | 894.406 ms | 891.447 ms |
| 完整 eager VAE 解码，珊瑚礁 | 894.977 ms | 891.527 ms |
| 每芯框架峰值分配 | 3,087.52 MiB | **2,162.75 MiB** |
| 每芯框架峰值预留 | 3,306 MiB | 3,306 MiB |

两份固定输入在改动前后输出的 4K PNG 均逐字节相同。**每芯少分配 924.76 MiB** 的结论适用于这次 eager VAE 解码，不含去噪、服务排队等环节。

[操作 441 块交互图](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/#vae) · [补丁、测试与复核](community/README.md) · [本地 CLIP 和图片哈希](benchmarks/samples.json)

## 协作与许可

比赛方案由 **Thebearcoding** 与 **[wu-jintao](https://github.com/wu-jintao)** 协作完成。Thebearcoding 主导 Wave 系列实现，wu-jintao 整理公开版本，并独立提交 VAE 拼接 PR。感谢 [vLLM-Omni 社区](https://github.com/vllm-project/vllm-omni) 提供推理框架和评审。

源码采用 [Apache-2.0](LICENSE) 许可，来源说明见 [NOTICE](NOTICE)。[模型权重](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) 需按模型自身条款单独获取。封面与展示站插图由[数学曲线程序](website/scripts/landscapes.mjs)绘制。
