# 在本地核验和运行 Wave15A

[中文首页](../README.zh-CN.md) · [运行细节与版本表](RUNNING.md) · [实验口径](../benchmarks/README.md)

## 普通电脑可以完成的检查

在项目根目录使用 Python 3.9 或更新版本。下面三条命令都不发起网络请求。

```bash
python3 tools/verify.py
python3 -m unittest discover -s tests -v
python3 tools/example.py --sample zh4k-001
```

第一条检查源码和计时记录，复算两芯配对中位数。第二条检查缺失记录、损坏的 PNG 等异常。第三条打印公开样例的完整请求体。

## 还原适配后的源码

使用 Python 3.12 和 Git。选择两个尚未使用的相邻目录。如果本机已有含指定提交的 vLLM-Omni 仓库，直接把它的路径传给 `--upstream` 即可。

```bash
git init ../h3-omni-upstream
git -C ../h3-omni-upstream fetch --depth=1 https://github.com/vllm-project/vllm-omni.git eb8b991ff692c3c304472044ef18772c65bc7eee
python3 tools/prepare.py --upstream ../h3-omni-upstream --output ../h3-runtime
python3 tools/prepare.py --verify ../h3-runtime
bash tools/run_a3.sh --plan ../h3-runtime
```

脚本只读取目标提交的 `vllm_omni/` 目录，新增 23 个文件、应用 16 个补丁，最后逐个核对 39 个目标文件。输出目录已存在时会停止。38 个文件与比赛源码逐字节一致。剩下的 `h3_vae_postproc.py` 去掉了跨临时目录搜索动态库的兜底逻辑，由启动脚本明确提供本次构建路径。两套哈希都在[清单](../wave15a/manifest.json)中。

`--plan` 打印[8 个编译目标](../wave15a/README.md)的源文件名、动态库环境变量和各自的编译选项，不编译也不访问 NPU。[PR #12464](../community/README.md) 对应另一个上游版本，需在独立目录验证。

## 已具备昇腾环境时

原测试使用 A3 单板两颗 Ascend910_9362，每芯 64 GiB，Linux aarch64，CANN 9.2.1。依赖版本见[英文环境表](RUNNING.md#3-prepare-an-ascend-a3-host)。请先按[昇腾官方文档](https://www.hiascend.com/zh/document)准备工具链、HCCL、MindIE-SD 算子和兼容的 vLLM 软件栈。需自行按[模型许可](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)获取权重。

检查两芯空闲且对当前进程可见，`TMPDIR` 支持动态库加载。使用没有旧实验变量的全新进程。将模型目录改为本机含 `model_index.json` 的实际路径。

```bash
npu-smi info
command -v bisheng
export MODEL_DIR=/path/to/MiniMax-H3-Image
bash tools/run_a3.sh ../h3-runtime "$MODEL_DIR" 18089
```

服务仅绑定本机，串行编译八个算子，编译失败就停止。就绪后在第二个终端执行以下命令。

```bash
curl --fail http://127.0.0.1:18089/v1/models
python3 tools/example.py --sample zh4k-002 --local-port 18089 --output reef.png
```

客户端只向本机发一次请求，检查 PNG 尺寸、文件结构和校验码，拒绝覆盖同名图片。用 Ctrl+C 结束服务并确认子进程退出后，再按需清理本次启动打印的临时目录。

**适用范围**为固定 6 步、引导系数 1、4096 × 4096 的文生图。该配置会跳过视觉塔并按固定时间表预计算部分权重投影。变更时间表或启用图像编辑需要重新评估配置。公开版完成了代码还原和离线检查，尚未用这套独立启动脚本在 A3 上重新跑图。正式成绩来自原比赛部署。
