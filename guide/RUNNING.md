# Reproducing the Wave15A integration

[Project](../README.md) · [中文首页](../README.zh-CN.md) · [Measurement protocol](../benchmarks/README.md)

Choose the smallest check that answers your question. You can verify the numbers, reconstruct the sources and inspect the [eight build targets](../wave15a/README.md) and their flags without a model or an accelerator. Device execution requires a matching, already provisioned host.

## 1. Check the records on a laptop

Use Python 3.9 or newer in the root of this repository. These commands run offline and do not import PyTorch.

```bash
python3 tools/verify.py
python3 -m unittest discover -s tests -v
python3 tools/example.py --sample zh4k-001
```

The first command checks the 39 distributed sources and patches plus the measurement files. It recalculates the timing and allocation tables. The last command prints the exact public request body and makes no HTTP request. Use `--sample zh4k-002` for the other prompt.

## 2. Reconstruct the source tree

The patches target [vLLM-Omni at eb8b991](https://github.com/vllm-project/vllm-omni/tree/eb8b991ff692c3c304472044ef18772c65bc7eee). Use Python 3.12 for this step and a Git checkout that contains that commit. From the project root, the following creates two new sibling directories. Choose unused names.

```bash
git init ../h3-omni-upstream
git -C ../h3-omni-upstream fetch --depth=1 https://github.com/vllm-project/vllm-omni.git eb8b991ff692c3c304472044ef18772c65bc7eee

python3 tools/prepare.py --upstream ../h3-omni-upstream --output ../h3-runtime
python3 tools/prepare.py --verify ../h3-runtime
bash tools/run_a3.sh --plan ../h3-runtime
```

The script exports just `vllm_omni/` from the requested commit. It copies 23 additions, applies 16 patches and checks all 39 resulting files against the [manifest](../wave15a/manifest.json). It refuses to overwrite an existing output. You can point `--upstream` to a trusted local clone to avoid a download.

The output is a Python import root. It has no bundled Python environment. Of the 39 affected files, 38 match the competition snapshot byte for byte. The public `h3_vae_postproc.py` drops a fallback search for libraries in other temporary runs. The manifest retains both hashes. The launcher supplies the exact library path.

The [independent VAE patch](../community/README.md) targets a different upstream revision. Keep it in a separate checkout.

## 3. Prepare an Ascend A3 host

The historical environment used one A3 board exposing two Ascend910_9362 dies, 64 GiB per die. The launcher targets Linux on aarch64. Hardware counts are per visible die.

| Component | Reference environment |
|---|---|
| Compiler and runtime | CANN 9.2.1, `bisheng` targeting `dav-2201`, HCCL |
| Python and device support | Python 3.12.16, Torch 2.10.0+cpu, torch_npu 2.10.0.post7 |
| Inference | vLLM 0.33.0 build from `4ba787ec9`, vLLM Ascend build from `221fb096c`, vLLM-Omni source as above |
| Other packages | MindIE-SD 3.2.0, Triton Ascend 3.6.0.post2, orjson 3.11.6 |

These are environment identifiers. Matching a release number alone does not establish ABI compatibility. Use a compatible environment with the vLLM-Omni CLI and plugin dependencies installed. Follow [CANN documentation](https://www.hiascend.com/zh/document) to initialize the toolkit, Python paths and driver libraries for the host. Make sure the Ascend C headers, `bisheng` and the custom operators used by MindIE-SD are available. Obtain [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) separately and review the [model license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) before use.

```bash
npu-smi info
command -v bisheng
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__); print([torch.npu.get_device_name(i) for i in range(torch.npu.device_count())])'
```

Use an idle, isolated pair of dies. Ensure your process sees exactly two devices. Use a fresh shell without experimental `H3_*` overrides. Give `TMPDIR` enough space for a private executable build directory.

## 4. Build and serve locally

Set `MODEL_DIR` to the local directory containing `model_index.json`. The launcher compiles the kernels from source one at a time, stops on any build failure and binds to loopback. Supply only code and libraries you trust.

```bash
export MODEL_DIR=/path/to/MiniMax-H3-Image
bash tools/run_a3.sh ../h3-runtime "$MODEL_DIR" 18089
```

In a second shell, wait until the service is ready, then send a single request.

```bash
curl --fail http://127.0.0.1:18089/v1/models
python3 tools/example.py --sample zh4k-001 --local-port 18089 --output street.png
```

The client checks HTTP status, image count, PNG framing, chunk checksums and dimensions before creating a new file. It prints the PNG hash. This is a functional smoke check. New prompt-to-image runs can differ from the [fixed decoder replay](../community/README.md), which uses stored latents.

Stop the local service with Ctrl+C. The launcher prints its private build directory so you can inspect the binaries. Remove only your own build directory after all workers have exited.

## 5. Interpret the execution path

- This configuration is specialized for text-to-image, a fixed six-step schedule, guidance 1 and 4K output. It skips the vision tower. Start a fresh process for a different configuration, especially after AdaLN weights have been released.
- The server uses tensor parallelism of two. `--enforce-eager` applies to the server. The VAE has its own optional batch graph. The independent PR benchmarks use eager decoding.
- [Execution flags](../wave15a/flags.sh) choose a six-unit projection split, fused row reduction, exact schedule-dependent projections and 221 VAE slots per rank. Unsupported shapes can select fallback paths. A flag alone does not verify kernel selection.
- Compare a synchronized pair of ranks, use the same prompts and seeds, and check quality separately. Never sum two ranks or extrapolate a complete 15-request time from an isolated matrix operation.

**Validation boundary.** We tested source reconstruction, hashes, patch application, Python syntax, command planning, offline record checks and mock client responses for this release. The original competition stack produced the published scores. We have not rerun the standalone public launcher on A3. The distribution excludes model weights, vendor binaries, private images, environment archives and the official evaluator.
