# How the VAE stitches 441 tiles

[PR #12464](https://github.com/vllm-project/vllm-omni/pull/12464) · [Patch and tests](vae-assembly.patch) · [Interactive grid](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#vae) · [A3 records](https://github.com/wu-jintao/vllm-omni/tree/c19119abd00e26bb20ae56e9b363f517af2451a6)

Wu Jintao proposed this change to vLLM-Omni independently of the Wave15A release. The patch captures [02c759e](https://github.com/wu-jintao/vllm-omni/commit/02c759e02b3cda5baaabdcd75ed138bcae2d7599) against [96f1191](https://github.com/vllm-project/vllm-omni/commit/96f11915b524ad21c8739ba90e6087cbc8ac9455). See the live PR for review and merge status.

## The corner case

A 4096 px side fits 21 tiles of 256 px with a 192 px stride. The neighboring 64 px strips overlap. At an intersection, vertical blending has already changed the tile on the left. Reading that updated strip for the horizontal blend changes the result.

The optimized path preserves the needed part of the original left neighbor before vertical blending. It consumes an owned grid, groups equal-sized runs, and copies rectangles into one output. A strided view owned by the caller must remain unchanged.

On two ranks, a round-robin split assigns tile IDs 0, 2, …, 440 to the first rank and 1, 3, …, 439 to the second. One padding slot makes both gather inputs the same size. Interleaving the results restores image order. The last slot is dropped.

## What we measured

One Ascend A3 board, two 64 GiB Ascend910_9362 dies, CANN 9.2.1, Python 3.12.16, Torch 2.10.0+cpu, torch_npu 2.10.0.post7, eager BF16 decoder, FP32 assembly. Each rank decodes up to eight tiles per batch. The full-decode experiment replays the same latent through each implementation.

| Scope | Before | After | Samples per arm |
|---|---:|---:|---:|
| Synthetic 4K assembly | 9.896 ms | 8.723 ms | 24 |
| Rainy street, full VAE | 894.406 ms | 891.447 ms | 12 paired |
| Coral reef, full VAE | 894.977 ms | 891.527 ms | 12 paired |
| Peak framework allocation per die | 3,087.52 MiB | 2,162.75 MiB | Across measured calls |
| Peak reserved per die | 3,306 MiB | 3,306 MiB | Across measured calls |

Each 4K pair had the same PNG bytes and zero RGB difference. The two local Chinese CLIP cosines were 0.483687 and 0.442592, unchanged within each pair. We used [Chinese CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/36e679e65c2a2fead755ae21162091293ad37834) with the full text. This check covers two fixed inputs. It provides no estimate of general prompt quality, full-service latency or graph replay performance.

## Apply the patch to a clean checkout

Run from the root of this project. Use a fresh sibling directory for the PR, separate from the competition import tree.

```bash
patch_file="$PWD/community/vae-assembly.patch"
git init ../h3-omni-pr
git -C ../h3-omni-pr fetch --depth=1 https://github.com/vllm-project/vllm-omni.git 96f11915b524ad21c8739ba90e6087cbc8ac9455
git -C ../h3-omni-pr checkout --detach FETCH_HEAD
git -C ../h3-omni-pr apply --check "$patch_file"
git -C ../h3-omni-pr apply "$patch_file"
```

In an environment with the upstream test dependencies, run the two CPU suites. The submitted PR reported 136 passing tests. The graph adapter tests exercise CPU control flow.

```bash
cd ../h3-omni-pr
python -m pytest -q tests/diffusion/models/minimax_h3/test_minimax_h3_image.py \
  tests/platforms/npu/test_minimax_h3_image_graphs.py
```

## Independently verify the full-resolution records

The local [record checker](../tools/verify.py) recalculates all medians without large files. The original PR evidence includes four full PNGs, two fixed latent inputs and replay scripts. It requires roughly 210 MiB of payload plus Git storage. Review the [model terms](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) before accessing or using those materials.

If applicable, use Python with Pillow and a separate checkout of the public evidence commit.

```bash
git init ../h3-proof
git -C ../h3-proof fetch --depth=1 https://github.com/wu-jintao/vllm-omni.git c19119abd00e26bb20ae56e9b363f517af2451a6
git -C ../h3-proof checkout --detach FETCH_HEAD
python3 ../h3-proof/check.py
```

See the [device replay protocol](https://github.com/wu-jintao/vllm-omni/blob/c19119abd00e26bb20ae56e9b363f517af2451a6/README.md#reproduce-the-comparison) for checkpoint hashes and environment settings. The supplemental trials used an earlier source with the same executable syntax tree. The main measurements above use the submitted module.
