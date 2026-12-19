# How to read the measurements

[Interactive charts](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/#results) · [中文图表](https://wu-jintao.github.io/MiniMax-H3-Ascend-Optimization/zh/#results) · [Verification code](../tools/verify.py)

This directory separates three experiments with different units of work. The same wall-clock unit can describe a full batch, a component called by both ranks, or a single assembly call. Compare rows only within one experiment.

## 1. Official image generation

[contest.json](contest.json) contains the team's aggregate figures for four selected official runs. Each row records one evaluation. A warm-up preceded the 15 timed requests. The official quality result averages 10 samples. The public aggregate omits private prompts, per-request records and account metadata.

| Version | T15 in seconds ↓ | Score ↑ | Official mean CLIP |
|---|---:|---:|---:|
| Single-tile | 341.109065 | 43.148489 | 0.395275 |
| B8 | 297.710412 | 50.381598 | 0.394643 |
| **Wave15A** | **200.906318** | **66.515614** | **0.394867** |
| Wave15C | 203.974287 | 66.004285 | 0.394867 |

B8 batches eight tiles in the decoder. Wave15A includes changes across the pipeline. The reduction in elapsed time is `100 × (1 − 200.906317824 / 297.710412288) = 32.5162%`. This compares two recorded submissions. It does not identify the contribution of any one kernel.

### Why we kept Wave15A

On our development workload of two public and thirteen team-written prompts, one warm-up and concurrency five, Wave15C completed one batch in 201.740846 s against 202.271521 s for Wave15A. The 0.53 s advantage reversed in the official evaluation, where Wave15C took 3.07 s longer. A single run per entry cannot separate small effects from system variation.

We also tried writing a normalized shard into its final gather buffer and exchanging the peer's half directly. One component comparison improved by 0.45%. Across a complete development batch, this path took 202.292863 s against 202.271521 s, with all 15 PNG hashes matching. The team kept the simpler measured configuration.

Quality needs a separate check. In one development comparison against B8 the mean local Chinese CLIP cosine rose by 0.000759. Two individual changes of −0.010057 and −0.023820 crossed our own −0.01 review threshold. The official Wave15A result passed the competition quality check. The local test and official evaluation use different sample sets and scoring procedures.

## 2. Two-rank projection experiments

[tp2.csv](tp2.csv) stores paired wall times for two equivalent paths. We used synthetic BF16 inputs with 16,512 total rows, 8,256 rows per rank. QKV includes normalization and partial RoPE. FC1 includes SwiGLU. Output projection and FC2 include reduce-scatter.

| Field | Meaning |
|---|---|
| `operation` | `qkv`, `out_proj`, `fc1` or `fc2` |
| `slot` | Original position within the operation. Gaps correspond to omitted diagnostic trials that moved communication outside the timed window. |
| `round` | One of three measurement rounds |
| `path` | `serial` runs the collective and compute in sequence. `overlapped` uses the Wave15A schedule or fused primitive. |
| `calls` | Four calls in this synchronized window |
| `rank0_ms`, `rank1_ms` | Per-call wall time on each participant, already divided by four |

For each slot, take `max(rank0_ms, rank1_ms)`. Pool the paired maxima by operation and path and take the median. The two column projections have 24 slots per path, the two row projections 36. This gives 240 slots in total.

```python
import csv
from statistics import median

with open("benchmarks/tp2.csv", newline="") as file:
    rows = list(csv.DictReader(file))

def elapsed(path):
    return median(
        max(float(r["rank0_ms"]), float(r["rank1_ms"]))
        for r in rows if r["operation"] == "out_proj" and r["path"] == path
    )

print(f"{100 * (1 - elapsed('overlapped') / elapsed('serial')):.2f}%")  # 25.51%
```

The component comparison includes differences in scheduling, cache behavior and kernel choice. The timing records cannot isolate the exact fraction of communication hidden by compute.

## 3. Independent VAE replay

The [VAE change](../community/README.md) uses a separate upstream revision. The three source records below match the [published A3 evidence](https://github.com/wu-jintao/vllm-omni/tree/c19119abd00e26bb20ae56e9b363f517af2451a6).

- [assembly.csv](assembly.csv) contains 288 synthetic timings. For each square side, four blocks in base / PR / PR / base order contribute 12 calls each. We use all 24 calls per version, including outliers.
- [two-rank.csv](two-rank.csv) contains 104 rows for two fixed inputs. Keep round 0 for inspection but exclude it from the steady-state comparison. In rounds 1–6, pair by sample, round, slot and version. Use the slower rank, giving 12 paired values per version per input. The reported memory maxima use measured rows and 1 MiB = 1,048,576 bytes.
- [samples.json](samples.json) binds two public prompts to fixed decoder inputs, output hashes, pixel checks and local Chinese CLIP scores. Image paths inside the record refer to the upstream evidence archive. We do not bundle the original images.

Run `python3 tools/verify.py --json` from the repository root to recalculate [summary.json](summary.json). [SHA256SUMS](SHA256SUMS) protects the chosen inputs against accidental changes. Local checks verify internal consistency. They cannot certify the contest service or replay hidden cases.
