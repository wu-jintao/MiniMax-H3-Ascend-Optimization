#!/usr/bin/env python3
"""Recompute the project's measurements from the public records using only Python."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from prepare import inventory, require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
MIB = 1024**2


def read_csv(file):
    with (DATA / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def timing(value):
    number = float(value)
    require(math.isfinite(number) and number > 0, "Invalid time")
    return number


def improvement(base, new):
    return round(100 * (1 - new / base), 4)


def tp2(rows):
    expected = {"qkv": 24, "out_proj": 36, "fc1": 24, "fc2": 36}
    require({r["operation"] for r in rows} == set(expected), "Wrong TP2 operations")
    results = {}
    for name, n in expected.items():
        group = [r for r in rows if r["operation"] == name]
        require(len(group) == len({r["slot"] for r in group}) == 2 * n, name)
        stats = {"slots_per_path": n}
        for arm in ("serial", "overlapped"):
            selected = [r for r in group if r["path"] == arm]
            require(Counter(r["round"] for r in selected) == {str(i): n // 3 for i in (1, 2, 3)}, arm)
            require(all(s["calls"] == "4" for s in selected), "Invalid call count")
            # Each column is already a per-call mean from one synchronized four-call slot.
            stats[arm + "_ms"] = median(max(timing(s["rank0_ms"]), timing(s["rank1_ms"])) for s in selected)
        stats["reduction_pct"] = improvement(stats["serial_ms"], stats["overlapped_ms"])
        results[name] = stats
    return results


def decode(rows):
    moments = defaultdict(dict)
    require(len(rows) == 52 and len({r["float32_sha256"] for r in rows}) == 1, "Decoder outputs")
    for r in rows:
        key = (int(r["round"]), int(r["slot"]), r["arm"])
        require(r["rank"] not in moments[key], "Duplicate rank")
        moments[key][r["rank"]] = timing(r["ms"])
    require(all(set(group) == {"0", "1"} for group in moments.values()), "Missing peer")
    for i in range(1, 7):
        order = sorted((s, a) for j, s, a in moments if j == i)
        require([s for s, _ in order] == list(range(4)), "Invalid decode slots")
        require(
            [a for _, a in order] in (["base", "pr", "pr", "base"], ["pr", "base", "base", "pr"]), "Order"
        )
    measurements = {}
    for arm in ("base", "pr"):
        times = [max(v.values()) for (i, _, a), v in moments.items() if a == arm and i != 0]
        samples = [s for s in rows if s["arm"] == arm and int(s["round"]) > 0]
        require(len(times) == 12, "Invalid paired timing count")
        measurements[arm] = {
            "paired_calls": len(times),
            "median_ms": median(times),
            "peak_mib": max(int(s["peak_allocated_bytes"]) for s in samples) / MIB,
            "reserved_mib": max(int(s["peak_reserved_bytes"]) for s in samples) / MIB,
        }
    measurements["saved_mib"] = measurements["base"]["peak_mib"] - measurements["pr"]["peak_mib"]
    return measurements


def assembly(rows):
    stats = {}
    require(len(rows) == 6 * 48, "Unexpected assembly rows")
    for side in (272, 528, 608, 1024, 2048, 4096):
        group = [r for r in rows if int(r["side"]) == side]
        require(len({r["float32_sha256"] for r in group}) == 1, f"Tile output mismatch at {side}")
        expected = [
            (str(b), arm, str(k))
            for b, arm in enumerate(("base", "pr", "pr", "base"), 1)
            for k in range(1, 13)
        ]
        require([(s["block"], s["arm"], s["sample"]) for s in group] == expected, f"ABBA {side}")
        row = {
            arm + "_ms": median(timing(s["ms"]) for s in group if s["arm"] == arm) for arm in ("base", "pr")
        }
        row["reduction_pct"] = improvement(row["base_ms"], row["pr_ms"])
        stats[str(side)] = row
    return stats


def report():
    inventory()
    contest = json.loads((DATA / "contest.json").read_text())
    require([r["version"] for r in contest] == ["Single-tile", "B8", "Wave15A", "Wave15C"], "Version order")
    for record in contest:
        timing(record["seconds"])
        require(-1 <= record["clip_mean"] <= 1 and record["score"] > 0, "Invalid score")
    fastest = min(contest, key=lambda r: r["seconds"])
    result = {
        "fastest": fastest["version"],
        "b8_to_fastest_pct": improvement(contest[1]["seconds"], fastest["seconds"]),
        "tp2": tp2(read_csv("tp2.csv")),
        "assembly": assembly(read_csv("assembly.csv")),
        "decode": {},
    }
    samples = json.loads((DATA / "samples.json").read_text(encoding="utf-8"))
    rows = read_csv("two-rank.csv")
    require(len(rows) == 104 and [s["id"] for s in samples] == ["zh4k-001", "zh4k-002"], "4K pair list")
    for s in samples:
        require(s["before"] == s["after"], "Published image hashes or scores differ")
        require(s["pixel_metrics"]["mae"] == s["pixel_metrics"]["maxabs"] == 0, "RGB difference")
        result["decode"][s["id"]] = decode([r for r in rows if r["sample_id"] == s["id"]])
    return result


def check_files():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Digest mismatch at {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="print calculated values as JSON")
    args = p.parse_args()
    check_files()
    stats = report()
    require(stats == json.loads((DATA / "summary.json").read_text()), "Calculated summary differs")
    if args.json:
        print(json.dumps(stats, indent=2))
        return
    print(
        f"39 Wave15A sources verified. B8 to {stats['fastest']}: {stats['b8_to_fastest_pct']:.2f}% less time."
    )
    for op, values in stats["tp2"].items():
        print(f"{op:>8}  {values['serial_ms']:7.4f} -> {values['overlapped_ms']:7.4f} ms")
    print(f"4K synthetic assembly: {stats['assembly']['4096']['reduction_pct']:.2f}% less time.")
    for name, item in stats["decode"].items():
        print(f"{name}: {item['saved_mib']:.2f} MiB saved per die. Matching published PNG hashes.")
    print("Offline record check only. Raw PNG verification is documented in community/README.md.")


if __name__ == "__main__":
    main()
