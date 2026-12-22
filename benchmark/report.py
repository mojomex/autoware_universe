#!/usr/bin/env python3
"""Turn the two result files of run.sh into Markdown tables."""

import json
from pathlib import Path
import sys


def load(results_dir, variant):
    return json.loads((Path(results_dir) / f"{variant}.json").read_text())


def index(rows, *keys):
    return {tuple(row[key] for key in keys): row for row in rows}


def millimetres(value):
    if value >= 100:
        return f"{value / 1000:.2f} m"
    if value >= 1:
        return f"{value:.1f} mm"
    if value < 0.0005:
        return "<0.001 mm"
    return f"{value:.3f} mm"


def accuracy_tables(baseline, candidate):
    keys = ("scenario", "order", "points", "corrector")
    base = index(baseline["accuracy"], *keys)
    cand = index(candidate["accuracy"], *keys)

    lines = [
        "| Scenario | Point order | Points | Corrector | Baseline max | Baseline mean "
        "| Candidate max | Candidate mean | Candidate max at | float32 floor |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, row in cand.items():
        scenario, order, points, corrector = key
        before = base[key]
        lines.append(
            f"| {scenario} | {order} | {points:,} | {corrector} "
            f"| {millimetres(before['max_error_mm'])} | {millimetres(before['mean_error_mm'])} "
            f"| {millimetres(row['max_error_mm'])} | {millimetres(row['mean_error_mm'])} "
            f"| {row['time_of_max_ms']:.3f} ms | {millimetres(row['float_floor_mm'])} |"
        )
    return lines


def latency_tables(baseline, candidate):
    keys = ("case", "order", "corrector")
    base = index(baseline["latency"], *keys)
    cand = index(candidate["latency"], *keys)

    lines = [
        "| Case | Point order | Corrector | Baseline median | Candidate median | Speed-up |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for key, row in cand.items():
        case, order, corrector = key
        before = base[key]
        lines.append(
            f"| {case} | {order} | {corrector} | {before['median_ms']:.2f} ms "
            f"| {row['median_ms']:.2f} ms | {before['median_ms'] / row['median_ms']:.1f}x |"
        )
    return lines


def main():
    results_dir = sys.argv[1]
    baseline = load(results_dir, "baseline")
    candidate = load(results_dir, "candidate")
    environment = (Path(results_dir) / "environment.txt").read_text().strip().splitlines()

    print("# Distortion corrector benchmark results\n")
    print(f"- baseline: `{baseline['label']}`")
    print(f"- candidate: `{candidate['label']}`")
    for line in environment:
        print(f"- {line}")

    print("\n## Accuracy\n")
    print(
        "Distance between each corrected point and the exact correction of `reference.hpp`. "
        "The float32 floor is what remains of the exact result after rounding it to the "
        "pointcloud's float32.\n"
    )
    print("\n".join(accuracy_tables(baseline, candidate)))

    if candidate["latency"]:
        points = candidate["latency"][0]["points"]
        print("\n## Latency\n")
        print(
            f"`undistort_pointcloud()` for {points:,} points, median of "
            f"{candidate['latency_runs']} runs on one pinned core.\n"
        )
        print("\n".join(latency_tables(baseline, candidate)))


if __name__ == "__main__":
    main()
