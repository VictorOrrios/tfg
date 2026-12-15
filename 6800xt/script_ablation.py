#!/usr/bin/env python3
"""
Create six ablation plots from bbox and chess benchmark files.

For each scene (bbox and chess), this script creates three plots:
    - Frame
    - Generation
    - Tracing

Each plot uses:
    X axis: number of objects
    Y axis: mean metric value across all phases
    One line per ablation

Expected input filenames:
    test_bbox_abalation_0.txt
    test_chess_abalation_0.txt
    ...

Expected line format:
    Phase,<phase_name>,NumObjects,<count>,Frame,<value>,...,Generation,<value>,...,Tracing,<value>,...
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

import math
import matplotlib.ticker as ticker

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
})

ABLATION_NAMES = [
    "Full pipeline",
    "No near object list",
    "Globally evaluated materials",
    "Compute tracing",
    "Single LOD",
    "Dense updates",
    "Sphere tracing",
    "Flat normals",
]

FILE_PATTERN = re.compile(
    r"^test_(bbox|chess|ultra_extense)_abalation_(\d+)\.txt$",
    re.IGNORECASE,
)

PLOT_METRICS = ("Frame", "Generation", "Tracing")


def parse_number(value: str) -> float | None:
    """Parse a numeric field, returning None when it is not numeric."""
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def parse_file(path: Path, scene: str, ablation: int) -> list[dict[str, Any]]:
    """Parse every valid phase record in one input file."""
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                fields = next(csv.reader([line], skipinitialspace=True))
            except csv.Error as error:
                print(
                    f"[WARNING] {path.name}:{line_number}: invalid CSV line: {error}",
                    file=sys.stderr,
                )
                continue

            fields = [field.strip() for field in fields]

            while fields and not fields[-1]:
                fields.pop()

            if len(fields) < 4 or fields[0].lower() != "phase":
                continue

            phase_name = fields[1]
            remaining_fields = fields[2:]

            if len(remaining_fields) % 2 != 0:
                print(
                    f"[WARNING] {path.name}:{line_number}: "
                    "unpaired field found; skipping this line.",
                    file=sys.stderr,
                )
                continue

            values: dict[str, float] = {}
            valid_record = True

            for index in range(0, len(remaining_fields), 2):
                field_name = remaining_fields[index]
                raw_value = remaining_fields[index + 1]
                numeric_value = parse_number(raw_value)

                if not field_name or numeric_value is None:
                    print(
                        f"[WARNING] {path.name}:{line_number}: "
                        f"invalid value for '{field_name}': {raw_value!r}; "
                        "skipping this line.",
                        file=sys.stderr,
                    )
                    valid_record = False
                    break

                values[field_name] = numeric_value

            if not valid_record:
                continue

            if "NumObjects" not in values:
                print(
                    f"[WARNING] {path.name}:{line_number}: "
                    "NumObjects is missing; skipping this line.",
                    file=sys.stderr,
                )
                continue

            records.append(
                {
                    "scene": scene.lower(),
                    "ablation": ablation,
                    "phase": phase_name,
                    "NumObjects": values.pop("NumObjects"),
                    "source_file": path.name,
                    "line": line_number,
                    **values,
                }
            )

    return records


def load_all_records(input_dir: Path) -> list[dict[str, Any]]:
    """Find and parse all bbox/chess ablation files in the input directory."""
    all_records: list[dict[str, Any]] = []

    for path in sorted(input_dir.glob("test_*_abalation_*.txt")):
        match = FILE_PATTERN.match(path.name)
        if not match:
            continue

        scene = match.group(1).lower()
        ablation = int(match.group(2))

        file_records = parse_file(path, scene, ablation)
        all_records.extend(file_records)

        print(f"[READ] {path.name}: {len(file_records)} records")

    return all_records


def calculate_means_across_phases(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Average each metric across every phase for each scene/ablation/object-count
    combination.

    If a combination has multiple records for a metric, all available values
    contribute to that metric's mean.
    """
    grouped: dict[tuple[str, int, float], list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        key = (
            record["scene"],
            int(record["ablation"]),
            float(record["NumObjects"]),
        )
        grouped[key].append(record)

    averages: list[dict[str, Any]] = []

    for (scene, ablation, num_objects), group in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2]),
    ):
        result: dict[str, Any] = {
            "scene": scene,
            "ablation": ablation,
            "NumObjects": num_objects,
            "n_phase_records": len(group),
            "n_distinct_phases": len({record["phase"] for record in group}),
        }

        for metric in PLOT_METRICS:
            metric_values = [record[metric] for record in group if metric in record]

            if metric_values:
                result[metric] = sum(metric_values) / len(metric_values)

        averages.append(result)

    return averages


def write_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    columns: list[str],
) -> None:
    """Write records to a CSV file."""
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def create_plot(
    averages: list[dict[str, Any]],
    scene: str,
    metric: str,
    output_dir: Path,
) -> None:
    """Create one plot for a scene and metric, with one line per ablation."""
    scene_records = [
        record for record in averages if record["scene"] == scene and metric in record
    ]

    if not scene_records:
        print(f"[WARNING] No data available for {scene}/{metric}; no plot created.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    ablation_ids = sorted({int(record["ablation"]) for record in scene_records})
    plot_order = [a for a in ablation_ids if a != 0]

    if 0 in ablation_ids:
        plot_order.append(0)

    for ablation in plot_order:
        ablation_records = [
            record for record in scene_records if int(record["ablation"]) == ablation
        ]
        ablation_records.sort(key=lambda record: record["NumObjects"])

        x_values = [record["NumObjects"] for record in ablation_records]
        y_values = [record[metric] / 1000.0 for record in ablation_records]

        ax.plot(
            x_values,
            y_values,
            marker="D" if ablation == 0 else "o",
            linewidth=1.8,
            markersize=5,
            label=(
                ABLATION_NAMES[ablation]
                if ablation < len(ABLATION_NAMES)
                else f"Unknown {ablation}"
            ),
        )

    ax.set_xscale("log", base=2)

    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, _: f"$2^{{{int(round(math.log2(x)))}}}$"
            if x > 0 else ""
        )
    )

    ax.set_xlabel("Number of objects ($2^n$)")
    ax.set_ylabel(f"Mean {metric} (ms)")
    ax.set_title(f"{scene.upper()} scene - {metric}")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Ablation")
    fig.tight_layout()

    output_path = output_dir / f"{scene}_{metric.lower()}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[PLOT] {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create six ablation plots: Frame, Generation and Tracing "
            "for the bbox and chess scenes."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Directory containing the test_*_abalation_*.txt files (default: current directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("graphs"),
        help="Directory where plots and CSV files will be saved (default: graphs).",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(
            f"[ERROR] Input directory does not exist: {args.input_dir}", file=sys.stderr
        )
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_all_records(args.input_dir)

    if not records:
        print(
            "[ERROR] No valid records were found. Check the input filenames and file format.",
            file=sys.stderr,
        )
        return 1

    averages = calculate_means_across_phases(records)

    raw_columns = [
        "scene",
        "ablation",
        "phase",
        "NumObjects",
        "source_file",
        "line",
    ]
    for record in records:
        for key in record:
            if key not in raw_columns:
                raw_columns.append(key)

    write_csv(
        args.output_dir / "parsed_data.csv",
        records,
        raw_columns,
    )
    write_csv(
        args.output_dir / "mean_times_across_phases.csv",
        averages,
        [
            "scene",
            "ablation",
            "NumObjects",
            "n_phase_records",
            "n_distinct_phases",
            *PLOT_METRICS,
        ],
    )

    plots_created = 0

    for scene in ("bbox", "chess", "ultra_extense"):
        for metric in PLOT_METRICS:
            create_plot(averages, scene, metric, args.output_dir)
            if any(
                record["scene"] == scene and metric in record for record in averages
            ):
                plots_created += 1

    print()
    print(f"Total parsed records: {len(records)}")
    print(f"Mean-data groups: {len(averages)}")
    print(f"Plots created: {plots_created}")
    print(f"Output directory: {args.output_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
