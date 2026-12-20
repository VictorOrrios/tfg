#!/usr/bin/env python3
"""
Create six paper-style ablation plots in one PDF.

Layout:
    Row 1: BBox  - Frame, Generation, Tracing
    Row 2: Chess - Frame, Generation, Tracing

Features:
    - Pastel color palette
    - Full pipeline highlighted on top
    - Log-log axes
    - 60 FPS reference line in Frame plots
    - Shared legend
    - Vector PDF export
    - CSV export
    - Aligned X/Y axis limits across all panels
    - Tick labels shown on EVERY panel (not just outer edges)
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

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

PASTEL_COLORS = [
    "#B22222",  # Full pipeline
    "#007C91",  # No near object list
    "#287A4B",  # Globally evaluated materials
    "#7950A1",  # Compute tracing
    "#D17A22",  # Single LOD
    "#466B9A",  # Dense updates
    "#278C83",  # Sphere tracing
    "#737373",  # Flat normals
]

FULL_PIPELINE_COLOR = "#B22222"

METRICS = ("Frame", "Generation", "Tracing")
SCENES = ("bbox", "chess")

FPS_60_MS = 1000.0 / 60.0

FILE_PATTERN = re.compile(
    r"^test_(bbox|chess|ultra_extense)_abalation_(\d+)\.txt$",
    re.IGNORECASE,
)


# ---------------------------------------------------------
# MATPLOTLIB STYLE
# ---------------------------------------------------------

plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    }
)


# ---------------------------------------------------------
# PARSING
# ---------------------------------------------------------


def parse_number(value: str) -> float | None:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def parse_file(
    path: Path,
    scene: str,
    ablation: int,
) -> list[dict[str, Any]]:

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                fields = next(csv.reader([line], skipinitialspace=True))
            except csv.Error:
                continue

            fields = [field.strip() for field in fields]

            while fields and not fields[-1]:
                fields.pop()

            if len(fields) < 4 or fields[0].lower() != "phase":
                continue

            phase_name = fields[1]
            remaining_fields = fields[2:]

            if len(remaining_fields) % 2 != 0:
                continue

            values = {}
            valid = True

            for i in range(0, len(remaining_fields), 2):
                name = remaining_fields[i]
                value = parse_number(remaining_fields[i + 1])

                if not name or value is None:
                    valid = False
                    break

                values[name] = value

            if not valid or "NumObjects" not in values:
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


def load_all_records(input_dir: Path):

    all_records = []

    for path in sorted(input_dir.glob("test_*_abalation_*.txt")):
        match = FILE_PATTERN.match(path.name)

        if not match:
            continue

        scene = match.group(1).lower()
        ablation = int(match.group(2))

        records = parse_file(path, scene, ablation)
        all_records.extend(records)

        print(f"[READ] {path.name}: {len(records)} records")

    return all_records


# ---------------------------------------------------------
# DATA AGGREGATION
# ---------------------------------------------------------


def calculate_means_across_phases(records):

    grouped = defaultdict(list)

    for record in records:
        key = (
            record["scene"],
            int(record["ablation"]),
            float(record["NumObjects"]),
        )

        grouped[key].append(record)

    averages = []

    for (scene, ablation, num_objects), group in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            item[0][2],
        ),
    ):
        result = {
            "scene": scene,
            "ablation": ablation,
            "NumObjects": num_objects,
            "n_phase_records": len(group),
            "n_distinct_phases": len({record["phase"] for record in group}),
        }

        for metric in METRICS:
            values = [record[metric] for record in group if metric in record]

            if values:
                result[metric] = sum(values) / len(values)

        averages.append(result)

    return averages


# ---------------------------------------------------------
# CSV EXPORT
# ---------------------------------------------------------


def write_csv(output_path, rows, columns):

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------
# AXIS FORMATTING
# ---------------------------------------------------------


def compute_global_limits(averages):
    """
    Compute global X and Y limits (in ms) across ALL scenes and ALL metrics,
    so every panel shares the same axis ranges.
    """
    x_values = []
    y_values = []

    for r in averages:
        if r.get("scene") not in SCENES:
            continue
        if "NumObjects" not in r or r["NumObjects"] <= 0:
            continue

        x_values.append(r["NumObjects"])

        for metric in METRICS:
            if metric in r and r[metric] > 0:
                y_values.append(r[metric])

    if not x_values or not y_values:
        return None

    x_min = min(x_values) / 1.25
    x_max = max(x_values) * 1.25
    y_min = min(y_values) / 1.5
    y_max = max(y_values) * 1.5

    return x_min, x_max, y_min, y_max


def configure_log_axes(ax, xlim, ylim_ms):
    """
    Configure a panel with log-log axes and apply the given limits.
    Tick labels are shown on EVERY panel (no sharing suppression).
    """

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)

    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, _: rf"$2^{{{int(round(math.log2(x)))}}}$" if x > 0 else ""
        )
    )
    ax.xaxis.set_major_locator(ticker.LogLocator(base=2))

    ax.yaxis.set_major_locator(ticker.LogLocator(base=10))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10))

    # Apply aligned limits — convert y from ms to seconds (data plotted in seconds)
    ax.set_xlim(xlim)
    ax.set_ylim((ylim_ms[0] / 1000.0, ylim_ms[1] / 1000.0))

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.55,
        alpha=0.35,
    )
    ax.grid(
        True,
        which="minor",
        linestyle=":",
        linewidth=0.35,
        alpha=0.18,
    )

    ax.tick_params(
        direction="in",
        which="both",
        top=True,
        right=True,
    )

    # -------------------------------------------------
    # FORCE tick labels visible on every panel
    # (sharex/sharey can otherwise hide them)
    # -------------------------------------------------
    ax.tick_params(
        axis="x",
        which="major",
        labelbottom=True,
        labeltop=False,
    )
    ax.tick_params(
        axis="y",
        which="major",
        labelleft=True,
        labelright=False,
    )

    # Make sure labels aren't auto-hidden by the shared-axis machinery
    for label in ax.get_xticklabels():
        label.set_visible(True)
    for label in ax.get_yticklabels():
        label.set_visible(True)


# ---------------------------------------------------------
# SIX-PANEL FIGURE
# ---------------------------------------------------------


def create_combined_plot(
    averages,
    output_dir: Path,
):

    global_limits = compute_global_limits(averages)

    if global_limits is None:
        print("[WARN] Could not compute global axis limits; falling back to auto.")
        xlim = None
        ylim_ms = None
    else:
        x_min, x_max, y_min, y_max = global_limits
        xlim = (x_min, x_max)
        ylim_ms = (y_min, y_max)
        print(
            f"[AXES] Aligned limits -> "
            f"X: [{x_min:.1f}, {x_max:.1f}]  "
            f"Y: [{y_min:.4f} ms, {y_max:.4f} ms]"
        )

    # NOTE: sharex/sharey = False so tick labels show on every panel.
    # Limits are kept identical via the manual set_xlim/set_ylim above.
    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(12, 7.2),
        sharex=False,
        sharey=False,
    )

    all_ablation_ids = sorted(
        {int(record["ablation"]) for record in averages if record["scene"] in SCENES}
    )

    plot_order = [a for a in all_ablation_ids if a != 0]
    if 0 in all_ablation_ids:
        plot_order.append(0)

    legend_handles = {}

    for row, scene in enumerate(SCENES):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]

            scene_records = [
                record
                for record in averages
                if record["scene"] == scene and metric in record
            ]

            configure_log_axes(ax, xlim, ylim_ms)

            for ablation in plot_order:
                ablation_records = [
                    record
                    for record in scene_records
                    if int(record["ablation"]) == ablation
                ]

                ablation_records.sort(key=lambda r: r["NumObjects"])

                if not ablation_records:
                    continue

                x_values = [
                    r["NumObjects"]
                    for r in ablation_records
                    if r["NumObjects"] > 0 and r[metric] > 0
                ]

                y_values = [
                    r[metric] / 1000.0
                    for r in ablation_records
                    if r["NumObjects"] > 0 and r[metric] > 0
                ]

                if not x_values:
                    continue

                is_full = ablation == 0

                color = (
                    FULL_PIPELINE_COLOR
                    if is_full
                    else PASTEL_COLORS[ablation % len(PASTEL_COLORS)]
                )

                (line,) = ax.plot(
                    x_values,
                    y_values,
                    color=color,
                    linewidth=(2.0 if is_full else 1.5),
                    markersize=(4),
                    marker=("D" if is_full else "o"),
                    markeredgecolor=("#8E3044" if is_full else color),
                    markeredgewidth=(0.8 if is_full else 0.4),
                    alpha=(1.0 if is_full else 0.85),
                    zorder=(20 if is_full else 5),
                    label=(
                        ABLATION_NAMES[ablation]
                        if ablation < len(ABLATION_NAMES)
                        else f"Unknown {ablation}"
                    ),
                )

                if ablation not in legend_handles:
                    legend_handles[ablation] = line

            if metric == "Frame":
                ax.axhline(
                    y=FPS_60_MS,
                    color="#555555",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.8,
                    zorder=2,
                )

                ax.annotate(
                    "60 FPS",
                    xy=(0.02, FPS_60_MS),
                    xycoords=("axes fraction", "data"),
                    xytext=(3, 5),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=7,
                    color="#555555",
                    zorder=30,
                )

            ax.set_title(
                f"{metric}",
                pad=8,
                fontweight="semibold",
            )

            # X label on every panel (since tick labels are now on all panels,
            # labeling each one keeps it unambiguous)
            ax.set_xlabel(
                "Number of objects ($2^n$)",
                labelpad=5,
            )

            # Y label on every panel
            ax.set_ylabel(
                "Mean time (ms)",
                labelpad=5,
            )

            if col == 0:
                ax.text(
                    -0.30,
                    0.5,
                    scene.upper(),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )

    ordered_handles = [legend_handles[a] for a in sorted(legend_handles)]

    ordered_labels = [
        ABLATION_NAMES[a] if a < len(ABLATION_NAMES) else f"Unknown {a}"
        for a in sorted(legend_handles)
    ]

    if 0 in legend_handles:
        full_idx = sorted(legend_handles).index(0)
        ordered_handles[full_idx] = Line2D(
            [0],
            [0],
            color=FULL_PIPELINE_COLOR,
            linewidth=2.0,
            marker="D",
            markersize=4.0,
            label="Full pipeline",
        )

    fig.legend(
        ordered_handles,
        ordered_labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.6,
        handlelength=2.5,
        handletextpad=0.6,
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.93,
        bottom=0.17,
        wspace=0.30,
        hspace=0.42,
    )

    pdf_path = output_dir / "ablation_study.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")

    png_path = output_dir / "ablation_study.png"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"[PDF] {pdf_path}")
    print(f"[PNG] {png_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------


def main():

    parser = argparse.ArgumentParser(
        description="Generate a six-panel ablation study PDF."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("graphs"),
    )

    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(
            f"[ERROR] Input directory does not exist: {args.input_dir}",
            file=sys.stderr,
        )
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_all_records(args.input_dir)

    if not records:
        print("[ERROR] No valid records found.", file=sys.stderr)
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
            *METRICS,
        ],
    )

    create_combined_plot(averages, args.output_dir)

    print()
    print(f"Total parsed records: {len(records)}")
    print(f"Mean-data groups: {len(averages)}")
    print(f"Output directory: {args.output_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
