
#!/usr/bin/env python3

import argparse
import csv
from collections import defaultdict
from pathlib import Path


# Phases to exclude from the output.
EXCLUDED_PHASES = {
    "Buffer updates",
    "Simulation",
    "AO",
    "Bilateral blur",
    "Shading",
    "Post process",
}

# Generation-related phases.
GENERATION_SUBPHASES = {
    "Update Object instances",
    "Object AS update",
    "Build jobs",
    "Brick jobs",
    "Brick AS update",
}

# All timings are converted from microseconds to milliseconds.
TIME_DIVISOR = 1000.0


def parse_file(input_file):
    """
    Parse timing measurements.

    Expected format:
    Phase,scene,NumObjects,value,PhaseName,value,...

    Returns:
        Dictionary: scene -> phase -> list of measurements
    """
    measurements = defaultdict(lambda: defaultdict(list))

    with open(input_file, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            fields = next(csv.reader([line]))

            if len(fields) < 4 or fields[0] != "Phase":
                continue

            scene = fields[1].strip()

            # Ignore NumObjects and its value.
            timing_fields = fields[4:]

            if len(timing_fields) % 2 != 0:
                raise ValueError(
                    f"Invalid timing data at line {line_number}."
                )

            for i in range(0, len(timing_fields), 2):
                phase_name = timing_fields[i].strip()

                try:
                    value = float(timing_fields[i + 1])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid value at line {line_number}: "
                        f"{timing_fields[i + 1]}"
                    ) from exc

                if phase_name in EXCLUDED_PHASES:
                    continue

                # Convert microseconds to milliseconds.
                value /= TIME_DIVISOR

                measurements[scene][phase_name].append(value)

    return measurements


def generate_latex(measurements):
    """
    Generate a LaTeX table using booktabs and tabular*.
    Timings are expressed in milliseconds.
    """

    scenes = list(measurements.keys())

    phases = []

    for scene in scenes:
        for phase in measurements[scene]:
            if phase not in phases:
                phases.append(phase)

    columns = "l" + "r" * len(scenes)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Average execution time per frame section and scene (ms).}",
        r"\label{tab:average_timings}",
        rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}",
        r"\toprule",
        r"\textbf{Scene} & "
        + " & ".join(r"\textbf{" + scene + "}" for scene in scenes)
        + r" \\",
        r"\midrule",
    ]

    for phase in phases:
        values = []

        for scene in scenes:
            samples = measurements[scene].get(phase, [])

            if samples:
                average = sum(samples) / len(samples)
                values.append(f"{average:.3f}")
            else:
                values.append("--")

        if phase in GENERATION_SUBPHASES:
            phase_label = r"\quad " + phase
        else:
            phase_label = r"\textbf{" + phase + "}"

        lines.append(
            phase_label + " & " + " & ".join(values) + r" \\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ])

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate average phase timings from an input file "
            "and export the results as a LaTeX table."
        ),
        epilog=(
            "Examples:\n"
            "  python script_orbital.py -i measurements.txt -o results.tex\n"
            "  python script_orbital.py --input ./data/timings.csv "
            "--output ./output/table.tex\n\n"
            "Hint: Both input and output arguments are required."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "-i", "--input",
        type=Path,
        required=True,
        help="Path to the input file containing timing measurements."
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        required=True,
        help="Path to the output file where the LaTeX table will be saved."
    )

    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(
            f"Input file does not exist: '{args.input}'.\n"
            "Hint: Check the file path or use an absolute path."
        )

    try:
        measurements = parse_file(args.input)

        if not measurements:
            parser.error(
                "No valid measurements found in the input file.\n"
                "Hint: Check that the input contains valid Phase records."
            )

        latex_table = generate_latex(measurements)

        args.output.parent.mkdir(parents=True, exist_ok=True)

        args.output.write_text(
            latex_table,
            encoding="utf-8"
        )

        total_measurements = sum(
            len(values)
            for scene in measurements.values()
            for values in scene.values()
        )

        print("\nSuccessfully generated LaTeX table!")
        print(f"Input:        {args.input}")
        print(f"Output:       {args.output}")
        print(f"Scenes:       {len(measurements)}")
        print(f"Measurements: {total_measurements}")
        print("Time unit:    milliseconds (ms)")

    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
