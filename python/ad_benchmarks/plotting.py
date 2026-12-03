"""Plots and command-line entry point for C++ benchmark CSV files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .accuracy import Sample, load_accuracy, load_runtime, root_mean_square_error, runtime_summary


def plot_accuracy(methods: dict[str, list[Sample]]) -> Figure:
    figure, (derivative_axis, error_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 6), layout="constrained"
    )
    reference = sorted(next(iter(methods.values())), key=lambda sample: sample.coordinate)
    derivative_axis.plot(
        [sample.coordinate for sample in reference],
        [sample.reference for sample in reference],
        color="black",
        linewidth=2,
        label="Analytical reference",
    )
    for method, samples in methods.items():
        ordered = sorted(samples, key=lambda sample: sample.coordinate)
        coordinates = [sample.coordinate for sample in ordered]
        (line,) = derivative_axis.plot(
            coordinates, [sample.estimate for sample in ordered], "--", label=method
        )
        error_axis.plot(
            coordinates, [sample.absolute_error for sample in ordered], color=line.get_color()
        )
    derivative_axis.set_ylabel("Width derivative")
    derivative_axis.legend()
    error_axis.set_yscale("symlog", linthresh=1e-16)
    error_axis.set(xlabel="Dimensionless coordinate", ylabel="Absolute error")
    for axis in (derivative_axis, error_axis):
        axis.grid(alpha=0.25)
    return figure


def plot_runtime(methods: dict[str, list[float]]) -> Figure:
    figure, axis = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    medians, minima, maxima = zip(*(runtime_summary(values) for values in methods.values()))
    axis.barh(
        list(methods), medians,
        xerr=([mid - low for mid, low in zip(medians, minima)],
              [high - mid for mid, high in zip(medians, maxima)]),
        color="steelblue", capsize=4,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Median runtime per derivative (ns), with trial range")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    return figure


def save_figure(figure: Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(output.parent / f"{output.name}.{extension}", dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("accuracy", "runtime"))
    parser.add_argument("csv", type=Path, nargs="+", help="one CSV file per backend")
    parser.add_argument("--output", type=Path, required=True, help="output path stem")
    args = parser.parse_args()
    try:
        if args.metric == "accuracy":
            accuracy: dict[str, list[Sample]] = {}
            for path in args.csv:
                for method, samples in load_accuracy(path).items():
                    if method in accuracy:
                        raise ValueError(f"duplicate accuracy method: {method}")
                    accuracy[method] = samples
            baseline = sorted(
                (sample.coordinate, sample.width, sample.reference)
                for sample in next(iter(accuracy.values()))
            )
            for method, samples in accuracy.items():
                points = sorted((sample.coordinate, sample.width, sample.reference) for sample in samples)
                if points != baseline or len({sample.width for sample in samples}) != 1:
                    raise ValueError(f"{method}: expected a shared reference grid at one width")
                print(f"{method} RMSE: {root_mean_square_error(samples):.6g}")
            figure = plot_accuracy(accuracy)
        else:
            durations: dict[str, list[float]] = {}
            for path in args.csv:
                for method, values in load_runtime(path).items():
                    durations.setdefault(method, []).extend(values)
            figure = plot_runtime(durations)
        try:
            save_figure(figure, args.output)
        finally:
            plt.close(figure)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
