"""Analytical reference, finite differences and benchmark CSV parsing."""

import csv
from dataclasses import dataclass
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median


def profile(coordinate: float, width: float) -> float:
    return width / (width * width + coordinate * coordinate)


def exact_derivative(coordinate: float, width: float) -> float:
    coordinate_squared = coordinate * coordinate
    width_squared = width * width
    denominator = coordinate_squared + width_squared
    return (coordinate_squared - width_squared) / (denominator * denominator)


def central_difference(coordinate: float, width: float, step: float) -> float:
    if not all(map(isfinite, (coordinate, width, step))) or not 0 < step < width:
        raise ValueError("central difference requires a finite coordinate and 0 < step < width")
    upper_width = width + step
    lower_width = width - step
    if not isfinite(upper_width) or upper_width == width or lower_width == width:
        raise ValueError("central difference step is outside floating-point resolution")
    return (profile(coordinate, upper_width) - profile(coordinate, lower_width)) / (2 * step)


@dataclass(frozen=True)
class Sample:
    coordinate: float
    width: float
    reference: float
    estimate: float

    @property
    def absolute_error(self) -> float:
        return abs(self.estimate - self.reference)


def load_accuracy(path: Path) -> dict[str, list[Sample]]:
    """Read an accuracy CSV grouped by method, and validate its error column."""
    columns = ["method", "coordinate", "width", "reference", "estimate", "absolute_error"]
    methods: dict[str, list[Sample]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected an accuracy CSV with columns {', '.join(columns)}")
        for row in reader:
            try:
                if None in row or not row["method"] or not row["method"].strip():
                    raise ValueError
                values = [float(row[column]) for column in columns[1:]]
                sample = Sample(*values[:-1])
                if not all(map(isfinite, values)) or sample.width <= 0:
                    raise ValueError
                if not isclose(sample.absolute_error, values[-1], rel_tol=1e-12):
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid accuracy row") from error
            methods.setdefault(row["method"], []).append(sample)
    if not methods:
        raise ValueError(f"{path}: accuracy CSV contains no samples")
    return methods


def root_mean_square_error(samples: list[Sample]) -> float:
    return sqrt(fsum(sample.absolute_error**2 for sample in samples) / len(samples))


def load_runtime(path: Path) -> dict[str, list[float]]:
    """Read nonnegative nanoseconds per evaluation, grouped by method."""
    columns = ["method", "trial", "evaluations", "elapsed_seconds", "ns_per_evaluation", "checksum"]
    methods: dict[str, list[float]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected a runtime CSV with columns {', '.join(columns)}")
        for row in reader:
            try:
                if None in row or not row["method"] or not row["method"].strip():
                    raise ValueError
                trial, evaluations = int(row["trial"]), int(row["evaluations"])
                seconds, duration, checksum = (float(row[column]) for column in columns[3:])
                if min(trial, evaluations) <= 0 or min(seconds, duration) < 0:
                    raise ValueError
                if not all(map(isfinite, (seconds, duration, checksum))):
                    raise ValueError
                if not isclose(duration, seconds * 1e9 / evaluations, rel_tol=1e-12):
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid runtime row") from error
            methods.setdefault(row["method"], []).append(duration)
    if not methods:
        raise ValueError(f"{path}: runtime CSV contains no trials")
    return methods


def runtime_summary(durations: list[float]) -> tuple[float, float, float]:
    """Return median, minimum and maximum nanoseconds per evaluation."""
    return median(durations), min(durations), max(durations)
