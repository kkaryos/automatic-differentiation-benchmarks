import math
from pathlib import Path

import pytest

from ad_benchmarks.accuracy import central_difference, exact_derivative, load_accuracy, load_runtime


@pytest.mark.parametrize(("coordinate", "width", "expected"), [(0, 1, -1), (2, 2, 0), (2, 1, 0.12)])
def test_against_closed_form(coordinate: float, width: float, expected: float) -> None:
    assert exact_derivative(coordinate, width) == pytest.approx(expected)
    assert central_difference(coordinate, width, 1e-5) == pytest.approx(expected, abs=1e-9)


def test_second_order_convergence() -> None:
    errors = [abs(central_difference(0, 1, step) + 1) for step in (0.01, 0.005)]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.001)


@pytest.mark.parametrize("step", [0.0, -0.01, 1.0, 1e-30, math.nan])
def test_invalid_steps(step: float) -> None:
    with pytest.raises(ValueError, match="central difference"):
        central_difference(0.0, 1.0, step)


def test_parse_accuracy(tmp_path: Path) -> None:
    csv = tmp_path / "accuracy.csv"
    header = "method,coordinate,width,reference,estimate,absolute_error\n"
    csv.write_text(header + "example,0,1,-1,-0.5,0.5\n", encoding="utf-8")
    assert load_accuracy(csv)["example"][0].absolute_error == 0.5
    csv.write_text(header + "example,0,1,-1,-0.5,0.25\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid accuracy row"):
        load_accuracy(csv)


def test_parse_runtime(tmp_path: Path) -> None:
    csv = tmp_path / "runtime.csv"
    header = "method,trial,evaluations,elapsed_seconds,ns_per_evaluation,checksum\n"
    csv.write_text(header + "example,1,1000,0.001,1000,42\n", encoding="utf-8")
    assert load_runtime(csv) == {"example": [1000.0]}
    csv.write_text(header + "example,1,0,0.001,nan,42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid runtime row"):
        load_runtime(csv)
