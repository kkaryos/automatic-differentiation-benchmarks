#pragma once

namespace adbench {

// Dimensionless analytic peak with half-width 'width'. Benchmark inputs use width > 0.
template <typename Scalar>
Scalar profile(double coordinate, Scalar width) {
    return width / (width * width + coordinate * coordinate);
}

inline double exact_derivative(double coordinate, double width) {
    const double coordinate_squared = coordinate * coordinate;
    const double width_squared = width * width;
    const double denominator = coordinate_squared + width_squared;
    return (coordinate_squared - width_squared) / (denominator * denominator);
}

}  // namespace adbench
