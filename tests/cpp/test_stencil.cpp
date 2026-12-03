#include "adbench/methods.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using adbench::central_difference;
    const double coarse_error = std::abs(central_difference(0.0, 1.0, 0.01) + 1.0);
    const double fine_error = std::abs(central_difference(0.0, 1.0, 0.005) + 1.0);
    if (!(fine_error > 0.0 && coarse_error / fine_error > 3.9 && coarse_error / fine_error < 4.1)) {
        std::cerr << "Expected second-order convergence for the derivative of 1 / width\n";
        return 1;
    }

    const auto invalid_steps = std::array{0.0, -0.01, 1.0, 1e-30,
                                         std::numeric_limits<double>::infinity()};
    for (const double step : invalid_steps) {
        try {
            central_difference(0.0, 1.0, step);
        } catch (const std::invalid_argument&) {
            continue;
        }
        std::cerr << "Invalid step was accepted: " << step << '\n';
        return 1;
    }
}
