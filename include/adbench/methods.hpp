#pragma once

#include <string_view>
#include <vector>

namespace adbench {

struct Method {
    std::string_view name;
    double (*differentiate)(double coordinate, double width);
    double absolute_tolerance;
};

// Each executable links only the methods implemented by its selected backend.
std::vector<Method> backend_methods();

inline constexpr int grid_size = 257;
inline constexpr double benchmark_width = 1.0;
inline constexpr double difference_step = 1e-5 * benchmark_width;

inline double grid_coordinate(int index) {
    return -2.0 + 4.0 * index / (grid_size - 1);
}

double central_difference(double coordinate, double width, double step);

}  // namespace adbench
