#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <cmath>
#include <iostream>

int main() {
    const auto methods = adbench::backend_methods();
    if (methods.empty()) {
        std::cerr << "Backend registered no differentiation methods\n";
        return 1;
    }
    for (const auto& method : methods) {
        for (const double width : {0.5, 1.0, 2.0}) {
            for (int index = 0; index < adbench::grid_size; ++index) {
                const double coordinate = adbench::grid_coordinate(index);
                const double expected = adbench::exact_derivative(coordinate, width);
                const double actual = method.differentiate(coordinate, width);
                if (!std::isfinite(actual) || std::abs(actual - expected) > method.absolute_tolerance) {
                    std::cerr << method.name << " failed at coordinate " << coordinate << ", width "
                              << width << ": expected " << expected << ", got " << actual << '\n';
                    return 1;
                }
            }
        }
    }
}
