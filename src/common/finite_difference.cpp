#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <cmath>
#include <stdexcept>

namespace adbench {

double central_difference(double coordinate, double width, double step) {
    if (!std::isfinite(coordinate) || !std::isfinite(width) || !std::isfinite(step)
        || step <= 0.0 || width <= step) {
        throw std::invalid_argument("central difference requires a finite coordinate and 0 < step < width");
    }
    const double upper_width = width + step;
    const double lower_width = width - step;
    if (!std::isfinite(upper_width) || upper_width == width || lower_width == width) {
        throw std::invalid_argument("central difference step is outside floating-point resolution");
    }
    return (profile(coordinate, upper_width) - profile(coordinate, lower_width)) / (2.0 * step);
}

}  // namespace adbench
