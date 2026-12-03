#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <clad/Differentiator/Differentiator.h>

namespace adbench {
namespace {

double forward(double coordinate, double width) {
    const auto derivative = clad::differentiate(profile<double>, "width");
    return derivative.execute(coordinate, width);
}

double reverse(double coordinate, double width) {
    const auto gradient = clad::gradient(profile<double>, "width");
    double width_derivative = 0.0;
    gradient.execute(coordinate, width, &width_derivative);
    return width_derivative;
}

}  // namespace

std::vector<Method> backend_methods() {
    return {{"clad_forward", forward, 1e-12}, {"clad_reverse", reverse, 1e-12}};
}

}  // namespace adbench
