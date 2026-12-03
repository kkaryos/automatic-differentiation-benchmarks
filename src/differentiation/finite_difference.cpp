#include "adbench/methods.hpp"

namespace adbench {
namespace {

double finite_difference(double coordinate, double width) {
    return central_difference(coordinate, width, difference_step * width / benchmark_width);
}

}  // namespace

std::vector<Method> backend_methods() {
    return {{"finite_difference", finite_difference, 1e-9}};
}

}  // namespace adbench
