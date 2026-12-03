#include <autodiff/forward/dual.hpp>
#include <autodiff/reverse/var.hpp>

#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

namespace adbench {
namespace {

double forward(double coordinate, double width) {
    autodiff::dual active_width = width;
    const auto evaluate = [coordinate](autodiff::dual input) { return profile(coordinate, input); };
    return autodiff::derivative(evaluate, autodiff::detail::wrt(active_width),
                                autodiff::detail::at(active_width));
}

double reverse(double coordinate, double width) {
    autodiff::var active_width = width;
    const autodiff::var output = profile(coordinate, active_width);
    return autodiff::derivatives(output, autodiff::reverse::detail::wrt(active_width))[0];
}

}  // namespace

std::vector<Method> backend_methods() {
    return {{"autodiff_forward", forward, 1e-12}, {"autodiff_reverse", reverse, 1e-12}};
}

}  // namespace adbench
