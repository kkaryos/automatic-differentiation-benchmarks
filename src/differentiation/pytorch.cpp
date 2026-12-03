#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <torch/torch.h>

namespace adbench {
namespace {

double reverse(double coordinate, double width) {
    const auto options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64);
    auto active_width = torch::scalar_tensor(width, options);
    active_width.requires_grad_(true);
    const auto output = profile(coordinate, active_width);
    return torch::autograd::grad({output}, {active_width}).front().item<double>();
}

}  // namespace

std::vector<Method> backend_methods() {
    return {{"pytorch_reverse", reverse, 1e-12}};
}

}  // namespace adbench
