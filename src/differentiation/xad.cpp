#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <XAD/XAD.hpp>

namespace adbench {
namespace {

double forward(double coordinate, double width) {
    using Active = xad::fwd<double>::active_type;
    Active active_width = width;
    derivative(active_width) = 1.0;
    const Active output = profile(coordinate, active_width);
    return derivative(output);
}

double reverse(double coordinate, double width) {
    using Mode = xad::adj<double>;
    Mode::tape_type tape;
    Mode::active_type active_width = width;
    tape.registerInput(active_width);
    tape.newRecording();
    auto output = profile(coordinate, active_width);
    tape.registerOutput(output);
    derivative(output) = 1.0;
    tape.computeAdjoints();
    return derivative(active_width);
}

}  // namespace

std::vector<Method> backend_methods() {
    return {{"xad_forward", forward, 1e-12}, {"xad_reverse", reverse, 1e-12}};
}

}  // namespace adbench
