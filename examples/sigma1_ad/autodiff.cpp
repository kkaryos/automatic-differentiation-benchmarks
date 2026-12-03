#include <autodiff/forward/dual.hpp>
#include <autodiff/reverse/var.hpp>
#include <exception>
#include <iostream>

#include "model.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: sigma1_demo_autodiff INPUT.csv OUTPUT.csv\n";
        return 2;
    }
    try {
        const auto table = sigma1_demo::read_table(argv[1]);
        auto output = sigma1_demo::create_result_file(argv[2]);
        constexpr double temperature = 600.0;

        for (double energy = 976.0; energy <= 1024.0; energy += 0.5) {
            const auto evaluate_forward = [&](autodiff::dual active_temperature) {
                return sigma1_demo::broadened_cross_section<autodiff::dual>(
                    active_temperature, energy, table.energy_eV.data(), table.cross_section_barn.data(),
                    table.energy_eV.size());
            };
            autodiff::dual forward_temperature = temperature;
            const double forward =
                autodiff::derivative(evaluate_forward, autodiff::detail::wrt(forward_temperature),
                                     autodiff::detail::at(forward_temperature));

            autodiff::var reverse_temperature = temperature;
            const autodiff::var reverse_value = sigma1_demo::broadened_cross_section<autodiff::var>(
                reverse_temperature, energy, table.energy_eV.data(), table.cross_section_barn.data(),
                table.energy_eV.size());
            const double reverse =
                autodiff::derivatives(reverse_value, autodiff::reverse::detail::wrt(reverse_temperature))[0];

            const double primal =
                sigma1_demo::broadened_cross_section(temperature, energy, table.energy_eV.data(),
                                                     table.cross_section_barn.data(), table.energy_eV.size());
            const double finite_difference = sigma1_demo::central_difference(temperature, energy, table);
            sigma1_demo::write_result(output, energy, temperature, primal, forward, "autodiff_cpp",
                                      "forward");
            sigma1_demo::write_result(output, energy, temperature, primal, reverse, "autodiff_cpp",
                                      "reverse");
            sigma1_demo::write_result(output, energy, temperature, primal, finite_difference, "reference",
                                      "central_difference");
        }
    } catch (const std::exception& error) {
        std::cerr << "sigma1_demo_autodiff: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
