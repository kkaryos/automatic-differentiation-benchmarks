#include <XAD/XAD.hpp>
#include <exception>
#include <iostream>

#include "model.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: sigma1_demo_xad INPUT.csv OUTPUT.csv\n";
        return 2;
    }
    try {
        const auto table = sigma1_demo::read_table(argv[1]);
        auto output = sigma1_demo::create_result_file(argv[2]);
        constexpr double temperature = 600.0;

        for (double energy = 976.0; energy <= 1024.0; energy += 0.5) {
            using ForwardMode = xad::fwd<double>;
            using Forward = ForwardMode::active_type;
            Forward forward_temperature = temperature;
            xad::derivative(forward_temperature) = 1.0;
            const Forward forward_value = sigma1_demo::broadened_cross_section<Forward>(
                forward_temperature, energy, table.energy_eV.data(), table.cross_section_barn.data(),
                table.energy_eV.size());
            const double forward = xad::derivative(forward_value);

            using ReverseMode = xad::adj<double>;
            using Reverse = ReverseMode::active_type;
            ReverseMode::tape_type tape;
            Reverse reverse_temperature = temperature;
            tape.registerInput(reverse_temperature);
            tape.newRecording();
            Reverse reverse_value = sigma1_demo::broadened_cross_section<Reverse>(
                reverse_temperature, energy, table.energy_eV.data(), table.cross_section_barn.data(),
                table.energy_eV.size());
            tape.registerOutput(reverse_value);
            xad::derivative(reverse_value) = 1.0;
            tape.computeAdjoints();
            const double reverse = xad::derivative(reverse_temperature);

            const double primal =
                sigma1_demo::broadened_cross_section(temperature, energy, table.energy_eV.data(),
                                                     table.cross_section_barn.data(), table.energy_eV.size());
            const double finite_difference = sigma1_demo::central_difference(temperature, energy, table);
            sigma1_demo::write_result(output, energy, temperature, primal, forward, "xad", "forward");
            sigma1_demo::write_result(output, energy, temperature, primal, reverse, "xad", "reverse");
            sigma1_demo::write_result(output, energy, temperature, primal, finite_difference, "reference",
                                      "central_difference");
        }
    } catch (const std::exception& error) {
        std::cerr << "sigma1_demo_xad: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
