#include <clad/Differentiator/Differentiator.h>

#include <cmath>
#include <exception>
#include <iostream>

#include "model.hpp"

// Clad differentiates this scalar quadrature contribution. The outer loop
// then sums its derivatives, which is equivalent to differentiating the
// finite quadrature sum because the quadrature nodes and weights are fixed.
double sigma1_quadrature_contribution(double temperature_K, double energy_eV, double relative_energy_eV,
                                      double cross_section_barn, double quadrature_weight_eV) {
    constexpr double alpha_numerator = sigma1_demo::kTargetToNeutronMassRatio;
    const double alpha = alpha_numerator / (sigma1_demo::kBoltzmannElectronVoltPerKelvin * temperature_K);
    const double y = std::sqrt(alpha * energy_eV);
    const double x = std::sqrt(alpha * relative_energy_eV);
    const double lower_argument = y - x;
    const double upper_argument = y + x;
    const double kernel =
        std::exp(-lower_argument * lower_argument) - std::exp(-upper_argument * upper_argument);
    return std::sqrt(alpha) * quadrature_weight_eV * std::sqrt(relative_energy_eV) * cross_section_barn *
           kernel / (2.0 * std::sqrt(sigma1_demo::kPi) * energy_eV);
}

template <class Callback>
void for_each_quadrature_point(double energy_eV, const sigma1_demo::Table& table, Callback callback) {
    const sigma1_demo::QuadratureRule quadrature;
    for (std::size_t interval = 0; interval + 1 < table.energy_eV.size(); ++interval) {
        const double lower_energy = table.energy_eV[interval];
        const double upper_energy = table.energy_eV[interval + 1];
        const double midpoint = 0.5 * (lower_energy + upper_energy);
        const double half_width = 0.5 * (upper_energy - lower_energy);
        const double slope = (table.cross_section_barn[interval + 1] - table.cross_section_barn[interval]) /
                             (upper_energy - lower_energy);
        for (std::size_t point = 0; point < quadrature.nodes.size(); ++point) {
            const double relative_energy = midpoint + half_width * quadrature.nodes[point];
            const double cross_section =
                table.cross_section_barn[interval] + slope * (relative_energy - lower_energy);
            const double weight = half_width * quadrature.weights[point];
            callback(relative_energy, cross_section, weight);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: sigma1_demo_clad INPUT.csv OUTPUT.csv\n";
        return 2;
    }
    try {
        const auto table = sigma1_demo::read_table(argv[1]);
        auto output = sigma1_demo::create_result_file(argv[2]);
        const auto forward_derivative = clad::differentiate(sigma1_quadrature_contribution, "temperature_K");
        const auto reverse_derivative = clad::gradient(sigma1_quadrature_contribution, "temperature_K");
        constexpr double temperature_K = 600.0;

        for (double energy_eV = 976.0; energy_eV <= 1024.0; energy_eV += 0.5) {
            double forward = 0.0;
            double reverse = 0.0;
            for_each_quadrature_point(
                energy_eV, table, [&](double relative_energy, double cross_section, double weight) {
                    forward += forward_derivative.execute(temperature_K, energy_eV, relative_energy,
                                                          cross_section, weight);
                    double contribution = 0.0;
                    reverse_derivative.execute(temperature_K, energy_eV, relative_energy, cross_section,
                                               weight, &contribution);
                    reverse += contribution;
                });
            const double primal =
                sigma1_demo::broadened_cross_section(temperature_K, energy_eV, table.energy_eV.data(),
                                                     table.cross_section_barn.data(), table.energy_eV.size());
            const double finite_difference = sigma1_demo::central_difference(temperature_K, energy_eV, table);
            sigma1_demo::write_result(output, energy_eV, temperature_K, primal, forward, "clad", "forward");
            sigma1_demo::write_result(output, energy_eV, temperature_K, primal, reverse, "clad", "reverse");
            sigma1_demo::write_result(output, energy_eV, temperature_K, primal, finite_difference,
                                      "reference", "central_difference");
        }
    } catch (const std::exception& error) {
        std::cerr << "sigma1_demo_clad: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
