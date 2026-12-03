#include <torch/torch.h>

#include <exception>
#include <iostream>
#include <vector>

#include "model.hpp"

namespace {

struct QuadratureSamples {
    std::vector<double> relative_energy_eV;
    std::vector<double> weighted_cross_section;
};

QuadratureSamples make_quadrature_samples(const sigma1_demo::Table& table) {
    const sigma1_demo::QuadratureRule quadrature;
    QuadratureSamples samples;
    samples.relative_energy_eV.reserve((table.energy_eV.size() - 1) * quadrature.nodes.size());
    samples.weighted_cross_section.reserve(samples.relative_energy_eV.capacity());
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
            samples.relative_energy_eV.push_back(relative_energy);
            samples.weighted_cross_section.push_back(half_width * quadrature.weights[point] *
                                                     std::sqrt(relative_energy) * cross_section);
        }
    }
    return samples;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: sigma1_demo_pytorch INPUT.csv OUTPUT.csv\n";
        return 2;
    }
    try {
        const auto table = sigma1_demo::read_table(argv[1]);
        auto output = sigma1_demo::create_result_file(argv[2]);
        constexpr double temperature = 600.0;
        const auto options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64);
        const auto samples = make_quadrature_samples(table);
        const auto relative_energy = torch::tensor(samples.relative_energy_eV, options);
        const auto weighted_cross_section = torch::tensor(samples.weighted_cross_section, options);

        for (double energy = 976.0; energy <= 1024.0; energy += 0.5) {
            auto active_temperature = torch::scalar_tensor(temperature, options).set_requires_grad(true);
            const auto alpha = sigma1_demo::kTargetToNeutronMassRatio /
                               (sigma1_demo::kBoltzmannElectronVoltPerKelvin * active_temperature);
            const auto y = torch::sqrt(alpha * energy);
            const auto x = torch::sqrt(alpha * relative_energy);
            const auto lower_argument = y - x;
            const auto upper_argument = y + x;
            const auto kernel =
                torch::exp(-lower_argument * lower_argument) - torch::exp(-upper_argument * upper_argument);
            const auto active_value = torch::sqrt(alpha) * torch::sum(weighted_cross_section * kernel) /
                                      (2.0 * std::sqrt(sigma1_demo::kPi) * energy);
            active_value.backward();
            const double derivative = active_temperature.grad().item<double>();
            const double primal =
                sigma1_demo::broadened_cross_section(temperature, energy, table.energy_eV.data(),
                                                     table.cross_section_barn.data(), table.energy_eV.size());
            const double finite_difference = sigma1_demo::central_difference(temperature, energy, table);
            sigma1_demo::write_result(output, energy, temperature, primal, derivative, "pytorch", "reverse");
            sigma1_demo::write_result(output, energy, temperature, primal, finite_difference, "reference",
                                      "central_difference");
        }
    } catch (const std::exception& error) {
        std::cerr << "sigma1_demo_pytorch: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
