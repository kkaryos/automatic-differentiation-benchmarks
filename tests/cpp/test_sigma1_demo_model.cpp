#include <cmath>
#include <iostream>
#include <vector>

#include "model.hpp"

int main() {
    std::vector<double> energies;
    std::vector<double> cross_sections;
    for (int index = 0; index <= 4000; ++index) {
        energies.push_back(900.0 + 0.05 * index);
        cross_sections.push_back(2.0);
    }

    constexpr double temperature = 600.0;
    constexpr double incident_energy = 1000.0;
    const double broadened = sigma1_demo::broadened_cross_section(
        temperature, incident_energy, energies.data(), cross_sections.data(), energies.size());
    const double derivative = sigma1_demo::central_difference(temperature, incident_energy,
                                                              sigma1_demo::Table{energies, cross_sections});

    if (!std::isfinite(broadened) || std::abs(broadened - 2.0) > 1e-6 || !std::isfinite(derivative) ||
        std::abs(derivative) > 1e-8) {
        std::cerr.precision(17);
        std::cerr << "constant cross-section check failed: value=" << broadened
                  << " d_sigma_dT=" << derivative << '\n';
        return 1;
    }
    return 0;
}
