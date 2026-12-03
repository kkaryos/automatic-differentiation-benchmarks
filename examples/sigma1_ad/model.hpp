#pragma once

// Independent pedagogical implementation of the published free-atom
// Doppler-broadening integral. It is not derived from the internship sources.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sigma1_demo {

constexpr double kBoltzmannElectronVoltPerKelvin = 8.617333262145e-5;
constexpr double kTargetToNeutronMassRatio = 238.0;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kFiniteDifferenceStepKelvin = 0.1;

struct Table {
    std::vector<double> energy_eV;
    std::vector<double> cross_section_barn;
};

struct QuadratureRule {
    std::array<double, 8> nodes{-0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
                                -0.1834346424956498, 0.1834346424956498,  0.5255324099163290,
                                0.7966664774136267,  0.9602898564975363};
    std::array<double, 8> weights{0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
                                  0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
                                  0.2223810344533745, 0.1012285362903763};
};

inline Table read_table(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("could not open synthetic cross-section table: " + path);

    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("cross-section table is empty");

    Table table;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) continue;
        std::istringstream row(line);
        double energy = 0.0;
        double cross_section = 0.0;
        char separator = '\0';
        if (!(row >> energy >> separator >> cross_section) || separator != ',') {
            throw std::runtime_error("invalid CSV row at line " + std::to_string(line_number));
        }
        std::string trailing;
        if (row >> trailing)
            throw std::runtime_error("unexpected column at line " + std::to_string(line_number));
        table.energy_eV.push_back(energy);
        table.cross_section_barn.push_back(cross_section);
    }

    if (table.energy_eV.size() < 3 || table.energy_eV.size() != table.cross_section_barn.size()) {
        throw std::runtime_error("table needs at least three energy/cross-section rows");
    }
    for (std::size_t i = 0; i < table.energy_eV.size(); ++i) {
        if (!std::isfinite(table.energy_eV[i]) || table.energy_eV[i] <= 0.0 ||
            !std::isfinite(table.cross_section_barn[i])) {
            throw std::runtime_error("table values must be finite and energies positive");
        }
        if (i > 0 && table.energy_eV[i] <= table.energy_eV[i - 1]) {
            throw std::runtime_error("table energies must be strictly increasing");
        }
    }
    return table;
}

template <class Scalar>
struct ScalarMath {
    static Scalar constant(double value, const Scalar&) { return Scalar(value); }

    static Scalar square_root(const Scalar& value) {
        using std::sqrt;
        return sqrt(value);
    }

    static Scalar exponential(const Scalar& value) {
        using std::exp;
        return exp(value);
    }
};

// Composite 8-point Gauss-Legendre quadrature of the free-atom SIGMA1 kernel:
// sigma(E,T) = sqrt(alpha)/(2 sqrt(pi) E) * integral sqrt(Er) sigma(Er,0)
//   * [exp(-alpha (sqrt(E)-sqrt(Er))^2)
//      - exp(-alpha (sqrt(E)+sqrt(Er))^2)] dEr,
// where alpha = (M/m)/(k_B T). Linear interpolation is applied in energy.
// Integration is limited to the supplied table range; this demo omits the
// production algorithm's truncation, tail handling, and data-processing rules.
template <class Scalar, class Math = ScalarMath<Scalar>>
Scalar broadened_cross_section(const Scalar& temperature_K, double energy_eV, const double* energies,
                               const double* cross_sections, std::size_t count) {
    if (count < 3 || energies == nullptr || cross_sections == nullptr) {
        throw std::invalid_argument("Sigma1 demonstration requires at least three table points");
    }
    if (!(energy_eV > 0.0) || !std::isfinite(energy_eV)) {
        throw std::invalid_argument("incident energy must be finite and positive");
    }

    const Scalar alpha = Math::constant(kTargetToNeutronMassRatio, temperature_K) /
                         (kBoltzmannElectronVoltPerKelvin * temperature_K);
    const Scalar y = Math::square_root(alpha) * std::sqrt(energy_eV);
    const Scalar negative_one = Math::constant(-1.0, temperature_K);
    Scalar integral = Math::constant(0.0, temperature_K);
    const QuadratureRule quadrature;

    for (std::size_t interval = 0; interval + 1 < count; ++interval) {
        const double midpoint = 0.5 * (energies[interval] + energies[interval + 1]);
        const double half_width = 0.5 * (energies[interval + 1] - energies[interval]);
        const double cross_section_slope = (cross_sections[interval + 1] - cross_sections[interval]) /
                                           (energies[interval + 1] - energies[interval]);

        for (std::size_t point = 0; point < quadrature.nodes.size(); ++point) {
            const double relative_energy = midpoint + half_width * quadrature.nodes[point];
            const double cross_section =
                cross_sections[interval] + cross_section_slope * (relative_energy - energies[interval]);
            const Scalar x = Math::square_root(alpha) * std::sqrt(relative_energy);
            const Scalar lower_argument = y - x;
            const Scalar upper_argument = y + x;
            const Scalar lower_kernel = Math::exponential(negative_one * lower_argument * lower_argument);
            const Scalar upper_kernel = Math::exponential(negative_one * upper_argument * upper_argument);
            const double weight =
                half_width * quadrature.weights[point] * std::sqrt(relative_energy) * cross_section;
            integral = integral + weight * (lower_kernel - upper_kernel);
        }
    }

    return Math::square_root(alpha) * integral / (2.0 * std::sqrt(kPi) * energy_eV);
}

inline double central_difference(double temperature_K, double energy_eV, const Table& table) {
    const double step = kFiniteDifferenceStepKelvin;
    if (!(temperature_K > step)) {
        throw std::invalid_argument("temperature must exceed the finite-difference step");
    }
    const double above = broadened_cross_section(temperature_K + step, energy_eV, table.energy_eV.data(),
                                                 table.cross_section_barn.data(), table.energy_eV.size());
    const double below = broadened_cross_section(temperature_K - step, energy_eV, table.energy_eV.data(),
                                                 table.cross_section_barn.data(), table.energy_eV.size());
    return (above - below) / (2.0 * step);
}

inline void write_result(std::ofstream& output, double energy_eV, double temperature_K, double cross_section,
                         double derivative, const std::string& backend, const std::string& mode) {
    output << std::setprecision(17) << energy_eV << ',' << temperature_K << ',' << cross_section << ','
           << derivative << ',' << backend << ',' << mode << '\n';
    if (!output) throw std::runtime_error("failed while writing output CSV");
}

inline std::ofstream create_result_file(const std::string& path) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("could not open output CSV: " + path);
    output << "energy_eV,temperature_K,cross_section_barn,d_sigma_dT_barn_per_K,backend,mode\n";
    return output;
}

}  // namespace sigma1_demo
