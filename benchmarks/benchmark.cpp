#include "adbench/methods.hpp"
#include "adbench/profile.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using adbench::Method;
constexpr double width = adbench::benchmark_width;

int positive_count(std::string_view input) {
    int value = 0;
    const auto end = input.data() + input.size();
    const auto parsed = std::from_chars(input.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
        throw std::invalid_argument("passes and trials must be positive integers");
    }
    return value;
}

void accuracy(const std::vector<Method>& methods) {
    std::cout << "method,coordinate,width,reference,estimate,absolute_error\n";
    for (const auto& method : methods) {
        for (int index = 0; index < adbench::grid_size; ++index) {
            const double coordinate = adbench::grid_coordinate(index);
            const double reference = adbench::exact_derivative(coordinate, width);
            const double estimate = method.differentiate(coordinate, width);
            if (!std::isfinite(estimate)) {
                throw std::runtime_error("backend produced a non-finite derivative");
            }
            std::cout << method.name << ',' << coordinate << ',' << width << ',' << reference << ','
                      << estimate << ',' << std::abs(estimate - reference) << '\n';
        }
    }
}

double evaluate_grid(const Method& method, int passes) {
    double checksum = 0.0;
    for (int pass = 0; pass < passes; ++pass) {
        for (int index = 0; index < adbench::grid_size; ++index) {
            checksum += method.differentiate(adbench::grid_coordinate(index), width);
        }
    }
    return checksum;
}

void runtime(const std::vector<Method>& methods, int passes, int trials) {
    using Clock = std::chrono::steady_clock;
    const auto evaluations = static_cast<long long>(passes) * adbench::grid_size;
    std::cout << "method,trial,evaluations,elapsed_seconds,ns_per_evaluation,checksum\n";
    for (const auto& method : methods) {
        if (!std::isfinite(evaluate_grid(method, 1))) {
            throw std::runtime_error("backend produced a non-finite warm-up checksum");
        }
        for (int trial = 0; trial < trials; ++trial) {
            const auto start = Clock::now();
            const double checksum = evaluate_grid(method, passes);
            const std::chrono::duration<double> elapsed = Clock::now() - start;
            if (!std::isfinite(checksum)) {
                throw std::runtime_error("backend produced a non-finite runtime checksum");
            }
            const double ns_per_evaluation = elapsed.count() * 1e9 / evaluations;
            std::cout << method.name << ',' << trial + 1 << ',' << evaluations << ',' << elapsed.count()
                      << ',' << ns_per_evaluation << ',' << checksum << '\n';
        }
    }
}

void workload(const std::vector<Method>& methods, std::string_view name, int passes) {
    for (const auto& method : methods) {
        if (method.name == name) {
            const double checksum = evaluate_grid(method, passes);
            if (!std::isfinite(checksum)) {
                throw std::runtime_error("backend produced a non-finite workload checksum");
            }
            std::cout << checksum << '\n';
            return;
        }
    }
    throw std::invalid_argument("unknown method; use 'methods' to list valid names");
}

constexpr auto usage =
    "Usage: bench_BACKEND methods | accuracy | runtime [passes [trials]] | workload METHOD [passes]";

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const auto methods = adbench::backend_methods();
        const std::string_view command = argc > 1 ? argv[1] : "";
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (command == "methods" && argc == 2) {
            for (const auto& method : methods) {
                std::cout << method.name << '\n';
            }
        } else if (command == "accuracy" && argc == 2) {
            accuracy(methods);
        } else if (command == "runtime" && argc <= 4) {
            const int passes = argc > 2 ? positive_count(argv[2]) : 100;
            const int trials = argc > 3 ? positive_count(argv[3]) : 5;
            runtime(methods, passes, trials);
        } else if (command == "workload" && (argc == 3 || argc == 4)) {
            const int passes = argc == 4 ? positive_count(argv[3]) : 100;
            workload(methods, argv[2], passes);
        } else if (command == "--help" && argc == 2) {
            std::cout << usage << '\n';
        } else {
            throw std::invalid_argument(usage);
        }
    } catch (const std::exception& error) {
        std::cerr << "Benchmark error: " << error.what() << '\n';
        return 2;
    }
}
