# Sigma1 internship implementations

This folder contains the four `.cxx` implementations supplied for the internship. They include the tabulated SIGMA1 broadening calculation, analytic sensitivity calculations, and one PyTorch C++ Autograd implementation. The SIGMA1 path does not contain separate autodiff C++, XAD, or Clad implementations; those adapters in this repository exercise a synthetic analytic function. Program entry points accept input and output paths, validate table dimensions and values, and avoid machine-specific paths. The original nuclear-data files and generated results are not included. The calculations have not been independently validated against reference nuclear-data results.

## Scientific context

Neutron cross-sections vary with incident energy and have resonance peaks. At nonzero material temperature, target nuclei move according to a thermal velocity distribution. Their motion changes the relative neutron–nucleus energy, which broadens resonance features in the cross-section. SIGMA1 computes a broadened cross-section from tabulated values at a lower temperature, commonly 0 K. It assumes an isotropic Maxwell-Gas model and linear interpolation between table points. A change of variables reduces the Doppler integral to Gaussian-weighted integrals, whose moments can be evaluated using error functions. The code truncates the integration window around the transformed incident energy.

Temperature sensitivity follows from the chain rule through the transformed energy variable. `temperature_sensitivity.cxx` evaluates an analytic derivative and compares it with a central finite difference. `pytorch_autograd.cxx` differentiates the tabulated broadening calculation with PyTorch Autograd. Cross-sections are energy-dependent interaction probabilities, so their temperature derivatives describe the local response of the broadened data to a temperature change. These programs do not calculate a reactor-wide Doppler reactivity coefficient.

## Programs

| Source | Purpose | Input | Output |
| --- | --- | --- | --- |
| `table_broadening.cxx` | Evaluate the tabulated SIGMA1 broadening formula over all energy points | Binary table, temperature | CSV energy and broadened cross-section |
| `temperature_sensitivity.cxx` | Compute the analytic temperature sensitivity and compare it with a central temperature difference | Binary table, temperature | CSV with broadened value and both derivative estimates |
| `analytic_transformed_energy_derivative.cxx` | Compute the analytic derivative with respect to the transformed energy parameter | Two plain numeric columns, energy and cross-section, plus temperature | CSV derivative |
| `pytorch_autograd.cxx` | Differentiate the broadening calculation with PyTorch C++ Autograd at one table index | Binary table and energy index | One CSV record with value and temperature derivative |

The built executable names and argument forms are:

```text
sigma1_table_broadening INPUT.bin TEMPERATURE_K OUTPUT.csv
sigma1_temperature_sensitivity INPUT.bin TEMPERATURE_K OUTPUT_PREFIX
sigma1_analytic_transformed_energy_derivative ENERGY.txt CROSS_SECTION.txt TEMPERATURE_K OUTPUT.csv
sigma1_pytorch_autograd INPUT.bin ENERGY_INDEX
```

The sensitivity program writes `OUTPUT_PREFIX.csv`. The PyTorch program currently evaluates at 100 K and reports one row at the requested zero-based index.

The binary table format is a native-endian `size_t` point count followed by that many `double` energies and that many `double` cross-sections. Its representation depends on the platform ABI. Plain-text energy inputs for the transformed-energy derivative use the same units as the binary table. Each file contains one number per line. Energies must be finite, positive and strictly increasing. Paired energy and cross-section arrays must have equal lengths. The original data files are not included.

## Build

These programs are excluded from the default build. Enable the three standard C++ programs with:

```sh
cmake -S . -B build-sigma1 -DCMAKE_BUILD_TYPE=Release -DADBENCH_SIGMA1_CXX=ON
cmake --build build-sigma1 --parallel
```

The PyTorch program requires CPU LibTorch and its compatible C++ toolchain:

```sh
cmake -S . -B build-sigma1-torch -DCMAKE_BUILD_TYPE=Release \
  -DADBENCH_SIGMA1_PYTORCH=ON -DCMAKE_PREFIX_PATH="$LIBTORCH_PREFIX"
cmake --build build-sigma1-torch --parallel
```

Each executable prints its argument syntax when called without the required arguments. Results depend on input tables and compiler and library versions. The existing synthetic benchmark remains the reproducible, data-free default. The supplied Sigma1 programs require domain validation before research results are interpreted.
