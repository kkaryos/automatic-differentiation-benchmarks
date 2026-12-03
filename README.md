# Automatic Differentiation Benchmarks

> This repository presents the independently developed and publicly shareable components of a Master's research internship conducted at CEA Saclay in 2024. The integration into TRIPOLI-5® and all associated proprietary source code, internal implementations, tests and data are not included and are not publicly available for security and confidentiality reasons. This repository is not an official distribution of TRIPOLI-5® or CEA software.

Temperature sensitivity helps quantify how changes in material temperature affect Doppler-broadened neutron cross-sections. The internship studied whether automatic differentiation (AD) could compute these derivatives accurately and at a practical computational cost.

This repository contains newly written synthetic benchmarks inspired by the internship’s evaluation methods. The workload is a dimensionless peak with a variable width and a closed-form derivative. It supports pointwise comparisons of forward mode, reverse mode and central finite differences using the same inputs. See [benchmark methodology](docs/methodology.md) for the analytical reference and measurement conditions.

## Build and test

The default C++ build needs CMake 3.20 or newer and a C++17 compiler. All AD dependencies are opt-in. Configure a separate build directory and use Release mode for performance measurements. The commands below assume a single-configuration generator on Linux or macOS.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The Python tools require Python 3.10 or newer. The development requirements include JupyterLab and pytest.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

Install just the analysis tools with `python -m pip install .`. The [GitHub Actions workflow](.github/workflows/ci.yml) builds and tests the baseline and executes the synthetic notebook.

## Differentiation backends

The repository contains a baseline synthetic benchmark, supplied tabulated-cross-section Sigma1 programs, and new independent AD examples for the published Sigma1 integral. The baseline uses a dimensionless analytic function; the AD examples use a generated synthetic resonance table. The supplied Sigma1 programs accept user-provided data and remain separate from both reproducible examples. Details and input formats are in [src/sigma1/README.md](src/sigma1/README.md).

| Backend | Methods | Build option | Installation |
| --- | --- | --- | --- |
| Finite difference | Central stencil | Default | Standard C++ library |
| autodiff C++ | Forward and reverse | `ADBENCH_AUTODIFF` | Install autodiff 1.1.2 with its CMake package. [Upstream source and MIT licence](https://github.com/autodiff/autodiff/tree/v1.1.2) |
| XAD | Forward and reverse | `ADBENCH_XAD` | Install XAD with the `XAD::xad` CMake target. Review the selected release's licensing terms before distributing linked builds. [Upstream installation and licence](https://github.com/auto-differentiation/xad) |
| PyTorch C++ Autograd | Reverse | `ADBENCH_PYTORCH` | Install CPU LibTorch and use a C++20 compiler compatible with its ABI. [Installation guide](https://docs.pytorch.org/cppdocs/installing.html), [licence and notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| Clad | Forward and reverse | `ADBENCH_CLAD` | Install the Clad plugin and headers with the matching upstream Clang compiler. [Installation guide](https://clad.readthedocs.io/en/latest/user/InstallationAndUsage.html), [upstream source and licence](https://github.com/vgvassilev/clad) |

### Library logos and Sigma1 workflow

| autodiff C++ | XAD | PyTorch C++ Autograd | Clad |
| --- | --- | --- | --- |
| [<img src="https://raw.githubusercontent.com/autodiff/autodiff/v1.1.2/art/autodiff-logo.svg" alt="autodiff C++ logo" height="42">](https://github.com/autodiff/autodiff) | [<img src="https://www.xcelerit.com/img/docs/xad-logo.svg" alt="XAD logo" height="42">](https://github.com/auto-differentiation/xad) | [<img src="https://pytorch.org/assets/images/pytorch-logo.png" alt="PyTorch logo" height="42">](https://pytorch.org/brand-guidelines/) | [Clad](https://github.com/vgvassilev/clad) |

Clad is shown as a text wordmark because its upstream repository does not provide a logo image. The library marks link to their upstream projects. PyTorch and its logo are trademarks of the Linux Foundation; this educational repository is not affiliated with or sponsored by the PyTorch Foundation.

```mermaid
flowchart LR
    DATA["Synthetic tabulated σ(E,0)"] --> KERNEL["SIGMA1 thermal broadening integral"]
    T["Temperature T"] --> KERNEL
    E["Incident energy E"] --> KERNEL
    KERNEL --> SIGMA["Broadened cross-section σ(E,T)"]
    SIGMA --> AD["autodiff C++: forward and reverse"]
    SIGMA --> X["XAD: forward and reverse"]
    SIGMA --> P["PyTorch C++ Autograd: reverse"]
    SIGMA --> C["Clad: forward and reverse"]
    AD --> CHECK["Compare with central finite differences"]
    X --> CHECK
    P --> CHECK
    C --> CHECK
    CHECK --> FIGURES["PNG and PDF graphs"]
```

For upstream library references, see the links in the [backend table](#differentiation-backends). The [scientific background](logical/README.md#references) lists primary references on SIGMA1 and Doppler broadening.

## Automatic differentiation, in brief

Automatic differentiation (AD) applies the chain rule to the sequence of arithmetic operations in a program. It computes the derivative of the implemented calculation up to floating-point rounding; it does not perturb the input as finite differences do, and it does not require a separate symbolic formula for the whole program.

Here, the active input is temperature $T$. Incident energy $E$, the synthetic tabulated cross-section and the quadrature nodes are held fixed while the temperature derivative is propagated through the broadening calculation.

| Mode | How the derivative moves | Implementations in the Sigma1 demo |
| --- | --- | --- |
| Forward | Seed $dT/dT=1$, then carry a tangent alongside each value toward the result. | autodiff C++ `dual`, XAD `fwd<double>`, Clad `differentiate` |
| Reverse | Evaluate the result, seed its adjoint with 1, then propagate sensitivities back to $T$. | autodiff C++ `var`, XAD `adj<double>`, PyTorch Autograd, Clad `gradient` |
| Central finite difference | Evaluate at $T+h$ and $T-h$, then divide their difference by $2h$. This is an approximation that depends on the step $h$. | Reference comparison |

```mermaid
flowchart LR
    subgraph FORWARD["Forward mode: tangent moves with the calculation"]
        T1["T, dT/dT = 1"] --> A1["α(T)"] --> K1["Thermal-kernel terms"] --> Q1["Quadrature sum"] --> S1["σ(E,T), dσ/dT"]
    end
    subgraph REVERSE["Reverse mode: adjoint moves back to the input"]
        T2["T"] <-- A2["α sensitivity"] <-- K2["Kernel sensitivities"] <-- Q2["Integral sensitivity"] <-- S2["σ(E,T), adjoint = 1"]
    end
```

The comparison plots later in this README put AD derivatives beside central finite differences on the same deterministic input. Their agreement checks these examples against a numerical approximation; it is not a proof of production-level accuracy.

## Neutron cross-sections and the SIGMA1 algorithm

A microscopic neutron cross-section $\sigma(E)$ is an energy-dependent measure of the probability of a particular interaction, such as scattering, capture or fission. It has units of area; nuclear data commonly use barns, where 1 barn is $10^{-28}\,\mathrm{m}^2$. Resonances create narrow peaks in a cross-section table. When target nuclei move thermally, the neutron-target relative energy varies, smearing these peaks. Doppler broadening describes this temperature-dependent change in shape.

The SIGMA1 method evaluates a broadened cross-section by integrating a lower-temperature tabulation against a free-atom thermal kernel. In the formulation used by these examples,

$$
\sigma(E,T)=\frac{\sqrt{\alpha}}{2\sqrt{\pi}E}
\int_{E_{\min}}^{E_{\max}}\sqrt{E_r}\,\sigma(E_r,0)
\left[
e^{-\alpha(\sqrt{E}-\sqrt{E_r})^2}
-e^{-\alpha(\sqrt{E}+\sqrt{E_r})^2}
\right]dE_r,
\qquad \alpha=\frac{A}{k_B T},
$$

Here $E$ is the incident neutron energy, $E_r$ is an energy in the input table, $T$ is target temperature, $A=M/m_n$ is the target-to-neutron mass ratio, and $k_B$ is Boltzmann's constant. The kernel weights contributions around the incident energy according to the target thermal motion.

The public teaching example implements this calculation in five steps: read a generated synthetic table; linearly interpolate the tabulated cross-section within each interval; apply composite 8-point Gauss–Legendre quadrature to the integral over that table's finite range; evaluate $\sigma(E,T)$; and differentiate that discretized result with each selected AD library. The included example uses energies in eV, temperature in kelvin, cross-sections in barns and $A=238$.

```mermaid
flowchart LR
    TABLE["Synthetic table: energy and σ(Eᵣ,0)"] --> INTERP["Linear interpolation"]
    INTERP --> SIGMA0["σ(Eᵣ,0) at quadrature nodes"]
    E["Incident energy E"] --> KERNEL["Thermal kernel"]
    T["Temperature T"] --> ALPHA["α = A / (k_B T)"] --> KERNEL
    SIGMA0 --> WEIGHT["Kernel-weighted integrand"]
    KERNEL --> WEIGHT
    WEIGHT --> QUAD["8-point Gauss–Legendre sum over table intervals"]
    QUAD --> BROADENED["Broadened cross-section σ(E,T)"]
    BROADENED --> DERIVATIVE["AD computes dσ/dT"]
```

This example intentionally uses a finite synthetic table and fixed quadrature. It omits production SIGMA1 features such as integration-window selection, tail handling, thresholds and nuclear-data processing rules. The published formulation is described in [Cullen's 1977 SIGMA1 report](https://www.osti.gov/servlets/purl/7259021); the [example guide](examples/sigma1_ad/README.md) documents the precise numerical choices and limitations.

For a CMake package, pass its installation prefix or package directory during configuration. For example, with `AUTODIFF_PREFIX` set to an installed autodiff prefix:

```sh
cmake -S . -B build-autodiff -DCMAKE_BUILD_TYPE=Release \
  -DADBENCH_AUTODIFF=ON -DCMAKE_PREFIX_PATH="$AUTODIFF_PREFIX"
cmake --build build-autodiff --parallel
ctest --test-dir build-autodiff --output-on-failure
```

Use the equivalent option and prefix for XAD or LibTorch. For Clad, configure a fresh build directory with `CMAKE_CXX_COMPILER` pointing to the matching `clang++`. If CMake cannot discover the installation, set `CLAD_INCLUDE_DIR` to the directory containing the `clad/` header tree and `CLAD_PLUGIN` to the installed plugin file.

The baseline, autodiff C++, XAD, CPU LibTorch and Clad builds were validated locally. Tested versions and scope are listed in the [Sigma1 example guide](examples/sigma1_ad/README.md); the checks use synthetic inputs and do not validate production nuclear-data results.

## Run benchmarks and make figures

```sh
mkdir -p results
build/bench_fd accuracy > results/fd-accuracy.csv
build/bench_fd runtime 100 5 > results/fd-runtime.csv

adbench-plot accuracy results/fd-accuracy.csv --output results/accuracy
adbench-plot runtime results/fd-runtime.csv --output results/runtime
```

Each plot is saved as PNG and PDF. For an AD comparison, run the same subcommands on `bench_autodiff`, `bench_xad`, `bench_pytorch` or `bench_clad` from its build directory, then pass the additional CSV files to `adbench-plot`. Use `methods` to list the method names offered by an executable.

On Linux, use GNU Time to measure process-level peak resident memory in KiB. Run one fresh process per method and use the same pass count:

```sh
/usr/bin/time -f 'peak_rss_kib=%M' -o results/fd-memory.txt \
  build/bench_fd workload finite_difference 100
```

## Sigma1 source programs

The optional Sigma1 programs are organized separately from the synthetic benchmark. They accept input paths and runtime parameters, write CSV results, and contain no bundled nuclear-data inputs. The native binary table format and individual command syntaxes are documented in [src/sigma1/README.md](src/sigma1/README.md).

Build the three non-PyTorch supplied programs with `-DADBENCH_SIGMA1_CXX=ON`. Build the supplied PyTorch program with `-DADBENCH_SIGMA1_PYTORCH=ON` and an installed LibTorch prefix. The independent public-equation PyTorch example has its own `-DADBENCH_SIGMA1_DEMO_PYTORCH=ON` option, like the autodiff C++, XAD and Clad examples. The supplied Sigma1 programs have not been independently validated against reference nuclear-data results.

## Independent AD examples for SIGMA1

New illustrative implementations apply autodiff C++, XAD, PyTorch C++ Autograd and Clad to the published SIGMA1 broadening integral using a generated synthetic resonance table. They are separate from the internship source programs and are not production nuclear-data processing code. See [the example guide](examples/sigma1_ad/README.md) for formulas, build options and limits.

![Synthetic cross-section and Doppler-broadened examples](docs/figures/sigma1-ad/sigma1_broadening.png)
[PDF version](docs/figures/sigma1-ad/sigma1_broadening.pdf)

![AD temperature derivatives compared with finite differences](docs/figures/sigma1-ad/sigma1_temperature_sensitivity.png)
[PDF version](docs/figures/sigma1-ad/sigma1_temperature_sensitivity.pdf)

![Absolute differences between AD and finite-difference derivatives](docs/figures/sigma1-ad/sigma1_derivative_difference.png)
[PDF version](docs/figures/sigma1-ad/sigma1_derivative_difference.pdf)

## Notebook and repository layout

Open [Width sensitivity and finite-difference accuracy](notebooks/differentiation_accuracy.ipynb) with `jupyter lab`. The notebook generates its inputs locally, plots the reference derivative and explores truncation and rounding errors as the finite-difference step changes.

| Path | Contents |
| --- | --- |
| `include/`, `src/` | Synthetic derivative model, finite differences, optional AD adapters and Sigma1 source programs |
| `examples/sigma1_ad/` | Independent autodiff C++, XAD, PyTorch and Clad examples for the published SIGMA1 integral |
| `benchmarks/` | Accuracy, runtime and memory workload commands |
| `python/`, `notebooks/` | CSV analysis, plotting and a finite-difference step-size study |
| `tests/` | C++ analytical checks and Python numerical and CSV tests |
| `data/`, `docs/`, `logical/` | Synthetic-input guidance, benchmark methodology, generated graphs, scientific background and diagrams |

## Sigma1, cross-sections and libraries

The default benchmark uses a dimensionless synthetic peak; the independent SIGMA1 examples use a generated resonance table and differentiate the published broadening integral. They are illustrative numerical examples, not production nuclear-data processing. The supplied Sigma1 source programs form a separate track and have not been independently validated against reference nuclear-data results.

The autodiff C++, XAD, PyTorch C++ Autograd and Clad adapters are demonstrated on both the synthetic benchmark and, in the independent examples, the SIGMA1 integral. A separate [Sigma1 implementation track](src/sigma1/README.md) contains the provided tabulated-cross-section C++ programs, including a PyTorch Autograd example. See the [scientific background, library logos, diagrams and references](logical/README.md).

## Internship document excerpts

Selected background pages from the internship report and presentation are included in [docs/internship-excerpts/](docs/internship-excerpts/README.md). These are not complete copies of the source documents. Library-specific integration details and original comparison, runtime and memory results are omitted from the excerpts.

## Reproducibility and scope

The deterministic grid is generated at run time, so no download or random seed is needed. The C++ benchmark uses double precision and scalar evaluations. The timing includes derivative setup for each call. The memory measurement includes the process and its libraries. Compare results collected under the same compiler, build flags, dependency versions and hardware. The synthetic workload does not establish performance or numerical accuracy for neutron transport. Sigma1 source programs accept user-provided tables, which are excluded from this repository. Their numerical results have not been independently validated here. All benchmark results produced here are new measurements.

Publication and any project licence require explicit intellectual-property and redistribution clearance. Third-party dependencies retain their respective licences.

## Author and acknowledgements

**Kyriakos Karyos** · CEA Saclay, DES/DM2S/SERMA/LTSD · Academic year 2023–2024

Master's internship, *Testing the Computation of the Doppler Effect on Cross Sections Using an Automatic Differentiation Method*. Thanks to supervisors Alexis Jinaphanh and Davide Mancusi for their guidance.
