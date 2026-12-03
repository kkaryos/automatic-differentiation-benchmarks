# Automatic differentiation examples for the SIGMA1 integral

These are new, self-contained teaching examples of differentiating the published free-atom Doppler-broadening integral. They were written from the public mathematical formulation cited below. They do not reuse, adapt, or reconstruct code from the internship sources or any transport code.

## Numerical model

The examples evaluate

\[
\sigma(E,T)=\frac{\sqrt{\alpha}}{2\sqrt{\pi}E}
\int_{E_{\min}}^{E_{\max}}\sqrt{E_r}\,\sigma(E_r,0)
\left[e^{-\alpha(\sqrt E-\sqrt{E_r})^2}
-e^{-\alpha(\sqrt E+\sqrt{E_r})^2}\right]dE_r,
\qquad \alpha=\frac{M/m}{k_B T}.
\]

The input table uses linear interpolation in energy. The integral is evaluated with composite 8-point Gauss–Legendre quadrature over the table's finite energy range. The example uses a deterministic synthetic resonance curve, a heavy-target mass ratio of 238, energies in eV, cross-sections in barns and temperature in kelvin.

This quadrature example demonstrates AD through the SIGMA1 Doppler kernel. It omits production SIGMA1's integration-window truncation, tail and threshold handling, error control and nuclear-data processing rules. It is not a production nuclear-data implementation and its synthetic results are not internship measurements.

## Library implementations

| Source | Library | Modes demonstrated |
| --- | --- | --- |
| `autodiff.cpp` | autodiff C++ | Forward `dual` and reverse `var` |
| `xad.cpp` | XAD | Forward `fwd<double>` and adjoint `adj<double>` |
| `pytorch.cpp` | PyTorch C++ Autograd | Reverse mode |
| `clad.cpp` | Clad | Forward `differentiate` and reverse `gradient` |

All programs write the same CSV schema so the derivative curves can be compared with the same central finite-difference reference. They all evaluate the same scalar temperature derivative at 600 K for incident energies from 976 to 1024 eV.

```mermaid
flowchart LR
    DATA["Synthetic tabulated cross-section σ(E,0)"] --> INTERP["Linear interpolation on table segments"]
    INTERP --> QUAD["Composite 8-point Gauss–Legendre quadrature"]
    TEMP["Temperature T"] --> KERNEL["SIGMA1 thermal kernel"]
    ENERGY["Incident energy E"] --> KERNEL
    QUAD --> KERNEL
    KERNEL --> SIGMA["Broadened cross-section σ(E,T)"]
    SIGMA --> DUAL["autodiff C++ and XAD: forward and reverse"]
    SIGMA --> TORCH["PyTorch C++ Autograd: reverse"]
    SIGMA --> CLAD["Clad: differentiate each fixed quadrature contribution"]
    DUAL --> CHECK["Compare with central finite differences"]
    TORCH --> CHECK
    CLAD --> CHECK
    CHECK --> FIGURES["PNG and PDF graphs"]
```

The Clad example asks the library to differentiate one scalar quadrature contribution, then sums those derivatives over the fixed quadrature nodes. Differentiation distributes over this finite sum, so this produces the derivative of the same discretized integral without asking Clad to analyze the full pointer-based loop.

## Build and run

Install the selected library using its upstream instructions. Configure a separate build directory with one or more options enabled:

```sh
cmake -S . -B build-sigma1-ad -DCMAKE_BUILD_TYPE=Release \
  -DADBENCH_SIGMA1_DEMO_AUTODIFF=ON \
  -DADBENCH_SIGMA1_DEMO_XAD=ON \
  -DADBENCH_SIGMA1_DEMO_PYTORCH=ON \
  -DADBENCH_SIGMA1_DEMO_CLAD=ON
cmake --build build-sigma1-ad --parallel
```

Each demo has an independent option, so only the desired backend library needs to be installed. The autodiff C++ and XAD options use their respective CMake packages. Clad requires its matching upstream Clang compiler, headers and plugin. See the main README for dependency documentation and licensing links.

Generate the synthetic input and run each example:

```sh
mkdir -p results/sigma1-ad
python examples/sigma1_ad/synthetic_table.py results/sigma1-ad/synthetic.csv
build-sigma1-ad/sigma1_demo_autodiff results/sigma1-ad/synthetic.csv results/sigma1-ad/autodiff.csv
build-sigma1-ad/sigma1_demo_xad results/sigma1-ad/synthetic.csv results/sigma1-ad/xad.csv
build-sigma1-ad/sigma1_demo_pytorch results/sigma1-ad/synthetic.csv results/sigma1-ad/pytorch.csv
build-sigma1-ad/sigma1_demo_clad results/sigma1-ad/synthetic.csv results/sigma1-ad/clad.csv
python examples/sigma1_ad/plot_results.py \
  --results-dir results/sigma1-ad --output-dir docs/figures/sigma1-ad
```

The plotting script saves PNG and PDF figures and a JSON summary. Its derivative-difference plot compares AD values with a central difference using `h = 0.1 K`; this comparison is not an independent accuracy certification.

## Local verification

The four examples were built in Release mode and run on the synthetic table. The tested toolchains were GCC 15.2 with autodiff C++ 1.1.2, XAD 2.2.0 and CPU LibTorch 2.9.1, plus Clang 21.1.8 with Clad 2.1. CTest passed for the baseline, the autodiff C++/XAD/PyTorch adapters and Clad in their respective builds. These checks cover the examples and synthetic inputs only; they do not validate production nuclear-data processing.

## Included figures

The committed figures are generated from the synthetic input and example program outputs:

![Synthetic cross-section before and after Doppler broadening](../../docs/figures/sigma1-ad/sigma1_broadening.png)
[PDF version](../../docs/figures/sigma1-ad/sigma1_broadening.pdf)

![Temperature derivative from the AD libraries and finite differences](../../docs/figures/sigma1-ad/sigma1_temperature_sensitivity.png)
[PDF version](../../docs/figures/sigma1-ad/sigma1_temperature_sensitivity.pdf)

![Absolute differences between AD and finite-difference derivatives](../../docs/figures/sigma1-ad/sigma1_derivative_difference.png)
[PDF version](../../docs/figures/sigma1-ad/sigma1_derivative_difference.pdf)

## References

- D. E. Cullen and C. R. Weisbin, “Exact Doppler Broadening of Tabulated Cross Sections,” *Nuclear Science and Engineering* 60 (1976), 199–229. [Journal record](https://www.ans.org/pubs/journals/nse/article-26878/).
- D. E. Cullen, *Program SIGMA1 (Version 77-1): Doppler Broaden Evaluated Cross Sections in the ENDF/B Format*, UCRL-50400, Volume 17, Part B (1977). [Public OSTI report](https://www.osti.gov/servlets/purl/7259021).
