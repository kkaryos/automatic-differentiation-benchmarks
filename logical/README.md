# Sigma1 method and neutron cross-sections

## What a cross-section represents

A microscopic neutron cross-section, conventionally written $\sigma(E)$, describes the probability of a specified interaction at neutron energy $E$. It has units of area, commonly barns. Evaluated nuclear-data files tabulate reaction-specific cross-sections, including capture, fission, and scattering. These energy-dependent data are inputs to transport and reactor calculations.

A tabulated cross-section is commonly represented by points joined with a specified interpolation rule. A narrow resonance can change rapidly with energy, so a small energy shift can change the cross-section sampled at a given incident energy.

## Why temperature changes the shape

At nonzero temperature, target nuclei move. A neutron with laboratory velocity $\mathbf v_n$ therefore encounters a range of relative velocities, $v_r=\lVert\mathbf v_n-\mathbf V_t\rVert$, where $\mathbf V_t$ is the target velocity. Under the free-gas approximation, thermal motion is averaged over a Maxwellian target-velocity distribution. This smears narrow energy resonances and makes them broader and less tall. The effect is called Doppler broadening.

The broadening depends on energy and target temperature. A temperature sensitivity such as $\partial \sigma(E,T)/\partial T$ quantifies the local rate of change at a fixed energy. Automatic differentiation can propagate that derivative through a numerical broadening calculation when its operations are compatible with the selected differentiation method.

## What the SIGMA1 method does

SIGMA1 is a kernel-broadening method for Doppler broadening cross-sections tabulated with linear-linear interpolation. Conceptually, the temperature-dependent value is an integral of the lower-temperature tabulated cross-section weighted by a thermal-motion kernel. The method evaluates this integral from the table segments and the broadening kernel.

The repository includes separate Sigma1 internship programs in [`src/sigma1/`](../src/sigma1/README.md), as well as independent AD demonstrations in [`examples/sigma1_ad/`](../examples/sigma1_ad/README.md) based on the public broadening integral. The new demonstrations use a generated synthetic resonance table and composite Gaussian quadrature. They are illustrative and omit production data-processing features. No nuclear-data inputs are included. Source inclusion does not establish independent numerical validation of the internship programs.

## Differentiation-library map

Four optional adapters exercise the synthetic benchmark. The supplied internship Sigma1 sources include one PyTorch C++ Autograd implementation. Separate, new public-equation examples apply all four libraries to the synthetic SIGMA1 integral; see the example guide for implementation and limitations.

| Library | Logo or wordmark | General differentiation approach |
| --- | --- | --- |
| [autodiff C++](https://github.com/autodiff/autodiff) | <img src="https://raw.githubusercontent.com/autodiff/autodiff/v1.1.2/art/autodiff-logo.svg" alt="autodiff C++ logo" height="42"> | Operator-overloaded active scalar types, including forward and reverse modes |
| [XAD](https://github.com/auto-differentiation/xad) | <img src="https://www.xcelerit.com/img/docs/xad-logo.svg" alt="XAD logo" height="42"> | Operator-overloaded active scalar types, forward tangents and reverse tape |
| [PyTorch C++ Autograd](https://pytorch.org/brand-guidelines/) | <img src="https://pytorch.org/assets/images/pytorch-logo.png" alt="PyTorch logo" height="42"> | Reverse-mode automatic differentiation through a recorded tensor computation graph |
| [Clad](https://github.com/vgvassilev/clad) | Clad | Clang plugin that generates derivatives from C++ source |

Clad is shown as a text wordmark because its upstream repository does not provide a logo image. PyTorch and its logo are trademarks of the Linux Foundation. Follow each library name for upstream documentation and licensing.

## Workflow diagrams

The SIGMA1 concept and the synthetic derivative benchmark share the idea of propagating a change through a function. Their inputs and physical meaning differ.

```mermaid
flowchart LR
    A["Tabulated lower-temperature cross-section σ(E)"] --> K["Thermal-motion broadening kernel"]
    T["Target temperature T"] --> K
    K --> I["Integrate over the tabulated energy segments"]
    I --> S["Broadened cross-section σ(E,T)"]
```

```mermaid
flowchart LR
    X["Synthetic coordinate x"] --> F["Analytic profile p(x,w)"]
    W["Synthetic width w"] --> F
    F --> V["Scalar output"]
    V --> D["Forward tangent or reverse adjoint"]
    D --> R["Compare with closed-form derivative"]
    R --> N["Accuracy, runtime and process-memory measurements"]
```

## References

1. D. E. Cullen and C. R. Weisbin, *Exact Doppler Broadening of Tabulated Cross Sections*, Nuclear Science and Engineering 60 (1976), 199–229. [Journal record](https://www.ans.org/pubs/journals/nse/article-26878/)
2. D. E. Cullen, *Program SIGMA1 (Version 77-1): Doppler Broaden Evaluated Cross Sections in the ENDF/B Format*, UCRL-50400, Volume 17, Part B (1977). [OSTI report](https://www.osti.gov/servlets/purl/7259021)
3. R. E. MacFarlane et al., *The NJOY Nuclear Data Processing System, Version 2012*, Los Alamos National Laboratory report LA-UR-12-27079. See the BROADR chapter for kernel broadening. [Report](https://t2.lanl.gov/nis/codes/NJOY12/NJOY2012.8.pdf)
4. T. Endo et al., *FRENDY: Nuclear data processing code*, JAEA-Data/Code 2022-009. [JAEA report](https://jopss.jaea.go.jp/pdfdata/JAEA-Data-Code-2022-009.pdf)

Consult the cited publications for assumptions, derivations and the algorithm’s scope. The summary above is background and is not an implementation guide.
