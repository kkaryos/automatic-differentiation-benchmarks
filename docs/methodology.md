# Benchmark methodology

## Synthetic width derivative

For dimensionless coordinate $x$ and positive width $w$, the benchmark uses
$p(x,w)=w/(x^2+w^2)$. The quotient rule gives
$\partial p/\partial w=(x^2-w^2)/(x^2+w^2)^2$.
A width derivative isolates a sensitivity calculation on a smooth peak. There
is no calibration from width to material temperature.

The C++ grid consists of 257 equally spaced points from −2 to 2, inclusive,
at $w=1$. Tests cover widths 0.5, 1 and 2. Central differencing evaluates
$[p(x,w+h)-p(x,w-h)]/(2h)$, using $h=10^{-5}w$. The error decreases at
second order in $h$ while truncation dominates. Eventually subtraction of
nearly equal values amplifies floating-point error. The notebook sweeps
the step size to show this transition.

The accuracy CSV includes the reference, estimate and pointwise absolute
error. The Python CLI reports the root mean square error for each method.
Absolute errors remain defined at $x=\pm w$, where the derivative is zero.

## Forward and reverse mode

Forward mode propagates a unit tangent for the width through the computation.
Reverse mode evaluates the output and propagates adjoints from a unit output
seed back to the width. Every method computes a single scalar derivative at a
time. Forward/reverse results on a scalar problem cannot predict the cost
of large gradients, batched outputs or application-specific implementations.

## Runtime and memory

The runtime command performs one untimed grid pass per method. Each timed
trial evaluates the entire grid the requested number of times using a
monotonic clock. The elapsed time includes the derivative call, any per-call
tape or graph setup, and checksum accumulation. CSV output occurs after the
timer stops. The default is five trials of 100 passes each. Compare the
median and trial range with the same pass count, compiler, optimisation flags,
dependency versions, thread settings and machine. Avoid concurrent workloads
and report the actual configuration.

Measure memory with GNU Time in a fresh process for each method. The
`workload` command evaluates the same grid and reports a checksum. The
peak resident set size is a process high-water mark affected by library
loading, allocator behaviour and the runtime environment. It cannot isolate
tape storage. Repeat memory runs and report the spread, particularly when
comparing small workloads. Compilers, library versions and flags can change
both measurements.
