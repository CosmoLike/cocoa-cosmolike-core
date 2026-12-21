# FFTLog endpoint correction and its validation

The smoothing variance is an integral of the supplied dimensionless power,
$`\Delta^2(k) = k^3 P(k)/(2\pi^2)`$, against a window squared. FFTLog divides
this spectrum by $`k^b`$ and represents the result as periodic in $`\ln k`$.
Here $`b = 0.8`$. If an endpoint continuation has $`\Delta^2 = A k^s`$, the
weighted function grows towards high $`k`$ when $`s > b`$, or towards low $`k`$
when $`s < b`$. Its periodic image can contaminate radii well inside the
requested range. Extending a growing continuation further does not fix it.
Without the correction, the unbroken $`P \propto k^{-2}`$ stress test has a
9.72% nonlinear radius error and an 11.69% sigma8 error. These are analytic
stress tests, not measured errors of a DES forecast.

## Mathematical identity

For each problematic continuation, subtract $`A k^s`$ at every wavenumber,
transform the residual, and add $`A R^{-s} M_W(s)`$ to the variance. Here
$`M_W(s) = \int dx\, x^{s-1} W(x)^2`$ is the analytic Mellin integral of
the selected window. For the Gaussian window squared it is
$`\Gamma(s/2)/2`$. For the spherical top-hat window squared it is

```math
M_{\rm TH}(s)=
\frac{9\pi\,\Gamma(4-s)\Gamma(s/2)}
{2^{5-s}\Gamma^2((5-s)/2)\Gamma(4-s/2)}.
```

The top-hat expression requires $`0 < s < 4`$. The Gaussian expression
requires $`s > 0`$. These are convergence conditions of the analytic
counterterm. A nonpositive low-k exponent makes the original infinite
variance diverge; a top-hat high-k exponent at least four also diverges.
Those cases are refused rather than assigned a finite truncated answer.
The radial derivative of each added term is $`-s`$ times that term.

The input spectrum and its endpoint continuation remain the same. The
subtraction changes the numerical representation of their integral. Each
row owns two small endpoint descriptors; no new persistent cache exists.
The fixed-bias FFT kernels, retained plans and threading remain unchanged.
Outside an endpoint, the matching residual is zero by algebra. Evaluating
that zero by subtracting two large rounded exponentials manufactures false
power, so the C implementation avoids
that subtraction. Interior near-cancellation uses `expm1`.

A bias-matched high-$`k`$ tail is included in the correction. Leaving that
single spectrum on the zero-padded path gives a small mean offset but a
0.366% error in a spectral-slope derivative at step 0.00025. The corrected
path passes the unchanged 0.1% derivative bound at steps 0.001, 0.0005 and
0.00025. The shared threshold on endpoint slopes prevents roundoff from
selecting different treatments for an exactly matched spectrum.

## Checks and limits

The component tests cover five analytic slopes and curved spectra that
activate neither, either or both corrections. They check the derivative
step, compare one and four workers and exercise reset, copied inputs and
refusals of out-of-date state. The power-law and curved-spectrum accuracy bounds
remain 0.1%.

The independent low-tail quadrature must extend below $`k = 10^{-7}\,h`$/Mpc.
For $`\Delta^2 \propto \sqrt{k}`$, truncating there omits approximately
0.001 of variance. Its reference extends to $`10^{-16}\,h`$/Mpc. The low-tail
curved case has a z = 1 unit crossing near R = 0.005 Mpc/h. At the default
Gaussian-table resolution its radius error is 0.1088%; refining the existing
scale-factor and inverse tables reduces it. The test requires a decrease
by more than a factor of three and the original 0.1% bound after two nested
refinements. This is a recorded resolution requirement, not evidence that
default sampling suffices for every spectrum.

Use the [variance checks](VALIDATION.md) to test the corrected moments
and their dependence on sampling. Survey-level tests also need the full
data vector, derivatives and covariance of the project.
