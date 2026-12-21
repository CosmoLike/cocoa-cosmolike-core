# BiHalofit theory block

# Table of contents

1. [Acknowledgements and origin](#acknowledgements)
2. [What the fit receives and computes](#fit)
3. [Uniform triangle coordinates and the C reader](#coordinates)
4. [Producer and ownership](#producer)
5. [Refinement controls](#refinement)
6. [Cobaya Theory adapter](#cobaya-adapter)
7. [Validation and physical limits](#validation)
8. [Shared variance inputs](#shared-variance)

For gravity-only predictions, use this block with CAMB. For BACCO feedback,
keep this block and add `bacco_bispectrum`: BiHalofit supplies the absolute
gravity-only matter bispectrum $`B^D`$, while BACCO supplies the ratios
$`R_B`$ and $`R_P`$. The response
alone cannot replace the absolute bispectrum. See the
[BACCO theory guide](../bacco_bispectrum/README.md#cobaya).

BiHalofit is one producer for the supplied-bispectrum interface. Its fit
and calibration belong to this theory component; they are not requirements
on an alternative matter-bispectrum model.

The [bihalofit.py](bihalofit.py) module adapts the fit to Cobaya;
[variance.py](variance.py) supplies the optional shared variance engine.
The theory block supplies the positive, full dark-matter-only bispectrum.
Python computes the fit coefficients and interpolates the linear power.
[The OpenMP kernel](bihalofit_table.c) fills the ordered triangle table.
CosmoLike consumes the table for projection, intrinsic alignment, aperture
integration and covariance. Configurations without explicit
axes use the Cobaya adapter's default uniform sampling (see
[Cobaya Theory adapter](#cobaya-adapter)), with the background z endpoint
belonging to their own project.

The provider owns the background and matter prescription. It supplies the
matter-density fraction `omega_m_z` from the same cosmology as $`P`$, $`B`$,
growth and distances. The C model requires $`B`$ and this fraction; missing
inputs are
errors. Tree-level F2 and power calculations remain in C because the tidal
alignment and tidal torquing intrinsic-alignment model (TATT) needs them.
One-/three-halo fit diagnostics are available from Python BiHalofit,
not from a full-B native projection model.

The required table introduces a separate interpolation error and preparation
cost. The regression tests compare the Python equation with stored C outputs
pinned by SHA-256, and test C projection/state behavior with explicitly
supplied tables. See [Validation and physical limits](#validation).

## Acknowledgements and origin <a name="acknowledgements"></a>

**We thank Sunao Sugiyama for fastnc, including its TATT branch, and Rafael
Gomes for 3pcf_integrator, the DES Y6 pipeline, and the analyses that motivate
this joint two/three-point implementation. Their original work and code are
the basis for this port.**

- [Sunao Sugiyama's fastnc TATT branch](https://github.com/git-sunao/fastnc/tree/tatt),
  with comparison revision `7b2336ce37a909bed51f07f32a2a4f096e71b6ce`.
- [Rafael Gomes's 3pcf_integrator](https://github.com/rchgomes/3pcf_integrator)
  and [DES Y6 pipeline](https://github.com/rchgomes/desy6-3pcf).
- The [methods analysis](https://arxiv.org/abs/2503.03964) and
  [subsequent analysis](https://arxiv.org/abs/2601.09133) motivate the
  observable and inference work. The BiHalofit fitting formula itself is
  from [Takahashi et al., *Fitting the nonlinear matter bispectrum by the
  Halofit approach*](https://arxiv.org/abs/1911.07886).

The Python module includes Sunao's MIT notice. The equation comparison pins
the `physics_3pcf.c` revision it compares against by SHA-256,
`af3c533d7a85ddf493ab5840823134206fcd154ac2d5cd648875185de41ac351`.
That identifies the implementation whose numerical conventions were
ported; it is not a replacement for citing the fit or the original codes.

## What the fit receives and computes <a name="fit"></a>

The inputs are the linear power spectrum at redshift zero, a growth factor,
the primordial spectral index, the present-day fluctuation amplitude and
the matter-density fraction as a function of redshift. All are supplied
explicitly. Table 1 lists the units.

**Table 1.** Units and conventions of the fit inputs and the returned
bispectrum.

| Quantity | Convention |
| --- | --- |
| `k` | $`h/\mathrm{Mpc}`$ |
| `p_linear0` | $`(\mathrm{Mpc}/h)^3`$ |
| `growth` | dimensionless $`D(z)`$, with $`D(0)=1`$ |
| `omega_m_z` | dimensionless $`\rho_m(z)/\rho_{\mathrm{crit}}(z)`$ |
| returned $`B`$ | $`(\mathrm{Mpc}/h)^6`$ |

The fit begins with the dimensionless spectrum

```math
\Delta^2(k,z)=\frac{k^3 P_{\mathrm{L}}(k,0)D(z)^2}{2\pi^2}.
```

It finds a nonlinear radius $`R_\sigma(z)`$ from

```math
\sigma_G^2(R,z)=\int d\ln k\,\Delta^2(k,z)e^{-k^2R^2}=1.
```

At this radius, the logarithmic slope of the variance gives an effective
spectral slope. The fitted coefficients depend on that slope, the
redshift-dependent top-hat fluctuation amplitude and, for one coefficient,
$`\Omega_m(z)`$. The final result is the sum of the fit's one-halo and
three-halo pieces. These names describe the terms in the fitting formula;
they do not imply that the implementation performs a separate halo-mass
integral for each queried triangle.

The producer uses the same input-grid convention as the Cocoa likelihoods:
`log10k = np.linspace(...)`, followed by `k = 10.0**log10k`, and redshift
segments constructed with `np.linspace`. Production power and growth
preparation uses a natural cubic within each uniform segment, followed by
dense linear interpolation with arithmetic cell indices. Refinement keeps
every segment endpoint, including a join between fine low-redshift sampling
and coarser high-redshift sampling. Each join needs a coarse-grid refinement
check because natural end conditions need not match the physical curvature.
The explicit `source_readers=True` comparison retains fastnc's original
not-a-knot spline end condition. Python and C must select the same
convention when
comparing their fitted equations; changing a dense sampling factor cannot
remove a discrepancy between different cubic boundary conditions.

The normalization convention of the ported C implementation is deliberately
retained. First, a top-hat integral
over $`10^{-3}\leq k\leq100\ h/\mathrm{Mpc}`$ rescales the input power to the
supplied `sigma8`. The later fit variances use a lower limit of
$`10^{-4}\ h/\mathrm{Mpc}`$. The Gaussian variance includes the same analytic
power-law tail beyond $`100\ h/\mathrm{Mpc}`$ as C. Its incomplete-gamma
integral is evaluated for positive, zero and negative shape parameters.
There is no adaptive integration in the production producer: the numerical
rules use explicit uniform logarithmic nodes and Simpson integration, with
the same even-node closing correction as C.

A special-function check found that naive downward recurrence loses
precision when its gamma shape approaches zero: a subtraction of nearly
equal numbers is divided by that small shape.
The corrected evaluation removes that cancellation analytically for
absolute shape below 0.001. It uses a convergent series when the
dimensionless lower bound is at most one, and a continued fraction above
one. Negative shapes with larger lower bounds also use that fraction to
avoid a second recurrence cancellation. These are evaluations of the same
integral, with explicit iteration limits; the physical Simpson grids and
root tolerance are unchanged.

The special-function tests (`tests/data_vector/test_bihalofit_python.py` in the des_3pcf project)
compare with 80-digit mpmath values at 13 shapes on both sides of zero,
including the 0.001 branch boundary and a negative-integer recurrence
crossing, with 12 lower bounds from $`10^{-300}`$ to 1000. The test requires
relative agreement within $`2\times10^{-12}`$ wherever mpmath gives a
positive value, and exact underflow to zero otherwise. A separate check
integrates six more shapes directly with SciPy quadrature. mpmath is a
validation dependency already present in Cocoa, and does not enter the
production calculation.

These conventions matter for an implementation comparison. Removing the
power renormalization, changing the integration bounds or supplying a
different density history can change a prediction even if the equation
port is correct. The producer records its normalization factor so a user
can inspect it. A fit that trusts the raw power normalization would be a
separate, tested change.

### Why squeezed triangles need the power difference directly

Let $s\leq k\leq l$ be the three physical wavenumbers, $u=s/k$ and
$v=(l-k)/s$. In the three-halo term the two short–long contributions
from the gravitational kernel contain the product

$$
\frac{(l-k)(l+k)}{4s^2}\,[P_{\rm eff}(k)-P_{\rm eff}(l)].
$$

The prefactor approaches $v/(2u)$. At $\ln u=-24$ it can exceed
$10^{10}$. Rounding each effective power before subtracting them
can therefore spoil several digits in the bispectrum.

For $u<0.01$ the code factors the difference analytically. Write
$q_1=k R_{\rm nl}$, $q_2=l R_{\rm nl}$, $P_i=P_{\rm lin}(k_i,0)$,
and let $D$ denote the common linear growth factor. The fit in Eq. B6
can be written as

$$
P_{\rm eff}(k_i)=D^2 A_i P_i+C_i,\qquad
A_i=\frac{1+f q_i^2}{H_i},\qquad H_i=1+g q_i+h q_i^2.
$$

Here $H_i$ is a polynomial in the fit. The linear contribution uses

$$
A_1P_1-A_2P_2=A_1(P_1-P_2)+P_2(A_1-A_2),\qquad
A_1-A_2=\frac{(k-l)R_{\rm nl}
  [(f-h)(q_1+q_2)-g+fg q_1 q_2]}{H_1H_2}.
$$

Compute the small physical side gap before multiplication by the radius.
The factor $D^2$ multiplies this entire difference. For the additive
correction use

$$
C_i=\frac{S_i}{T_i},\qquad
S_i=\frac{(p q_i)^3}{1+(p q_i)^3},\qquad
T_i=m q_i^\mu+n q_i^\nu.
$$

Define $x=(l-k)/k$, $I_\alpha=(1+x)^\alpha-1$ and
$\delta_X=(X_2-X_1)/X_1$. The result is

$$
\begin{aligned}
\delta_S&=\frac{x(3+3x+x^2)}{1+(p q_2)^3},\\
\delta_T&=\frac{m q_1^\mu I_\mu+n q_1^\nu I_\nu}{T_1},\\
C_1-C_2&=C_1\frac{\delta_T-\delta_S}{1+\delta_T}.
\end{aligned}
$$

Python evaluates each increment with `expm1(alpha * log1p(x))`.
C uses a ninth-degree binomial expansion within an exponent-dependent
remainder bound and falls back to the same elementary functions outside
that range. The increment vanishes at $l=k$. Only the amplified term
needs this factorization. The triangle nodes, fitted coefficients,
one-halo model and projection settings stay fixed.

The high-precision test evaluates the cyclic sum directly at 70 decimal
digits from the supplied binary64 powers and wavenumbers. It isolates
arithmetic in the fit. Interpolation and input-table accuracy require
their own convergence checks.

## Uniform triangle coordinates and the C reader <a name="coordinates"></a>

Sort the three wavenumber magnitudes as $`a\leq b\leq c`$. The stored
coordinates are

```math
z,\qquad \ln r=\ln b,\qquad \ln u=\ln(a/b),\qquad v=(c-b)/a.
```

In the native kernel the same ordered sides are called short $`s=a`$,
middle $`k=b`$ and long $`l=c`$.
The triangle inequality makes $`0\leq v\leq1`$, and $`u\leq1`$. At $`v=0`$
the two longer sides coincide; at $`v=1`$ the triangle is flattened. The
native key `logk` denotes $`\ln r`$, the middle side. This spelling matches
the existing feedback-table interface. The shortest side can be much
smaller than the middle side, so `logu` is logarithmic. Every axis must have
at least four finite, increasing, uniformly spaced nodes in its stored
coordinate.

The stored buffer `log_bispectrum` is the one-dimensional C-order ravel of
the $`[n_z, n_k, n_u, n_v]`$ grid: a flat array of length
$`n_z n_k n_u n_v`$, with `v` varying fastest (`model.py`). A positive full
$`B`$ is required to take its logarithm. A signed
diagnostic piece cannot be substituted for the full table or clipped to
make the logarithm possible. The supplied C route retains the power-derived
tree diagnostic and explicitly refuses the unavailable one-halo/three-halo
diagnostics. The Python equation object can still evaluate all four pieces
for reference checks.

Preparation uses cubic interpolation to construct the dense uniform C
table. Repeated C reads use an arithmetic cell index and linear weights;
they need no binary search or mutable interpolation accelerator. Python's
power/background readers use the same cubic-preparation/uniform-linear-read
strategy in production mode. `source_readers=True` is an explicit comparison
mode that retains the upstream cubic conventions. It is not the default.

The default table policy refuses a query outside its domain. The standalone
producer also accepts `domain="clamp"`, which holds boundary values. Clamping
changes the prediction and requires its own accuracy study; it must not be
used to conceal missing table coverage. The project configuration exposes
the refusing policy. The chosen domain must cover all triangles reached by
the mean and covariance, including squeezed triangles and the lowest
line-of-sight distance used in a projection.

## Producer and ownership <a name="producer"></a>

The reusable implementation is
[model.py](model.py). `BiHalofit` evaluates the
equation, `BiHalofitProducer` prepares a uniform table, and
the result is an ordinary dictionary of arrays, background and metadata. A minimal preparation is:

```python
from theory.bihalofit.model import BiHalofitProducer

producer = BiHalofitProducer(
    z=baseline_z,
    logk=baseline_logk,
    logu=baseline_logu,
    v=baseline_v,
    boost=2,
    domain="error",
    use_native_table=True,
)
baseline = producer.prepare(
    tables=physical_tables,
    fit_nz=33,
    table_boost=8,
)
```

`physical_tables` contains `k`, `p_linear0`, `z`, `growth`, `omega_m_z`,
`ns` and `sigma8`. An optional `omega_m_redshift` gives the coordinate axis
of the density-fraction samples when it differs from `z`. For equal axes,
the returned background preserves the supplied `omega_m_z` bytes. For
different axes, `baseline["background_omega_m_z"]` is the explicitly resampled
array on `baseline["background_z"]`. A direct native caller must use those
returned background arrays, so the baseline and its C model share one
background. The project helper checks this agreement.

At the native boundary pass `baseline["native"]`. This dictionary contains
exactly `z`, `logk`, `logu`, `v`, `log_bispectrum`, `boost` and `clamp`,
with `log_bispectrum` the flat C-order array described above, not a
four-dimensional array.
The likelihood base checks the shapes, finite values, uniform axes and
background agreement. The C constructor copies the arrays and prepares its
interpolation tables. There is no required Python table class; another
theory can supply the same arrays.

The producer keeps its latest result. It hashes every consumed physical
array, its dtype and shape, the output axes, and every numerical control.
An unchanged call returns that owner. A changed call constructs a new owner
before replacing the cache. The input key and its owner are published
together, so independent Python preparations cannot pair one cosmology
with another cosmology's table. An invalid replacement leaves the last valid
owner usable. The A-to-B-to-A sequence therefore recovers the same A values
without requiring a notebook restart. Source distributions and
intrinsic-alignment amplitudes do not enter the dark-matter-only fit; they remain dependencies
of the projected C model.

`baseline["metadata"]` contains the calculation record.
It includes source credits, the pinned C source hash, physical-input
hashes, numerical controls, the selected builder and the normalization
factor. Direct `prepare()` calls also hash the native table and background.
The Cobaya adapter skips this extra read of the 231 MiB table on sampling
steps. For an export, set `native_input_hash: true` under `bihalofit` to
include `native_input_sha256`. Likelihood comparisons must also hash the
data vector, covariance and mask separately.

## Refinement controls <a name="refinement"></a>

There are several different approximations. Increasing only a dense-table
boost does not repair an inadequately sampled coarse function. Table 2
lists which approximation each control changes.

**Table 2.** Refinement controls of the producer and the approximation
each one changes.

| Control | Approximation it changes |
| --- | --- |
| output `z`, `logk`, `logu`, `v` axes | Sampling of the full bispectrum before four-dimensional interpolation |
| producer `boost` | C uniform upsampling of that full table |
| `fit_nz` | Redshift anchors of the fitted radius and coefficients |
| `table_boost` | Python dense readers for input power, growth and fit coefficients |
| `variance_nodes` | Normalization and Gaussian/top-hat integration; default 1000 |
| `slope_nodes` | Effective-slope integration; default 2000 |
| `radius_rtol` | Nonlinear-radius bisection; default $`10^{-5}`$ |
| `block_size` | Number of triangles per block in the Python table builder, controlling its temporary memory |

The coarse output axes set the sampling of the full table: the direct
producer takes them as constructor arguments, and the Cobaya adapter builds
them from its `baseline_*` options. The producer `boost` (the adapter's
`baseline_boost`) refines only the dense C copy of that table; `fit_nz` and
`table_boost` refine the Python fit readers. The two entry points use
different dense-copy defaults: the direct producer's `boost` default is 2
(`model.py`), while the adapter's `baseline_boost` default is 1
(`bihalofit.py`). The likelihood's `threepcf_accuracy` preset passes this
table through unchanged; it rescales other stages, such as the
baryon-response reader. Use the individual
controls to isolate an error source before refining several at once.
The direct producer exposes quadrature/root controls for additional studies.
The final four-dimensional table and its dense C copy are always stored
explicitly. Python block evaluation bounds the temporary arrays, and the
native builder manages its own work buffers. Count the dense nodes before
choosing a large boost on four axes.

## Cobaya Theory adapter <a name="cobaya-adapter"></a>

### Building and checking the table

Cocoa enables this module by default. Leave `IGNORE_BIHALOFIT_CODE`
unset in `set_installation_options.sh`. The normal `compile_cocoa.sh`
cleans and rebuilds the extension on each invocation. After linking, the
Makefile removes the intermediate objects and dependency files. This
also makes a second `make all` recompile both sources. The start and
stop scripts manage its link under
`cobaya/cobaya/theories/`. To rebuild only the theory from an active
`Cocoa/` directory, run

```bash
source external_modules/code/cosmolike_core/theory/bihalofit/compile_bihalofit.sh
python -c 'from cobaya.theories.bihalofit import _native; print(_native.__file__)'
```

No DES 3PCF extension is needed to build or import the table builder.
OpenMP distributes middle sides among workers within each MPI rank.
Set `theory.bihalofit.omp_threads` in YAML or pass `omp_threads` to
`BiHalofitProducer` to select a team for the native table fill. With
no explicit value, the producer reads the first level of
`OMP_NUM_THREADS` at setup and uses one worker if it is unset.
For example, `OMP_NUM_THREADS=8,1` requests eight workers. This choice
is independent of the likelihood's `omp_threads` setting.

The table fill requests the team locally because an earlier import,
such as a PyTorch emulator on Linux, can change the runtime default.
The request leaves other libraries' defaults intact. OpenMP limits
still apply, and the number of middle-side samples caps the useful
worker count. The private native entry point accepts
`return_team_size=True` for diagnostics and returns the array together
with the number of workers observed inside this fill.

The native builder processes four triangle shapes at a time on both
Apple silicon and x86. For each shape and redshift it prepares the short-
and long-side factors of the one-halo term once. The middle leg then
supplies two powers shared by all three legs. The ratios depend only on
the shape, so a change in cosmology reuses the side lengths and logarithms
while rebuilding the power spectrum and fit. Changing an axis rebuilds
the corresponding geometry. If factoring the one-halo powers would cause
overflow or underflow below the smallest normal double, the producer
instead supplies the three original shape planes (amplitude and two
exponents) to the kernel, which evaluates the powers directly.

For squeezed triangles the kernel evaluates the
[effective-power difference](#why-squeezed-triangles-need-the-power-difference-directly)
before applying the large geometric factor. Both builders retain the
full redshift and triangle grids.

In a Cobaya YAML, `use_native_table: true` selects the compiled builder
when available. An absent extension falls back to the Python calculation.
A broken installed extension raises its import error. Set
`use_native_table: false` to run the Python comparison explicitly.
Inspect `matter_bispectrum["metadata"]["table_builder"]` to see which
ran. Direct `BiHalofitProducer` calls default to the Python reference.

### Provider inputs

[bihalofit.py](bihalofit.py) is an actual
`cobaya.theory.Theory` subclass with two provider routes. With
`use_emulator: 0` (CAMB) it declares requirements for the linear
total-matter `Pk_interpolator`, `sigma8_z`, `Hubble`, `Omega_b`,
`Omega_cdm`, `Omega_nu_massive` and `ns`. With `use_emulator: 2` (EMUL2,
no CAMB product) it declares `Pk_interpolator`, `sigma8_z` and `Hubble`
on the background grid, and the parameters `ns`, `H0`, `omegam`,
`omegab` and `mnu`. It provides `matter_bispectrum` and
`matter_bispectrum_background`. A consuming component requests these products
through the normal Cobaya provider. Merely importing the module enables
nothing.

The axis options `baseline_z`, `baseline_logk`, `baseline_logu` and
`baseline_v` are optional. When a YAML omits them, `initialize()` builds
uniform axes with `baseline_nz: 49`, `baseline_nk: 193`, `baseline_nu: 97`
and `baseline_nv: 33` nodes, spanning redshift from 0 to
`baseline_zmax: 3.1`, $`\ln r`$ from -18 to 12, $`\ln u`$ from -24 to 0 and
$`v`$ from 0 to 1 (`bihalofit.py`). `background_z` can specify the C model's
different background grid and defaults to 125 uniform nodes spanning zero
through the baseline maximum redshift. With `use_emulator: 0` the provider
is asked for the matter fractions on that grid; their sum is used directly,
including the provider's massive-neutrino and expansion treatment. With
`use_emulator: 2` the matter fraction is
$`\Omega_m(z)=\Omega_m(1+z)^3\,(H(0)/H(z))^2`$ from the emulated
$`H(z)`$, the same construction as the des_3pcf likelihood. The
adapter's growth factor is
$`D(z)=\sqrt{P_{\mathrm{L}}(z,k_D)/P_{\mathrm{L}}(0,k_D)}`$ at the
sub-horizon wavenumber $`k_D`$ of the `growth_k` option (default 0.05
per Mpc), the growth the des_3pcf likelihood sends to cosmolike.

The adapter converts physical units exactly once:

```math
k_{\mathrm{physical}}=h\,k_{h},\qquad
P_{h}=h^3 P_{\mathrm{physical}}.
```

Its default Boltzmann computation limit is `kmax_boltzmann=5` in
$`\mathrm{Mpc}^{-1}`$. The wider output `power_k` grid is sampled through the
provider interpolator with explicit power-law extrapolation. Asking for
large output wavenumbers therefore does not silently request a Boltzmann
calculation up to $`1000\ h/\mathrm{Mpc}`$. The extrapolation remains a physical
assumption whose effect requires testing; a fast interpolation is not a
calibration of high-$`k`$ power.

The direct project pipeline uses the reusable producer without Cobaya's
component manager. The focused unit test instantiates Cobaya's real base
class with an explicit array provider. The separate
actual provider-graph check (`tests/studies/bihalofit_cobaya_check.py` in the des_3pcf project) creates
a real Cobaya Model, loads the installed CAMB 1.6.7, and uses a validating
likelihood consumer to request both baseline and background products.
Its A, unchanged A, B, restored A sequence passed: unchanged inputs retain
the same owner, a changed primordial amplitude replaces it, and restoring
the amplitude restores identical table values.

The saved provider result (`tests/studies/results/bihalofit_cobaya_provider.json` in the des_3pcf project)
records all component settings, requirements and input hashes, and pins the
exact component revisions it checked by SHA-256. CAMB was
asked for a physical wavenumber limit of 5 per Mpc; its internally extended
raw grid ended near 5.7 per Mpc (the record keeps the exact value). The
much wider output grid was obtained
through the explicitly requested interpolator extrapolation. This is a
small component and cache check with a zero-valued validating likelihood.
It does not test a survey likelihood or replace a full inference run.

## Validation and physical limits <a name="validation"></a>

Component regression, supplied-table projection and refinement are
different checks. The recorded comparisons (`tests/studies/bihalofit_validation.md` in the des_3pcf project)
retain their input choices and numerical results. Full-forecast accuracy,
timing and convergence of each survey Fisher derivative require separate
measurements. The fit's use of
$`P(k,0)D(z)^2`$ assumes scale-independent growth; agreement with its
implementation does not extend its dark-matter-only calibration to
arbitrary neutrino, dark-energy or feedback models.

## Shared variance inputs <a name="shared-variance"></a>

Both the direct project producer and the optional Cobaya theory block can
consume Gaussian and top-hat variances from the ordinary CosmoLike FFTLog
engine. Select `variance_source: shared` in the theory block and set
`variance_module` to the calling project's compiled interface import name
(for DES, `cosmolike_des_3pcf_interface`). The covariance command-line
driver supports only `local` and refuses a bihalofit block that selects
`shared` (`covariance/des_3pcf_covariance.py`). The default
remains `local` until full joint mean and Fisher acceptance is established.
The shared route supplies owned `z`/`rnl`/`neff`/`sigma8` arrays to the fit
and retains the amplitude of the supplied power spectrum; a separate
`sigma8` scalar does not renormalize that power.

The default `variance_growth: factorized` uses $`P(k,0)D(z)^2`$. The
optional `evolving` choice uses the supplied full $`P(k,z)`$. Those
prescriptions can differ with massive neutrinos; neither changes the
existing growth choice on the perturbative tree and intrinsic-alignment
power legs. For the Cobaya adapter, $`D`$ is the
power-spectrum ratio at `growth_k`, and $`\Omega_m(z)`$ follows the adapter's
route: the fraction sum with `use_emulator: 0`, the emulated-$`H(z)`$
expression with `use_emulator: 2`. All h-unit
conversions occur at the Python boundary.

The theory's `variance_accuracy` mapping accepts the shared controls
described in [Accuracy](../../cosmolike/3pcf/README.md#shared-smoothing). The
Cobaya shared owner reads the core's reset sampling defaults without resetting
the likelihood's installed state. It restores the previous variance counts
after a snapshot. Table counts derive from the unchanged reset baseline. The cached bispectrum includes every supplied
variance array in its input identity, and old outputs retain their own
copies after replacement. The physical-model and CLI tests compare C and
Python equations with identical anchors, exercise both covariance adapters,
and check unchanged power when only the redundant `sigma8` scalar changes.
These tests establish the interface contract within the physical limits
described above.
