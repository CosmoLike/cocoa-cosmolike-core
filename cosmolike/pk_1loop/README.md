# Redshift-space galaxy power at one loop

## Table of contents

1. [What does a redshift survey measure?](#observable)
2. [Which file computes each stage?](#files)
3. [Which density and velocity fields enter?](#fields)
4. [How is the smooth spectrum constructed?](#smooth)
5. [Where do the 31 moments come from?](#loops)
6. [How do redshift evolution and BAO damping work?](#resummation)
7. [How are angles, wavenumbers and multipoles related?](#projection)
8. [What do the 19 coefficients mean?](#coefficients)
9. [How does the survey enter the likelihood?](#measurement)
10. [Which interface should a project use?](#interfaces)
11. [Which numerical settings change the prediction?](#accuracy)
12. [How does FFTLog compute the radial transforms?](#fftlog)
13. [What can be reused safely?](#state)
14. [How can users verify a calculation?](#checks)
15. [Acknowledgements and software notices](#credits)

Paths beginning with `likelihood/`, `interface/` or `tests/` refer to the
companion DESI (Dark Energy Spectroscopic Instrument) project in
`Cocoa/projects/desi/` of an installed Cocoa checkout. Links to C and C++
files point inside this core repository.

## What does a redshift survey measure? <a name="observable"></a>

A galaxy pair with a small angular separation can have a large separation
along the line of sight. Its measured redshift difference includes both
cosmic expansion and the galaxies' peculiar velocities, their motion
relative to the expansion. A redshift survey therefore measures an
anisotropic power spectrum $`P^s_g(k,\mu)`$, where $`k`$ is the Fourier
wavenumber and $`\mu`$ is the cosine of its angle to the line of sight.

On large scales, coherent velocities increase the power along the line
of sight by the Kaiser factor $`(b_1+f\mu^2)^2`$ relative to the linear
matter power. Here $`b_1`$ is the linear bias of the tracer, the population
the survey counts (galaxies or quasars), and $`f`$ is the linear growth rate.

On smaller scales, gravitational evolution couples Fourier modes. Bias
describes how the tracer population responds to the density and tidal
field. The one-loop calculation keeps the first nonlinear correction in
perturbation theory, together with velocity moments, terms describing
unresolved short-scale physics and stochastic tracer power.

The result is a model of the large-scale two-point statistic over the
survey's fitted range. Its internal integrals cover a much wider range of
wavenumbers. This directory ports the resummed Eulerian perturbation
theory (REPT) model of the **velocileptors** Python package to native
CosmoLike. Table 1 lists its four calculation stages.
[Upstream EPT examples](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/notebooks/EPT%20Examples.ipynb) ·
[Native moment rows and projection columns](rept.h)

**Table 1.** The four calculation stages and the physical output of each.

| Stage | Physical output |
|---|---|
| Prepare the cold density and velocity spectra | Full and smooth power, scale-dependent growth and tracer normalizations |
| Evaluate the one-loop and velocity moments | Full and smooth moment tables at one anchor redshift |
| Evolve, damp and project | Monopole, quadrupole and hexadecapole of each coefficient at every tracer redshift |
| Apply a survey measurement | A windowed prediction and its conditional likelihood at specified tracer parameters |

## Which file computes each stage? <a name="files"></a>

Each C file has a header of the same name that declares its public
functions, and each C++ file has a matching `.hpp` header. Table 2 lists
every source file of this directory.

**Table 2.** The C and C++ files of this directory and what each holds.

| File | Contents |
|---|---|
| [`rept.c`](rept.c) | Every C kernel, in calling order: the peak-average smooth spectrum (`peakaverage_rept`), the power-law continuation of the input power (`continue_rept_power`), the top-hat rms (`sigma8_rept`), the FFTLog radial transforms with the 31 one-loop moments and the BAO displacement variance at the anchor redshift (`pt_rept_moments`), and the growth scaling, BAO damping, Alcock–Paczyński remapping and Legendre projection (`multipoles_rept_grid`); also the shared cubic interpolation and the 64-byte-aligned scratch rows |
| [`rept.h`](rept.h) | Declarations of the C kernels: the moment-row order, the coefficient-column order, the projection arguments and the rms and loop workspace resets |
| [`rept_interface.cpp`](rept_interface.cpp) | Grid sizes and the angular order, resolved from the global and local accuracy factors of Table 6, and the production call, written with the Armadillo C++ linear-algebra library: it reads the installed cold power and runs the preparation, moment and projection kernels for every tracer |
| [`rept_interface.hpp`](rept_interface.hpp) | Declarations of the accuracy setter, reset and getters, the `ReptAnchor` record and the two interface declarations |
| [`rept_wrapper.cpp`](rept_wrapper.cpp) | Named notebook views of the prepared spectra and anchor moment tables |
| [`rept_wrapper.hpp`](rept_wrapper.hpp) | Declaration of the notebook view |
| [`likelihood_interface.cpp`](likelihood_interface.cpp) | The `IPk` measurement block: window, covariance factor and $`\chi^2`$ |
| [`likelihood_interface.hpp`](likelihood_interface.hpp) | Declaration of the `IPk` class |

## Which density and velocity fields enter? <a name="fields"></a>

The input $`P_{\rm cb}(k,z)`$ is the **linear** auto power of cold dark matter
and baryons. Adding one-loop corrections to a nonlinear spectrum would
count nonlinear evolution twice. The interface therefore reads linear
spectra from the provider, the Cobaya theory code that supplies the
cosmology (CAMB or the EMUL2 emulators of Cocoa).

The native interface reads the shared density table with `p_lin_cb` and
takes the positive linear velocity-divergence auto power
$`P_{\theta\theta,\rm cb}`$ at each tracer redshift. In the growing-mode
convention $`\theta=-\nabla\!\cdot\boldsymbol v/(aH)`$, with peculiar
velocity $`\boldsymbol v`$, scale factor $`a`$ and Hubble rate $`H`$. The
scale-dependent growth used by REPT is

```math
 f(k,z)=\sqrt{P_{\theta\theta,\rm cb}(k,z)/P_{\rm cb}(k,z)}.
```

When CAMB is the provider, the DESI project builds the velocity field from
the density-weighted baryon and cold dark matter (CDM) velocities. With the
baryon and CDM density fractions $`\Omega_b`$ and $`\Omega_c`$, write
$`u_b=\Omega_b/(\Omega_b+\Omega_c)`$ and $`u_c=1-u_b`$. The velocity power is
$`u_b^2P_{bb}+2u_bu_cP_{bc}+u_c^2P_{cc}`$, where these three spectra are
**velocity** spectra. Massive neutrinos affect the cosmology and cold
spectra but do not enter this sum as tracers.

The shared EMUL2 provider obtains cold power from the emulated total linear
power and a cold-to-total transfer ratio. It uses the linear continuity
relation $`f=\tfrac12\partial\ln P_{\rm cb}/\partial\ln a`$ to obtain the
velocity input. Each provider supplies its own distances and the drag
sound horizon $`r_d`$, the sound horizon at the end of the baryon drag
epoch. `likelihood/_cosmolike_prototype_base.py`

Native $`k`$ uses $`h/\mathrm{Mpc}`$ and power uses $`(\mathrm{Mpc}/h)^3`$,
with $`h`$ the Hubble constant in units of 100 km/s/Mpc. The provider
supplies $`r_d`$ in Mpc. Converting a provider's $`k`$ in
$`\mathrm{Mpc}^{-1}`$ and power in $`\mathrm{Mpc}^3`$ requires dividing
$`k`$ by $`h`$ and multiplying power by $`h^3`$. The core keeps lengths in
units of $`c/H_0`$ internally; the interface converts them, so a caller
sees only $`h/\mathrm{Mpc}`$ and $`(\mathrm{Mpc}/h)^3`$.

The interface needs two shared tables of the core on one grid: the total
linear power and the cold power. Their setters expect $`\log_{10}k`$ on a
uniform grid and $`\ln P`$, with redshift varying fastest within each
wavenumber. A project calls `set_linear_power_spectrum` first and
`set_linear_power_spectrum_cb` second: the cold table uses the grid of the
total table, and a changed total spectrum removes the old cold table.
[Theory interface, `prepare_rept_interface`](rept_interface.cpp) · [Shared setters](../cosmo3D_interface.cpp)

## How is the smooth spectrum constructed? <a name="smooth"></a>

The smooth, or no-wiggle, spectrum $`P_{\rm nw}`$ follows the broadband
shape of $`P_{\rm cb}`$ without the acoustic oscillations. The remainder
$`P_{\rm w}=P_{\rm cb}-P_{\rm nw}`$ contains the baryon acoustic
oscillations (BAO).

To isolate $`P_{\rm w}`$, the native port of the peak-average filter of the
cosmoprimo package divides the input by $`P_{\rm EH}`$, the Eisenstein–Hu
fitting formula for the power without oscillations. Its overall amplitude
cancels.

The code interpolates $`\ln(P_{\rm cb}/P_{\rm EH})`$ through the peaks to
give an upper envelope $`\eta_{\rm up}(k)`$ and, separately, through the
troughs to give a lower envelope $`\eta_{\rm low}(k)`$. It averages the
**two exponentiated envelopes**:
$`P_{\rm nw}=P_{\rm EH}(e^{\eta_{\rm up}}+e^{\eta_{\rm low}})/2`$.

The peak and trough positions of the DESI Data Release 1 (DR1) fiducial
cosmology are fixed in the code. At each redshift the filter rescales
their wavenumbers by the trial $`h r_d`$ over its fiducial value. The
supplied $`r_d`$, not the Eisenstein–Hu continuum, sets the BAO distance scale.
[Native filter, `peakaverage_rept`](rept.c) · [Brieden, Gil-Marín & Verde, Appendix D](https://arxiv.org/abs/2204.11868) ·
[cosmoprimo peak-average implementation](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/bao_filter.py#L519-L589) ·
[cosmoprimo Eisenstein–Hu model](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/eisenstein_hu_nowiggle.py)

The loop needs an extension of both input spectra. Inside the intermediate
input grid, the logarithmic grid on which the code resamples both inputs,
it uses a natural cubic through $`P`$ as a function of $`\ln k`$.
Outside an endpoint $`k_e`$ the endpoint derivative fixes the power law

```math
 P_{\rm ext}(k)=P(k_e)(k/k_e)^s,\qquad
 s=\left.\frac{1}{P}\frac{\mathrm{d}P}{\mathrm{d}\ln k}\right|_{k_e}.
```

A small change $`\delta s`$ multiplies the continued power by
$`(k/k_e)^{\delta s}`$. Resolving the endpoint derivative matters even
when every fitted $`k`$ is inside the intermediate grid, because a loop
also samples modes above $`k_e`$. [Native continuation, `continue_rept_power`](rept.c) ·
[velocileptors continuation](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/loginterp.py)

## Where do the 31 moments come from? <a name="loops"></a>

In the mapping from real to redshift space, a pair's line-of-sight
velocity changes its inferred separation. Expanding the Fourier-space
velocity dependence generates moments of the pairwise velocity weighted
by tracer density. At one loop, terms through fourth order in velocity
contribute.

Each moment has angular components and a finite set of bias
coefficients. The native C implementation ports the Eulerian perturbation
theory (EPT) and moment calculation in **velocileptors**. EPT expands the
density and velocity fields at fixed positions in space. The code
computes the moments from both the full and the smooth spectrum at the
anchor redshift, the first tracer redshift. [Native moment calculation, `pt_rept_moments`](rept.c) ·
[velocileptors EPT implementation](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT)

**Table 3.** The 31 moment rows of the anchor tables, in C row order.

| C rows, counting from zero | Contents |
|---|---|
| 0–6 | Density, with seven Eulerian bias combinations |
| 7–13 | Mean pairwise velocity, with seven bias combinations |
| 14–18 | Isotropic velocity dispersion, with five coefficients |
| 19–23 | Quadrupolar velocity dispersion, with five coefficients |
| 24–25 | Dipole component of the third moment, with two coefficients |
| 26–27 | Octopole component of the third moment, with two coefficients |
| 28–30 | Fourth moment, with three angular components |

The loop integrals are convolutions. A spherical Bessel transform turns
the required inputs into radial correlations and displacement functions.
Products and further transforms give the density, velocity and bias
pieces.

The integration input is regulated by $`\exp[-(k/k_{\rm cut})^2]`$, with
$`k_{\rm cut}=20\,h/\mathrm{Mpc}`$ fixed in the production interface. This
scale regulates the **internal** wavenumbers of the loop integrals, not the
observed ones.

Four moment rows contain linear terms in the underlying EPT tables. The
native calculation subtracts them with the linear power on the output
nodes, evaluated with the natural-cubic and power-law continuation of the
input. The projection then adds the analytic tree-level (linear)
contribution once.
[Array contract, `pt_rept_moments`](rept.h) ·
[velocileptors correlation functions](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/qfuncfft.py)

**How the moments enter the anisotropy.** Let $`u=f(k,z)\,k`$ and take each
symbol below to include its bias weights. In the upstream moment
convention the one-loop angular combination is

```math
\begin{aligned}
P_{\rm loop}(k,\mu)={}&P_\delta-u\mu^2 V
-\tfrac12 u^2\mu^2 [S_0+\mathcal L_2(\mu) S_2]\\
&+\tfrac16 u^3\mu^4[G_1+\mu^2 G_3]
+\tfrac1{24}u^4\mu^4[K_0+\mu^2 K_2+\mu^4 K_4].
\end{aligned}
```

Here $`P_\delta`$ is the density moment and $`V`$ the mean pairwise
velocity. $`S_0`$ and $`S_2`$ are the isotropic and quadrupolar velocity
dispersion, $`G_1`$ and $`G_3`$ the dipole and octopole of the third moment,
and $`K_0`$, $`K_2`$ and $`K_4`$ the fourth-moment components (Table 3). The
second Legendre polynomial is $`\mathcal L_2(\mu)=(3\mu^2-1)/2`$.

The powers of $`u`$ convert the velocity moments into power-spectrum
units. Each group is then scaled in redshift and its BAO part damped.
[Native angular coefficients, `multipoles_rept_grid`](rept.c) ·
[Chen, Vlah & White on one-loop velocity statistics](https://doi.org/10.1088/1475-7516/2020/07/062)

## How do redshift evolution and BAO damping work? <a name="resummation"></a>

The first tracer redshift supplied to the interface is the anchor $`z_*`$.
The interface requires strictly increasing tracer redshifts, so the anchor
is also the lowest. The DR1 prescription defines
$`D^2(z)=P_{\rm cb}(k_*,z)/P_{\rm cb}(k_*,z_*)`$ at $`k_*=1\,h/\mathrm{Mpc}`$.
Each anchor one-loop moment scales as $`D^4`$ and the displacement variance
scales as $`D^2`$.

The linear full and smooth powers already refer to the target redshift.
This factorization uses a single growth amplitude for the time evolution
of the loops, while keeping the linear density and velocity scale
dependence at each redshift. It is an approximation in a cosmology with
scale-dependent growth, including massive neutrinos. [Native evolution, `prepare_rept_interface`](rept_interface.cpp) ·
[DESI DR1 wrapper](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/reptvelocileptors.py)

Large displacements blur the acoustic peak. For two points a distance
$`r`$ apart, the covariance of their relative displacement is
$`A_{ij}(r)=X(r)\delta_{ij}+Y(r)\hat r_i\hat r_j`$. Here $`\delta_{ij}`$ is
the Kronecker delta, $`\hat r`$ the unit separation vector, and $`X`$ and
$`Y`$ the isotropic and radial parts. REPT evaluates
$`\Sigma_*^2=X(r_{\rm BAO})+Y(r_{\rm BAO})/3`$ from the **smooth anchor
spectrum**, at $`r_{\rm BAO}=110\,\mathrm{Mpc}/h`$.

Define the exponent $`S=k^2 D^2\Sigma_*^2[1+f(k,z)(2+f(k,z))\mu^2]/2`$.
Velocities strengthen the damping along the line of sight. With $`L`$ any
unresummed loop moment, the three quantities used by the projection are

```math
\begin{aligned}
P_{\rm tree}&=P_{\rm nw}+(1+S)e^{-S}P_{\rm w},\\
L_{\rm IR}&=D^4\left[L_{\rm nw}+e^{-S}(L_{\rm full}-L_{\rm nw})\right],\\
P_{\rm ct}&=P_{\rm nw}+e^{-S}P_{\rm w}.
\end{aligned}
```

Here $`L_{\rm full}`$ and $`L_{\rm nw}`$ are that moment computed from the
full and from the smooth anchor spectrum. The tree contributes
$`(b_1+f\mu^2)^2P_{\rm tree}`$. The factor $`1+S`$ cancels the term linear
in $`S`$ on expanding its damping factor, retaining the intended one-loop
expansion. Counterterms multiply $`k^2P_{\rm ct}`$.
[Native redshift-space assembly, `multipoles_rept_grid`](rept.c) ·
[Reference REPT implementation with redshift and neutrino dependence](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT/ept_fullresum_varyDz_nu_fftw.py)

## How are angles, wavenumbers and multipoles related? <a name="projection"></a>

A catalog uses a fiducial cosmology to convert redshifts and angles into
positions. Positive Alcock–Paczyński (AP) dilation parameters
$`q_\parallel`$ and $`q_\perp`$ convert those positions to the trial
cosmology.

The DESI full-shape inputs use $`q_\parallel=E_{\rm fid}/E`$ and
$`q_\perp=hD_A/(h_{\rm fid}D_{A,\rm fid})`$ at the tracer redshift, with
$`E=H/H_0`$, angular diameter distance $`D_A`$ and the subscript fid
marking the fiducial cosmology. For a mode with observed wavenumber
$`k_o`$ and direction cosine $`\mu_o`$,

```math
 k_\parallel=k_o\mu_o/q_\parallel,\qquad
 k_\perp=k_o\sqrt{1-\mu_o^2}/q_\perp,\qquad
 k=\sqrt{k_\parallel^2+k_\perp^2},\quad \mu=k_\parallel/k .
```

The remapping acts on the angular spectrum **before** the Legendre
projection. The observed multipoles, with $`\mathcal L_\ell`$ the Legendre
polynomials, are

```math
P_\ell(k_o)=\frac{2\ell+1}{2q_\parallel q_\perp^2}
  \int_{-1}^1\!\mathrm{d}\mu_o\,
    \mathcal L_\ell(\mu_o)\,P^s_g(k,\mu).
```

The angular sum uses reflection symmetry and evaluates one hemisphere.
At each angle the projection combines the moments at true $`k`$, including
$`f(k,z)`$, and interpolates the resulting angular spectrum to the mapped
wavenumbers.

The production call does not project on the requested wavenumbers
directly. It builds its own logarithmic table between the first and last
requested values, with 200 nodes at unit factors (`pk_table_accuracyboost`,
Table 6). It extends that table at the same logarithmic step, one step
past the lowest and highest AP-mapped wavenumber, to form the intrinsic
grid. After the angular sum it interpolates the three multipoles
$`\ell=0,2,4`$ from the table onto the requested wavenumbers.

In the DESI project these are the theory wavenumbers of the survey window,
which can mix the hexadecapole into the measured monopole and quadrupole.
[Intrinsic-grid coverage, `prepare_rept_interface`](rept_interface.cpp) ·
[AP projection, `multipoles_rept_grid`](rept.c) · `tests/data_vector/test_ap_coverage.py`

## What do the 19 coefficients mean? <a name="coefficients"></a>

Write $`P_\ell(k)=\sum_j c_j B_{\ell j}(k)`$. For a fixed cosmology the
basis $`B`$ contains the scale and angular dependence and the coefficients
$`c`$ carry the tracer parameters. Table 4 lists the coefficients in
column order $`j`$.

The four bias symbols describe linear density bias ($`b_1`$), quadratic
density bias ($`b_2`$), tidal bias ($`b_s`$) and the cubic combination
($`b_3`$) in the velocileptors convention. Their normalizations belong to
this basis. [Coefficient order, `multipoles_rept`](rept.h) ·
[Reference Eulerian bias conversion](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT/ept_fftw.py)

**Table 4.** The 19 coefficient columns of the projected basis, counting from zero.

| Column $`j`$ | Coefficient $`c_j`$ |
|---:|---|
| 0 | $`1`$ |
| 1 | $`b_1`$ |
| 2 | $`b_1^2`$ |
| 3 | $`b_2`$ |
| 4 | $`b_1 b_2`$ |
| 5 | $`b_2^2`$ |
| 6 | $`b_s`$ |
| 7 | $`b_1 b_s`$ |
| 8 | $`b_2 b_s`$ |
| 9 | $`b_s^2`$ |
| 10 | $`b_3`$ |
| 11 | $`b_1 b_3`$ |
| 12 | $`\alpha_0`$, multiplying $`k^2P_{\rm ct}`$ |
| 13 | $`\alpha_2`$, multiplying $`k^2P_{\rm ct}\mu^2`$ |
| 14 | $`\alpha_4`$, multiplying $`k^2P_{\rm ct}\mu^4`$ |
| 15 | $`\alpha_6`$, multiplying $`k^2P_{\rm ct}\mu^6`$ |
| 16 | $`s_0`$, multiplying $`1`$ |
| 17 | $`s_2`$, multiplying $`k^2\mu^2`$ |
| 18 | $`s_4`$, multiplying $`k^4\mu^4`$ |

**From sampled biases to Eulerian biases.** Let $`\sigma=\sigma_{8,\rm cb}`$
and $`f_8=\sigma_{8,\theta}/\sigma_{8,\rm cb}`$. Here $`\sigma_{8,\rm cb}`$ is
the rms of the linear cold density in spheres of radius
$`R=8\,\mathrm{Mpc}/h`$, and $`\sigma_{8,\theta}`$ the same rms of the
velocity divergence. Each rms comes from its own linear power convolved
with a spherical top-hat of radius $`R`$,

```math
 \sigma_R^2=\int\frac{k^2\,\mathrm{d}k}{2\pi^2}\,P(k)
 \left[\frac{3j_1(kR)}{kR}\right]^2 .
```

Here $`j_1`$ is the spherical Bessel function of order one. The DESI
project converts its sampled coordinates, marked with a subscript p (the
primed DR1 coordinates), separately at each tracer redshift. With the
Lagrangian linear bias $`b_1^L=b_{1p}/\sigma-1`$, the bias of the tracers'
initial positions,

```math
 b_1=1+b_1^L,\quad b_2=b_{2p}/\sigma^2+\tfrac{8}{21}b_1^L,\quad
 b_s=b_{sp}/\sigma^2-\tfrac27 b_1^L,\quad b_3=3b_{3p}/\sigma^3+b_1^L .
```

In the supplied DR1 likelihood $`b_{3p}=0`$. This still gives a cubic
Eulerian contribution when $`b_1^L\ne0`$. The scalar $`f_8`$ weights the
physical counterterms; the angular power uses the scale-dependent $`f(k,z)`$.

**Counterterms and stochastic power.** Counterterms absorb the effect of
unresolved short-scale physics on large scales. For $`a_0=\alpha_{0p}`$
and $`a_2=\alpha_{2p}`$, the four raw counterterm weights are
$`(b_1^2a_0,\ b_1 f_8(a_0+a_2),\ f_8^2a_2,\ 0)`$. Thus the raw
$`\mu^4`$ counterterm can be nonzero with only two sampled amplitudes.
The raw counterterm coefficients have length-squared units.

The stochastic weights are
$`(P_{\rm shot}\,s_{0p},\ P_{\rm shot}f_{\rm sat}\sigma_v^2 s_{2p},\ 0)`$,
with shot noise $`P_{\rm shot}`$, satellite fraction $`f_{\rm sat}`$ (the
share of tracers that orbit inside a larger halo) and velocity-dispersion
scale $`\sigma_v`$ from the tracer prescription. The
stochastic coefficients carry power, power times length squared, and
power times length to the fourth, respectively.

In the DESI project each tracer has four sampled amplitudes, `alpha0p`,
`alpha2p`, `sn0p` and `sn2p`, with Gaussian priors set in
`likelihood/params_tracers.yaml`. The likelihood at fixed values of these
amplitudes is conditional on them. The public DR1 likelihood can also
integrate them out, which defines a different likelihood statistic.
[DESI physical nuisance mapping](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/reptvelocileptors.py#L183-L225)

## How does the survey enter the likelihood? <a name="measurement"></a>

The DESI project reads, for each tracer, the original window $`W`$,
covariance $`C`$ and measurement $`d`$. The window is the matrix that maps
the theory multipoles at the theory wavenumbers to the measured values.
The three theoretical multipoles are stacked with $`k`$ varying first, then
the reconstructed BAO distances are appended. Reconstruction moves the
galaxies back along their estimated displacements to sharpen the
acoustic peak.

The full-shape projection uses AP factors at its effective redshift. The
BAO entries instead compare $`D_H/r_d`$ and $`D_M/r_d`$ to their fiducial
values at the reconstruction redshift, with the Hubble distance
$`D_H=c/H`$ and the transverse comoving distance $`D_M=(1+z)D_A`$. Write
$`\alpha_\parallel`$ and $`\alpha_\perp`$ for the ratios of $`D_H/r_d`$ and
$`D_M/r_d`$ to their fiducial values.

An isotropic BAO entry uses $`(\alpha_\parallel\alpha_\perp^2)^{1/3}`$.
These ratios are distinct from the full-shape dilations $`q_\parallel`$ and
$`q_\perp`$. A BAO-only block, such as the DESI Lyman-α forest block, holds
BAO distances and no power multipoles.
[DESI DR1 full-shape and BAO data](https://data.desi.lbl.gov/doc/releases/dr1/vac/full-shape-bao-clustering/)

The Armadillo class `IPk` owns one block. If $`B`$ stacks the three theory
multipoles of all 19 columns and $`a`$ contains the BAO ratios, it computes

```math
 m=(W_{\rm poles}B)c+W_{\rm BAO}a,\qquad
 \chi^2=(m-d)^{\mathsf T} C^{-1}(m-d).
```

Here $`W_{\rm poles}`$ holds the window columns that act on the multipoles
and $`W_{\rm BAO}`$ those that act on the BAO ratios. The log likelihood is
$`-\chi^2/2`$ up to a constant.

At fixed cosmology, both window products can be reused as $`c`$ varies.
The likelihood factors the **correlation** matrix with a Cholesky
decomposition, scaling each residual by its measured standard deviation
before the triangular solve. This keeps dimensional powers and
dimensionless distances on comparable numerical scales and preserves the
off-diagonal power–BAO covariance.

The conditional log likelihoods of the blocks add.
[Armadillo measurement class](likelihood_interface.cpp) ·
[Public joint likelihood](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/desi_fs_bao_all.py)

## Which interface should a project use? <a name="interfaces"></a>

In a Cocoa checkout the companion DESI project selects the cosmological
provider, installs the shared spectra, supplies survey inputs and
registers the Python bindings. A project using this directory can call
the interfaces of Table 5, according to the inputs already available.

**Table 5.** The callable entry points, their inputs and their results.

| Entry point | Inputs | Result |
|---|---|---|
| [`rept_power_templates_interface`](rept_interface.hpp) | Tracer redshifts, velocity power, requested observed wavenumbers, one AP pair per tracer, spectral index and $`r_d`$; it reads the installed cold density | The production result: the projected basis as an Armadillo cube $`(n_k,19,3n_z)`$ with slice $`3i_z+i_\ell`$, and the two rms values per tracer |
| [`prepare_rept_interface`](rept_interface.hpp) | The same inputs, with the extreme AP dilations in place of one pair per tracer | Full and smooth spectra, growth, normalizations and both anchor moment tables, on the intrinsic grid that covers the AP queries |
| [`rept_spectra_wrapper`](rept_wrapper.cpp) | The same inputs without AP dilations; it calls the preparation with unit dilation bounds | The prepared quantities by name, for notebooks, on the requested, unmapped interval |
| [`pt_rept_moments`](rept.h) | Explicit endpoint-inclusive, log-uniform anchor arrays and the linear power on the output grid for the subtractions | Two loop-only tables in C row order $`[31][n_k]`$ and the BAO variance |
| [`multipoles_rept`](rept.h) | Caller-supplied tables, powers, $`f(k)`$, growth ratio, BAO variance and AP factors for one tracer | The three multipoles of the 19 columns, projected on the supplied grid and interpolated to the requested wavenumbers |
| [`IPk`](likelihood_interface.hpp) | One measurement through `set_data`, a raw basis through `set_basis`, then the coefficients | The windowed model and its $`\chi^2`$ |

The second rms is the velocity rms $`\sigma_{8,\theta}`$, stored as
`fsigma8` in `ReptAnchor`. The DESI Python binding returns the basis ordered
$`[n_z,3,19,n_k]`$. To form the raw matrix for a tracer's window, group
all $`k`$ for each multipole and keep the 19 coefficients as columns.
The project notebook wrapper obtains tracer coefficients from the actual
likelihood. The C kernels do not start a cosmological provider. `interface/interface.cpp` ·
`interface/cosmolike_desi_notebook_wrappers.py`

## Which numerical settings change the prediction? <a name="accuracy"></a>

The core resolves each sampling count from the global `accuracyboost`
times the local factor of that grid. At unit factors the grids have the
sizes of the released DR1 theory code. A reset sets every local factor to
one. The getters combine the current values, so the order of the setter
calls does not matter and each factor applies exactly once.

The angular rule uses the separate global `integration_accuracy` level.
Table 6 lists the local options and their node counts at unit factors. A
project sets its own factors in its likelihood yaml
(`likelihood/full_shape_bao.yaml` in DESI). [Resolution rules, `init_pk_accuracy` and its getters](rept_interface.cpp)

**Table 6.** The local sampling options and their node counts with every factor at one and `integration_accuracy: 0`.

| Local option | Grid it sets | Nodes at unit factors |
|---|---|---:|
| `pk_input_accuracyboost` | Intermediate density and velocity input | 500 |
| `pk_smooth_accuracyboost` | Acoustic envelope filter | 1024 |
| `pk_norm_accuracyboost` | Top-hat rms transform | 1024 |
| `pk_loop_accuracyboost` | Loop transform, before padding | 4000 |
| `pk_table_accuracyboost` | Observed projection table | 200 |
| `integration_accuracy_pk_mu` | Full Gauss–Legendre angular rule | 8 |

Write $`N_0`$ for the node count of an endpoint-inclusive grid at unit
factors and $`A`$ for the net sampling factor, the global `accuracyboost`
times the local factor. The number of nodes is $`\lceil N_0 A\rceil`$ for
$`0<A\leq1`$ and $`1+(N_0-1)2^{\lceil\log_2 A\rceil}`$ for $`A>1`$. For
example, the input grid ($`N_0=500`$) at $`A=3`$ rounds up to four times as
many intervals and gives $`1+499\times4=1997`$ nodes, keeping every
original node.

The periodic normalization transform rounds $`\lceil N_0 A\rceil`$ up to a
power of two. The loop workspace pads the logical loop grid separately for
FFTW, the fast Fourier transform library. Explicit raw loop arrays set
their own logical size.

The integer angular level $`n_{\rm int}`$ is the global
`integration_accuracy` and $`b_\mu`$ is the local
`integration_accuracy_pk_mu`. The full Gauss–Legendre order is

```math
N_\mu=2\left\lceil\frac{8\,2^{\min(|n_{\rm int}|,10)}b_\mu}{2}\right\rceil .
```

The implementation accepts even orders from 8 through 8192. Reflection
symmetry gives four hemisphere evaluations at the unit full order of eight.

For a windowed prediction difference $`\delta m`$ and survey covariance
$`C`$, the numerical criterion is $`\Delta\chi^2=\delta m^{\mathsf T}C^{-1}\delta m<0.2`$.
A finer input grid resolves the endpoint slope $`s`$ of the power-law
continuation, which the loop integrals sample above the grid.

The DESI data-vector test guide reports this $`\Delta\chi^2`$ for the DESI
input grid against a finer reference, at cosmologies drawn from the priors
and from a Fisher approximation of the posterior (section "How accurate
are the grids away from the fiducial cosmology?").

## How does FFTLog compute the radial transforms? <a name="fftlog"></a>

At the anchor redshift, each regulated linear power $`P_{\rm reg}`$
generates several radial correlations. For separation $`q`$, a spherical
Bessel function $`j_\ell`$ and integer spectral weight $`m`$, they are

```math
\xi_\ell^m(q)=\frac{1}{2\pi^2}\int_0^\infty \mathrm{d}k\,
                k^{2+m}P_{\rm reg}(k)\,j_\ell(kq).
```

A direct quadrature would revisit every $`k`$ for every separation.
FFTLog samples the input uniformly in $`\ln k`$ and rescales it by a
power of $`k`$ before the transform. This numerical tilt is unrelated to
galaxy bias and is undone in the output weights. The rescaled input is
expanded in Fourier modes on that grid. Each Fourier mode in $`\ln k`$ is
a complex power of $`k`$. Its integral against $`j_\ell`$ is analytic.
For a complex exponent $`z`$ the kernel used by the code is

```math
U_\ell(z)=\int_0^\infty \mathrm{d}x\,x^{z-1}j_\ell(x)
=\sqrt{\pi}\,2^{z-2}
  \frac{\Gamma[(\ell+z)/2]}{\Gamma[(3+\ell-z)/2]} .
```

Here $`x=kq`$ and $`\Gamma`$ is the gamma function. The forward fast
Fourier transform (FFT), multiplication by these coefficients and inverse
FFT give all sampled separations together. The native code precomputes
the kernel, its low-ringing grid shift, interpolation offsets and
input/output weights for each required order. The shift matches the
transform's endpoint phases to reduce oscillations from the periodic
boundary.

Products of correlations at a common separation supply the loop
integrands. A second set of radial transforms takes those products back
to wavenumber. [Native transforms, `pt_rept_moments`](rept.c) ·
[Hamilton, 2000, FFTLog appendix](https://arxiv.org/abs/astro-ph/9905191) ·
[Schmittfull, Vlah & McDonald on radial transforms in perturbation theory](https://arxiv.org/abs/1603.04405)

One outer OpenMP team (the threads of one parallel region) at a time
distributes independent full and smooth correlations and then transforms
the resulting loop terms. Each worker executes the same serial FFTW plans
(precomputed transform recipes) on its own aligned real and complex
buffers. Contiguous grids allow SIMD multiplication by the weights (one
processor instruction acting on several adjacent values).

Conjugating the Fourier product reflects the padded input. For an odd
logical length, the inverse crop uses the right padding, one sample
shorter than the left.
[FFTW new-array execution contract](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html) ·
[CosmoLike non-Limber implementation](../nonlimber/cosmo2D_nonlimber.c) ·
[Temporary row storage, `pk_scratch_rows`](rept.c)

## What can be reused safely? <a name="state"></a>

The endpoint pair, logical count and team size determine whether the
loop workspace can be reused. Every call refills the cosmology-dependent
full and smooth rows. The normalization transform owns a second cache
keyed by its grid count. The multipole projector owns its per-call
scratch. Armadillo and the BLAS linear-algebra routines it calls run
serially for the small algebra operations while the native outer loops
own their OpenMP teams.

Callers serialize computation, reconfiguration and reset: they run one at
a time. The Python binding retains Python's global interpreter lock, which
lets one thread run Python at a time, while calling the shared workspace.

A project that compiles this module calls `reset_pk_1loop` (in
`rept_interface.cpp`) from its own `initial_setup` binding, after the core
reset. That function resets `cosmolike_interface::pk_accuracy` directly,
then calls `reset_pt_rept` to release the loop
workspace and its plans, and `reset_rept_sigma8` to release the rms
workspace and its plans.

When the shared power, cosmology, geometry or effective numerical
settings change, the project refreshes its windowed basis. Replacing a
measurement validates its new dimensions, finite values and covariance
factor before installation; a successful replacement invalidates its
previous basis. `interface/interface.cpp` ·
`tests/data_vector/test_cache_consistency.py`

The public C++ layer reports incompatible inputs or a failed covariance
factorization with exceptions, which the Python binding raises as Python
errors. A missing total or cold power table and tracer redshifts that do
not increase are two examples. Low-level C kernels also contain fatal
checks, including invalid grids, nested OpenMP entry to the loop kernel
and nonfinite transforms. [Loop input checks, `pt_rept_moments`](rept.c) ·
[Survey input checks](likelihood_interface.cpp)

> [!WARNING]
> A failed check in a C kernel prints an error and calls `exit`, which ends
> the Python process; in Jupyter the kernel dies. The cold-power setter
> `set_linear_power_spectrum_cb` does the same when no total power is
> installed. Embedded callers should validate shapes, units, positive power
> for logarithmic interpolation and supported grids, and serialize access,
> before entering these kernels.

## How can users verify a calculation? <a name="checks"></a>

The DESI project tests this module. Its tests guide, "Tests of the
full-shape and BAO likelihood" (section "Run the tests"), gives the build
step, the thread settings and the pytest command. Each comparison answers
a different question.

- **Implementation.** Supplying the same anchor inputs, tracer kinematics
  and matched projection resolution compares native moments and the
  survey calculation with independent velocileptors predictions. A
  separately stored public example runs the native CAMB-to-likelihood
  path at the public settings. `tests/frozen/dr1_release_reference.json`
- **Native numerical accuracy.** Varying grids with fixed provider
  spectra measures $`\delta m^{\mathsf T} C^{-1}\delta m`$ after the window.
  A Gaussian convolution tests the transform separately from the survey.
  A fixed-point agreement does not by itself establish accuracy at other
  cosmologies.
- **Provider accuracy.** Matching the acoustic angle, physical densities
  and nuisance parameters, then evaluating the full EMUL2 and independent
  CAMB routes, includes errors in geometry, cold power and velocities.
  This tests provider predictions at the selected points.
- **Parameter derivatives.** The Fisher forecast compares five-point
  derivatives and exact linear nuisance responses under numerical
  refinement. Its estimated changes in figure of merit measure sensitivity
  to derivative noise. Marginalized posterior constraints require
  matching priors, likelihoods and converged chains.

## Acknowledgements and software notices <a name="credits"></a>

We thank **Shi-Fan Chen, Zvonimir Vlah, Martin White and the
velocileptors contributors** for making their redshift-space perturbation
theory and its implementation available. Their Eulerian density and
velocity moment kernels, spherical transforms, Eulerian bias basis and
IR-resummed REPT projection are the direct scientific and algorithmic
basis for the port in this directory.

The package also contains a complementary Lagrangian calculation. Users
of this module should cite the Eulerian velocity-statistics paper along
with Cocoa/CosmoLike.
[Chen, Vlah & White, 2020](https://doi.org/10.1088/1475-7516/2020/07/062) ·
[velocileptors reference implementation](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722)

We thank the **cosmoprimo contributors** for the peak-average BAO
envelopes, spectrum interpolation and squared top-hat transform used by
the public wrapper. Daniel Eisenstein and Wayne Hu developed the
analytic transfer functions used here to define the smooth reference
shape. Cite the smoothing implementation and the original transfer
function work when using this construction.

The cosmoprimo filter follows a simplified peak-average prescription
credited to Samuel Brieden, Héctor Gil-Marín and Licia Verde.
[Peak-average method, Appendix D](https://arxiv.org/abs/2204.11868) · [cosmoprimo interpolation](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/interpolator.py) ·
[Squared top-hat transform](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/fftlog.py#L381) ·
[Eisenstein & Hu, 1998](https://arxiv.org/abs/astro-ph/9709112)

The spherical transforms in velocileptors build on Yin Li’s **mcfit** and
the logarithmic Fourier–Bessel transform introduced by Talman and developed
for cosmological transforms by Andrew Hamilton.

FFTW supplies the real-to-complex and inverse transforms. The native port
implements its array layout, plan reuse, parallel work distribution and
window application in CosmoLike.
[Upstream spherical transform and credits](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/spherical_bessel_transform_fftw.py) ·
[mcfit](https://github.com/eelregit/mcfit) · [FFTLog history and references](https://jila.colorado.edu/~ajsh/FFTLog/) ·
[Frigo & Johnson on FFTW](https://www.fftw.org/fftw-paper-ieee.pdf)

We thank **the DESI Collaboration** for the DR1 observations, survey
windows, covariances, fiducial conventions and the public likelihood
which make a numerical comparison possible.

We also thank the **desilike contributors**. `desilike` is the DESI
likelihood framework in which the DR1 full-shape analysis and its
perturbation-theory models were implemented and validated; cite and
credit it alongside the DESI papers.

Analyses using these measurements should acknowledge DESI and cite its
BAO and full-shape measurement and cosmological interpretation papers
alongside the modeling and software references.
[DESI BAO from galaxies and quasars](https://arxiv.org/abs/2404.03000) ·
[DESI BAO from the Lyman-alpha forest](https://arxiv.org/abs/2404.03001) ·
[DESI cosmological constraints from BAO](https://arxiv.org/abs/2404.03002) ·
[DESI full-shape measurements](https://arxiv.org/abs/2411.12021) · [DESI full-shape cosmological constraints](https://arxiv.org/abs/2411.12022) ·
[DR1 data release](https://arxiv.org/abs/2503.14745) ·
[Pinon et al. on window modeling with angular cuts](https://arxiv.org/abs/2406.04804) ·
[Maus et al. on velocileptors for DESI 2024](https://arxiv.org/abs/2404.07312) ·
[Public likelihood](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/tree/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya) ·
[desilike](https://github.com/cosmodesi/desilike) · [desilike documentation](https://desilike.readthedocs.io/)

**Redistribution notices.** The velocileptors material carries an MIT
notice and the cosmoprimo material carries a BSD 3-Clause notice.
Their original copyright and license texts accompany this port. They
are separate from the scholarly citations. DESI distributes its data under
CC BY 4.0 and provides an acknowledgement for publications and derived
works. [DESI attribution and data terms](https://data.desi.lbl.gov/doc/acknowledgments/) · [velocileptors license](LICENSE.velocileptors) · [cosmoprimo license](LICENSE.cosmoprimo)
