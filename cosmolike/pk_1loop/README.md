# Redshift-space galaxy power at one loop

1. [What does a redshift survey measure?](#observable)
2. [Which density and velocity fields enter?](#fields)
3. [How is the smooth spectrum constructed?](#smooth)
4. [Where do the 31 moments come from?](#loops)
5. [How do redshift evolution and BAO damping work?](#resummation)
6. [How are angles, wavenumbers and multipoles related?](#projection)
7. [What do the 19 coefficients mean?](#coefficients)
8. [How does the survey enter the likelihood?](#measurement)
9. [Which interface should a project use?](#interfaces)
10. [Which numerical settings change the prediction?](#accuracy)
11. [How does FFTLog compute the radial transforms?](#fftlog)
12. [What can be reused safely?](#state)
13. [How can users verify a calculation?](#checks)
14. [Acknowledgements and software notices](#credits)

Paths beginning with `likelihood/`, `interface/`, `data/` or `tests/`
refer to the companion project in `Cocoa/projects/desi/` of an installed
Cocoa checkout. Links to C and C++ files point inside this core repository.

## What does a redshift survey measure? <a name="observable"></a>

A galaxy pair with a small angular separation can have a large separation
along the line of sight. Its measured redshift difference includes both
cosmic expansion and the galaxies' peculiar velocities. A redshift survey
therefore measures an anisotropic power spectrum $`P^s_g(k,\mu)`$, where
$`k`$ is the Fourier wavenumber and $`\mu`$ is the cosine of its angle to the
line of sight. On large scales, coherent velocities increase the power
along the line of sight by the Kaiser factor $`(b_1+f\mu^2)^2`$ relative
to the linear matter power. Here $`b_1`$ is the linear tracer bias and
$`f`$ is the linear growth rate.

On smaller scales, gravitational evolution couples Fourier modes. Bias
describes how the tracer population responds to the density and tidal
field. The one-loop calculation keeps the first nonlinear correction in
perturbation theory, together with velocity moments, terms describing
unresolved short-scale physics and stochastic tracer power. The result
is a model of the large-scale two-point statistic over the survey's fitted
range. Its internal integrals cover a much wider range of wavenumbers.
This directory ports the resummed Eulerian perturbation theory (REPT)
model of **velocileptors** to native CosmoLike.
[Upstream EPT examples](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/notebooks/EPT%20Examples.ipynb) ·
[Native moment definitions](pt_rept.h) · [Redshift-space projection](multipoles_pk.h)

**Table 1.** The four calculation stages and the physical output of each.

| Stage | Physical output |
|---|---|
| Prepare the cold density and velocity spectra | Full and smooth power, scale-dependent growth and tracer normalizations |
| Evaluate the one-loop and velocity moments | Full and smooth moment tables at one anchor redshift |
| Evolve, damp and project | Monopole, quadrupole and hexadecapole of each coefficient at every tracer redshift |
| Apply a survey measurement | A windowed prediction and its conditional likelihood at specified tracer parameters |

## Which density and velocity fields enter? <a name="fields"></a>

The input $`P_{\rm cb}(k,z)`$ is the **linear** auto power of cold dark matter
and baryons. Adding one-loop corrections to a nonlinear provider spectrum
would count nonlinear evolution twice. The native interface reads the
shared density table with `p_lin_cb` and takes the positive linear
velocity-divergence auto power $`P_{\theta\theta,\rm cb}`$ at each tracer
redshift. In the growing-mode convention
$`\theta=-\nabla\!\cdot\boldsymbol v/(aH)`$, and the scale-dependent
growth used by REPT is

```math
 f(k,z)=\sqrt{P_{\theta\theta,\rm cb}(k,z)/P_{\rm cb}(k,z)}.
```

In the DESI CAMB route the velocity field is the density-weighted combination
of the baryon and CDM velocities. With $`u_b=\Omega_b/(\Omega_b+\Omega_c)`$
and $`u_c=1-u_b`$, its power is $`u_b^2P_{bb}+2u_bu_cP_{bc}+u_c^2P_{cc}`$,
where these three spectra are **velocity** spectra. Massive neutrinos
affect the cosmology and cold spectra but do not enter this sum as tracers.
The shared EMUL2 provider obtains cold power from the emulated total linear
power and a cold-to-total transfer ratio. It uses the linear continuity
relation $`f=\tfrac12\partial\ln P_{\rm cb}/\partial\ln a`$ to obtain the
velocity input. Each provider supplies its own distances and drag horizon.
`likelihood/_cosmolike_prototype_base.py` ·
`tests/data_vector/README.md`

Native $`k`$ uses $`h/\mathrm{Mpc}`$ and power uses $`(\mathrm{Mpc}/h)^3`$.
The drag sound horizon $`r_d`$ supplied by the provider is in Mpc.
Converting a provider's $`k`$ in $`\mathrm{Mpc}^{-1}`$ and power in
$`\mathrm{Mpc}^3`$ requires dividing $`k`$ by $`h`$ and multiplying power
by $`h^3`$. The shared density setter expects $`\log_{10}k`$ on a uniform
grid and $`\ln P`$, with redshift varying fastest within each wavenumber.
[Theory interface](rept_interface.cpp)

## How is the smooth spectrum constructed? <a name="smooth"></a>

The acoustic part $`P_{\rm w}=P_{\rm cb}-P_{\rm nw}`$ contains the baryon
acoustic oscillations (BAO). To isolate it, the native port of cosmoprimo's
peak-average filter divides the input by an Eisenstein–Hu smooth reference
$`P_{\rm EH}`$. Its overall amplitude cancels. The code interpolates
$`\ln(P_{\rm cb}/P_{\rm EH})`$ along separate sets of peaks and troughs,
then averages the **two exponentiated envelopes**. For envelopes
$`u`$ and $`l`$, the output is $`P_{\rm nw}=P_{\rm EH}(e^u+e^l)/2`$.
The DESI fiducial peak positions are fixed, but their wavenumbers are
rescaled using the trial $`h r_d`$. The filter is evaluated afresh at each
redshift. Its Eisenstein–Hu continuum is a smoothing aid. The supplied
$`r_d`$ sets the BAO distance scale. [Native filter](prepare_pk.c) ·
[Brieden, Gil-Marín & Verde, Appendix D](https://arxiv.org/abs/2204.11868) ·
[cosmoprimo peak-average implementation](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/bao_filter.py#L519-L589) ·
[cosmoprimo Eisenstein–Hu model](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/eisenstein_hu_nowiggle.py)

The loop needs an extension of both input spectra. Inside the intermediate
grid it uses a natural cubic through $`P`$ as a function of $`\ln k`$.
Outside an endpoint $`k_e`$ the endpoint derivative fixes the power law

```math
 P_{\rm ext}(k)=P(k_e)(k/k_e)^s,\qquad
 s=\left.\frac{1}{P}\frac{\mathrm{d}P}{\mathrm{d}\ln k}\right|_{k_e}.
```

A small change $`\delta s`$ multiplies the continued power by
$`(k/k_e)^{\delta s}`$. Resolving the endpoint derivative matters even
when every fitted $`k`$ is inside the intermediate grid, because a loop
also samples modes above $`k_e`$. [Native continuation](prepare_pk.c) ·
[velocileptors continuation](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/loginterp.py)

## Where do the 31 moments come from? <a name="loops"></a>

In the mapping from real to redshift space, a pair's line-of-sight
velocity changes its inferred separation. Expanding the Fourier-space
velocity dependence generates moments of the pairwise velocity weighted
by tracer density. At one loop, terms through fourth order in velocity
contribute. Each moment has angular components and a finite set of bias
coefficients. The native C implementation ports the Eulerian perturbation
theory (EPT) and moment calculation in **velocileptors**. It evaluates both
the full and smooth anchor inputs. [Native moment calculation](pt_rept.c) ·
[velocileptors EPT implementation](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT)

**Table 2.** The 31 moment rows of the anchor tables, in C row order.

| C rows, counting from zero | Contents |
|---|---|
| 0–6 | Density, with seven Eulerian bias combinations |
| 7–13 | Mean pairwise velocity, with seven bias combinations |
| 14–18 and 19–23 | Isotropic and quadrupolar velocity dispersion, five coefficients each |
| 24–25 and 26–27 | Two angular components of the third moment, two coefficients each |
| 28–30 | Three angular components of the fourth moment |

The loop integrals are convolutions. A spherical Bessel transform turns
the required inputs into radial correlations and displacement functions.
Products and further transforms give the density, velocity and bias
pieces. The integration input is regulated by $`\exp[-(k/k_{\rm cut})^2]`$,
with $`k_{\rm cut}=20\,h/\mathrm{Mpc}`$ in the DESI calculation. This scale
regulates **internal** wavenumbers. Four moment rows contain linear terms
in the underlying EPT tables. The native calculation subtracts them using
the exterior linear interpolation on the requested nodes, so that the
projection adds the analytic tree contribution once. [Array contract](pt_rept.h) ·
[velocileptors correlation functions](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/qfuncfft.py)

**How the moments enter the anisotropy.** Let $`u=fk`$ and take each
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

The symbols follow the density, velocity, dispersion, third and fourth
moment groups in Table 2. Their powers of $`k`$ convert the velocity
moments into power-spectrum units. Each group is evolved and resummed
as described below. [Native angular coefficients](multipoles_pk.c) ·
[Chen, Vlah & White on one-loop velocity statistics](https://doi.org/10.1088/1475-7516/2020/07/062)

## How do redshift evolution and BAO damping work? <a name="resummation"></a>

The first tracer redshift supplied to the interface is the anchor $`z_*`$.
The DR1 (DESI Data Release 1) prescription defines $`D^2(z)=P_{\rm cb}(k_*,z)/P_{\rm cb}(k_*,z_*)`$
at $`k_*=1\,h/\mathrm{Mpc}`$. Each anchor one-loop moment scales as $`D^4`$
and the displacement variance scales as $`D^2`$. The linear full and smooth
powers already refer to the target redshift. This factorization uses a
single growth amplitude for the time evolution of the loops, while keeping
the linear density and velocity scale dependence at each redshift. It is
an approximation in a cosmology with scale-dependent growth, including
massive neutrinos. [Native evolution](rept_interface.cpp) ·
[DESI DR1 wrapper](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/reptvelocileptors.py)

Large displacements blur the acoustic peak. In the displacement covariance
$`A_{ij}(r)=X(r)\delta_{ij}+Y(r)\hat r_i\hat r_j`$, $`r`$ is pair separation.
REPT evaluates
$`\Sigma_*^2=X(r_{\rm BAO})+Y(r_{\rm BAO})/3`$ from the **smooth anchor
spectrum**, at $`r_{\rm BAO}=110\,\mathrm{Mpc}/h`$. Define the exponent
$`S=k^2 D^2\Sigma_*^2[1+f(k,z)(2+f(k,z))\mu^2]/2`$. Velocities strengthen
the damping along the line of sight. With $`L`$ any unresummed loop moment,
the three quantities used by the projection are

```math
\begin{aligned}
P_{\rm tree}&=P_{\rm nw}+(1+S)e^{-S}P_{\rm w},\\
L_{\rm IR}&=D^4\left[L_{\rm nw}+e^{-S}(L_{\rm full}-L_{\rm nw})\right],\\
P_{\rm ct}&=P_{\rm nw}+e^{-S}P_{\rm w}.
\end{aligned}
```

The tree contributes $`(b_1+f\mu^2)^2P_{\rm tree}`$. The factor $`1+S`$
cancels the term linear in $`S`$ on expanding its damping factor, retaining
the intended one-loop expansion. Counterterms multiply $`k^2P_{\rm ct}`$.
[Native redshift-space assembly](multipoles_pk.c) ·
[Reference REPT implementation with redshift and neutrino dependence](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT/ept_fullresum_varyDz_nu_fftw.py)

## How are angles, wavenumbers and multipoles related? <a name="projection"></a>

A catalog uses a fiducial cosmology to convert redshifts and angles into
positions. Positive Alcock–Paczyński dilation parameters $`q_\parallel`$
and $`q_\perp`$ convert those positions to the trial cosmology. The DESI
full-shape inputs use $`q_\parallel=E_{\rm fid}/E`$ and
$`q_\perp=hD_A/(h_{\rm fid}D_{A,\rm fid})`$ at the tracer redshift, with
$`E=H/H_0`$ and angular diameter distance $`D_A`$. For a mode with observed
wavenumber $`k_o`$ and direction cosine $`\mu_o`$,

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
wavenumbers. The high-level path extends the intrinsic logarithmic grid
to cover the AP queries while retaining the requested observed nodes.
The three multipoles $`\ell=0,2,4`$ are then interpolated onto the survey
window grid. The window can mix the hexadecapole into the measured
monopole and quadrupole. [Intrinsic-grid coverage](rept_interface.cpp) ·
[AP projection](multipoles_pk.c) · `tests/data_vector/test_ap_coverage.py`

## What do the 19 coefficients mean? <a name="coefficients"></a>

Write $`P_\ell(k)=\sum_j c_j B_{\ell j}(k)`$. For a fixed cosmology the
basis $`B`$ contains the scale and angular dependence and the coefficients
$`c`$ carry the tracer parameters. The four bias symbols describe linear
density bias ($`b_1`$), quadratic density bias ($`b_2`$), tidal bias ($`b_s`$)
and the cubic combination ($`b_3`$) in the velocileptors convention. Their
normalizations belong to this basis. [Coefficient order](multipoles_pk.h) ·
[Reference Eulerian bias conversion](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/EPT/ept_fftw.py)

**Table 3.** The 19 coefficient columns of the projected basis.

| Columns, counting from zero | Coefficients, in order |
|---|---|
| 0–5 | $`1,b_1,b_1^2,b_2,b_1 b_2,b_2^2`$ |
| 6–11 | $`b_s,b_1 b_s,b_2 b_s,b_s^2,b_3,b_1 b_3`$ |
| 12–15 | $`\alpha_0,\alpha_2,\alpha_4,\alpha_6`$ multiplying $`k^2P_{\rm ct}`$ times $`1,\mu^2,\mu^4,\mu^6`$ |
| 16–18 | $`s_0,s_2,s_4`$ multiplying $`1,k^2\mu^2,k^4\mu^4`$ |

**From sampled biases to Eulerian biases.** Let $`\sigma=\sigma_{8,\rm cb}`$
and $`f_8=\sigma_{8,\theta}/\sigma_{8,\rm cb}`$. Each rms comes from its own
linear power convolved with a spherical top-hat of radius
$`R=8\,\mathrm{Mpc}/h`$,

```math
 \sigma_R^2=\int\frac{k^2\,\mathrm{d}k}{2\pi^2}\,P(k)
 \left[\frac{3j_1(kR)}{kR}\right]^2 .
```

The project converts the DR1 primed sampled coordinates separately at
each tracer redshift. With $`b_1^L=b_{1p}/\sigma-1`$,

```math
 b_1=1+b_1^L,\quad b_2=b_{2p}/\sigma^2+\tfrac{8}{21}b_1^L,\quad
 b_s=b_{sp}/\sigma^2-\tfrac27 b_1^L,\quad b_3=3b_{3p}/\sigma^3+b_1^L .
```

In the supplied DR1 likelihood $`b_{3p}=0`$. This still gives a cubic
Eulerian contribution when $`b_1^L\ne0`$. The scalar $`f_8`$ weights the
physical counterterms; the angular power uses the scale-dependent $`f(k,z)`$.

**Counterterms and stochastic power.** For $`a_0=\alpha_{0p}`$ and
$`a_2=\alpha_{2p}`$, the four raw counterterm weights are
$`(b_1^2a_0,\ b_1 f_8(a_0+a_2),\ f_8^2a_2,\ 0)`$. Thus the raw
$`\mu^4`$ counterterm can be nonzero with only two sampled amplitudes.
The stochastic weights are
$`(P_{\rm shot}\,s_{0p},\ P_{\rm shot}f_{\rm sat}\sigma_v^2 s_{2p},\ 0)`$,
with shot noise, satellite fraction and velocity-dispersion scale from
the tracer prescription. The raw counterterm coefficients have length-squared units.
The stochastic coefficients carry power, power times length squared,
and power times length to the fourth, respectively.

The six tracers each have four explicitly sampled amplitudes
`alpha0p`, `alpha2p`, `sn0p`, `sn2p` with independent Gaussian prior
widths 12.5, 12.5, 2 and 5. A score at fixed amplitudes is conditional.
The public DR1 likelihood also supports integrating these amplitudes out,
which defines a different likelihood statistic. [DESI physical nuisance mapping](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/reptvelocileptors.py#L183-L225) ·
`likelihood/params_tracers.yaml`

## How does the survey enter the likelihood? <a name="measurement"></a>

The DESI project reads the original window $`W`$, covariance $`C`$ and
measurement $`d`$ for each tracer. The three theoretical multipoles are
stacked with $`k`$ varying first, then the reconstructed BAO distances are
appended. The full-shape projection uses AP factors at its effective
redshift. The BAO entries instead compare $`D_H/r_d`$ and $`D_M/r_d`$ to
their fiducial values at the reconstruction redshift, where $`D_H=c/H`$
and $`D_M=(1+z)D_A`$. Writing $`\alpha_\parallel`$ and $`\alpha_\perp`$
for the ratios of $`D_H/r_d`$ and $`D_M/r_d`$ to their fiducial values,
an isotropic BAO entry uses $`(\alpha_\parallel\alpha_\perp^2)^{1/3}`$;
these ratios are distinct from the full-shape dilations $`q_\parallel`$
and $`q_\perp`$ above. The Lyα block supplies two
BAO distances. The released data and their row ordering give 444
measurements across seven blocks. `data/README.md` ·
[DESI DR1 full-shape and BAO data](https://data.desi.lbl.gov/doc/releases/dr1/vac/full-shape-bao-clustering/)

The Armadillo class `IPk` owns one block. If $`B`$ stacks the three theory
multipoles of all 19 columns and $`a`$ contains the BAO ratios, it computes

```math
 m=(W_{\rm poles}B)c+W_{\rm BAO}a,\qquad
 -2\ln\mathcal L=(m-d)^\mathsf T C^{-1}(m-d)+\mathrm{constant}.
```

At fixed cosmology, both window products can be reused as $`c`$ varies.
The likelihood factors the **correlation** matrix, scaling each residual
by its measured standard deviation before the triangular solve. This
keeps dimensional powers and dimensionless distances on comparable
numerical scales and preserves the off-diagonal power–BAO covariance.
The seven conditional log likelihoods add over the released blocks.
[Armadillo measurement class](likelihood_interface.cpp) ·
[Public joint likelihood](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/blob/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya/desi_fs_bao_all.py)

## Which interface should a project use? <a name="interfaces"></a>

In a Cocoa checkout the companion DESI project selects the cosmological
provider, installs the shared spectra, supplies survey inputs and
registers the Python bindings. A project using this directory can call
the following interfaces according to the inputs already available.

**Table 4.** The callable entry points: each row names one interface and its inputs and result.

| Entry point | Inputs and result |
|---|---|
| [`rept_power_templates_interface`](rept_interface.hpp) | The production theory call. It reads the installed cold density, takes velocity and geometry, and returns the projected basis and the two rms values per tracer. The Armadillo cube is $`(n_k,19,3n_z)`$ with slice $`3i_z+i_\ell`$. |
| [`prepare_rept_interface`](rept_interface.hpp) | Prepares the full/smooth spectra, growth, normalizations and both anchor moment tables. The production caller supplies extrema of the AP dilations to cover the required intrinsic grid. |
| [`rept_spectra_wrapper`](rept_wrapper.cpp) | Exposes these quantities by name for notebooks on the requested, unmapped interval. It calls the same preparation with unit dilation bounds. |
| [`pt_rept_moments`](pt_rept.h) | Takes explicit endpoint-inclusive, log-uniform anchor arrays and the linear subtractions on the output grid. Returns two loop-only tables with C row order $`[31][n_k]`$ and the BAO variance. |
| [`multipoles_rept`](multipoles_pk.h) | Projects caller-supplied tables, powers, $`f(k)`$, growth ratio, variance and AP factors for one tracer. This raw-table call replays interpolation on the supplied grid. |
| [`IPk`](likelihood_interface.hpp) | Installs one measurement with `set_data`, projects with `set_basis`, combines updated coefficients and scores the resulting model. |

The second rms is the velocity rms $`\sigma_{8,\theta}`$, stored as
`fsigma8` in `ReptAnchor`. The DESI Python binding returns the basis ordered
$`[n_z,3,19,n_k]`$. To form the raw matrix for a tracer's window, group
all $`k`$ for each multipole and keep the 19 coefficients as columns.
The project notebook wrapper obtains tracer coefficients from the actual
likelihood. The C kernels do not start a cosmological provider. `interface/interface.cpp` ·
`interface/cosmolike_desi_notebook_wrappers.py`

## Which numerical settings change the prediction? <a name="accuracy"></a>

The core resolves a sampling count from global `accuracyboost` times
the corresponding local factor. Core unit factors reproduce the grid
sizes of the released theory. The DESI sampling configuration refines
the intermediate input grid. All local factors reset to one. The getters
combine the current values, so changing setter order applies each factor
exactly once. The angular rule uses the separate global
`integration_accuracy` level. [Resolution rules](accuracy_pk.cpp) ·
`likelihood/full_shape_bao.yaml`

**Table 5.** The local sampling options with their unit and DESI counts.

| Local option | Unit count | DESI sampling count |
|---|---:|---:|
| `pk_input_accuracyboost` — intermediate density and velocity | 500 | 3993 |
| `pk_smooth_accuracyboost` — acoustic envelope | 1024 | 1024 |
| `pk_norm_accuracyboost` — top-hat rms | 1024 | 1024 |
| `pk_loop_accuracyboost` — logical loop transform | 4000 | 4000 |
| `pk_table_accuracyboost` — observed projection table | 200 | 200 |
| `integration_accuracy_pk_mu` — full angular order | 8 | 8 |

For an endpoint-inclusive grid with baseline $`N_0`$ and net sampling
factor $`A`$, the number of nodes is $`\lceil N_0 A\rceil`$ for
$`0<A\leq1`$ and $`1+(N_0-1)2^{\lceil\log_2 A\rceil}`$ for $`A>1`$.
Thus the production input multiplier of eight retains every original
node and gives $`1+499\times8=3993`$ nodes. The periodic normalization
transform rounds $`\lceil N_0 A\rceil`$ up to a power of two. The loop
workspace pads the logical loop grid separately for FFTW. Explicit raw
loop arrays set their own logical size.

The integer angular level $`L`$ is the global `integration_accuracy` and
$`b_\mu`$ is the local `integration_accuracy_pk_mu`. The full
Gauss–Legendre order is

```math
N_\mu=2\left\lceil\frac{8\,2^{\min(|L|,10)}b_\mu}{2}\right\rceil .
```

The implementation accepts even orders from 8 through 8192. Reflection
symmetry gives four hemisphere evaluations at the unit full order of eight.

For a windowed prediction difference $`\delta m`$ and survey covariance
$`C`$, the numerical criterion is $`\Delta\chi^2=\delta m^{\mathsf T}C^{-1}\delta m<0.2`$.
At 50 broad and Fisher-focused cosmologies with fixed tracer parameters,
the adopted input grid gives a largest $`\Delta\chi^2=0.012`$ relative
to the finer recorded reference. This refinement resolves
the endpoint slope of the log-grid continuation. The fixed public replay
retains its 500-node input to compare identical numerical prescriptions.
The highest-resolution reference and its independent refinement checks
are recorded with the sampled cosmologies. `tests/data_vector/README.md`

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

The forward FFT, multiplication by these coefficients and inverse FFT
give all sampled separations together. The native code precomputes the
kernel, its low-ringing grid shift, interpolation offsets and input/output
weights for each required order. The shift matches the transform's endpoint
phases to reduce oscillations from the periodic boundary. Products of
correlations at a common
separation supply the loop integrands. A second set of radial transforms
takes those products back to wavenumber. [Native transforms](pt_rept.c) ·
[Hamilton, 2000, FFTLog appendix](https://arxiv.org/abs/astro-ph/9905191) ·
[Schmittfull, Vlah & McDonald on radial transforms in perturbation theory](https://arxiv.org/abs/1603.04405)

One outer OpenMP team at a time distributes independent full and smooth
correlations and then transforms the resulting loop terms. Each worker
executes the same serial FFTW plans on its own aligned real and complex
buffers. Contiguous grids allow SIMD multiplication by the weights
(one processor instruction acting on several adjacent values).
Conjugating the Fourier product reflects the padded input. For an odd
logical length, the inverse crop uses the right padding, one sample
shorter than the left. [FFTW new-array execution contract](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html) ·
[CosmoLike non-Limber implementation](../cosmo2D.c) ·
[Temporary row storage](scratch_pk.h)

## What can be reused safely? <a name="state"></a>

The endpoint pair, logical count and team size determine whether the
loop workspace can be reused. Every call refills the cosmology-dependent
full and smooth rows. The normalization transform owns a second cache
keyed by its grid count. The multipole projector owns its per-call
scratch. Armadillo and the BLAS linear-algebra routines it calls run
serially for the small algebra operations while the native outer loops
own their OpenMP teams.

Callers serialize computation, reconfiguration and reset. The Python
binding retains the interpreter lock while calling the shared workspace.
A new project’s `initial_setup` binding must call `reset_pk_accuracy`
to restore every local factor, `reset_pt_rept` to release the loop
workspace and its plans, and `reset_rept_sigma8` to release the rms
workspace and its plans. When the shared power, cosmology, geometry or
effective numerical settings change, the project refreshes its windowed
basis. Replacing a measurement validates its new dimensions, finite values
and covariance factor before installation; a successful replacement
invalidates its previous basis. `interface/interface.cpp` ·
`tests/data_vector/test_cache_consistency.py`

The public C++ layer reports incompatible inputs or a failed covariance
factorization with exceptions. Low-level C kernels also contain fatal
checks, including invalid grids, nested OpenMP entry to the loop kernel
and nonfinite transforms. Embedded callers should validate shapes,
units, positive power for logarithmic interpolation and supported grids, and
serialize access before entering these kernels. [Loop input checks](pt_rept.c) ·
[Survey input checks](likelihood_interface.cpp)

## How can users verify a calculation? <a name="checks"></a>

Assume Cocoa and the DESI project interface have been compiled, the Cocoa
Conda environment is active, and the working directory is `cocoa/Cocoa`.
The project's `tests/README.md` describes each check in detail.

**Step :one:**: Activate Cocoa's project and library paths.

```bash
source start_cocoa.sh
```

**Step :two:**: Set the OpenMP thread count for each worker and give BLAS
one thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:**: Run the native tests, including analytic limits, public
spectra, original data windows, AP coverage and state changes.

```bash
python -m pytest -q -s projects/desi/tests/data_vector
```

Each comparison answers a different question.

- **Implementation.** Supplying the same anchor inputs, tracer kinematics
  and matched projection resolution compares native moments and the
  survey calculation with independent velocileptors predictions. A
  separately stored public example runs the native CAMB-to-likelihood
  path at the public settings. `tests/frozen/dr1_release_reference.json`
- **Native numerical accuracy.** Varying grids with fixed provider
  spectra measures $`\delta m^\mathsf T C^{-1}\delta m`$ after the window.
  A Gaussian convolution tests the transform separately from the survey.
  A fixed-point agreement does not by itself establish accuracy at other
  cosmologies. `tests/data_vector/README.md`
- **Provider accuracy.** Matching the acoustic angle, physical densities
  and nuisance parameters, then evaluating the full EMUL2 and independent
  CAMB routes, includes errors in geometry, cold power, velocities and
  any external CMB likelihood. This tests provider predictions at
  the selected points. `tests/data_vector/README.md`
- **Parameter derivatives.** The Fisher forecast compares five-point
  derivatives and exact linear nuisance responses under numerical
  refinement. Its estimated changes in figure of merit measure sensitivity
  to derivative noise. Marginalized posterior constraints require
  matching priors, likelihoods and converged chains. `tests/data_vector/README.md`

## Acknowledgements and software notices <a name="credits"></a>

We thank **Shi-Fan Chen, Zvonimir Vlah, Martin White and the
velocileptors contributors** for making their redshift-space perturbation
theory and its implementation available. Their Eulerian density and
velocity moment kernels, spherical transforms, Eulerian bias basis and
IR-resummed REPT projection are the direct scientific and algorithmic
basis for the port in this directory. The package also contains a
complementary Lagrangian calculation. Users of this module should cite
the Eulerian velocity-statistics paper along with Cocoa/CosmoLike.
[Chen, Vlah & White, 2020](https://doi.org/10.1088/1475-7516/2020/07/062) ·
[velocileptors reference implementation](https://github.com/sfschen/velocileptors/tree/83d82aec331fc2e19ffac3891e2f2bf27927a722)

We thank the **cosmoprimo contributors** for the peak-average BAO
envelopes, spectrum interpolation and squared top-hat transform used by
the public wrapper. Daniel Eisenstein and Wayne Hu developed the
analytic transfer functions used here to define the smooth reference
shape. Cite the smoothing implementation and the original transfer
function work when using this construction. The cosmoprimo filter follows
a simplified peak-average prescription credited to Samuel Brieden,
Héctor Gil-Marín and Licia Verde. [Peak-average method, Appendix D](https://arxiv.org/abs/2204.11868) · [cosmoprimo interpolation](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/interpolator.py) ·
[Squared top-hat transform](https://github.com/cosmodesi/cosmoprimo/blob/fec335417f23d43e87be54aded6cc50a4c43f382/cosmoprimo/fftlog.py#L381) ·
[Eisenstein & Hu, 1998](https://arxiv.org/abs/astro-ph/9709112)

The spherical transforms in velocileptors build on Yin Li’s **mcfit** and
the logarithmic Fourier–Bessel transform introduced by Talman and developed
for cosmological transforms by Andrew Hamilton. FFTW supplies the real-to-complex and inverse
transforms. The native port implements its array layout, plan reuse,
parallel work distribution and window application in CosmoLike.
[Upstream spherical transform and credits](https://github.com/sfschen/velocileptors/blob/83d82aec331fc2e19ffac3891e2f2bf27927a722/velocileptors/Utils/spherical_bessel_transform_fftw.py) ·
[mcfit](https://github.com/eelregit/mcfit) · [FFTLog history and references](https://jila.colorado.edu/~ajsh/FFTLog/) ·
[Frigo & Johnson on FFTW](https://www.fftw.org/fftw-paper-ieee.pdf)

We thank **the DESI Collaboration** for the DR1 observations, survey
windows, covariances, fiducial conventions and the public likelihood
which make a numerical comparison possible. Analyses using these
measurements should acknowledge DESI and cite its full-shape measurement
and cosmological interpretation papers alongside the modeling and
software references. [DESI full-shape measurements](https://arxiv.org/abs/2411.12021) ·
[DESI full-shape cosmological constraints](https://arxiv.org/abs/2411.12022) ·
[DR1 data release](https://arxiv.org/abs/2503.14745) ·
[Pinon et al. on window modeling with angular cuts](https://arxiv.org/abs/2406.04804) ·
[Public likelihood](https://github.com/cosmodesi/desi-kp-cosmological-likelihoods/tree/7d51f4f86dc3bee6bf10f1a684913c943a89a844/dr1/cobaya)

**Redistribution notices.** The velocileptors material carries an MIT
notice and the cosmoprimo material carries a BSD 3-Clause notice.
Their original copyright and license texts accompany this port. They
are separate from the scholarly citations. DESI distributes its data under
CC BY 4.0 and provides an acknowledgement for publications and derived
works. [DESI attribution and data terms](https://data.desi.lbl.gov/doc/acknowledgments/) · [velocileptors license](LICENSE.velocileptors) · [cosmoprimo license](LICENSE.cosmoprimo)
