# CMB lensing: cross correlations and the auto spectrum

## Table of contents

1. [What does this directory compute?](#overview)
2. [Which file computes each stage?](#files)
3. [The CMB-lensing kernel](#kernel)
4. [The Limber spectra gk, ks and kk](#spectra)
5. [Real-space correlations and the map filter](#real_space)
6. [The kk band powers](#bandpowers)
7. [Scale-cut responses of ks](#scale_cuts)
8. [The joint data vector](#data_vector)
9. [How Python calls the module](#contract)
10. [How the module relates to the core](#core)
11. [Which projects compile the module?](#projects)
12. [How is the module tested?](#tests)
13. [References](#references)

Paths beginning with `interface/`, `likelihood/` or `tests/` refer to the
DES Y1 x Planck project (`Cocoa/projects/desy1xplanck/` of an installed
Cocoa checkout). Links to C and C++ files point inside this core
repository.

## What does this directory compute? <a name="overview"></a>

The cosmic microwave background (CMB) was emitted at redshift
$`z\approx1090`$. On its way to us, its light is deflected by all the
matter in between. The **lensing convergence** $`\kappa`$ measures the
resulting magnification of the CMB pattern; CMB experiments reconstruct
maps of $`\kappa`$ from their temperature and polarization data.

Because $`\kappa`$ traces the projected matter, it correlates with the
positions and the shapes of the galaxies of a galaxy survey. Table 1
lists the three statistics of this directory. The letters follow the
core's convention: g is a galaxy position, s a galaxy shape (shear) and
k the CMB convergence.

**Table 1.** The CMB-lensing statistics, their physical question and the
C function that computes each.

| Statistic | Physical question | Symbol | C function |
| --- | --- | --- | --- |
| Galaxy–CMB lensing (gk) | How does the convergence correlate with galaxy positions? | $`w_{gk}(\theta)`$ | `w_gk_tomo` |
| CMB lensing–shear (ks) | How does the convergence correlate with galaxy shapes? | $`w_{ks}(\theta)`$ | `w_ks_tomo` |
| CMB-lensing auto spectrum (kk) | How strongly does the convergence fluctuate on each angular scale? | $`C^{kk}_\ell`$ | `C_kk_limber` |

Together with the cosmic shear (ss), galaxy–galaxy lensing (gs) and
galaxy clustering (gg) of the core, these statistics form the six blocks
of the **6x2pt** [joint data vector](#data_vector).

The module works in the core's units: comoving distance $`\chi`$ in
$`c/H_0`$ and wavenumber $`k`$ in $`(c/H_0)^{-1}`$. The scale-cut
functions take wavenumbers in $`h/\mathrm{Mpc}`$, and the interface takes
the beam width in arcminutes and stores it in radians.

## Which file computes each stage? <a name="files"></a>

Five C files compute the physics and three C++ files connect it to
Python. Each name is the name of the core file it extends plus `_cmb`, so
the object files in a project's flat `interface/` folder never collide.
Table 2 lists every source and header pair.

**Table 2.** The sources of this directory and what each computes.

| Source and header | What it computes |
| --- | --- |
| [structs_cmb.c](./structs_cmb.c), [header](./structs_cmb.h) | The global `cmb` struct (`CMBparams`): the three probe flags, the three accuracy factors, the beam width, the HEALPix window, the multipole range of the real-space sums, the band-power settings and the cache key `cmb.random`. `reset_cmb_struct` restores the defaults. |
| [redshift_spline_cmb.c](./redshift_spline_cmb.c), [header](./redshift_spline_cmb.h) | `g_cmb`, the lensing efficiency of the CMB source plane. |
| [radial_weights_cmb.c](./radial_weights_cmb.c), [header](./radial_weights_cmb.h) | `W_k`, the CMB convergence kernel. |
| [cosmo2D_cmb.c](./cosmo2D_cmb.c), [header](./cosmo2D_cmb.h) | The Limber spectra $`C^{gk}_\ell`$, $`C^{ks}_\ell`$ and $`C^{kk}_\ell`$, the beam and pixel filters (`beam_cmb`, `w_pixel`) and the real-space $`w_{gk}`$ and $`w_{ks}`$. |
| [cosmo2D_scuts_cmb.c](./cosmo2D_scuts_cmb.c), [header](./cosmo2D_scuts_cmb.h) | The wavenumber responses of $`C^{ks}_\ell`$ and $`w_{ks}`$ for the physical scale cuts. |
| [generic_interface_cmb.cpp](./generic_interface_cmb.cpp), [header](./generic_interface_cmb.hpp) | The production interface: the class `IPCMB`, a C++ front end to `cmb` that records which settings were loaded; the setup functions of Table 5; and the CMB blocks of the data vector (`append_cmb_blocks`, `fill_cmb_blocks`, `calibrate_cmb_blocks`). |
| [cosmo2D_wrapper_cmb.cpp](./cosmo2D_wrapper_cmb.cpp), [header](./cosmo2D_wrapper_cmb.hpp) | Notebook versions of $`w_{ks}`$, $`C^{gk}_\ell`$, $`C^{ks}_\ell`$ and $`C^{kk}_\ell`$, at one multipole or for arrays. |
| [cosmo2D_scuts_wrapper_cmb.cpp](./cosmo2D_scuts_wrapper_cmb.cpp), [header](./cosmo2D_scuts_wrapper_cmb.hpp) | Notebook versions of the ks responses of the [scale cuts](#scale_cuts). |

## The CMB-lensing kernel <a name="kernel"></a>

The CMB is a single source plane at the comoving distance
$`\chi_*=\chi(z=1090)`$. Matter at distance $`\chi`$ deflects its light
with the lensing efficiency

```math
g_\mathrm{cmb}(\chi)=\frac{f_K(\chi_*-\chi)}{f_K(\chi_*)},
```

where $`f_K`$ is the transverse comoving distance ($`f_K(\chi)=\chi`$ in
a flat universe). The convergence kernel is

```math
W_\kappa(\chi)=\frac{3}{2}\,\Omega_m\,\frac{f_K(\chi)}{a}\,g_\mathrm{cmb}(\chi),
```

with $`\Omega_m`$ the matter density parameter and $`a`$ the scale
factor. Distances are in units of $`c/H_0`$, so the usual factor
$`(H_0/c)^2`$ equals one. In the code both functions take the scale
factor: `g_cmb(a)` and `W_k(a, fK)`.

## The Limber spectra gk, ks and kk <a name="spectra"></a>

All three spectra use the Limber approximation at every multipole. Each
has the form $`C^{AB}_\ell=\int d\chi\,W_A W_B\,P(k,a)/f_K^2`$ at
$`k=(\ell+1/2)/f_K`$, with $`W_\kappa`$ as one or both weights. The code
multiplies it by the curved-sky multipole factors of
[Chisari et al.](https://arxiv.org/abs/1812.05995):
$`\ell(\ell+1)/(\ell+1/2)^2`$ for each convergence field and
$`\sqrt{(\ell-1)\ell(\ell+1)(\ell+2)}/(\ell+1/2)^2`$ for a shear field.

- **gk**, one spectrum per lens bin: the galaxy weight carries linear
  bias and magnification, and the one-loop bias terms when the galaxy
  model has them. Halo-occupation galaxies and the orientation-dependent
  selection $`A_\mathrm{sel}`$ stop the run with an error.
- **ks**, one spectrum per source bin: the lensing of the sources minus
  their intrinsic alignment. Only the linear alignment amplitude enters,
  under every alignment model; the one-loop TATT terms have no
  convergence counterpart in the code.
- **kk** gives the convergence auto spectrum from today to the
  last-scattering surface, with no tomographic index. The part behind
  z = 40 is a closed form that assumes matter domination.

The gk code has a redshift-space row, gated by the file-scope switch
`include_RSD_GK`. The switch is 0 and has no setter, so the gk spectra
carry no redshift-space distortions.

The quadrature nodes of each integral follow the global
`integration_accuracy` level times a per-probe factor,
`integration_accuracy_gk`, `_ks` or `_kk`. The project's combined
accuracy setter passes them to `apply_cmb_accuracy_boost`, which stores
them in `cmb`. As in the core, multipoles below `Ntable.LMIN_tab` use
exact quadrature, and higher multipoles interpolate a tabulated spectrum.

## Real-space correlations and the map filter <a name="real_space"></a>

A CMB-lensing map is smoothed by the instrument beam and divided into
the pixels of the HEALPix sphere grid; a measured cross correlation
inherits both effects. The code therefore multiplies each $`C_\ell`$ by a
filter $`F_\ell=B_\ell W_\ell`$ before the sum over multipoles.

- The beam is Gaussian, $`B_\ell=\exp[-\ell(\ell+1)\sigma^2]`$ with
  $`\sigma=\mathrm{FWHM}/\sqrt{16\ln2}`$, and zero outside the multipole
  range of the sum. A zero width leaves the map unsmoothed.
- The pixel window $`W_\ell`$ is read from a table with at least two
  columns, one row per multipole: row $`\ell`$ of the **second** column is
  $`W_\ell`$, the first column (normally $`\ell`$ itself) is ignored, and
  the window is zero beyond the last row. A file written in
  $`(W_\ell, \ell)`$ order passes every check and loads the $`\ell`$
  column as the window, so keep the window in the second column.

The real-space correlation of angular bin $`i`$ is
$`w(\theta_i)=\sum_\ell P_{i\ell}\,F_\ell\,C_\ell`$, where $`P_{i\ell}`$
is the bin-averaged Legendre kernel of the core. $`w_{gk}`$ uses the
spin-0 kernel of $`w(\theta)`$ and $`w_{ks}`$ the spin-2 kernel of
$`\gamma_t(\theta)`$. Both are Limber only: the notebook argument
`limber = 0` stops with an error.

`init_cmb_cross_correlation(lmin, lmax, fwhm, healpixwin_filename)` sets
the multipole range (`lmin` may be zero), the beam width in arcminutes
and the pixel-window file.

## The kk band powers <a name="bandpowers"></a>

A measured CMB-lensing auto spectrum comes as **band powers**: weighted
sums of $`C^{kk}_\ell`$ over multipole bands. With the binning matrix
$`M`$ of the measurement and its per-band offset $`o_b`$, the prediction
of band $`b`$ is

```math
\hat C^{kk}_b=\sum_{\ell=\ell_\mathrm{min}}^{\ell_\mathrm{max}} M_{b\ell}\,C^{kk}_\ell-o_b.
```

`init_cmb_auto_bandpower(nbins, lmin, lmax, binning_matrix,
theory_offset, alpha)` loads $`M`$ (`nbins` rows and
`lmax - lmin + 1` columns) and the offsets; an empty offset file name
gives zero offsets. Without band powers, kk is $`C^{kk}_\ell`$ at the
band centers of the project's Fourier binning.

The kk covariance is often estimated from $`N_\mathrm{sim}`$ simulations.
The inverse of such an estimate is biased high by the factor $`1/\alpha`$,
with $`\alpha=(N_\mathrm{sim}-N_b-2)/(N_\mathrm{sim}-1)`$ and $`N_b`$ the
number of bands ([Hartlap et al.](https://arxiv.org/abs/astro-ph/0608064)).

The likelihood computes $`\alpha`$ and passes it. The measurement class
`IP` divides the kk block of the covariance by $`\alpha`$ before the
inversion. When kk has no covariance with the other blocks, this
multiplies the kk block of the inverse by $`\alpha`$.

> **Note** If `init_cmb_auto_bandpower` fails while it reads its files,
> the band powers are cleared and the kk block leaves the layout; the
> module never falls back to the unbinned spectrum. A later valid call,
> or `initial_setup` through `reset_cmb`, restores kk. The gk and ks
> settings are kept.

## Scale-cut responses of ks <a name="scale_cuts"></a>

The response function of the core's
[physical scale cuts](../README.md#physical-scale-cuts) also serves ks.
It measures which wavenumbers build up each multipole of $`C^{ks}_\ell`$
(`dlnC_ks_dlnk_tomo_limber`, `RF_C_ks_tomo_limber_work`) and each angular
bin of $`w_{ks}`$, with the map filter (`dlnw_ks_dlnk_tomo`,
`RF_w_ks_tomo_limber_work`).

Each pair $`(k,\ell)`$ maps to the single Limber distance
$`\chi=(\ell+1/2)/k`$. A distance outside the support of a source bin
gives zero for that bin. The gk and kk statistics have no scale-cut
response.

## The joint data vector <a name="data_vector"></a>

The joint vector stacks six blocks in the order ss, gs, gg, gk, ks, kk:
the core's 3x2pt layout (`layout_3x2pt`) followed by the blocks of
`append_cmb_blocks` (Table 3). The gk and ks blocks need real-space
angular bins; a prediction without them stops with an error. Masked
entries are zero.

**Table 3.** The CMB blocks of the joint data vector, in order.

| Block | Rows | Factor applied |
| --- | --- | --- |
| gk | angular bins × lens bins | none |
| ks | angular bins × source bins | $`1+m_i`$, the shear calibration of source bin $`i`$ |
| kk | the band powers, or the Fourier bins without band powers | none; the covariance block is divided by $`\alpha`$ |

`init_probes_cmb` selects the blocks by name (Table 4). Letter case and
surrounding spaces do not matter. Any other name goes to the core's
`init_probes` and turns the three CMB blocks off.

**Table 4.** The probe names of `init_probes_cmb` and the blocks each
turns on.

| Name | Blocks |
| --- | --- |
| `6x2pt` | ss, gs, gg, gk, ks, kk |
| `5x2pt` | ss, gs, gg, gk, ks |
| `3x2pt_ks_gk_kk` | gk, ks, kk |
| `3x2pt_ss_sk_sk` | ss, ks, kk |
| `2x2pt_ss_sk` | ss, ks |
| `2x2pt_ss_gk` | ss, gk |
| `2x2pt_ss_kk` | ss, kk |

## How Python calls the module <a name="contract"></a>

The DES Y1 x Planck project registers the Python names of Table 5 in its
`interface/interface.cpp`. Its likelihood
(`likelihood/_cosmolike_prototype_base.py`) calls them in a fixed order,
because the block sizes depend on every setting before `init_data_real`.

**Setup, once per model:**

1. `initial_setup()` resets the core state and then calls `reset_cmb()`,
   which restores the `cmb` defaults, clears the loaded-settings flags of
   `IPCMB` and draws a fresh table key.
2. `init_probes(possible_probes)` selects the blocks by a name of
   Table 4.
3. The core setup of any project: angular binning, accuracy settings
   (`init_accuracy_boost`, which also takes the three CMB factors) and
   the galaxy redshift distributions.
4. `init_cmb_cross_correlation(lmin, lmax, fwhm, healpixwin_filename)`
   with the dataset keys `lmin_kx`, `lmax_kx`, `fwhm_kx` and
   `healpix_win_func_kx_file`.
5. `init_cmb_auto_bandpower(nbins, lmin, lmax, binning_matrix,
   theory_offset, alpha)` with the dataset keys `nbp_kk`, `lminbp_kk`,
   `lmaxbp_kk`, `binmat_kk_file` and `offset_kk_file`, and $`\alpha`$
   computed from `hartlap_nvar_kk`.
6. `init_data_real(COV, MASK, DATA)` loads the measurement with the
   six-block layout.

**Each likelihood evaluation:** set the cosmology and nuisance
parameters as in any project, then call `compute_data_vector_masked()`
for the prediction and `compute_chi2(datavector)` for $`\chi^2`$.

**Table 5.** The Python names of the CMB module, by purpose.

| Purpose | Python names |
| --- | --- |
| Setup | `initial_setup`, `init_probes`, `init_accuracy_boost`, `init_accuracy_boost_cmb`, `init_cmb_cross_correlation`, `init_cmb_auto_bandpower`, `init_data_real` |
| Likelihood | `compute_data_vector_masked`, `compute_chi2` |
| Notebooks | `w_ks_tomo`, `C_ks_tomo_limber`, `dlnC_ks_dlnk_tomo_limber`, `rf_C_ks_tomo_limber`, `dlnw_ks_dlnk_tomo`, `rf_w_ks_tomo` |

The notebook wrappers of $`C^{gk}_\ell`$ and $`C^{kk}_\ell`$ exist in
`cosmo2D_wrapper_cmb.cpp` but have no Python binding.

## How the module relates to the core <a name="core"></a>

The module is built on the core. Its C files include the core headers
and call the core for:

- distances, growth and the matter power (`cosmo3D.c`);
- the galaxy and shear kernels, the n(z) and the galaxy bias
  (`radial_weights.c`, `redshift_spline.c`, `bias.c`), the alignment
  amplitudes (`IA.c`) and the one-loop bias tables (`pt_cfastpt.c`);
- the Limber quadrature nodes and the Legendre sums (`cosmo2D.c`) and the
  scale-cut helpers (`cosmo2D_scuts.c`).

The C++ files use the cache-key generator of `basics_interface.hpp` and
the data-vector layout, the probe setter and the measurement class `IP`
of `generic_interface.cpp`.

No core file includes a header of this directory, and the core never
calls the module. The project composes the two in its
`interface/interface.cpp`:

- its `initial_setup` calls the core `initial_setup` and then
  `reset_cmb`;
- its `init_accuracy_boost` validates the global controls, then calls
  the core and CMB `apply_*_accuracy_boost` functions before refreshing
  the shared cache key;
- its `init_probes` is `init_probes_cmb`;
- its layout appends the CMB blocks after the core's 3x2pt blocks, and
  its prediction fills and calibrates both.

**Cached tables.** `init_cmb_cross_correlation` and
`init_cmb_auto_bandpower` draw a fresh key `cmb.random`, and the real-space
tables that depend on the CMB settings rebuild. The standalone
`init_accuracy_boost_cmb` refreshes `Ntable.random` and `cmb.random`;
the project's combined setter refreshes the shared key after applying
all module settings. `reset_cmb` also refreshes the keys. `g_cmb`
recomputes the distance to the CMB when the cosmology changes.

## Which projects compile the module? <a name="projects"></a>

One Cocoa project compiles the module: DES Y1 x Planck, whose
likelihoods (for example `combo_6x2pt`, `combo_3x2pt_ks_gk_kk` and
`combo_3x2pt_ss_sk_sk`) evaluate the joint vector. No other project
compiles it.

A project adds the module in four steps:

1. Append the five C sources to `CSOURCES`, and their objects to
   `OBJECTC`, of `interface/MakefileCosmolike`:

   ```make
   ${ROOTDIR}/external_modules/code/cosmolike/cmb_data_vector/structs_cmb.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cmb_data_vector/redshift_spline_cmb.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cmb_data_vector/radial_weights_cmb.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cmb_data_vector/cosmo2D_cmb.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cmb_data_vector/cosmo2D_scuts_cmb.c \
   ```

2. Append `generic_interface_cmb.cpp`, `cosmo2D_wrapper_cmb.cpp` and
   `cosmo2D_scuts_wrapper_cmb.cpp`, with the same folder, to `CPPSOURCES`
   and their objects to `OBJECTCPP`.
3. In `interface/interface.cpp`, include the headers, register the names
   of Table 5 and compose the core and module calls as in
   [How the module relates to the core](#core). The DES Y1 x Planck
   project's `interface.cpp` is the template.
4. In the likelihood, follow the call order of
   [How Python calls the module](#contract).

## How is the module tested? <a name="tests"></a>

The tests of the module run in the DES Y1 x Planck project. Its tests
guide (`tests/data_vector/README.md`) gives the commands; the CMB checks
are:

- the frozen examples and their reference $`\chi^2`$
  (`tests/data_vector/test_examples.py`);
- the likelihood against its data, with the band-power covariance scale
  (`tests/data_vector/test_native_likelihood.py`);
- the quadrature of gk, ks and kk and a failed band-power reload
  (`tests/data_vector/test_projection_quadrature.py`);
- cache invalidation and setting sequences, including the CMB accuracy
  factors and a change of the source-bin count
  (`tests/data_vector/test_cache_consistency.py`,
  `tests/data_vector/test_cache_transitions.py`).

The shared setting sequences of
[harness.py](../../shared_test_units/harness.py) also read `w_ks_tomo`
and `C_ks_tomo_limber` when a project binds them.

## References <a name="references"></a>

- N. E. Chisari et al., the Core Cosmology Library, source of the
  curved-sky multipole factors:
  [arXiv:1812.05995](https://arxiv.org/abs/1812.05995).
- C. Doux et al., the response function of the physical scale cuts:
  [arXiv:2011.06469](https://arxiv.org/abs/2011.06469).
- J. Hartlap, P. Simon and P. Schneider, the debiasing factor of an
  inverse covariance estimated from simulations:
  [arXiv:astro-ph/0608064](https://arxiv.org/abs/astro-ph/0608064).
