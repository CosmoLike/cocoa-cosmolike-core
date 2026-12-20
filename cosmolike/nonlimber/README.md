# Non-Limber galaxy clustering and galaxy–galaxy lensing

## Table of contents

1. [What does non-Limber mean?](#overview)
2. [Which file holds each piece?](#files)
3. [The FKEM split and the low-rank route](#routes)
4. [How the calls flow](#calls)
5. [The controls](#controls)
6. [How a project uses the folder](#projects)
7. [References](#references)

Links to C and C++ files point inside this core repository. The
[core source guide](../README.md) describes the Limber code and the
rest of the angular prediction.

## What does non-Limber mean? <a name="overview"></a>

An angular spectrum $`C_\ell`$ projects the three-dimensional power
spectrum $`P(k)`$ along the line of sight. The exact projection is a
double integral over two comoving distances $`\chi_1`$ and $`\chi_2`$,
with one spherical Bessel function $`j_\ell(k\chi)`$ for each.

The **Limber approximation** replaces the two Bessel functions by one
wavenumber, $`k=(\ell+1/2)/\chi`$, and leaves a single radial integral.
It is accurate when the radial kernels are broad compared with the
transverse scale. It fails at low multipoles for narrow redshift bins and
for kernels that overlap, as in galaxy clustering (gg) and galaxy–galaxy
lensing (gs).

The **non-Limber** route keeps the Bessel functions below a multipole
cap, 150 by default. Above the cap the spectra are Limber. Cosmic shear
and the CMB-lensing spectra are Limber at every multipole; the cluster
module has its own non-Limber projections, which use the transforms of
this folder.

**FFTLog** evaluates the Bessel integrals fast. It samples each radial
kernel on a grid uniform in $`\ln\chi`$ and takes one fast Fourier
transform. Each multipole is then a product with an analytic
Gamma-function kernel and one inverse transform. The forward transform
does not depend on $`\ell`$, so it runs once; the inverse transforms run
in blocks of 16 multipoles.

In real space, a lens bin of $`w(\theta)`$ or a lens–source pair of
$`\gamma_t(\theta)`$ leaves the non-Limber route early. After each block
of multipoles, once its spectrum agrees with Limber within a tolerance,
it takes the Limber values. The Fourier-space spectra never exit early.

## Which file holds each piece? <a name="files"></a>

The folder has four source and header pairs (Table 1). Both routes use
the transforms of `cosmo2D_nonlimber.c`. One call crosses between the
route files: the Fourier-space clustering entry of the FKEM file passes
to the low-rank file when that route is on.

**Table 1.** The files of `nonlimber/` and what each holds.

| Source and header | What it holds |
| --- | --- |
| [cosmo2D_nonlimber.c](cosmo2D_nonlimber.c), [header](cosmo2D_nonlimber.h) | The FFTLog phases that both routes and the cluster module use (`cfftlog_ells_p1`, `cfftlog_ells_p2`, `cfftlog_ells_p2_lowrank`), the nonlinear Kaiser rows, the early-exit tolerances (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) and the Fourier-space cross-pair clustering block (`C_gg_cross_tomo_ells`). |
| [cosmo2D_nonlimber_fkem.c](cosmo2D_nonlimber_fkem.c), [header](cosmo2D_nonlimber_fkem.h) | The FKEM route: clustering (`C_cl_tomo` in real space, `C_gg_tomo_ells` in Fourier space), galaxy–galaxy lensing (`C_gs_tomo`, `C_gs_tomo_ells`) and the FKEM cross pairs. |
| [cosmo2D_nonlimber_svd.c](cosmo2D_nonlimber_svd.c), [header](cosmo2D_nonlimber_svd.h) | The low-rank clustering route: the setter `set_lowrank_DD_GG`, the per-bin decomposition, `C_cl_tomo_lowrank`, its Fourier entry `C_gg_tomo_lowrank_ells`, and the constant-power correction of the scale-cut window (`C_gg_kwindow_white_noise_ells`). |
| [cosmo2D_nonlimber_interface.cpp](cosmo2D_nonlimber_interface.cpp), [header](cosmo2D_nonlimber_interface.hpp) | The C++ controls of Table 2, which each project registers in Python. |

The switches that both routes read (the low-rank and nonlinear Kaiser
flags, the cross-pair list and the wavenumber window of the scale cuts)
live in [structs.c](../structs.c), with their getters. `initial_setup`
resets them.

## The FKEM split and the low-rank route <a name="routes"></a>

FFTLog can project only a spectrum whose redshift dependence factorizes:
one function of $`k`$ times one function of redshift for each transform
row. The two routes differ in how they meet this condition.

**FKEM**, the split of
[Fang, Krause, Eifler & MacCrann](https://arxiv.org/abs/1911.11947), is
the default for gg and gs:

```math
C_\ell=C_\ell^{\mathrm{FFTLog}}[P_\mathrm{lin}]+C_\ell^{\mathrm{Limber}}[P_\mathrm{NL}]-C_\ell^{\mathrm{Limber}}[P_\mathrm{lin}].
```

The linear spectrum with scale-independent growth,
$`D(z_1)D(z_2)P_\mathrm{lin}(k)`$, factorizes, so the first term projects
it exactly. Here $`D`$ is the linear growth factor. Everything linear
theory misses (nonlinear matter power, one-loop galaxy bias, alignment
terms beyond the linear amplitude) enters through the two Limber terms.
At high multipoles the first and last terms cancel, and $`C_\ell`$ returns
to the full Limber spectrum.

**The low-rank route** serves clustering in very thin lens bins. There the
Limber terms of FKEM stay inaccurate well past the cap, because they carry
the whole nonlinear remainder. The low-rank route projects the full
one-loop galaxy spectrum $`P_g`$ beyond Limber for the density–density
term. It is off by default.

A **singular value decomposition** (SVD) writes a matrix as a sum of
products of one column vector and one row vector, ordered by importance.
Keeping the first few terms gives the best low-rank fit in the least
squares sense. The factorization uses LAPACK's thin `dgesdd` when
available, with a GSL SVD fallback. Per lens bin, the code factors
$`\sqrt{P_g(k,z)}\simeq\sum_r T_r(k)Z_r(z)`$, and each kept term costs
one FFTLog row.

At each redshift, `Pdelta_at_a` reads the full fixed-z wavenumber row
before the SVD factors are assembled. The spectrum between two redshifts
is then the geometric mean
$`\sqrt{P_g(k,z_1)P_g(k,z_2)}`$. This assumes that the galaxy fields at
the two redshifts are fully correlated, which is the physical
approximation of the route. Redshift-space distortions and magnification
keep the FKEM treatment. The [thin-bin section](../README.md#thin_bins)
of the core guide explains the positive reference spectrum and the
Limber residual term.

A separate switch, the **nonlinear Kaiser rows**, replaces the linear
velocity spectra in the redshift-space rows of every clustering route by
their one-loop forms. The same thin-bin section describes it.

## How the calls flow <a name="calls"></a>

The shared FFTLog code retains up to 128 Gamma recurrence runs in a
32 MiB cache. The low-rank and FKEM paths reuse radial work rows and
process multipoles in blocks of 16; each block shares its wavenumber
rows (`y_rows`) across bins.

The Limber code in [cosmo2D.c](../cosmo2D.c) chooses the route. The
real-space correlations and the data vector call the entries below; the
scale-cut diagnostics of `cosmo2D_scuts.c` call the Fourier entries.

```text
w_gg_tomo (cosmo2D.c, real space)
    -> C_cl_tomo (fkem) or C_cl_tomo_lowrank (svd)
w_gammat_tomo (cosmo2D.c, real space)
    -> C_gs_tomo (fkem)
C_gg_tomo_ells (fkem, Fourier space)
    -> C_gg_tomo_lowrank_ells (svd) when the low-rank route is on
C_gs_tomo_ells (fkem, Fourier space)
C_gg_cross_tomo_ells (shared, Fourier-space cross pairs)
    -> Limber pair spectra plus the stored non-Limber correction

every route
    -> cfftlog_ells_p1 (forward transform, once per call)
    -> cfftlog_ells_p2 or cfftlog_ells_p2_lowrank (blocks of 16 multipoles)
```

The notebook wrapper `C_gg_tomo_cpp` of
[cosmo2D_wrapper.cpp](../cosmo2D_wrapper.cpp) (Python `ci.C_gg_tomo`)
returns the Fourier-space clustering spectra of the configured route.

## The controls <a name="controls"></a>

Table 2 lists the controls with their likelihood YAML keys. The two
Limber switches live in [cosmo2D_interface.cpp](../cosmo2D_interface.cpp),
next to the Limber code; `set_nonlinear_kaiser_GG` is a C setter
in `cosmo2D_nonlimber.c`. The other controls live in
`cosmo2D_nonlimber_interface.cpp`.

**Table 2.** The non-Limber controls, their YAML keys and their defaults.

| Python name | YAML keys | Default | What it sets |
| --- | --- | --- | --- |
| `init_adopt_limber_gg`, `init_adopt_limber_gs` | `adopt_limber_gg`, `adopt_limber_gs` | gg 0, gs 1 | 0 takes the multipoles below the cap from the non-Limber route; 1 uses Limber at every multipole. |
| `init_lmax_nonlimber` | `lmax_nonlimber` | 150 | The FKEM multipole cap, from 32 to `Ntable.LMAX`. |
| `init_nonlimber_tolerance` | `nonlimber_tolerance_gg`, `nonlimber_tolerance_gs` | 0.002, 0.01 | The early-exit tolerances of $`w(\theta)`$ and $`\gamma_t(\theta)`$; 0 turns the exit off. |
| `init_nonlimber_accuracy_boost` | `nonlimber_accuracyboost` | 1 | A refinement of the radial grid (512 points by default) on top of the global accuracy boost. |
| `init_nonlimber_zmax` | `nonlimber_zmax` | 4 | The finite upper redshift of the radial grid, at least 4 and within the distance grid (`1/(1+zmax) >= limits.a_min`). |
| `init_lowrank_nonlimber_gg` | `nonlimber_lowrank_gg`, `nonlimber_lowrank_rank`, `nonlimber_lowrank_lmax` | 0, 5, 150 | The low-rank clustering route, its number of kept terms (1 to 16) and its own multipole cap (32 to `Ntable.LMAX`). |
| `init_nonlinear_kaiser_gg` | `nonlinear_kaiser` | 0 | The one-loop velocity spectra in the redshift-space rows of every clustering route. |

The global `accuracyboost` also refines the radial grid, and above 1 it
divides both tolerances by $`1+2(\mathrm{boost}-1)`$. Narrow lens bins
need a finer grid than the default, so each project measures
`nonlimber_accuracyboost` for its own bins. The low-rank and nonlinear
Kaiser switches refuse halo-occupation galaxies.

## How a project uses the folder <a name="projects"></a>

Every Cocoa CosmoLike project compiles the folder, because the real-space
and Fourier-space galaxy spectra call both routes. Its
`interface/MakefileCosmolike` lists the three C sources,

```make
${ROOTDIR}/external_modules/code/cosmolike/nonlimber/cosmo2D_nonlimber.c \
${ROOTDIR}/external_modules/code/cosmolike/nonlimber/cosmo2D_nonlimber_svd.c \
${ROOTDIR}/external_modules/code/cosmolike/nonlimber/cosmo2D_nonlimber_fkem.c \
```

and `nonlimber/cosmo2D_nonlimber_interface.cpp` with the C++ sources.

[generic_interface.hpp](../generic_interface.hpp) includes the four
headers, so `interface/interface.cpp` needs no include of its own. It registers the controls of Table 2 that the project uses. The
nonlinear Kaiser option binds directly to `set_nonlinear_kaiser_GG`. The likelihood (`likelihood/_cosmolike_prototype_base.py`) reads
the YAML keys and calls those controls after `initial_setup`.

The [non-Limber checks](../../README.md#dv_nonlimber) and the
[thin-bin clustering checks](../../README.md#dv_thin_bins) of the
repository guide describe each project's `tests/data_vector/test_nonlimber.py`.
The [shared non-Limber checks](../../shared_test_units/README.md#survey_nonlimber)
explain how a project chooses the cap, the tolerances and the grid.

## References <a name="references"></a>

- X. Fang, E. Krause, T. Eifler and N. MacCrann, beyond-Limber
  calculation of angular power spectra with FFTLog, the FKEM split:
  [arXiv:1911.11947](https://arxiv.org/abs/1911.11947).
