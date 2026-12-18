DESIGN RECORD — read before changing mask_pair_area_cov (gaussian_cov.c), the
raw-mask pair geometry or the optional mask forecast inputs.

# Raw-mask pair geometry for pure-noise covariance

`mask_pair_area_cov` (`gaussian_cov.c/.h`) computes ordered-pair angular areas
from the same raw mask power spectrum used by SSC. The scalar-bin operator
retains every mask mode, including its monopole and dipole. These are footprint
modes, irrespective of low-mode removal in a cosmological estimator.

For the scalar operator K_L averaged in a bin with cosine width Delta_x,

    A_pair = 8 pi^2 Delta_x sum_L C_L^mask K_L.

This follows the spherical-harmonic addition theorem and
[Friedrich et al., Appendix C, Eqs. 104–108](https://arxiv.org/html/2012.08568v3).
It is an ordered-pair area in sr^2; multiplying by two number densities in
sr^-1 gives the expected unclustered pair count. It can be passed directly
to `gaussian_noise_pair_cov`, which supplies the catalog and shear-component
factors. An additional unordered-pair factor would double count them.

The normalization guard requires C_0=Omega^2/(4 pi). No division by C_0,
Omega or f_sky is performed. A full-sky footprint returns 8 pi^2 Delta_x.
The production noise contract assumes a common binary mask and uniform
noise within it. Different catalog footprints and general object weights
need their appropriate pair counts; this routine does not infer them.
Nonpositive reconstructed pair areas fail explicitly rather than being clipped.

## Independent geometry and resolution checks

Three tests pass in isolated optimized and debug builds:

- Full-sky pair areas and the auto-clustering Gaussian factor against
  closed forms, with zero/pi endpoints and narrow bins.
- A 12300 deg^2 cap against a 60-digit direct spherical-intersection
  calculation. The reference uses two spherical sectors minus two triangles,
  then integrates the overlap over separation; it uses no mask harmonics.
- Bitwise 1/4/8-thread outputs, a changed/restored cap, odd bin counts and
  sentinel-protected output arrays.

For all twenty 2.5–250 arcmin bins, maximum relative errors against direct
cap geometry are:

| Mask L_max | Maximum pair-area error |
|---:|---:|
| 1024 | 1.5770e-4 |
| 4096 | 1.0496e-5 |
| 16384 | 6.1211e-8 |
| 32768 | 1.0569e-8 |

On the pinned survey's 832 shells with the external smooth linear-power
interpolant, maximum SSC variance changes relative to L_max=32768 are
1.0521e-4, 1.2935e-6 and 9.8745e-9 for L_max=1024, 4096 and 16384.
These small-entry relative errors are resolution diagnostics; production
accuracy is judged by [the FoM-based protocol](covariance_accuracy.md).
L_max is a mask-resolution input to refine, not a hard-coded universal
setting; these results apply to this cap and these bins.

## Cost and numerical interpretation

Each SIMDe lane sums one whole bin in fixed multipole order; OpenMP assigns
complete pairs of bins. The function has no allocation, global cache or
BLAS call. For twenty bins and 32769 mask modes on the Apple M2 Pro, after
three warm-ups and 21 measured calls, mean ± sample standard deviation is
0.410 ± 0.009, 0.175 ± 0.006 and 0.144 ± 0.005 ms at 1/4/8 threads.
The scalar operators and mask are already constructed. This excludes
geometry construction, cosmology and all other covariance terms. Desktop
applications remained active; no test jobs ran concurrently. Native
disassembly confirms two-lane fused multiply-add in the mask contraction.

Mask calculations must distinguish ordered pairs, raw-mask and SSC
normalizations, footprint multipoles and signal multipoles. The full-sky
limit and mask truncation provide independent checks. Explicit workspace
and SIMD-lane ownership are required for deterministic parallel results.

External files: `mask_reference.py`, `build_mask.sh`,
`check_mask_resolution.py`, and `results/mask*_tests.log`,
`results/mask_resolution.{json,npz}`, `results/mask_simd.disassembly.txt`.
LSST's opt-in `test_covariance_mask.py` uses the reference directory and
`COSMOLIKE_MASK_LIBRARY`/`COSMOLIKE_OPERATORS_LIBRARY`.


## Optional forecast inputs (2026-11-24)

Both ordinary and joint-cluster forecasts accept `mask_cl` (raw common
binary-mask power from L=0) and `mask_pair_correlation` (one measured pair
availability factor per real-space angular bin). The latter replaces the
harmonic pair calculation entirely, so insufficient mask resolution cannot
reject valid measured pairs. It does not alter SSC. The monopole-derived
area replaces the declared area after a 0.1% agreement check. No general
Gaussian mask-mode coupling or catalog-dependent pair weights are added.
The covariance CLI accepts these arrays under `covariance:`; they are not
accuracy controls. Inputs and resolved area are archived with the result.

`load_mask_cl` reads contiguous L,C_L text; `footprint_mask` rejects a cutoff
that would discard supplied modes. Short spectra are treated as band
limited. Bad spectrum shape, nonfinite values, negative power, nonphysical
areas and invalid angular edges fail before native evaluation.

The cluster-area extension and its cross-window restriction are described
in [the joint forecast reference](covariance_cluster_joint.md). Retain the
cap import in forecast_cluster: its differing count areas still need it.

The port's isolated native build passed 59 DES cluster covariance tests;
10 opt-in slow halo tests stayed skipped. Four existing LSST Y1 CLI-reader
tests passed separately. Before/after ordinary and joint forecasts retained
all 27 returned numerical arrays byte for byte when no new inputs were
supplied. Runs used BLAS=1 and at most four OpenMP threads; legacy tests
requesting eight were capped at four, so this is no new eight-thread result.
