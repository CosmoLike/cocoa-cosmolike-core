DESIGN RECORD — read before changing the joint cluster forecast
(forecast_cluster, des_cluster_joint_covariance) or its cluster-lensing Y
localization.

# Joint angular cluster forecast

## Model boundary

`forecast_cluster.compute_forecast` assembles the DES 2812-entry layout:
ss, gs, gg, cg, N, cc, cs. `des_cluster_joint_covariance.py` owns the
project's three observed-redshift/four richness categories and the
initialization. Algorithms remain in the shared core notebook package.
All C work reuses existing covariance components; no data-vector C changes.

The model is massless, Limber or non-Limber Gaussian spectra (RSD only
with non-Limber), linear galaxy bias, zero IA and magnification,
fixed lognormal selection with selection_model=0, abundance-weighted
cluster windows, fixed NFW profiles and isotropic SSC. The Gaussian mean
model is the hybrid DES prescription: cc/cg from biased nonlinear power;
cs additionally contains the selected cluster's own halo profile.

For cNG alone, every density leg is approximated by b*delta_m, giving
the product of linear tracer biases times the full matter trispectrum.
This follows directly from multilinearity of a connected four-point
function. It is also the prescription in lighthouse's cluster covariance.
It is not the complete selected-halo model of Krause & Eifler Appendix A:
selected-cluster one-halo corrections remain omitted. Count cross
covariance contains SSC only. The non-SSC count-matter component already
exists separately, but integrating it with discrete cluster partners and
observed-catalog normalization remains open. Do not silently call those
missing terms zero in a purported complete discrete-halo calculation.

The output always records these omissions, including nonlinear bias,
tidal and environmental-selection responses, and non-Limber and RSD when
they are off. The exported forecast is a complete matrix only within this
stated approximation. Positivity and numerical refinement cannot validate
the omitted physical terms.

The [DES implementation audit](covariance_des_physics_audit.md) separates
missing DES ingredients from extensions of the adopted approximation.
Non-Limber covariance is explicit in the Y6 paper. The inspected Lighthouse
code instead shares the biased-matter cNG and SSC-only count-cross choices;
do not describe every broader halo-model extension as implemented by DES.

Sources directly checked: Krause & Eifler 1601.05779 Appendix A;
Takada & Hu 1302.6994 corrected Eq. 44; Schaan, Takada & Spergel
1406.3330 Eq. 35; To et al. 2008.10757; Park, Rozo & Krause 2004.07504;
DES 2503.13631 Sec. II.4. Local legacy code is a convention comparison,
not a substitute for those physical derivations.

## Shared SSC and localization

One radial rule supplies all count and two-point shell responses. The
selected own-profile contribution is J11/n at fixed reference n; subtract
the observed catalog response once as (U_A+U_B)*C_AB after angular
projection. U=f_K^2*B/nbar for cluster density, and zero for shear.
Absolute counts instead respond as Omega*f_K^2*B (f_K is the transverse
comoving distance; the implementation uses it, not chi). Their common weighted
outer product supplies all SSC cross blocks, including cross-redshift
and cross-richness categories.

The mass reader works in batches of 16 active shells, limiting temporary
storage when boosts increase mass/k sampling. The profile response uses
twice the ordinary halo per-panel mass count over the supplied full cluster
mass interval. Angular spectra stream in 1024-multipole blocks. Neither
storage size is an accuracy control or changes a sum's order.

The project's existing Y operator acts on both matrix axes and the mean.
The last angular bin of each of 48 cs rows is exactly zero. Full arrays
retain those rows; valid_indices removes only their defined null modes,
not physical small-scale cuts or numerically negative modes. After A*C*A^T,
the assembler copies one triangle to enforce exact symmetry, matching the
ordinary SSC/cNG assembly. Roundoff from the two multiplication orders is
not an eigenvalue repair, and no diagonal variance is adjusted.

## Cluster-lensing localization of the joint covariance

`covariance/forecast_cluster.py::localize_covariance` propagates the supplied
mean-model angular operator across all selected rows and columns of a joint
matrix. Explicit joint-vector positions allow counts between two-point
blocks. No large block-diagonal transformation matrix is constructed. Two
batched calls to the existing SIMDe/OpenMP projection carry out the
products, retaining each sum's order. No data-vector C is changed and BLAS
remains single-threaded.

Physics anchors checked directly: Park, Rozo & Krause (2021),
arXiv:2004.07504, Eqs. 9--12; DES (2025), arXiv:2503.13631, Sec. II.4.
The mean model's T=2S+SD supplies the same finite-difference convention.
The localization must include count and other-probe cross blocks. Use the
complete unmasked input grid and apply scale selection afterwards. The
last angular row is zero by definition and is not a negative-variance bug.
Selection factors are not inferred from this linear transformation.

Localization requires one transformation for a cross block and two for
an auto block. Explain the joint indexing, angular order and the axis
summed by each C projection. The second matrix product consumes the first
product's result. Deterministic zero rows from the Y transform must remain
distinct from unphysical negative covariance modes.

### Localization checks (2026-10-04)

Six public tests in `des_cluster/tests/covariance/test_transform_cluster.py`
pass. Affine polynomials in ln(theta) have a closed exact integral and
test the mean operator at 5/7/20 bins. For 5/20 bins a dense independent
joint transformation checks all cross blocks, including three intervening
count/other entries and two cluster-lensing rows. Results are bitwise
identical at 1/2/4/8 threads. Input ownership, signed components, malformed
maps and nonfinite input guards are checked. Removing only the known zero
rows leaves the positive input example positive definite.

An untimed physical check applies the operator to the saved full DES
2800-entry Gaussian two-point pilot: 48 cluster-lensing rows, 20 angular
bins each. The resulting 48 deterministic zero rows are exact. The other
2752 entries have minimum correlation eigenvalue 1.79570e-5 and pass
Cholesky, with maximum correlation reconstruction residual 9.99e-16.
Maximum correlation asymmetry is 5.55e-16. No physical scale cuts or
eigenvalue repair were applied. Counts, SSC and cNG are not included in
this particular pilot; it is not full joint-model validation.
External reproduction: `test/covariance_reference/cluster_localization_pilot.py`
and its JSON report.

## Checks (2026-10-04)

External independent assembly used 704 radial nodes (11 panels x 64),
ell_max=10000, mask_ell_max=4096, angle_nquad=128, nwindow=4097,
16 NG multipole samples and 256 selected-mass nodes over 1e12--1e16.
The G+Poisson+SSC pilot's minimum correlation eigenvalues were
0.00741330 before Y and 1.79478e-5 after removal of the 48 Y null rows.
The count-SSC blocks agreed with the independently called count component
within 3.71e-16 in their natural variance units.

Adding the biased-tracer cNG baseline gives minima 0.00731075 and
1.78194e-5 respectively. Cholesky reconstruction residuals are below
1e-15 in correlation units. These do not certify omitted terms or accuracy.

The public full driver agrees with the separately assembled G/SSC/cNG
pilots to maximum errors 2.077e-15, 3.111e-16 and 1.183e-15 when each
entry is scaled by sqrt(C_total,ii*C_total,jj). Its Y total has minimum
correlation eigenvalue 1.78193938255e-5, and Cholesky residual 9.99e-16.
External evidence: covariance_reference/cluster_ssc_pilot.py,
cluster_cng_pilot.py, check_cluster_joint_forecast.py and their JSON/NPZ
results. These runs overlapped regression tests and are not benchmarks.

All 46 DES covariance tests pass. The joint test uses all 140 rows and
12 counts with five angular bins. It checks bitwise one/eight-thread
G/SSC/cNG/total and mean arrays, count Poisson normalization, nonzero
SSC crosses, the deliberately absent non-SSC crosses, count means against
the independent ordinary count predictor (2e-6 relative), two-sided Y
propagation, all 48 zero rows, total positivity and archive roundtrips.
The archive retains every numerical array, row positions, resolved model
choices and omissions without pickle. Earlier component tests retain
their independent NumPy/analytic and debug/sanitizer checks.

The first full-driver run exposed the mean operator's Fortran-contiguous
layout at a C-array boundary; an explicit contiguous copy fixes it. The
next exact-symmetry assertion exposed the A*C*A^T roundoff described
above. Copying the computed upper triangle establishes the same convention
as other covariance assemblers. Neither issue involved physical refreezing.

## Didactic and optimization review

After component/full-matrix tests, the manual review followed every stage:
all-pairs versus measured spectra; absolute counts versus normalized
windows; one-factor selection; mass and distance units; core versus real
source conventions; shared matter work; J11 versus J01; a single projected
catalog subtraction; count insertion; omitted cNG/count terms; and Y
before any scale selection. Loop overviews explain their physics and why
work is batched. No new SIMD intrinsic or C loop was introduced.

Potential performance work remains measured, not presumed: own-profile
response requests the general moment interface although it uses only J11;
profile table reads are dispatched per radial shell; the matrix transforms
make owned copies. Profile first on a quiet machine, then compare 1/2/4/8
workers and check accuracy before changing these paths. No speedup claim
or notebook stage time from contended runs is performance evidence.

The DES notebook includes galaxy/shear real/Fourier examples and joint
angular boosts 1 and 2. The saved joint figures show correlation triangles
and component maps/histograms. Inspect the narrow count block as well as
the large two-point blocks; readable labels are necessary to interpret
cross-covariance structure.

Both 2764-entry Y totals are positive. Their minimum correlation
eigenvalues are 1.78193938305e-5 and 1.78220177945e-5. The maximum
generalized variance departure of boost 1 from boost 2 is 0.18190947;
the reference compared to itself differs by about 3.5e-11 from rounding.
No inference-accuracy claim follows from this teaching comparison.
The shared readmes, core README and all project README pages render with
working local links/anchors. The DES covariance-model note was updated;
unrelated quoted installation/usage blocks were preserved.

The galaxy/shear Fourier example remains separate; this joint cluster
generator is angular only. Notebook stage times are ordinary contended
run output, not controlled performance measurements.

## Full baseline timing and scaling (2026-10-04)

The complete 2812-entry angular forecast was timed on the Apple M2 Pro
after all tests, notebooks and builds finished. Preflight and postflight
process inspection found ordinary desktop background activity and no
competing numerical jobs. This was not an idle operating system: the
window server and desktop application services remained active.

This measurement uses accuracy_boost=1, the fixed massless Limber model,
biased-tracer matter cNG and SSC-only count crosses described above.
Y localization is enabled, retaining its 48 known zero rows in the output.
Initialization and CAMB are excluded. Each worker count has one excluded
warm-up followed by three complete covariance calls at the same cosmology;
core readers are warm, but covariance matrices are recomputed every call.
BLAS was checked to remain at one thread at each OpenMP worker count.

| OpenMP threads | Mean (s) | Sample standard deviation (s) | Speedup |
|---:|---:|---:|---:|
| 1 | 13.79681 | 0.03441 | 1.000 |
| 2 | 8.98278 | 0.01531 | 1.536 |
| 4 | 6.54586 | 0.02301 | 2.108 |
| 8 | 6.35110 | 0.05284 | 2.172 |

Every measured G, SSC, cNG, total and joint mean array is bitwise identical
to the one-thread reference. The mean stage times locate the remaining
scaling problem; they do not establish its cause.

| Stage | 1 thread (s) | 4 threads (s) | 8 threads (s) |
|---|---:|---:|---:|
| All-pairs Limber spectra | 2.19936 | 1.22692 | 1.09533 |
| Gaussian covariance and mean | 3.78297 | 1.73840 | 1.95219 |
| Shared halo tables | 6.55790 | 2.67425 | 2.36248 |
| Joint SSC and connected assembly | 1.01953 | 0.69770 | 0.73481 |
| Y localization | 0.22687 | 0.19774 | 0.19535 |

Eight threads reduce the four-thread wall time by only about 3%. Gaussian
assembly and shared halo work dominate at eight threads. Profile those
stages separately before choosing larger batches, collapsed loops or
scratch changes. Do not attribute the plateau to memory bandwidth, OpenMP
overhead or a serial fraction without testing those explanations. Good
scaling to 8--10 production cores is still an open optimization requirement.

These results neither certify the boost's accuracy nor time the omitted
selected-halo/count terms. They are not cold-cosmology costs or x86 results.
The external reproducibility record is
`covariance_reference/benchmark_cluster_joint.py` and
`covariance_reference/results/cluster_joint_timing.json`.

## Nested-grid comparison (2026-10-04)

After the shared nested-multipole and bounded-spectrum changes, the full
notebook was executed again. Both joint totals remain positive after
removing the same 48 defined Y null rows. The minimum correlation
eigenvalues are 1.78193938303e-5 at boost 1 and 1.78216250886e-5 at boost 2;
their maximum generalized variance departure is 0.18453723. The refreshed
figures were visually inspected. No eigenvalue adjustment was applied.

The individual joint calls took 6.12 s and 25.95 s, respectively, excluding
CAMB and initialization. These notebook times are not repeated benchmark
means. The controlled thread-scaling table above predates these changes.
All 46 DES covariance checks still pass. Numerical accuracy, the omitted
physics and scaling beyond four threads remain open; see the measured
component refinement in covariance_accuracy.md.


## Count area as a function of redshift (2026-11-24)

`cluster_area_table` contains redshift and area in square degrees, linearly
interpolated on the count quadrature. Rescale density and its response by
Omega(z)/Omega_2pt before count assembly: the unchanged compiled component
then gives shell counts Omega(z)*f_K^2*n. Poisson variance equals the mean.
Only active shells need area-table coverage; an empty footprint has zero
counts. All two-point blocks retain their original area.

Count-count SSC uses a cap of Omega(z), unless that area equals Omega_2pt,
when it reuses the two-point mask variance. Count/two-point SSC retains
V_cross=V_2pt. This is an approximation, since area alone gives no mask
cross-spectrum. Require V_count >= V_2pt within rounding: otherwise the
2-by-2 window covariance has negative determinant. Reject that input rather
than repairing a covariance. A passed bound is not physical validation of
the cross-window approximation; the archive names the omitted cross-spectrum.

The core port combines upstream PR63 (ce4de30) and PR64 (e94a3ec). Preserve
both the cap helper and the supplied-mask path. Measured pair counts bypass
the mask operator, whose temporary memory is released inside its own branch.
Tests in des_cluster/tests/covariance/test_footprint_inputs.py check area
normalization, count scaling, distinct masks, bound rejection, YAML inputs,
archive provenance, and native notebook/production agreement.
