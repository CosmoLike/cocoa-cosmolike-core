DESIGN RECORD. Read before changing the halo-model quadrature, tables,
splines, accuracy knobs or warm-up behavior.

# Halo-model numerics

Developer record for the halo model (files: `code_map.md`): quadrature
choices, table designs, accuracy protocols, measured accuracy and cost,
and the rules they imply. Source comments state what the code does and
its invariants; the numbers and their reasons live here. Dated figures
are snapshots: re-measure before relying on them. Measurements of the
`u_KS` gas profile and halo-model `p_mm` are historical. Both functions
can be inspected at core revision `7362e15`
(`git grep -n -w u_KS 7362e15`). The current halo-spectrum builders
compute `p_gm` and `p_gg`.

## Quadrature

`Ntable.high_def_integration` (hdi) selects the rule per integral family.
The following measurements explain the lower-order choices; the native-GSL
rule ladders (`integration_accuracy_4096.md`; the skill's "Deep unrolling"
section) supply higher orders for refinement:

- `u_KS` gas integrals: 96 / 128 / 256 / 512 / 1024; 96 nodes converge
  F0 to 2e-14, so the ladder buys nothing.
- `bias_norm`: 128 / 256 / 512; 128 nodes converged to 3e-15 (powers
  and one exponential; `sigma2` enters only at the end points). The
  ladder never needs raising.
- `ngal` / `bgal` (`hod_tables`), GL in ln M: 128 / 256 / 512 / 1024.
  Node study (2026-09-29; 5 bins x a = 0.5 / 0.75 / 0.95 vs 32-node
  panels 0.05 wide): 5e-7 / 1.3e-7 / 3e-8 / 5e-9 at 128 / 256 / 512 /
  1024 nodes. The floor is the linear reads of `sigma2` and
  `dlognudlogm` (a kink per cell), not the HOD shape; splitting at
  M_min / M_0 does not help. The linear read in a (<= 1.4e-5) dominates
  at 128 nodes: raising hdi buys nothing for `ngal` / `bgal` until
  `N_a` is raised.
- Mass integrals of the galaxy spectra (`p_gm`, `p_gg`): 64 / 128 / 256 /
  1024 (the largest tabulated size) at hdi
  0 / 1 / 2 / >= 3. Chi2 ladder at 64 nodes vs 1024 (2026-09-29, HOD
  gg+gs 3x2pt, per-point fiducial): roman_real 8.6e-6, lsst_y1 8.2e-11;
  spectrum builds at 64 nodes: p_mm 0.04 s, p_gm 0.06 s, p_gg 0.05 s
  (4 threads, M2) - no longer the MCMC bottleneck. Halo a/k grid cuts
  measured the same day and REJECTED (budget-to-speed ratio): a-grid /2
  0.047 (roman), k-grid /2 0.070 roman / 0.131 lsst_y1, /4 either
  > 1; all three together 0.09 / 0.13 for ~0.1 s - most of the whole
  code's 0.2 budget for nothing. Re-open only if a profile shows the
  halo builds hot again (then with coarse-exact + spline upsample, not
  plain linear reads). Acceptance depends on the total numerical error
  budget, |delta chi2| < 0.2 across the code. The 128-node result (2.1e-8)
  is far below that threshold; additional numerical precision must be
  justified against its MCMC runtime cost. Keep at least 64 nodes.
  Source comments explain the physics and algorithm rather than quoting
  a knob's current value; the code and this reference hold the settings.
  P(k)-level convergence is slow at HIGH k only (the NFW ringing is
  sampled in ln M; worst over k up to 330 h/Mpc: I02 1e-4 / 8e-4 at
  512 / 256 nodes, and at 256 nodes `p_gg` moves by up to 2.4e-3), but
  the observables never reach those k. Measured 2026-09-29 (roman_real
  3x2pt data vector with HOD gg live, delta^T C^-1 delta vs the
  1024-node build, per-point generated fiducial): 512 -> 4.4e-11,
  256 -> 5.4e-10, 128 -> 2.1e-8; largest single datavector entry moves
  by 1.2e-8 (256) / 8.6e-8 (128) relative. 256 is therefore also
  viable if the builds must halve again. These measurements cover the
  galaxy spectra. Thermal-SZ spectra require a separate chi2-level
  tolerance check. The integrands read `sigma2` and
  `dlognudlogm` by linear interpolation in ln M (a kink per cell,
  algebraic GL convergence); the gather rule of the skill's "Deep
  unrolling" section (quadrature nodes placed on an existing table's
  grid) is the way to make a small rule exact at every k.

Trapezoid rules, uniform in a log variable:

- `u_KS` Q and P in s = ln t: hdi 0: [-32, 4], step 0.2 (181 nodes);
  hdi 1: [-40, 4], 0.2 (221); hdi >= 2: [-40, 4], 0.1 (441). Dropped
  tail of Q ~ z e^{smin}: 3e-9 at z = ZHI = 2.5e5 (hdi 0), 1e-12
  (hdi >= 1); smax = 4 is generous (e^-164 at z = 3). End weights are
  not halved (the integrand is negligible at both ends).
- `tinker_alpha` in s = ln nu: [-90, 3.5], DS = 0.1 (936 nodes), exact
  to 2.9e-12 vs DS = 0.01 on [-200, 5] (the difference is the dropped
  lower tail).

## Halo-model IA (ia_tables; Fortuna et al. 2021)

- Kernel: closed-form l = 2, 4, 6 satellite-alignment profile, with a
  series branch below a per-edge switch. The l sum does NOT converge for the de-projected
  sin^-2 theta profile (prefactors -1.875, -1.875, -2.13, -2.39, ...):
  l <= 6 is F21's model choice, knob Ntable.halo_ia_lmax.
- f, g read: cubic Hermite on the nfw_ table with the exact slopes
  df/dln t = -t g, dG/dln t = t f (specific to the IA kernel): f to 1e-14,
  g to 1e-11, against 5e-9 / 2e-8 for the linear read,
  which the l = 4, 6 closed forms amplify by up to 1e6. nfw_um keeps the
  linear read.
- gamma_hat vs mpmath: 2e-11 (l = 2), ~1e-9 worst (l <= 6, at the c = 20
  switch gap), ~1e-10 elsewhere.
- Refill cost ~15-40 ms at 4 threads for l <= 6 (M2); 10-15 ms for l = 2.
- Mass nodes below the IA HOD's M_0 carry no red satellites and are
  skipped in the kernel sums (about half of the spectra's mass range);
  mapping the rule from M_0 upward (as p_gm) is an open improvement.

## Tables and splines

- House spline (`spline_coeffs_uniform` + direct-index Horner)
  instances: `tinker_alpha`'s table, `ks_upsample1d` (the historical
  `u_KS` tables), the `p_*` coarse ln k grid (`ln_k_spline_upsample`);
  `sigma2`'s refill solves the same natural-spline system
  (`sigma2_spline_coeffs`).
- Natural-spline padding: S'' = 0 at the ends is wrong for a curved
  function (alpha''(0.25) = -2.9 gives a 2e-5 miss unpadded). The
  [1 4 1] rows damp an end error by 2 - sqrt(3) = 0.268 per interval,
  so PAD = 6 leaves 4e-4 of it. Spline the quantity that is read back
  (alpha = 1/I, not I). A `*_shape` helper evaluated at padding nodes
  must not clamp; the clamp lives in the caller.
- NFW f/G table (`nfw_table`): NFW_TASY = 50 is the smallest switch to
  the asymptotic series at table accuracy: the series stops after
  8!/t^8 (f) and 9!/t^8 (g), and the first omitted terms are 4e-11 and
  4e-10 at t = 50. Below NFW_TMIN = 1e-10, f and G are flat to 3e-9, so
  the clamp is safe. `nfw_pos` readers stay at ln t <= ln NFW_TASY, so
  the last-interval clamp extrapolates by at most one ulp.
- `u_KS` axes: the ln c axis is 1e2-1e4x more accurate than uniform c
  at equal nodes; PAD = 6 (ln z padded below only) gives 20-200x less
  edge error than no padding. ZHI = 2.5e5 must exceed
  k_max r_v(M_max) = 3e6 x 3.8e-3 ~ 1.1e4; the c clamp [0.05, 100] is
  a safety margin (c ~ 0.16 at a = 1/41).
- `hod_tables` builds all lens bins at once, so every bin's HOD must be
  set before the first call; `hod_.lim[0]` is a placeholder a for
  `HOD_nc`'s range check (the HOD does not depend on a).

## Accuracy tests must see the small scales (masks hide them)

HOD effects are important on small scales. Tests using conservative
scale cuts can miss numerical errors there and incorrectly support
lower accuracy settings. The data vector is evaluated with the mask:
the model is not computed at cut points, so delta is exactly zero there.
A production-mask test alone cannot assess accuracy on those scales.

Protocol for any halo/HOD/small-scale knob:
1. Evaluate the model with no cuts: a scratch dataset with ones.mask
   (and a diagonal covariance so the interface accepts it - the full
   unmasked covariance can be non-positive-definite and the interface
   aborts on it).
2. Score with chi2 (reference arm injected as truth) on the most
   aggressive POSITIVE-DEFINITE mask: re-admit cut points while the
   correlation matrix's smallest eigenvalue stays >= 1e-4 (raw
   condition numbers mix units; Schur-complement tests per point do
   not bound the smallest eigenvalue). 2026-09-29: roman_real's
   unmasked correlation matrix has an eigenvalue of -0.5; the
   aggressive set re-admits 85 of 165 cut points (small-scale gammat
   theta bins 0-3 and w); lsst_y1 is usable fully unmasked
   (correlation min eig 5e-4).
3. Report the production-mask number next to it, never alone.

Measured the same day (coarse-k spline step 8 on the HOD spectra):
lsst_y1 chi2 9e-9 under its production mask, 1.87 with no cuts.

## The b_mag = 0 a-range trap (`amax_lens`, `create_cosmo_nodes_lens`)

The lens bins' Limber a-range is gated on whether magnification is
active: `amax_lens` tests `gbmag(0, ni) != 0` and extends the
range when it is. Crossing b_mag = 0 is therefore a DISCRETE quadrature
change, not a smooth limit: any accuracy or consistency sweep in the
magnification amplitude (e.g. the quadratic-structure and
second-difference oracle tests of test_hod_cell.py) must keep every
b_mag value nonzero, and a "magnification off" comparison arm uses a
tiny amplitude (1e-3) instead of 0. Symptom of getting this wrong: a
constant offset in the b_mag = 0 arm that mimics non-quadratic
structure (identical third-difference residual at every spacing).

## Accuracy protocols

Independent mpmath references; the record is the last run. Re-run when
the named knobs change.

- `tinker_alpha`: table vs exact Eq. 7 at 997 values of a. Record: max
  4.7e-8 (a = 0.2545), median 1.4e-9, set by the linear read of the
  ND = 4096 grid (alpha'' dx^2/8): to go lower raise ND, not NC. Re-run
  when ND, NC, PAD or the trapezoid window change.
- `u_nfw_c`: 3000 random (c, k, m), c in [0.05, 100], vs Eq. 81 of
  astro-ph/0206508 at 30 digits. Record: max 6.1e-7 (c < 0.1, where
  m(c) ~ c^2/2 amplifies the table error), median 1e-10. Re-run when
  `halo_nfw_n`, NFW_TMIN or NFW_TASY change.
- `u_KS`: 20000 random (c, z), c in [0.05, 100], z in [1e-6, 1.2e4],
  Gamma = 1.17, vs an mpmath-verified evaluator. Record: boost 1: max
  4.8e-6 of the local envelope (median 8e-7), 1.8e-5 relative where
  |u| > 1e-2; boost 2: 1.1e-6; hdi changes nothing (the floor is the
  table reads, not the quadrature). Re-run when a `u_KS` grid size,
  PAD, ZHI, a trapezoid window or a contour ray changes.

## Complex helpers (`ks_ctheta`, `ks_cg`)

- Complex ln(1 + x) near x = 0 (`ks_ctheta`):
  0.5 log1p(2 Re x + |x|^2) + i atan2(Im x, 1 + Re x), not clog(1 + x);
  below |x| = 1e-4 the 5-term Taylor series of ln(1 + x)/x (dropped
  term ~1e-21). Same recipe for any future complex profile helper.
- `ks_cg` takes theta^p as cexp(p clog theta) on the principal branch;
  |arg theta| < pi/2 is verified on both `u_KS` contour rays for c in
  [0.05, 100]. Changing the rays or the concentration range needs the
  check redone: a branch jump makes `u_KS` silently wrong.

## Constants under -frounding-math

- Compile-time physics constants (the Tinker bias coefficients at
  Delta = 200) are numeric literals, never log10/exp/pow expressions:
  under `-frounding-math` an inexact constant expression is not folded
  and runs on every call. Derive offline (mpmath, 40 digits; write 21
  significant digits) and guard with `#if Delta != 200` / `#error`.

## Warm-up and determinism

- Every lazily built static table is first called outside any parallel
  region. The halo model does this through one function, `halo_warmup`:
  it builds every lazy table the halo model reads, serially, before any
  threaded loop runs. A new lazy table is added to `halo_warmup`, not
  warmed at its call sites.
- Each table value is one serial sum over its quadrature nodes, and
  threading runs only across table nodes (`tinker_alpha`: each coarse
  value ye[i] is a serial sum over the NS nodes, threaded across coarse
  nodes). No cross-thread reductions, so no table depends on the thread
  count.

## Sizes and costs (snapshots; re-measure)

- `u_KS` at boost 1: NC = 40, NZ = 64, NW = 6, NY = 191, N1 = 60,
  PAD = 6; refinement MC = 12, MW = 32, MZ = 16, MY = 115, M1 = 70;
  dense grids 613 x 545 (S) and 613 x 1105 (each Q), ~13.8 MB total.
- `u_KS` at 7362e15, 4 threads: refill per Gamma change 1.1 ms (six
  upsamplings under `schedule(dynamic, 1)`, so the two Q jobs run side
  by side); one read 46 ns (cos, sin, 3 log, 3 exp, 5 table reads); the
  shared ln tau grid needs 563 `ks_cg` calls for P (36743 without it).
- `hod_tables` refill, 2026-09-29, 4 threads, 10 lens bins x
  N_a = 256: 3.9 ms.
- `tinker_alpha` build, 4 threads: 0.9 ms, once per process.
