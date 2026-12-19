# Measurements behind the numerical controls

These measurements come from the messages or source comments of the
cited CosmoLike core commits. The grid sizes and errors describe those
runs. The underlying run outputs are not included here.
For current symbols and file locations, see [the code map](code_map.md).

## Non-Limber radial resolution for narrow bins

At the 3x2pt fiducial with non-Limber galaxy clustering, the October 1,
2026 study in `adf2213` increased `Ntable.NL_Nchi` alone. The successive
comparisons at 512, 1024, 2048 and 4096 nodes gave squared prediction
distances of 8.4, 0.09 and 1e-5 for Roman KL's ten narrow lens bins.
Each distance is the difference of two data vectors weighted by the
inverse covariance, delta^T C^-1 delta. The first step gave at most
1e-4 for Roman Fourier, Roman Real and LSST Y1. Refining the other
tables alone changed Roman KL by less than 0.001. This motivated
`init_nonlimber_accuracy_boost` and the YAML key `nonlimber_accuracyboost`.

## Nested refinement of the distance grid

The grid includes both endpoints in ln chi. For N nodes the spacing
is ln(chi_max / chi_min) / (N - 1). Doubling the number of intervals
preserves the old nodes. Doubling the node count shifts interior nodes.

With the old rule the thin-bin study reported delta chi2 values of
1.3 and 1.1 across consecutive doublings from 8192 to 16384 to 32768
nodes. The commit reports monotonic convergence to 7.5e-6 at interval
multiplier 64 with nested refinement (`3687c7d`, November 4, 2026).
The cited record does not define its delta chi2 statistic. For a
512-node baseline the nested grid uses 511 times the interval
multiplier plus one node.
The earlier node counts above refer to the original rule.

## C-FAST-PT convolution grid

`Ntable.FPT_internal_accuracy_boost` sets the ratio of internal to
output grid sizes. A ratio of 1 uses a single grid. The LSST Y1 scan
in `6540d52` (September 25, 2026) found squared prediction distances
at most 1e-9 from that result down to 298 internal points, a ratio of
about 0.27. The default ratio is 0.5.

## Growth rate from a five-point stencil

`set_growth` computes the logarithmic growth rate f from G = D/a.
The comparison in `47b2797` (November 4, 2026) used CAMB power at
k = 0.05/Mpc. The slope of an interpolation interval missed f by 1.6e-3
on the dense grid (dz = 0.003) and by 1.2e-2 on the coarse grid
(dz = 0.029). With the five-point stencil the error on the dense grid
fell to 1.6e-5 for 0.1 < z < 2.9 and 7e-7 below z = 0.1. Above z = 3
both errors were about 1e-3, limited by the input G values sampled
from Cobaya's spline through CAMB's 35 transfer redshifts on [3, 50).
That comparison used the older input grid with its spacing change
at z = 3.

## FFTLog padding

Fixed padding of 200 or 500 nodes covered a shrinking logarithmic
range as the radial grid became finer. For 200 nodes the range fell
from 2.77 e-folds at boost 1 to 0.55 at boost 5. In the DES x Planck
6x2pt test, chi squared shifted by +0.256 at boost 4 and +27.06 at
boost 5. The changes were in w(theta) above 100 arcmin, largest in
the lens bins closest to the upper distance limit. The fix scaled
`N_pad` with the radial grid (`22c889a`, September 21, 2026).

## Fourier non-Limber early exit

A tolerance of 0.01 gave squared prediction distances of 1.9 for
Roman KL and 0.10 for Roman Fourier with non-Limber clustering. The
Fourier calculations in `C_gg_tomo_ells` and `C_gs_tomo_ells` use
zero tolerance to disable this early exit (`8942ac1`, October 1, 2026).

## Cluster counts

For the middle DES Y6 cluster bin, the 512-node counts integral differed
from the 1024-node result by 20 parts per million (`4549367`, November 25,
2026). The `CLUSTER_COUNTS` branch of `limber_gl_table_cluster` uses a
minimum base order of 1024.
