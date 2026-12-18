# Reading three-point shear figures

## Contents

1. [Loading the plotting functions](#loading)
2. [The files of this folder](#files)
3. [What is on the axes?](#axes)
4. [Comparing a prediction with a reference](#comparisons)
5. [Aperture moments and signed IA contributions](#apertures)
6. [Natural components as maps or slices](#natural)
7. [Covariance blocks and parameter errors](#covariance)
8. [Reading Fisher accuracy diagnostics](#fisher-accuracy)
9. [Derivative shapes and parameter degeneracy](#derivative-shapes)
10. [IA operators and ordered placements](#ia-operators)
11. [Style, errors and label checks](#style)
    1. [Running the plot checks](#running)
12. [Appendices about the published figures and codes](#appendix_sources)
    1. [FAQ: How do these figures relate to the DES papers?](#sources)
    2. [FAQ: Which codes does the calculation build on?](#credits)

## Loading the plotting functions <a name="loading"></a>

These functions display arrays that a calculation has already produced.
They do not run a cosmological model. They leave its angular bins, source
ordering, intrinsic-alignment (IA) prescription and covariance unchanged.

This separation matters when comparing the C implementation with its
original libraries: interpolation, sorting or a change of shear projection
inside a plotting function could hide the discrepancy that the figure is
meant to explain.

Assume a notebook whose setup adds the `cosmolike_core` folder to the
Python import path, as the project notebooks do for the data-vector and
covariance plots.

**Step :one:**: Load the shared plotting package. Python names cannot
begin with a digit, so load the `3pcf` folder with `importlib`:

```python
import importlib

threepoint_plots = importlib.import_module("cosmolike_notebook_utils.3pcf")
```

The functions use NumPy and Matplotlib only. They do not import the
compiled CosmoLike interface, CAMB, or either upstream three-point package.
They do not modify the supplied arrays or write files. Set `show=None` to
receive the figure and axes; save the returned figure explicitly in the
notebook or script.

For the physical definitions and the distinction between estimators, read the
[three-point calculation guide](../../cosmolike/3pcf/README.md). The
[numerical guide](../../cosmolike/3pcf/NUMERICS.md) explains the preparation and
integration grids, and the [covariance guide](../../cosmolike/3pcf/COVARIANCE.md)
describes the physical contributions to a joint covariance.

## The files of this folder <a name="files"></a>

Table 1 lists the files of this folder. The import shown in
[Loading the plotting functions](#loading) loads every figure function
except those of `derivative_templates.py`. The two sections that use
that module, [Reading Fisher accuracy diagnostics](#fisher-accuracy) and
[Derivative shapes and parameter degeneracy](#derivative-shapes), load it.

**Table 1.** The files of the three-point plotting package.

| File | What it holds |
|---|---|
| [`__init__.py`](__init__.py) | The package entry point: re-exports the figure functions of `plots.py`, `check_figure_labels` and three covariance figures. |
| [`plots.py`](plots.py) | Aperture-moment, natural-component, IA-component, code-comparison and parameter-error figures; `plot_ia_operator_placement`, the signed IA aperture terms by operator and by galaxy placement; `check_figure_labels`, which refuses labels and legends that touch the plotted data. |
| [`derivative_templates.py`](derivative_templates.py) | Fits one parameter response with another and draws the fit residuals; draws the saved Fisher-accuracy checks. |
| [`tests/test_plots.py`](tests/test_plots.py) | pytest checks of the `plots.py` and `derivative_templates.py` figures on small algebraic arrays. |
| [`tests/render_examples.py`](tests/render_examples.py) | Draws the line, map, covariance and parameter-error figures from public Y3 inputs, a saved reference of the original fastnc code and an analytic shear reference, into the des_3pcf project's `chains/` folder ([Running the plot checks](#running)). |

## What is on the axes? <a name="axes"></a>

An aperture mass is a weighted average of the projected density over a circle.
Its filter has positive and negative regions whose integral is zero. Its third
moment, written $`\langle M_{\rm ap}^3\rangle`$ and called Map3 in function
names, is sensitive to departures from a Gaussian density field.

For three source populations one can average the product of three aperture
masses, each formed from one population. A panel labeled `(1,3,4)` identifies
those populations; it does not denote three angular bins.

The `plot_Map3` function uses the same radius for the three filters and
places that common radius, in arcminutes, on the horizontal axis.
Unequal-radius measurements require a separately specified slice and can
use `plot_ia_components` with an explicit coordinate label.

The natural shear correlations $`\Gamma^{(0)},\ldots,\Gamma^{(3)}`$ are complex
three-point functions. Their four definitions differ in which shear factor is
complex conjugated. Their phases also depend on the directions used to project
the shear at each vertex. A centroid projection and an x projection are
different arrays, even for the same triangle.

The plotting functions therefore require a projection label and never rotate
the supplied components. Real and imaginary parts remain signed. A vanishing
imaginary part can follow from symmetry; it is not evidence that the
measurement was excluded.

Tomographic triplets are supplied as zero-based integer arrays. The figures
print one-based labels while retaining their order. With IA, exchanging only
two source labels need not leave a prediction unchanged. Sort neither the
triplets nor the two side-length axes merely to make two panels look alike.
Establish the simultaneous leg, source, and projection mapping in the
calculation before comparing their arrays.

## Comparing a prediction with a reference <a name="comparisons"></a>

Let $`f`$ denote a displayed prediction and $`r`$ its reference at the same array
entry. Passing a reference enables one of the four comparison definitions of
Table 2.

**Table 2.** The four reference-comparison modes of the `residual`
option.

| `residual` | Displayed value | Interpretation |
|---|---|---|
| `"percent"` | $`100(f-r)/r`$ | Pointwise change in percent; the default for Map3 and IA panels. |
| `"sigma"` | $`(f-r)/\sigma`$ | Difference in units of a supplied positive diagonal standard deviation. |
| `"scaled"` | $`100(f-r)/s_{\rm ref}`$ | Signed difference divided by one fixed positive scale per panel. |
| `"absolute"` | $`f-r`$ | Signed difference in the original units. |

The factor of 100 is part of the percent and scaled definitions. These figures
never silently display a fractional change as a percent. All compared
coordinate grids must agree exactly: the plot does not interpolate one model
onto the other.

A percent difference is undefined where the reference is exactly zero. Such
points are masked, with a diagnostic stating their number; the map version
draws them grey. A small nonzero reference is retained, even if it produces a
large ratio. Use an absolute difference to understand that region, rather than
clipping the ratio or imposing a denominator floor.

The scaled mode avoids a pointwise division near a zero crossing. By default,
$`s_{\rm ref}=\max_x |r(x)|`$ within each line panel. An entirely zero reference
has no such scale; provide a positive `reference_scale` in the same units, or
choose absolute mode. Gamma maps take one scale per triplet, over both side
axes. The scalar division does not remove the sign of the difference.

The sigma mode uses the supplied errors exactly. A line whose residual stays
below one sigma at every entry need not be negligible for a joint likelihood:
the covariance correlates those entries, and the parameter derivatives select
particular combinations of them. Likewise, smaller covariance diagonals do
not by themselves prove a larger Fisher figure of merit (FoM).

## Aperture moments and signed IA contributions <a name="apertures"></a>

`plot_Map3` takes a list of `(radius, values)` pairs. Each value array has shape
`[ntriplet, nradius]`; every curve uses the same coordinate grid. A reference is
one additional pair. The following example assumes that a calculation has
already supplied `radii_arcmin`, `map3`, `reference`, and `triplets`.

**Step :one:**: With the module loaded as in
[Loading the plotting functions](#loading), pass those arrays with their
physical labels.

```python
figure, axes = threepoint_plots.plot_Map3(
    map3=[(radii_arcmin, map3)],
    map3_ref=(radii_arcmin, reference),
    triplets=triplets,
    residual="percent",
    legend=["C calculation"],
    marker=["o"],
    show=None,
)
```

Omit `map3_ref` to display the actual moment. `rescale=1` then multiplies each
panel by an annotated power of ten so that populations with different signal
amplitudes remain readable. This changes the display scale only; it is not a
normalization by a fitted prediction.

`data=(radii_arcmin, observed)` and a matching `sigma` add data error bars to
an absolute-value plot. Error bars and model curves both contribute to the
computed vertical range. An optional Boolean `excluded[ntriplet]` explicitly
marks omitted panels. A zero array is otherwise drawn as a zero signal.

`plot_ia_components` accepts the same list-of-pairs structure, with shape
`[ncomponent, ncoordinate]`. The caller supplies `component_labels`,
`coordinate_label`, and `quantity_label`, including units. The function does
not infer what constitutes a component or construct their sum.

An operator decomposition differs from a decomposition into ordered
density/shear fields. Operator contributions involve the IA coefficients
$`C_1`$ (linear alignment), $`C_2`$ (tidal torque), $`C_{1\delta}`$ (density
weighting) or $`C_t`$ (velocity shear). If a coefficient appears in several
products, its separately evaluated response need not be an additive component
of the total. Supply actual components or label the arrays as responses.

The plotting function also never changes a component's sign for presentation.
If a publication displays $`-C_t`$ rather than $`C_t`$, calculate that explicitly
before plotting and put the minus sign in the panel label. This prevents a
visual convention from being mistaken for a physical sign prediction.

Step :four: of [Running the plot checks](#running) renders these
functions on saved inputs. Its `map3_absolute.png` shows the 80 entries of
the public simulated Y3 Map3 input: 20 source triplets, each at four equal
aperture radii. Each panel has its own amplitude scale, so compare its
axis as well as the curve height.

The renderer's `ia_residual_scaled.png` shows six field placements of the
saved original fastnc IA kernels on six declared test triangles. The panel
names mark the density (`d`) and intrinsic E-mode (`E`) field positions.

Each panel draws the nonlinear-power kernel minus the linear-power kernel,
in percent of the largest absolute linear-power value of that panel (the
scaled mode of Table 2). The plot compares two physical power-input
choices, not two numerical accuracies or two codes.

## Natural components as maps or slices <a name="natural"></a>

`plot_Gamma` displays a fixed-opening-angle map over two side lengths. Supply
`gamma=(theta1_arcmin, theta2_arcmin, values)`, where `values` is complex with
shape `[ntriplet, 4, ntheta1, ntheta2]`. The axes may have different lengths.

The function selects `component=0,1,2,3` and `part="real"` or `"imag"`. It
requires `opening_angle_deg`, `projection`, and the ordered `triplets`. The
vertical map axis is the second side; no source or shear-component permutation
accompanies the transpose needed by Matplotlib's image layout.

**Step :one:**: With the module loaded as in
[Loading the plotting functions](#loading), pass the map, its reference
and the declared projection.

```python
figure, axes = threepoint_plots.plot_Gamma(
    gamma=(theta1_arcmin, theta2_arcmin, gamma_centroid),
    gamma_ref=(theta1_arcmin, theta2_arcmin, gamma_without_ia),
    triplets=triplets,
    opening_angle_deg=60,
    projection="centroid",
    component=0,
    part="real",
    residual="percent",
    show=None,
)
```

All panels share a diverging color scale that retains both signs and every
finite displayed value. Optional `limits=(low, high)` must contain the complete
displayed range. When comparing separate figures, choose common limits from
both arrays; equal colors then have the same meaning. Masked ratios are grey,
not zero-valued white pixels.

`plot_natural_components` displays all four complex components along one
declared coordinate slice. Its input curves contain complex `[4,ncoordinate]`
arrays. The first row shows their real parts; the second shows their imaginary
parts.

Supply `coordinate_label`, `slice_label`, and `projection` to state what
is held fixed. The default reference comparison is an absolute difference,
because imaginary components frequently pass through zero. If needed, sigma
arrays have shape `[8,ncoordinate]`, ordered Re0 to Re3, then Im0 to Im3.

`plot_code_comparison` is a short route to the same signed line panels for
`reference[nseries,ncoordinate]` and `ported[nseries,ncoordinate]`. It defaults
to a scaled difference, rather than manufacturing a relative error at zeros.

The function does not certify the reference's provenance or calculate a
convergence tolerance. The comparison driver must record the upstream commit,
input arrays, physical choices, and numerical settings along with its
full-array error assessment. A convenient slice can illustrate that assessment
but cannot replace it.

The renderer's `gamma_map_imag.png` maps the imaginary part of
$`\Gamma^{(1)}`$ over the two triangle side lengths, at a 60 degree
opening angle. Its input is an exact polynomial-Gaussian shear reference,
with no DES cosmology or source populations. Its single label denotes one
hypothetical source field.

The imaginary component changes sign with triangle shape; replacing it by
an absolute value would discard information. The renderer's
`manifest.json` records the calculation and scale of each figure.

## Covariance blocks and parameter errors <a name="covariance"></a>

The package re-exports, without changing their behavior, the three figures
of the [shared covariance plotting module](../plot_covariances.py) that
Table 3 lists.

**Table 3.** The re-exported covariance plotting functions.

| Function | Inputs and meaning |
|---|---|
| `plot_correlation` | A covariance and optional reference; uses each matrix's own diagonal to form $`C_{ij}/\sqrt{C_{ii}C_{jj}}`$. |
| `plot_covariance_components` | A total and named signed component matrices; displays diagonal-normalized contributions or explicitly masked element ratios. |
| `plot_covariance_diagonal` | Covariance standard deviations by coordinate and panel, or their percent changes against a reference. |

For a joint data vector ordered as $`(\xi_+,\xi_-,M_{\rm ap}^3)`$, pass the
actual contiguous `block_sizes` and `block_labels`. A cross block $`C_{23}`$
correlates a two-point measurement with a three-point measurement. Deleting it
changes the statistical model; an empty-looking region of a color map is not
permission to delete it.

A matrix split into estimator blocks is also not a decomposition into
Gaussian, connected, and super-sample covariance. Label these two different
decompositions accordingly.

`plot_covariance_components` can mask element ratios where the total nearly
cancels, using its explicit `denominator_floor` argument. The line panels of
`plots.py` mask only exact zeros of the reference. Neither rule changes the
matrix. Read the [shared covariance plotting implementation](../plot_covariances.py)
for the normalizations, matrix-triangle convention, and return shapes.

`plot_parameter_errors` consumes already calculated positive marginalized
standard deviations. Pass `names`, a list of arrays `errors`, and optionally
`errors_ref`. With a reference it displays $`\sigma(p)/\sigma_{\rm ref}(p)`$ and
a horizontal line at one. This ratio is dimensionless and is **not** a percent
change.

The function performs no matrix inversion, prior addition, compression, or
treatment of unconstrained parameter directions. Those scientific choices
belong to the Fisher calculation. Without a reference, use parameters in common
units or explicitly normalized errors; unrelated parameter units should not be
compared on one unexplained vertical axis.

The renderer's `correlation.png` shows the correlation matrix of the
supplied public Y3 joint sample covariance, split into $`\xi_+`$,
$`\xi_-`$ and Map3 blocks. The labels preserve its 200 $`\xi_+`$,
200 $`\xi_-`$, and 80 Map3 entries. The cross blocks contain correlations
between distinct estimators. This picture alone does not establish the
accuracy of an analytic covariance or the numerical stability of its inverse.

## Reading Fisher accuracy diagnostics <a name="fisher-accuracy"></a>

The [derivative module](derivative_templates.py) also draws saved
numerical checks of a Fisher calculation.

**Step :one:**: Load it through the same explicit import mechanism.

```python
derivative_plots = importlib.import_module(
    "cosmolike_notebook_utils.3pcf.derivative_templates"
)
```

A Fisher calculation uses derivatives of every observable with respect
to the model parameters. A small error in a mean can become a large error
in a derivative because a finite difference divides by a small parameter
step. Apparent extra information can then be a numerical artifact.

The des_3pcf project starts from one full derivative calculation. It then
recalculates only selected derivative columns, one column per parameter,
to screen numerical settings before paying for another full calculation.
Table 4 lists the plotting functions, which keep those different checks
separately labeled.

**Table 4.** The Fisher-accuracy plotting functions of
`derivative_templates.py` and what each displays.

| Function | Supplied arrays and interpretation |
|---|---|
| `plot_noise_contributions` | One measured baseline contribution per parameter and a Boolean selection mask; heights show percentage shares of their sum |
| `plot_accuracy_screen` | Two ratios per setting: diagonal-noise expectation relative to the baseline expectation, and FoM after replacing only selected derivative columns, relative to the baseline FoM |
| `plot_full_checks` | FoMs from complete derivative recalculations at finite-difference steps $`h`$ and $`h/2`$, divided by the same fixed baseline FoM |
| `plot_xi_preflight` | Covariance-weighted distances $`\Delta\xi^{\mathsf T}C_\xi^{-1}\Delta\xi`$ of fiducial $`\xi_\pm`$ vectors under changed quadrature settings from the finest-setting vector |

The ratio figures display $`100\,(R-1)`$, where $`R`$ is the plotted ratio
and the factor 100 converts to percent. Their horizontal zero line means
agreement with the stated baseline; it is not a chosen scientific
tolerance. An unavailable or rank-unresolved ratio remains a gap.
Exact-zero $`\xi_\pm`$ differences are reported and omitted from the
logarithmic plot rather than replaced by an arbitrary positive floor.

The noise estimate assumes approximately independent evaluation errors.
Interpolation kinks and coherent derivative changes need different checks.
A small omitted-column share at the baseline does not bound that column's
error at another setting. Replacing selected columns does not calculate a
full finer-grid Fisher matrix.

The des_3pcf notebook `EXAMPLE_FISHER_ACCURACY.ipynb` reads those
distinctions from saved results. The
[accuracy guide](../../cosmolike/3pcf/README.md#accuracy-controls)
explains the estimator and its assumptions. None of these plotters imports
a compiled physical model or estimates an unmeasured FoM.

## Derivative shapes and parameter degeneracy <a name="derivative-shapes"></a>

A derivative gives the pattern of changes across the data vector when one
parameter moves. Proportional patterns can imitate each other. The
[derivative module](derivative_templates.py) fits one response with another
and draws the part that the fit cannot reproduce.

**Step :one:**: Load it through the same explicit import mechanism,
unless the Fisher-accuracy step above has already loaded it.

```python
derivative_plots = importlib.import_module(
    "cosmolike_notebook_utils.3pcf.derivative_templates"
)
```

`compare_templates` receives two responses
$`a_i=\Delta_p\partial\mu_i/\partial p`$ and
$`b_i=\Delta_q\partial\mu_i/\partial q`$, where $`\mu_i`$ is the mean
prediction of data-vector row $`i`$.

It also receives the full covariance and a Boolean selection of the
two-point rows. The intervals $`\Delta_p,\Delta_q`$ are explicit physical
parameter scales; the function assigns no priors.

The function returns $`a_i/\sqrt{C_{ii}}`$ and $`b_i/\sqrt{C_{ii}}`$ for
plotting. This normalization keeps individual angles and source labels
attached to their measurements. It does not divide by a possibly vanishing
mean or make correlated measurements independent.

One coefficient $`c`$ minimizes $`(a-cb)^{\mathsf T}C^{-1}(a-cb)`$ over the
$`\xi_\pm`$ rows; another uses every joint row. Applying the first
coefficient to the aperture rows without refitting tests whether the same
parameter exchange imitates the third-order measurement.

The returned squared norms include the cross-covariance and separate
the $`\xi_\pm`$ contribution from the Map3 contribution conditional on
$`\xi_\pm`$. The plotted residuals stay in individual row-error units;
their sum of squares is generally not that joint norm.

`plot_derivative_templates` receives per-panel angles, two normalized
derivative curves and the residuals from the two fits. It draws derivatives
above residuals, shares a linear vertical range within each row and uses
logarithmic angular axes. `show=None` returns the figure and axes.

The des_3pcf notebook `notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb`
compares the alignment amplitude $`A_1`$ with the primordial amplitude
$`A_s`$ in NLA, the nonlinear alignment model.

The notebook also compares $`A_1`$ with the tidal-torque amplitude $`A_2`$
in TATT, the tidal alignment and tidal torquing model. Both comparisons
follow the scaled-response construction of the fingers-of-God note
(`notes/fog_parameter_degeneracy_study/` in the lssty1xdesi project).

The notebook selects the source bins to display; it does not refit
coefficients on that subset.

The signed overlap of the two derivatives measures their relative shape
in the covariance metric. Its magnitude can increase even when added
measurements reduce parameter errors: absolute information can grow too.
This two-parameter fit fixes other parameters. A forecast marginalizing
cosmology, calibration and other IA parameters answers a different question.

## IA operators and ordered placements <a name="ia-operators"></a>

`plot_ia_operator_placement(radius, values, title="", show=1)` takes
increasing equal-aperture radii in arcminutes and signed moments `[5,8,nrow]`.
The operator axis is gravity, linear alignment, density weighting, tidal
torque, velocity shear. The placement axis is GGG, GGI, GIG, IGG, GII, IIG,
IGI, III: each letter says whether that galaxy contributes gravitational (G)
or intrinsic (I) shear.

Its left panel divides each operator's placement sum by the gravity-only
GGG moment. The right panel groups only the higher-order TATT placements
(density weighting and tidal torque), excluding linear alignment and
velocity shear. Negative values retain their physical sign.

Each legend lies outside the data axes, and a clearance check raises
`ValueError` when a legend overlaps a panel. The calculation lives in the
native `TransformPlan.aperture_components` method;
`plot_ia_operator_placement` only plots its signed terms and their total.

## Style, errors and label checks <a name="style"></a>

The line figures of `plots.py` take the option names of the data-vector
plotting functions: `legendloc`, `legendfontsize`, `xaxislabelsize`,
`yaxislabelsize`, `xaxisticklabelsize`, `yaxisticklabelsize`, `bintextpos`,
`bintextsize`, and `markersize`. Curve style sequences cycle when shorter
than the curve list.

Supplying `param` gives one sweep value per curve and uses the same
normalization for curve colors and their colorbar. `colorbar=0` suppresses
that bar; `colorbarshrink` controls its height. Avoid legends with dozens
of parameter values when a labeled colorbar explains them.

For line panels, `bintextpos=None` places component labels above the axes,
keeping them clear of extrema or zero crossings. A requested position
inside the panel stays where it is when the label is clear of the curves,
markers, error bars and other text. Otherwise the label moves to the first
clear corner, and above the panel when no corner is clear.

Moving a label never changes a vertical range: comparison, rescaled and
absolute panels keep the ranges described below. A logarithmic axis with
only a few aperture radii labels the supplied radii rather than crowding
logarithmic minor tick labels into each panel.

Residual and rescaled line panels share a vertical range within each row and
omit duplicated interior tick labels. Ranges computed from the data include
zero and add ten-percent padding. Ordinary absolute-value panels retain their
own amplitude ranges. `ylim` is an explicit display choice in the final
displayed units. Set STIX fonts and figure resolution in the notebook or
rendering script; the functions do not mutate global Matplotlib style.

Call `check_figure_labels(figure=figure)` before saving a line figure.
It draws the final layout and refuses labels or legends that touch the
visible line segments, markers, error bars or filled patches, including
the zero reference line. It also refuses a shared legend that extends
beyond the figure. The des_3pcf notebook `EXAMPLE_FEEDBACK_SCENARIOS.ipynb`
uses this check after choosing empty corners for its panel labels.

The helper supports rectangular clipping, markers at every supplied point
and error-bar line collections. It refuses custom clip shapes, marker
subsets and other collections, whose visible locations it has not checked.
Move a label or change the figure layout when the check fails, then render
and inspect the saved image as well.

Most functions follow the error convention of the data-vector plotting
functions: malformed input prints one message, `Bad Input (<figure>): <problem>`,
and returns `0`. Table 5 gives the behavior of each function of this folder.
The three covariance figures of Table 3 raise `ValueError` before creating
a figure and do not check their labels.

**Table 5.** What each function does with malformed input, and with a
label or legend that covers the data.

| Function | Malformed input | Label or legend over the data |
|---|---|---|
| `plot_Map3` | prints `Bad Input (Map3)`, returns `0` | moves the panel label; legend not checked |
| `plot_ia_components` | prints `Bad Input (IA components)`, returns `0` | moves the panel label; legend not checked |
| `plot_natural_components` | prints `Bad Input (natural components)`, returns `0` | moves the panel label; legend not checked |
| `plot_Gamma` | prints `Bad Input (Gamma map)`, returns `0` | not checked |
| `plot_code_comparison` | prints `Bad Input (code comparison)` for a reference without two axes, otherwise `Bad Input (IA components)`; returns `0` | moves the panel label; legend not checked |
| `plot_parameter_errors` | prints `Bad Input (parameter errors)`, returns `0` | raises `ValueError` |
| `plot_noise_contributions` | prints `Bad Input (noise contributions)`, returns `0` | raises `ValueError` |
| `plot_accuracy_screen` | prints `Bad Input (FoM ratios)`, returns `0` | raises `ValueError` |
| `plot_full_checks` | prints `Bad Input (FoM ratios)`, returns `0` | raises `ValueError` |
| `plot_xi_preflight` | prints `Bad Input (xi preflight)`, returns `0` | draws no legend |
| `plot_derivative_templates` | prints `Bad Input (derivative templates)`, returns `0` | raises `ValueError` |
| `compare_templates` | raises `ValueError`; a covariance that is not positive definite raises `numpy.linalg.LinAlgError` | draws no figure |
| `plot_ia_operator_placement` | prints `Bad Input (IA operator placement)`, returns `0` | raises `ValueError` |
| `check_figure_labels` | raises `ValueError` for custom clip shapes, marker subsets and collections other than error bars | raises `ValueError` naming the label, or when a shared legend leaves the figure |

The plotting functions close their figure before raising a clearance
`ValueError`. A valid call returns `(figure, axes)` when `show=None`;
otherwise it displays the figure and returns `None`. Every plotting
function of this folder uses `show=1` by default.

A returned plot is a presentation of supplied arrays, not a check of
their physical units, source-kernel normalization, positive definiteness, or
agreement with a published inference.

### Running the plot checks <a name="running"></a>

The two scripts under `tests/` (Table 1) draw figures from saved arrays
and run no compiled calculation. Assume Cocoa is installed, the des_3pcf
project is in `Cocoa/projects/des_3pcf`, and the working directory is
`cocoa/Cocoa`.

**Step :one:**: Activate Cocoa's project and library paths, then enter the
Cosmolike Core folder.

```bash
source start_cocoa.sh
cd external_modules/code/cosmolike_core
```

**Step :two:**: Give OpenMP and BLAS one thread each.

- Linux

      export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS

      export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :three:**: Run the array checks of the `plots.py` and
`derivative_templates.py` figures.

```bash
python -m pytest --import-mode=importlib \
  cosmolike_notebook_utils/3pcf/tests/test_plots.py
```

**Step :four:**: Render the figures. They go into
`projects/des_3pcf/chains/3pcf_plot_examples/`, the default output
folder of `render_examples.py`, and stay in the project. Replace
`/absolute/path/to/Cocoa` with the full path of the `Cocoa` folder.

```bash
python cosmolike_notebook_utils/3pcf/tests/render_examples.py \
  --project-dir /absolute/path/to/Cocoa/projects/des_3pcf
```

The renderer adds no figure title or legend title of its own. It
writes `manifest.json` next to the figures, which names the input of each
figure. It reads three inputs:

- public Y3 input files, checked against their Git blob hashes;
- a saved reference generated by the pinned fastnc source;
- an analytic Gaussian shear reference.

The public Y3 Map3 array is a supplied simulated data vector, not a C
prediction or an observed-sky measurement. Analytic shear examples have no
DES source model. The small illustrative parameter-error display tests the
plot convention and is not a Fisher forecast.

## Appendices about the published figures and codes <a name="appendix_sources"></a>

### FAQ: How do these figures relate to the DES papers? <a name="sources"></a>

The array arrangements follow the scientific questions illustrated in the
DES three-point papers:

- In [the joint two-/three-point analysis](https://arxiv.org/abs/2503.03964),
  Map3 panels and the $`C_{22}`$, $`C_{33}`$, and $`C_{23}`$ blocks describe
  different parts of one likelihood.
- In [the TATT three-point study](https://arxiv.org/abs/2601.09133), the
  first two figures show real natural-component maps at a fixed opening
  angle. Later figures separate alignment responses, signed operator
  contributions, and ordered field contributions.

The helpers here provide those array layouts and comparison definitions.
They do not infer the papers' scale cuts, fit their parameters, recover
unpublished input arrays, or reproduce their posteriors.

### FAQ: Which codes does the calculation build on? <a name="credits"></a>

The numerical calculation credits Sunao Sugiyama's
[fastnc TATT branch](https://github.com/git-sunao/fastnc/tree/tatt) and Rafael
Gomes's [3pcf_integrator](https://github.com/rchgomes/3pcf_integrator) and
[desy6-3pcf](https://github.com/rchgomes/desy6-3pcf). The plotting conventions
also follow the [data-vector](../plot_datavectors.py) and
[covariance](../plot_covariances.py) functions of this package.

The helpers here implement no upstream scientific kernel. The original-code
comparison belongs to the DES three-point project (des_3pcf), with its
pinned source and input records.
